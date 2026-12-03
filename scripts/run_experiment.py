"""Unified experiment runner: E1 (inner loop only) and the Phase 2 outer-loop arms.

    uv run python scripts/run_experiment.py --config configs/exp_fake.yaml
    uv run python scripts/run_experiment.py --config configs/exp_haiku_leduc.yaml --dry-run
    uv run python scripts/run_experiment.py --config configs/exp_haiku_leduc.yaml --yes

1. Start programs: n_starts per game, generated with the E1 prompt and sample
   indices 0..n_starts-1 (so cached E1 generations are reused for free), or
   copied from start_programs_dir.
2. Round 0 is exactly E1: every valid start is tuned with each seed and the
   E1 gap table is reported. `rounds: 0` stops here.
3. Each (game, start, arm) chain runs the outer loop (capstrat.loop.outer).
   Chains run in threads; program checks and leak reports run on the main
   thread (SIGALRM timeouts); tuning runs in a process pool.
4. report.md / report.json and one plot per game.

Money safety: before any LLM call the runner prints the worst-case number of
uncached calls and an estimated cost; a paid client (anthropic, openrouter)
refuses to run without --yes. The client's max_cost_usd spend cap is always
enforced; once reached, chains stop cleanly and the report is still written.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml
from run_e1 import _stats, aggregate_game, generate_and_tune, go_no_go, tune_all, validate_pipeline_client
from run_tune import DEFAULT_MAX_REPAIR_FRAC, git_commit

from capstrat.resources import resolve_workers
from capstrat.eval import uniform_exploitability
from capstrat.eval.reference import REFERENCE_ITERATIONS, cfr_plus_reference
from capstrat.games import get_adapter
from capstrat.gen import DEFAULT_MAX_ATTEMPTS, PROMPT_VERSION, GenResult, build_prompt, check_program, generate_many, slugify
from capstrat.gen.generate import MainThreadExecutor
from capstrat.gen.revise import REVISE_PROMPT_VERSION, revise_sample_index
from capstrat.llm import client_kind_is_paid
from capstrat.llm.anthropic_client import price_for
from capstrat.llm.base import Message
from capstrat.program import load_program
from capstrat.loop.outer import (
    ARMS,
    Hooks,
    OuterResult,
    RoundRecord,
    TuneConfig,
    Tuned,
    _leaks_inline,
    _tune_job,
    best_of_runs,
    run_outer,
    tune_jobs,
)

DEFAULTS = {
    "games": ["leduc"],
    "n_starts": 8,
    "rounds": 0,  # 0 = inner loop only, i.e. exactly E1
    "arms": list(ARMS),
    "patience": 3,
    "tuner": "cma",
    "tuner_kwargs": {},
    "budget": 1000,
    "seeds": 1,
    "workers": None,  # tuning processes
    "llm_workers": 4,  # concurrent chains / generation threads
    "pipeline": False,  # overlap finalized start generation with round-zero tuning
    "max_attempts": DEFAULT_MAX_ATTEMPTS,
    "max_tokens": 16000,  # per generation call (first drafts, best_of_n)
    "max_tokens_revise": 32000,  # per revision call; thinking must not exhaust it
    "max_repair_frac": DEFAULT_MAX_REPAIR_FRAC,
    "k_leaks": 8,
    "revise_memory": 0,  # last k rejected tuned revisions shown to full/tune_score
    "edit_mode": "full",  # targeted asks the full arm to fix only its top leak
    "cache_dir": "results/llm_cache",
    "log_path": "results/llm_logs/calls.jsonl",
    "start_programs_dir": None,  # a dir of sample_XXX.py, or one with a <game>/ subdir per game
    "cfr_cache": "results/cfr_cache/reference.json",
    "out": "results/experiments",
    "provenance": {},  # model revision, quantization and serving environment, when known
}

#: Token assumptions for the cost preview (input, output) per call.
GEN_TOKENS = (3_000, 7_000)
REVISE_TOKENS = (6_000, 7_000)
MAX_TOKENS = 16_000  # what generate/revise send; part of the cache key


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    unknown = sorted(set(cfg) - set(DEFAULTS) - {"client"})
    if unknown:
        raise ValueError(f"unknown keys in {path}: {unknown}")
    if "client" not in cfg:
        raise ValueError(f"{path} has no `client:` section")
    cfg = {**DEFAULTS, **cfg}
    cfg["workers"] = resolve_workers(cfg["workers"], (cfg["tuner_kwargs"] or {}).get("n_jobs", 1))
    if not isinstance(cfg["provenance"], dict):
        raise ValueError(f"provenance in {path} must be a mapping")
    bad = sorted(set(cfg["arms"]) - set(ARMS))
    if bad:
        raise ValueError(f"unknown arms {bad}; choose from {list(ARMS)}")
    validate_revision_options(cfg)
    return cfg


def validate_revision_options(cfg: dict) -> None:
    if not isinstance(cfg.get("pipeline", False), bool):
        raise ValueError("pipeline must be a boolean")
    memory = cfg["revise_memory"]
    if isinstance(memory, bool) or not isinstance(memory, int) or memory < 0:
        raise ValueError("revise_memory must be a non-negative integer")
    if memory and any(arm not in ("full", "tune_score") for arm in cfg["arms"]):
        raise ValueError("revise_memory is supported only for tuned revision arms (full, tune_score)")
    mode = cfg.get("edit_mode", "full")
    if mode not in ("full", "targeted"):
        raise ValueError("edit_mode must be 'full' or 'targeted'")
    if mode == "targeted" and any(arm != "full" for arm in cfg["arms"]):
        raise ValueError("targeted edit_mode is supported only for the full arm")


def start_dir_for(cfg: dict, game: str) -> Path | None:
    if not cfg.get("start_programs_dir"):
        return None
    base = Path(cfg["start_programs_dir"])
    return base / game if (base / game).is_dir() else base


# ---------------------------------------------------------------- cost preview


def _price(client) -> tuple[float, float] | None:
    """USD per MTok (input, output) of the underlying client; (0, 0) for local ones, None if unknown."""
    inner = getattr(client, "inner", client)
    kind = getattr(inner, "kind", None)
    if kind == "ollama" or type(inner).__name__ == "FakeClient" or (
        kind == "openai_compat" and getattr(inner, "is_paid", True) is False
    ):
        return (0.0, 0.0)
    input_price = getattr(inner, "input_price_per_million", None)
    output_price = getattr(inner, "output_price_per_million", None)
    if input_price is not None and output_price is not None:
        return (input_price, output_price)
    model = getattr(inner, "model", None)
    return price_for(model) if model else None


def _first_call_cached(client, game: str, sample_index: int) -> bool:
    is_cached = getattr(client, "is_cached", None)
    if is_cached is None:
        return False
    system, user = build_prompt(get_adapter(game))
    return is_cached(system, [Message("user", user)], MAX_TOKENS, sample_index)


def preview(cfg: dict, client) -> dict:
    """Worst-case uncached LLM calls and estimated cost, before anything is sent.

    A generation whose first call is cached is assumed fully cached: checks are
    deterministic, so its contract retries were cached by the same earlier
    run. Revision prompts depend on tuning results, so they are all counted as
    uncached (the worst case).
    """
    n, rounds, att = cfg["n_starts"], cfg["rounds"], cfg["max_attempts"]
    feedback_arms = [a for a in cfg["arms"] if ARMS[a].feedback is not None] if rounds else []
    gen_first = 0
    for game in cfg["games"]:
        if start_dir_for(cfg, game) is None:
            gen_first += sum(not _first_call_cached(client, game, i) for i in range(n))
        if rounds and "best_of_n" in cfg["arms"]:
            gen_first += sum(
                not _first_call_cached(client, game, revise_sample_index(s, "best_of_n", r))
                for s in range(n)
                for r in range(1, rounds + 1)
            )
    rev_first = len(cfg["games"]) * n * rounds * len(feedback_arms)
    price = _price(client)

    def cost(gen: int, rev: int) -> float | None:
        if price is None:
            return None
        per = lambda tok: (tok[0] * price[0] + tok[1] * price[1]) / 1e6  # noqa: E731
        return gen * per(GEN_TOKENS) + rev * per(REVISE_TOKENS)

    def ceiling(gen: int, rev: int) -> float | None:
        # Every call spends its whole max_tokens (e.g. thinking that never finishes).
        if price is None:
            return None
        per = lambda tin, tout: (tin * price[0] + tout * price[1]) / 1e6  # noqa: E731
        return gen * per(GEN_TOKENS[0], cfg["max_tokens"]) + rev * per(REVISE_TOKENS[0], cfg["max_tokens_revise"])

    return {
        "generation_calls_first": gen_first,
        "revision_calls_first": rev_first,
        "worst_case_calls": (gen_first + rev_first) * att,
        "expected_calls": gen_first + rev_first,
        "worst_case_cost_usd": cost(gen_first * att, rev_first * att),
        "expected_cost_usd": cost(gen_first, rev_first),
        "ceiling_cost_usd": ceiling(gen_first * att, rev_first * att),
        "price_per_mtok": price,
        "max_cost_usd": getattr(client, "max_cost_usd", None),
    }


def print_preview(p: dict, cfg: dict, client_name: str) -> None:
    def usd(x):
        return "unknown (no price for this model)" if x is None else f"${x:.2f}"

    price = p["price_per_mtok"]
    pr = "unknown" if price is None else f"${price[0]:.2f} in / ${price[1]:.2f} out per MTok"
    print(f"LLM call preview for {client_name} ({pr}):")
    print(
        f"  games {cfg['games']}, {cfg['n_starts']} starts, {cfg['rounds']} rounds, arms {cfg['arms'] if cfg['rounds'] else '(none: E1 only)'}"
    )
    print(f"  uncached generations (starts + best_of_n): {p['generation_calls_first']}")
    print(f"  revisions (all assumed uncached): {p['revision_calls_first']}")
    print(
        f"  worst case incl. {cfg['max_attempts'] - 1} contract retries each: {p['worst_case_calls']} calls, est. {usd(p['worst_case_cost_usd'])}"
    )
    print(f"  without retries: {p['expected_calls']} calls, est. {usd(p['expected_cost_usd'])}")
    print(
        f"  ceiling (every call, retries included, uses its full max_tokens "
        f"{cfg['max_tokens']}/{cfg['max_tokens_revise']}): {usd(p['ceiling_cost_usd'])}"
    )
    print(
        f"  (estimates: {GEN_TOKENS[0] // 1000}K in / {GEN_TOKENS[1] // 1000}K out per generation, "
        f"{REVISE_TOKENS[0] // 1000}K in / {REVISE_TOKENS[1] // 1000}K out per revision)"
    )
    cap = p["max_cost_usd"]
    print(f"  spend cap (max_cost_usd): {'none' if cap is None else f'${cap:.2f}'}", flush=True)


# ---------------------------------------------------------------- starts and round 0


def load_starts(cfg: dict, game: str, dest: Path) -> list[GenResult]:
    """Copy sample_000..n-1 from start_programs_dir and check them (no LLM calls)."""
    src = start_dir_for(cfg, game)
    adapter = get_adapter(game)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(cfg["n_starts"]):
        path = src / f"sample_{i:03d}.py"
        if not path.exists():
            raise FileNotFoundError(f"start program {path} is missing (n_starts={cfg['n_starts']})")
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        code = dest / path.name
        shutil.copyfile(path, code)
        checked = check_program(code.read_text(), adapter)
        g = GenResult(
            game=game,
            client=meta.get("client", "start_programs_dir"),
            sample_index=i,
            prompt_version=meta.get("prompt_version", PROMPT_VERSION),
            valid=checked.valid,
            error=checked.error,
            attempts=meta.get("attempts", 0),
            compliant=bool(checked.audit and checked.audit.compliant),
            code_path=str(code.resolve()),
            n_params=len(checked.program.params) if checked.program else None,
            cost_usd=0.0,  # paid for by an earlier run, not this one
        )
        if checked.eval is not None:
            g.expl_init, g.expl_init_normalized, g.n_repaired = (
                checked.eval.exploitability,
                checked.eval.normalized,
                checked.eval.n_repaired,
            )
        if checked.audit is not None:
            a = checked.audit
            g.repair_frac_init, g.repair_frac_max_random = a.repair_frac_init, a.repair_frac_max_random
            g.n_hidden_constants, g.unused_params = len(a.hidden_constants), list(a.unused_params)
            g.ignores_private_info, g.no_effect_params = a.ignores_private_info, a.no_effect_params
        (dest / f"sample_{i:03d}.json").write_text(json.dumps(_jsonable(g.to_dict()), indent=2) + "\n")
        out.append(g)
    return out


def round0_records(adapter, gen: GenResult, runs: list[dict]) -> tuple[RoundRecord, RoundRecord]:
    """(tuned, untuned) round-0 records of one start, from its E1 tuning runs and its generation check."""
    uniform = uniform_exploitability(adapter)
    if not gen.valid:
        bad = RoundRecord(0, gen.code_path, False, False, error=gen.error)
        return bad, bad
    theta0 = load_program(gen.code_path, adapter.name).init_theta()
    untuned = RoundRecord(
        0, gen.code_path, True, True, theta0, gen.expl_init, gen.expl_init / uniform, gen.expl_init / uniform
    )
    t = best_of_runs(runs)
    if t.error:
        return RoundRecord(0, gen.code_path, False, False, error=t.error), untuned
    tuned = RoundRecord(
        0, gen.code_path, True, True, t.theta, t.exploitability, t.exploitability / uniform, t.exploitability / uniform,
        tune_runs=runs,
    )
    return tuned, untuned


# ---------------------------------------------------------------- chains


def run_chains(client, cfg: dict, starts: dict, out: Path) -> dict[str, dict[str, list[OuterResult]]]:
    """Run every (game, start, arm) chain; return results[game][arm] in start order."""
    tune_cfg = TuneConfig(cfg["tuner"], cfg["budget"], cfg["seeds"], cfg["tuner_kwargs"] or {}, cfg["max_repair_frac"])
    main = MainThreadExecutor()
    results: dict[str, dict[str, list]] = {g: {a: [] for a in cfg["arms"]} for g in starts}

    tuning_chains = sum(
        tuned.valid and ARMS[arm].tune
        for recs in starts.values()
        for tuned, untuned in recs
        for arm in cfg["arms"]
    )
    useful_jobs = min(max(1, cfg["llm_workers"]), tuning_chains) * cfg["seeds"]
    workers = resolve_workers(cfg.get("workers"), (cfg["tuner_kwargs"] or {}).get("n_jobs", 1))
    with ProcessPoolExecutor(max_workers=min(workers, max(1, useful_jobs))) as procs:

        def tune(game: str, path: str, tc: TuneConfig) -> Tuned:
            futs = [procs.submit(_tune_job, j) for j in tune_jobs(game, path, tc)]
            return best_of_runs([f.result() for f in futs])

        hooks = Hooks(
            check=lambda code, adapter: main.run(check_program, code, adapter),
            leaks=lambda adapter, path, theta: main.run(_leaks_inline, adapter, path, theta),
            tune=tune,
        )

        def chain(game: str, i: int, arm: str, rec0: RoundRecord) -> OuterResult:
            res = run_outer(
                client,
                game,
                rec0.code_path,
                arm,
                cfg["rounds"],
                cfg["patience"],
                tune_cfg,
                out_dir=out / game / arm / f"start_{i:03d}",
                start_index=i,
                start=rec0,
                hooks=hooks,
                max_attempts=cfg["max_attempts"],
                k_leaks=cfg["k_leaks"],
                max_tokens_generate=cfg["max_tokens"],
                max_tokens_revise=cfg["max_tokens_revise"],
                revise_memory=cfg["revise_memory"],
                edit_mode=cfg.get("edit_mode", "full"),
            )
            print(
                f"  {game} {arm} start {i:03d}: {res.stopped}, best norm {res.best.normalized:.4f} "
                f"(round 0 {res.records[0].normalized:.4f}), {res.llm_calls} calls",
                flush=True,
            )
            return res

        with ThreadPoolExecutor(max_workers=max(1, cfg["llm_workers"])) as threads:
            jobs = []
            for game, recs in starts.items():
                for i, (tuned, untuned) in enumerate(recs):
                    if not tuned.valid and not untuned.valid:
                        continue
                    for arm in cfg["arms"]:
                        rec0 = tuned if ARMS[arm].tune else untuned
                        if rec0.valid:
                            jobs.append((game, arm, threads.submit(chain, game, i, arm, rec0)))
            main.serve_until([f for _, _, f in jobs])
            for game, arm, f in jobs:
                results[game][arm].append(f.result())
    return results


# ---------------------------------------------------------------- report


def arm_stats(res: list[OuterResult], rounds: int) -> dict:
    curves = [r.curve() for r in res]
    per_round = [_stats([c[i] for c in curves if c[i] is not None]) for i in range(rounds + 1)]
    improved = [c[-1] < c[0] - 1e-12 for c in curves if c[0] is not None and c[-1] is not None]
    n_rev = sum(r.n_revisions for r in res)
    stopped: dict[str, int] = {}
    for r in res:
        stopped[r.stopped] = stopped.get(r.stopped, 0) + 1
    return {
        "n_starts": len(res),
        "per_round": per_round,
        "final": per_round[-1],
        "share_improved": sum(improved) / len(improved) if improved else None,
        "n_revisions": n_rev,
        "valid_revision_rate": sum(r.n_valid_revisions for r in res) / n_rev if n_rev else None,
        "n_accepted": sum(sum(x.accepted for x in r.records[1:]) for r in res),
        "llm_calls": sum(r.llm_calls for r in res),
        "llm_cost_usd": sum(r.new_cost_usd for r in res),
        "llm_cost_recorded_usd": sum(r.cost_usd for r in res),
        "stopped": stopped,
        "curves": curves,
    }


def _f(x) -> str:
    return "n/a" if x is None else (f"{x:.2e}" if x != 0 and abs(x) < 1e-3 else f"{x:.4f}")


def _miq(s: dict) -> str:
    return "n/a" if s["median"] is None else f"{_f(s['median'])} [{_f(s['q25'])}, {_f(s['q75'])}]"


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def plot_game(game: str, arms: dict[str, dict], refs: dict, rounds: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Categorical slots in fixed arm order (validated palette; markers are the secondary encoding).
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    markers = ["o", "s", "^", "D", "v"]
    # Arm lines often end close together, so identity comes from a legend
    # outside the plot plus distinct markers rather than end labels.
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    x = list(range(rounds + 1))
    for j, arm in enumerate(ARMS):
        if arm not in arms:
            continue
        med = [s["median"] for s in arms[arm]["per_round"]]
        if all(m is None for m in med):
            continue
        ax.plot(x, med, color=colors[j], linewidth=2, marker=markers[j], markersize=6, label=arm, zorder=3)
    for n, r in refs.items():
        ax.axhline(r["normalized"], color="#b9b8b2", linewidth=1, linestyle="--", zorder=1)
        ax.annotate(f"CFR+ {n} it", xy=(0, r["normalized"]), xytext=(2, 3), textcoords="offset points", fontsize=7, color="#52514e")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xlabel("round (0 = start program)")
    ax.set_ylabel("best-so-far normalized exploitability\n(median over starts, log scale)")
    ax.set_title(f"{game}: outer loop by arm", fontsize=10, loc="left")
    ax.grid(True, which="major", axis="y", color="#e6e5e0", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_md(meta: dict, e1: dict, decision: dict, arms: dict, refs: dict, cfg: dict) -> str:
    lines = [
        f"# Experiment: {meta['client']}",
        "",
        f"{meta['date']}, commit `{meta['git_commit']}`, prompts `{PROMPT_VERSION}` / `{REVISE_PROMPT_VERSION}`, "
        f"tuner {cfg['tuner']} x {cfg['budget']} evals x {cfg['seeds']} seeds, {cfg['n_starts']} starts, "
        f"{cfg['rounds']} rounds, patience {cfg['patience']}. Spend: {meta['spend_cap_note']}.",
        "",
        f"LLM calls this run: {meta['llm_calls']} ({meta['llm_calls_uncached']} uncached), new spend ${meta['llm_cost_usd']:.4f}.",
        "",
    ]
    if cfg.get("provenance"):
        lines += ["## Model and server provenance", "", "```json", json.dumps(cfg["provenance"], indent=2), "```", ""]
    lines += [
        "## Round 0 (E1 gap table)",
        "",
        "Normalized exploitability (uniform random = 1), median [IQR] over valid starts. θ* is the best over seeds.",
        "",
        "| game | valid/n | Expl(θ_LLM) | Expl(θ*) best | param gap frac | CFR+ " + " / ".join(map(str, REFERENCE_ITERATIONS)) + " it |",
        "|---|---|---|---|---|---|",
    ]
    for g, a in e1.items():
        ref = " / ".join(_f(refs[g][n]["normalized"]) for n in REFERENCE_ITERATIONS)
        lines.append(
            f"| {g} | {a['n_valid']}/{a['n']} | {_miq(a['expl_llm_norm'])} | {_miq(a['expl_star_best_norm'])} | "
            f"{_miq(a['param_gap_frac'])} | {ref} |"
        )
    lines += ["", f"E1 rule: **{decision['verdict']}** ({decision['reason']}).", ""]
    if cfg["rounds"]:
        lines += [
            "## Outer loop",
            "",
            "Best-so-far normalized exploitability, median [IQR] over starts (a chain that stopped early keeps its "
            "last value). Tuning arms start from the tuned start program (θ*), no-tune arms from its init θ. "
            "improved = final < round 0. valid rev = valid revision rounds / recorded revision rounds, "
            "including rounds skipped when no target leak is available. Cost counts uncached calls.",
            "",
        ]
        for g, by_arm in arms.items():
            lines += [f"### {g}", "", f"![{g}]({g}_outer.png)", ""]
            head = "| arm | n | " + " | ".join(f"round {i}" for i in range(cfg["rounds"] + 1))
            lines += [head + " | improved | valid rev | accepted | calls | cost | stopped |"]
            lines += ["|---|---|" + "---|" * (cfg["rounds"] + 1) + "---|---|---|---|---|---|"]
            for arm, st in by_arm.items():
                cells = " | ".join(_miq(s) for s in st["per_round"])
                stopped = ", ".join(f"{k} {v}" for k, v in sorted(st["stopped"].items()))
                lines.append(
                    f"| {arm} | {st['n_starts']} | {cells} | {_pct(st['share_improved'])} | {_pct(st['valid_revision_rate'])} | "
                    f"{st['n_accepted']} | {st['llm_calls']} | ${st['llm_cost_usd']:.4f} | {stopped} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def _jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


# ---------------------------------------------------------------- driver


def run_experiment(cfg: dict, client, out_dir: str | Path) -> dict:
    """Run with an already-built client (after the preview/confirmation); write the report and return it."""
    cfg = {**DEFAULTS, **cfg}
    cfg["workers"] = resolve_workers(cfg["workers"], (cfg["tuner_kwargs"] or {}).get("n_jobs", 1))
    validate_revision_options(cfg)
    if cfg["pipeline"] and not cfg.get("start_programs_dir"):
        validate_pipeline_client(cfg, client)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    if cfg["pipeline"] and not cfg.get("start_programs_dir"):
        destinations = {game: out / game / "starts" for game in cfg["games"]}
        gens, runs = generate_and_tune(client, cfg, destinations, cfg["n_starts"], cfg["max_tokens"])
    else:
        gens: dict[str, list[GenResult]] = {}
        for game in cfg["games"]:
            dest = out / game / "starts"
            if start_dir_for(cfg, game) is not None:
                print(f"loading {cfg['n_starts']} start programs for {game} from {start_dir_for(cfg, game)}", flush=True)
                gens[game] = load_starts(cfg, game, dest)
            else:
                print(f"generating {cfg['n_starts']} start programs for {game}", flush=True)
                gens[game] = generate_many(client, game, cfg["n_starts"], dest, cfg["llm_workers"], cfg["max_attempts"], cfg["max_tokens"])
            print(f"  {game}: {sum(g.valid for g in gens[game])}/{len(gens[game])} valid", flush=True)
        runs = tune_all(gens, cfg)
    e1 = {g: aggregate_game(g, rs, runs) for g, rs in gens.items()}
    decision = go_no_go(e1)
    starts = {
        g: [round0_records(get_adapter(g), gen, runs.get(gen.code_path, [])) for gen in rs] for g, rs in gens.items()
    }
    refs = {g: cfr_plus_reference(get_adapter(g), REFERENCE_ITERATIONS, cfg["cfr_cache"]) for g in cfg["games"]}

    results = run_chains(client, cfg, starts, out) if cfg["rounds"] > 0 else {}
    arms = {g: {a: arm_stats(rs, cfg["rounds"]) for a, rs in by.items() if rs} for g, by in results.items()}
    arms = {g: by for g, by in arms.items() if by}  # games where no start was valid have no chains

    # Usage of this run: start generations plus every round of every chain.
    gen_calls = [c for rs in gens.values() for g in rs for c in g.calls]
    recs = [r for by in results.values() for rs in by.values() for res in rs for r in res.records[1:]]
    n_calls = len(gen_calls) + sum(r.llm_calls for r in recs)
    n_cached = sum(bool(c.get("cached")) for c in gen_calls) + sum(r.cached_calls for r in recs)
    new_cost = sum(c["cost_usd"] or 0.0 for c in gen_calls if not c.get("cached")) + sum(r.new_cost_usd for r in recs)
    capped = sum(g.spend_cap_hit for rs in gens.values() for g in rs)
    capped_chains = sum(st["stopped"].get("spend_cap", 0) for by in arms.values() for st in by.values())
    note = (
        f"spend cap reached ({capped} start generations, {capped_chains} chains stopped by it)"
        if capped or capped_chains
        else "spend cap not reached"
    )
    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "client": client.name,
        "config": cfg,
        "prompt_version": PROMPT_VERSION,
        "revise_prompt_version": REVISE_PROMPT_VERSION,
        "llm_calls": n_calls,
        "llm_calls_uncached": n_calls - n_cached,
        "llm_cost_usd": new_cost,
        "spend_cap_note": note,
        "total_wall_s": time.perf_counter() - start,
    }
    report = {
        "meta": meta,
        "cfr_plus_reference": refs,
        "e1": {"decision": decision, "games": e1},
        "outer": {g: {a: {k: v for k, v in st.items()} for a, st in by.items()} for g, by in arms.items()},
        "chains": {g: {a: [r.to_dict() for r in rs] for a, rs in by.items()} for g, by in results.items()},
    }
    (out / "report.json").write_text(json.dumps(_jsonable(report), indent=2) + "\n")
    (out / "report.md").write_text(render_md(meta, e1, decision, arms, refs, cfg))
    for g, by in arms.items():
        plot_game(g, by, refs[g], cfg["rounds"], out / f"{g}_outer.png")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--out", help="report dir (default <out>/<client-slug>/ from the config)")
    p.add_argument("--yes", action="store_true", help="confirm spending money with a paid client")
    p.add_argument("--dry-run", action="store_true", help="print the call/cost preview and exit")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    from generate_programs import build_client  # lazy: needs capstrat.llm.make_client

    client = build_client(cfg["client"], cfg["cache_dir"], cfg["log_path"])
    out = Path(args.out) if args.out else Path(cfg["out"]) / slugify(client.name)
    pv = preview(cfg, client)
    print_preview(pv, cfg, client.name)
    if args.dry_run:
        return 0
    paid = client_kind_is_paid(cfg["client"])
    if paid and not args.yes:
        print("refusing to run: this client costs money; rerun with --yes to confirm", file=sys.stderr)
        return 2
    if paid and getattr(client, "max_cost_usd", None) is None:
        print("warning: no max_cost_usd set for a paid client; spending is not capped", file=sys.stderr)
    report = run_experiment(cfg, client, out)
    print(f"wrote {out}/report.md and report.json ({report['meta']['spend_cap_note']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
