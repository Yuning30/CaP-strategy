"""Experiment E1, the gap study: how much of an LLM program's exploitability is
bad numbers (parameter gap) and how much is bad structure (Expl(θ*))?

    uv run python scripts/run_e1.py --config configs/e1_fake.yaml

1. Generate n_samples programs per game (LLM responses are cached); each is
   audited against the program contract (gen/audit.py) and retried on
   contract violations.
2. Tune every valid program with each seed (process pool, run_tune.run_one).
   Invalid programs are counted in the report but never tuned.
3. Aggregate per game and write results/e1/<client-slug>/report.md and .json.
   Gap statistics are given for all valid programs and for the compliant
   subset (valid, no numbers outside PARAMS, no unused PARAMS).

Per program, θ* is the best θ found over all seeds, so the parameter gap
fraction is (Expl(θ_LLM) - min_seed Expl(θ*_seed)) / Expl(θ_LLM).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from run_tune import DEFAULT_MAX_REPAIR_FRAC, git_commit, run_one

from capstrat.gen import DEFAULT_MAX_ATTEMPTS, PROMPT_VERSION, GenResult, generate_many, slugify

GAP_THRESHOLD = 0.3  # a program "has a parameter gap" if tuning removes >= 30% of Expl(θ_LLM)
GO_MIN_GAMES = 2  # non-Kuhn games that must clear the threshold (on the median)

DEFAULTS = {
    "games": ["leduc"],
    "n_samples": 20,
    "tuner": "cma",
    "tuner_kwargs": {},
    "budget": 1000,
    "seeds": 5,
    "workers": 8,
    "max_attempts": DEFAULT_MAX_ATTEMPTS,
    "max_repair_frac": DEFAULT_MAX_REPAIR_FRAC,  # tuning penalty threshold (run_tune)
    "out": "results/e1",
    "gen_dir": "results/generated",
    "cache_dir": "results/llm_cache",
    "log_path": "results/llm_logs/calls.jsonl",
}


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    unknown = sorted(set(cfg) - set(DEFAULTS) - {"client"})
    if unknown:
        raise ValueError(f"unknown keys in {path}: {unknown}")
    if "client" not in cfg:
        raise ValueError(f"{path} has no `client:` section")
    return {**DEFAULTS, **cfg}


# ---------------------------------------------------------------- tuning


def _tune_job(key: tuple) -> tuple[tuple, dict]:
    game, path, tuner, budget, seed, kwargs_json, max_repair_frac = key
    try:
        s = run_one(game, path, tuner, budget, seed, json.loads(kwargs_json), max_repair_frac)
        s.pop("history")  # keep report.json small
        return key, s
    except Exception as e:  # one broken run must not sink the whole experiment
        return key, {"error": f"{type(e).__name__}: {e}"}


def tune_all(gens: dict[str, list[GenResult]], cfg: dict) -> dict[str, list[dict]]:
    """Tune every valid program with every seed; return runs keyed by program path."""
    kwargs_json = json.dumps(cfg["tuner_kwargs"] or {}, sort_keys=True)  # hashable job key
    keys = [
        (game, r.code_path, cfg["tuner"], cfg["budget"], seed, kwargs_json, cfg["max_repair_frac"])
        for game, rs in gens.items()
        for r in rs
        if r.valid
        for seed in range(cfg["seeds"])
    ]
    runs: dict[str, list[dict]] = {}
    if cfg["workers"] > 1 and len(keys) > 1:
        with ProcessPoolExecutor(max_workers=min(cfg["workers"], len(keys))) as pool:
            done = list(pool.map(_tune_job, keys))
    else:  # in-process: no spawn cost for small runs and tests
        done = [_tune_job(k) for k in keys]
    for key, s in done:
        runs.setdefault(key[1], []).append({"seed": key[4], **s})
        tag = s.get("error") or f"expl_tuned_norm={s['expl_tuned_normalized']:.4f}"
        print(f"  tuned {key[0]} {Path(key[1]).name} s{key[4]}: {tag}", flush=True)
    return runs


# ---------------------------------------------------------------- aggregation


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    q25, med, q75 = np.percentile(xs, [25, 50, 75])
    return {"n": len(xs), "median": float(med), "q25": float(q25), "q75": float(q75)}


def program_row(gen: GenResult, runs: list[dict]) -> dict:
    ok = [r for r in runs if "error" not in r]
    row = {
        "sample_index": gen.sample_index,
        "code_path": gen.code_path,
        "valid": gen.valid,
        "compliant": gen.compliant,
        "error": gen.error,
        "n_params": gen.n_params,
        "attempts": gen.attempts,
        "final_attempt": gen.final_attempt,
        "n_repaired_init": gen.n_repaired,
        "repair_frac_init": gen.repair_frac_init,
        "repair_frac_max_random": gen.repair_frac_max_random,
        "n_hidden_constants": gen.n_hidden_constants,
        "unused_params": gen.unused_params,
        "ignores_private_info": gen.ignores_private_info,
        "no_effect_params": gen.no_effect_params,
        "expl_llm": gen.expl_init if gen.valid else None,
        "expl_llm_norm": gen.expl_init_normalized if gen.valid else None,
        "n_runs": len(runs),
        "n_failed_runs": len(runs) - len(ok),
        "run_errors": [r["error"] for r in runs if "error" in r],
    }
    if ok:
        best = min(ok, key=lambda r: r["expl_tuned"])
        expl_init = ok[0]["expl_init"]  # history[0] of the run, the same θ as generation's check
        row.update(
            expl_star_best=best["expl_tuned"],
            expl_star_best_norm=best["expl_tuned_normalized"],
            expl_star_median_norm=statistics.median(r["expl_tuned_normalized"] for r in ok),
            param_gap_frac=(expl_init - best["expl_tuned"]) / expl_init if expl_init > 0 else 0.0,
            tuned_repair_frac=best.get("tuned_repair_frac"),
            theta_init=best["theta_init"],
            theta_star=best["theta_star"],
        )
    return row


def gap_stats(rows: list[dict]) -> dict:
    """Gap statistics over a set of program rows (only tuned ones count for θ*)."""
    tuned = [r for r in rows if "param_gap_frac" in r]
    fracs = [r["param_gap_frac"] for r in tuned]
    return {
        "n": len(rows),
        "n_tuned": len(tuned),
        "expl_llm_norm": _stats([r["expl_llm_norm"] for r in rows if r["expl_llm_norm"] is not None]),
        "expl_star_best_norm": _stats([r["expl_star_best_norm"] for r in tuned]),
        "expl_star_median_norm": _stats([r["expl_star_median_norm"] for r in tuned]),
        "param_gap_frac": _stats(fracs),
        "share_gap_ge_threshold": (sum(f >= GAP_THRESHOLD for f in fracs) / len(fracs)) if fracs else None,
    }


def _share(flags: list) -> float | None:
    known = [f for f in flags if f is not None]
    return sum(map(bool, known)) / len(known) if known else None


def contract_stats(gens: list[GenResult]) -> dict:
    """Validity, compliance and strategy-quality metrics over all samples.

    Shares of flags are over valid programs (the ones that get tuned).
    """
    valid = [g for g in gens if g.valid]
    attempts: dict[int, int] = {}
    for g in gens:
        attempts[g.attempts] = attempts.get(g.attempts, 0) + 1
    rf = [g.repair_frac_init for g in valid if g.repair_frac_init is not None]
    no_eff = [len(g.no_effect_params) for g in valid if g.no_effect_params is not None]
    return {
        "n": len(gens),
        "n_valid": len(valid),
        "n_compliant": sum(g.compliant for g in gens),
        "attempts_dist": dict(sorted(attempts.items())),
        "median_repair_frac_init": statistics.median(rf) if rf else None,
        "share_hidden_constants": _share([g.n_hidden_constants and g.n_hidden_constants > 0 for g in valid]),
        "share_unused_params": _share([bool(g.unused_params) for g in valid]),
        "share_ignores_private_info": _share([g.ignores_private_info for g in valid]),
        "median_no_effect_params": statistics.median(no_eff) if no_eff else None,
    }


def aggregate_game(game: str, gens: list[GenResult], runs: dict[str, list[dict]]) -> dict:
    # Every sample gets a row; only valid ones were tuned, so invalid rows have no θ*.
    rows = [program_row(g, runs.get(g.code_path, []) if g.valid else []) for g in gens]
    valid_rows = [r for r in rows if r["valid"]]
    all_valid = gap_stats(valid_rows)
    return {
        "game": game,
        "n": len(gens),
        "n_valid": len(valid_rows),
        "n_tuned": all_valid["n_tuned"],
        "n_valid_first_try": sum(g.valid and g.attempts == 1 for g in gens),
        "contract": contract_stats(gens),
        # The headline statistics (and the GO rule) use all valid programs.
        **{k: all_valid[k] for k in ("expl_llm_norm", "expl_star_best_norm", "expl_star_median_norm", "param_gap_frac", "share_gap_ge_threshold")},
        "gaps_valid": all_valid,
        "gaps_compliant": gap_stats([r for r in valid_rows if r["compliant"]]),
        "llm_cost_usd": sum(g.cost_usd for g in gens),
        "llm_cost_unknown_samples": sum(not g.cost_known for g in gens),
        "invalid_errors": [{"sample_index": g.sample_index, "error": g.error} for g in gens if not g.valid],
        "programs": rows,
    }


def go_no_go(per_game: dict[str, dict]) -> dict:
    """GO if the median parameter gap fraction is >= 0.3 in at least 2 non-Kuhn games."""
    candidates = {g: a for g, a in per_game.items() if g != "kuhn" and a["param_gap_frac"]["median"] is not None}
    passing = sorted(g for g, a in candidates.items() if a["param_gap_frac"]["median"] >= GAP_THRESHOLD)
    if len(candidates) < GO_MIN_GAMES:
        verdict = "INSUFFICIENT GAMES"
        why = f"{len(candidates)} non-Kuhn game(s) with tuned programs; need {GO_MIN_GAMES}"
    else:
        verdict = "GO" if len(passing) >= GO_MIN_GAMES else "NO-GO"
        why = f"{len(passing)}/{len(candidates)} non-Kuhn games have median parameter gap fraction >= {GAP_THRESHOLD}"
    return {"verdict": verdict, "reason": why, "passing_games": passing, "threshold": GAP_THRESHOLD}


def _f(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"{x:.2e}" if x != 0 and abs(x) < 1e-3 else f"{x:.4f}"


def _miq(s: dict) -> str:
    return "n/a" if s["median"] is None else f"{_f(s['median'])} [{_f(s['q25'])}, {_f(s['q75'])}]"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _attempts(dist: dict) -> str:
    return ", ".join(f"{k}:{v}" for k, v in sorted(dist.items(), key=lambda kv: int(kv[0]))) or "n/a"


def _yn(x: bool | None) -> str:
    return "n/a" if x is None else ("yes" if x else "no")


def render_md(meta: dict, per_game: dict[str, dict], decision: dict) -> str:
    lines = [
        f"# E1 gap study: {meta['client']}",
        "",
        f"{meta['date']}, commit `{meta['git_commit']}`, prompt `{meta['prompt_version']}`, "
        f"tuner {meta['tuner']} x {meta['budget']} evals x {meta['seeds']} seeds, "
        f"tuning penalty above repair_frac {meta.get('max_repair_frac')}.",
        "",
        "## Contract and program quality",
        "",
        "valid = loads, never raises, and needs output repair at <= 5% of infostates at the init θ and at 5 random θ. "
        "compliant = valid, no non-integer numbers outside PARAMS, no unused PARAMS. Only contract violations are fed "
        "back to the LLM; the private-info and no-effect columns are metrics only. Shares are over valid programs.",
        "",
        "| game | valid/n | compliant/n | attempts (n:count) | median repair_frac init | hidden constants | unused params | ignores private info | median no-effect params |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g, a in per_game.items():
        c = a["contract"]
        med_rf = "n/a" if c["median_repair_frac_init"] is None else f"{c['median_repair_frac_init']:.4f}"
        med_ne = "n/a" if c["median_no_effect_params"] is None else f"{c['median_no_effect_params']:g}"
        lines.append(
            f"| {g} | {c['n_valid']}/{c['n']} | {c['n_compliant']}/{c['n']} | {_attempts(c['attempts_dist'])} | {med_rf} | "
            f"{_pct(c['share_hidden_constants'])} | {_pct(c['share_unused_params'])} | "
            f"{_pct(c['share_ignores_private_info'])} | {med_ne} |"
        )
    lines += [
        "",
        "## Gaps",
        "",
        "Exploitability is normalized by the uniform-random policy's. Cells are median [IQR]. "
        "θ* per program is the best over seeds (best) or each seed's result, medianed over seeds (median). "
        "Parameter gap fraction = (Expl(θ_LLM) - Expl(θ* best)) / Expl(θ_LLM). Invalid programs are not tuned.",
        "",
        "| game | subset | n | Expl(θ_LLM) | Expl(θ*) best | Expl(θ*) median | param gap frac | share ≥ 0.3 | LLM cost |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for g, a in per_game.items():
        cost = f"${a['llm_cost_usd']:.4f}" + ("*" if a["llm_cost_unknown_samples"] else "")
        for label, st in (("valid", a["gaps_valid"]), ("compliant", a["gaps_compliant"])):
            share = "n/a" if st["share_gap_ge_threshold"] is None else f"{100 * st['share_gap_ge_threshold']:.0f}%"
            lines.append(
                f"| {g} | {label} | {st['n']}/{a['n']} | {_miq(st['expl_llm_norm'])} | {_miq(st['expl_star_best_norm'])} | "
                f"{_miq(st['expl_star_median_norm'])} | {_miq(st['param_gap_frac'])} | {share} | "
                f"{cost if label == 'valid' else ''} |"
            )
    if any(a["llm_cost_unknown_samples"] for a in per_game.values()):
        lines += ["", "\\* some calls reported no cost; the total covers the known ones."]
    lines += ["", f"**{decision['verdict']}** (all valid programs): {decision['reason']}.", ""]

    for g, a in per_game.items():
        lines += [
            f"## {g}",
            "",
            "| sample | valid | compliant | attempts | repair_frac init / max random | params | Expl(θ_LLM) | Expl(θ*) best | gap frac |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in a["programs"]:
            rf = f"{_f(r['repair_frac_init'])} / {_f(r['repair_frac_max_random'])}" if r["repair_frac_init"] is not None else "n/a"
            lines.append(
                f"| {r['sample_index']:03d} | {_yn(r['valid'])} | {_yn(r['compliant'])} | {r['attempts']} | {rf} | "
                f"{r['n_params'] if r['n_params'] is not None else 'n/a'} | {_f(r['expl_llm_norm'])} | "
                f"{_f(r.get('expl_star_best_norm'))} | {_f(r.get('param_gap_frac'))} |"
            )
        if a["invalid_errors"]:
            lines += ["", "Invalid samples (counted, not tuned):", ""]
            lines += [f"- {e['sample_index']:03d}: {(e['error'] or '')[:200]}" for e in a["invalid_errors"]]
        lines.append("")
    return "\n".join(lines)


def _jsonable(x):
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


# ---------------------------------------------------------------- driver


def run_e1(cfg: dict, client, out_dir: str | Path | None = None) -> dict:
    """Run E1 with an already-built client; write report.md/.json and return the report."""
    cfg = {**DEFAULTS, **cfg}
    slug = slugify(client.name)
    out = Path(out_dir) if out_dir is not None else Path(cfg["out"]) / slug
    start = time.perf_counter()

    gens: dict[str, list[GenResult]] = {}
    for game in cfg["games"]:
        print(f"generating {cfg['n_samples']} programs for {game}", flush=True)
        gen_dir = Path(cfg["gen_dir"]) / slug / game
        gens[game] = generate_many(client, game, cfg["n_samples"], gen_dir, cfg["workers"], cfg["max_attempts"])
        n_ok = sum(r.valid for r in gens[game])
        n_comp = sum(r.compliant for r in gens[game])
        print(f"  {game}: {n_ok}/{len(gens[game])} valid, {n_comp} compliant", flush=True)

    runs = tune_all(gens, cfg)
    per_game = {g: aggregate_game(g, rs, runs) for g, rs in gens.items()}
    decision = go_no_go(per_game)

    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "client": client.name,
        "prompt_version": PROMPT_VERSION,
        "config": {k: v for k, v in cfg.items()},
        "tuner": cfg["tuner"],
        "budget": cfg["budget"],
        "max_repair_frac": cfg["max_repair_frac"],
        "seeds": cfg["seeds"],
        "total_wall_s": time.perf_counter() - start,
    }
    report = {"meta": meta, "decision": decision, "games": per_game}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(_jsonable(report), indent=2) + "\n")
    (out / "report.md").write_text(render_md(meta, per_game, decision))
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="E1 YAML config")
    p.add_argument("--out", help="report dir (default <out>/<client-slug>/ from the config)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    from generate_programs import build_client  # lazy: needs capstrat.llm.make_client

    client = build_client(cfg["client"], cfg["cache_dir"], cfg["log_path"])
    out = Path(args.out) if args.out else Path(cfg["out"]) / slugify(client.name)
    report = run_e1(cfg, client, out)
    print(f"wrote {out}/report.md and report.json")
    print(f"{report['decision']['verdict']}: {report['decision']['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
