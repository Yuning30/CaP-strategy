"""Phase 2 exit check: does the leak report point at the decisions that matter?

    uv run python scripts/check_leaks.py                         # hand-written programs, all games
    uv run python scripts/check_leaks.py --gen-dir DIR --game leduc --e1-report REPORT.json

For each valid program (at its init θ and/or a tuned θ), replace our policy
at the TOP-reported situation with the CFR+ equilibrium distribution there,
and compare the drop in exploitability with the same replacement at
uniformly random situations that are reached against the exploiter (the
expectation over the random draw is estimated from --n-random draws). A case
passes when the top leak lowers exploitability more than a random situation
does on average; ties (both changes have no effect, e.g. on a fully
exploitable deterministic program) are reported separately. Target: >= 80%
of the decided cases.

Tuned θ: theta_star from --e1-report when it lists the program (matched by
code path), otherwise a quick tuning run (--budget evals, seed 0).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

from capstrat.eval.leaks import leak_report_from_slots, policy_slots, situation_slots, slots_exploitability
from capstrat.eval.reference import cfr_plus_slots
from capstrat.games import GAMES, get_adapter
from capstrat.gen import audit_program
from capstrat.program import ProgramError, load_program
from capstrat.tune.runner import PROGRAMS_DIR, run_one

TARGET = 0.8
_TINY = 1e-9  # exploitability changes below this are ties


def check_case(adapter, sigma, cfr, n_random: int, rng: random.Random) -> dict:
    rep = leak_report_from_slots(adapter, sigma, k=None)
    base = rep.exploitability

    def drop(leak) -> float:
        s = sigma.copy()
        idx = situation_slots(adapter, leak)
        s[idx] = cfr[idx]
        return base - slots_exploitability(adapter, s)

    top = rep.leaks[0]
    if top.value_lost <= _TINY:
        return {"expl": base, "status": "no leak"}
    reached = [lk for lk in rep.leaks if lk.reach > 0]
    draws = rng.sample(reached, min(n_random, len(reached)))
    d_top = drop(top)
    d_rand = [drop(lk) for lk in draws]
    mean_rand = statistics.fmean(d_rand)
    return {
        "expl": base,
        "normalized": rep.normalized,
        "top_situation": f"player {top.seat}, {top.situation}",
        "top_value_lost": top.value_lost,
        "drop_top": d_top,
        "drop_random_mean": mean_rand,
        "share_random_beaten": sum(d_top > d + _TINY for d in d_rand) / len(d_rand),
        "n_reached": len(reached),
        "n_random": len(d_rand),
        "status": "pass" if d_top > mean_rand + _TINY else ("tie" if abs(d_top - mean_rand) <= _TINY else "fail"),
    }


def program_paths(args) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if not args.no_handwritten:
        for game in args.games:
            out += [(game, p) for p in sorted((PROGRAMS_DIR / game).glob("*.py"))]
    for d in args.gen_dir or []:
        d = Path(d)
        game = args.game or d.name
        if game not in GAMES:
            raise SystemExit(f"cannot tell the game of {d}; pass --game")
        out += [(game, p) for p in sorted(d.glob("*.py"))]
    return out


def tuned_thetas(report_paths: list[str]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for rp in report_paths or []:
        rep = json.loads(Path(rp).read_text())
        for g in rep.get("games", {}).values():
            for row in g.get("programs", []):
                if row.get("theta_star") and row.get("code_path"):
                    found[str(Path(row["code_path"]).resolve())] = row["theta_star"]
    return found


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", nargs="+", default=list(GAMES), help="games for the hand-written programs")
    p.add_argument("--gen-dir", action="append", help="directory of generated sample_*.py (repeatable)")
    p.add_argument("--game", help="game of the --gen-dir programs (default: the directory name)")
    p.add_argument("--no-handwritten", action="store_true")
    p.add_argument("--e1-report", action="append", help="E1 report.json to take tuned θ from (repeatable)")
    p.add_argument("--theta", choices=["init", "tuned", "both"], default="both")
    p.add_argument("--budget", type=int, default=300, help="cma evals when no tuned θ is on record")
    p.add_argument("--cfr-iters", type=int, default=1000)
    p.add_argument("--cfr-cache", default="results/cfr_cache")
    p.add_argument("--n-random", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the per-case results as JSON here")
    args = p.parse_args(argv)

    known = tuned_thetas(args.e1_report)
    cases = []
    cfr_by_game: dict[str, object] = {}
    for game, path in program_paths(args):
        adapter = get_adapter(game)
        try:
            prog = load_program(path, game)
        except ProgramError as e:
            print(f"skip {game}/{path.name}: does not load ({e})")
            continue
        if not audit_program(adapter, prog).valid:
            print(f"skip {game}/{path.name}: not a valid program")
            continue
        if game not in cfr_by_game:
            cfr_by_game[game] = cfr_plus_slots(adapter, args.cfr_iters, args.cfr_cache)
        thetas = []
        if args.theta in ("init", "both"):
            thetas.append(("init", prog.init_theta()))
        if args.theta in ("tuned", "both"):
            theta = known.get(str(path.resolve()))
            label = "tuned (E1)"
            if theta is None:
                theta = run_one(game, str(path), "cma", args.budget, 0)["theta_star"]
                label = f"tuned (cma {args.budget})"
            thetas.append((label, theta))
        for label, theta in thetas:
            rng = random.Random(f"{args.seed}:{game}:{path.name}:{label}")
            start = time.perf_counter()
            sigma, _ = policy_slots(adapter, prog, theta)
            res = check_case(adapter, sigma, cfr_by_game[game], args.n_random, rng)
            res.update(game=game, program=str(path), theta=label, wall_s=time.perf_counter() - start)
            cases.append(res)
            if res["status"] == "no leak":
                print(f"{game:10s} {path.name:28s} {label:16s} expl {res['expl']:.4f}  no leak")
                continue
            print(
                f"{game:10s} {path.name:28s} {label:16s} norm {res['normalized']:.4f}  drop top {res['drop_top']:+.4f}  "
                f"random mean {res['drop_random_mean']:+.4f}  beats {100 * res['share_random_beaten']:.0f}% of draws  "
                f"{res['status'].upper()}",
                flush=True,
            )

    judged = [c for c in cases if c["status"] in ("pass", "fail")]
    n_pass = sum(c["status"] == "pass" for c in judged)
    n_tie = sum(c["status"] == "tie" for c in cases)
    share = n_pass / len(judged) if judged else float("nan")
    print(
        f"\ntop leak beats a random reached situation in {n_pass}/{len(judged)} decided cases ({100 * share:.0f}%; "
        f"target {100 * TARGET:.0f}%); {n_tie} tie(s), {len(cases) - len(judged) - n_tie} case(s) without any leak"
    )
    for label in sorted({c["theta"] for c in judged}):
        sub = [c for c in judged if c["theta"] == label]
        print(f"  at {label}: {sum(c['status'] == 'pass' for c in sub)}/{len(sub)}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"share": share, "n_pass": n_pass, "n": len(judged), "n_tie": n_tie, "cases": cases}, indent=2) + "\n")
    return 0 if judged and share >= TARGET else 1


if __name__ == "__main__":
    sys.exit(main())
