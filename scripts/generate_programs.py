"""Generate strategy programs for one game with an LLM.

    uv run python scripts/generate_programs.py --client-config configs/e1_fake.yaml --game leduc --n 4

--client-config is a YAML or JSON file holding the client config passed to
make_client; an E1 config with a `client:` section works too. Writes
sample_XXX.py / sample_XXX.json to --out (default
results/generated/<client-slug>/<game>/).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import yaml

from capstrat.gen import DEFAULT_MAX_ATTEMPTS, generate_many, slugify

DEFAULT_CACHE = "results/llm_cache"
DEFAULT_LOG = "results/llm_logs/calls.jsonl"


def load_client_config(path: str | Path) -> dict:
    # yaml.safe_load parses JSON too. Accept a whole E1 config by unwrapping `client:`.
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    if isinstance(cfg.get("client"), dict):
        cfg = cfg["client"]
    return cfg


def build_client(cfg: dict, cache_dir: str | Path, log_path: str | Path = DEFAULT_LOG):
    # Imported lazily so this module does not depend on the client backends.
    from capstrat.llm import make_client

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    return make_client(cfg, cache_dir=str(cache_dir), log_path=str(log_path))


def summarize(results) -> str:
    valid = [r for r in results if r.valid]
    cost = sum(r.cost_usd for r in results)
    unknown = sum(not r.cost_known for r in results)
    norms = [r.expl_init_normalized for r in valid if r.expl_init_normalized is not None]
    med = f"{statistics.median(norms):.4f}" if norms else "n/a"
    lines = [
        f"valid {len(valid)}/{len(results)}, compliant {sum(r.compliant for r in results)}/{len(results)} (ok* = valid, not compliant)",
        f"total cost ${cost:.4f}" + (f" ({unknown} samples with unknown cost)" if unknown else ""),
        f"median normalized Expl(theta_init) over valid programs: {med}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--client-config", required=True, help="YAML or JSON client config")
    p.add_argument("--game", required=True)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", help="output dir (default results/generated/<client-slug>/<game>/)")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = p.parse_args(argv)

    client = build_client(load_client_config(args.client_config), args.cache_dir)
    out = Path(args.out or Path("results/generated") / slugify(client.name) / args.game)
    results = generate_many(client, args.game, args.n, out, workers=args.workers, max_attempts=args.max_attempts)
    for r in results:
        status = ("ok " if r.compliant else "ok*") if r.valid else "BAD"
        norm = f"{r.expl_init_normalized:.4f}" if r.valid else "-"
        err = "" if r.valid else f"  {(r.error or '')[:100]}"
        print(f"  sample {r.sample_index:03d} {status} attempts={r.attempts} expl_init_norm={norm}{err}")
    print(summarize(results))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
