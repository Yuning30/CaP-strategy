"""Freeze study data and run a paired comparison using the newest repository code.

Prepare a new study using the current implementation, without credentials or network:
  python scripts/run_design_comparison.py --protocol configs/designs/memory.yaml \
    --model-config configs/models/haiku.yaml --starts-dir STARTS --out NEW_DIR --dry-run
Run the saved study data with current code:
  python scripts/run_design_comparison.py --run NEW_DIR [--yes]

Check whether completed evidence still describes current code:
  python scripts/run_design_comparison.py --status NEW_DIR

No implementation copies are created or executed. Preparation records code
identity for provenance; execution records fresh identities before and after
the run. Changed implementations make old conclusions outdated and require a rerun.

One CachedClient spans both stages. Its cap covers their combined uncached
spend; as in the existing client, in-flight calls can overshoot by their cost.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit
import uuid

import yaml

# Resolve the repository containing this entry point before editable imports.
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import run_experiment as experiment
from capstrat.analysis.paired import compare_reports, render_markdown
from capstrat.analysis.provenance import current_implementation
from capstrat.llm import client_kind_is_paid, make_client
from capstrat.llm.anthropic_client import price_for

COMMON_KEYS = {"n_starts", "rounds", "patience", "budget", "seeds", "tuner", "tuner_kwargs",
               "max_attempts", "k_leaks", "max_repair_frac"}
STAGE_KEYS = {"arms", "revise_memory", "edit_mode"}


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def read_mapping(path: Path) -> dict:
    value = yaml.safe_load(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping: {path}")
    canonical(value)  # Reject YAML values that cannot be represented reproducibly in JSON.
    return value


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def positive_int(value, label: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def no_secrets(value) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in {"api_key", "api_token", "authorization", "auth_token", "access_token", "token",
                                    "password", "secret", "secret_key", "client_secret"}:
                raise ValueError("profiles must use environment-variable names, never embedded credentials")
            no_secrets(item)
    elif isinstance(value, list):
        for item in value:
            no_secrets(item)


def profile_price(profile: dict) -> tuple[float, float] | None:
    cfg = profile["client"]
    if not client_kind_is_paid(cfg):
        return (0.0, 0.0)
    prices = (cfg.get("input_price_per_million"), cfg.get("output_price_per_million"))
    if all(value is not None for value in prices):
        return prices
    return price_for(cfg.get("model", "")) if cfg["client"] == "anthropic" else None


def validate_profile(profile: dict) -> None:
    if set(profile) != {"schema_version", "label", "client", "generation", "execution", "metadata"}:
        raise ValueError("model profile requires exactly schema_version, label, client, generation, execution, metadata")
    if type(profile["schema_version"]) is not int or profile["schema_version"] != 1 or not isinstance(profile["label"], str) or not profile["label"].strip():
        raise ValueError("model profile needs schema_version 1 and a nonempty label")
    for key in ("client", "generation", "execution", "metadata"):
        if not isinstance(profile[key], dict):
            raise ValueError(f"profile {key} must be a mapping")
    no_secrets(profile)
    cfg = profile["client"]
    kind = cfg.get("client")
    if kind not in {"fake", "anthropic", "openai_compat", "openrouter", "ollama"}:
        raise ValueError(f"unknown client kind: {kind}")
    parsed = urlsplit(cfg.get("base_url", ""))
    if parsed.username or parsed.password or parsed.query:
        raise ValueError("endpoint URLs must not embed credentials or query secrets")
    paid = client_kind_is_paid(cfg)
    cap = cfg.get("max_cost_usd")
    if paid or cap is not None:
        if not finite(cap) or cap <= 0:
            raise ValueError("max_cost_usd must be a finite positive combined spend cap")
    prices = (cfg.get("input_price_per_million"), cfg.get("output_price_per_million"))
    if any(value is not None for value in prices) and not all(finite(value) and value >= 0 for value in prices):
        raise ValueError("input/output_price_per_million must be a finite nonnegative pair")
    if paid and kind == "openai_compat" and not all(value is not None for value in prices):
        raise ValueError("paid generic endpoints require explicit input/output_price_per_million")
    if paid and kind == "anthropic" and profile_price(profile) is None:
        raise ValueError("Anthropic model has no known token prices for spend accounting")
    if set(profile["generation"]) != {"max_tokens", "max_tokens_revise"}:
        raise ValueError("generation must specify max_tokens and max_tokens_revise only")
    if set(profile["execution"]) != {"workers", "llm_workers"}:
        raise ValueError("execution must specify workers and llm_workers only")
    for key, value in {**profile["generation"], **profile["execution"]}.items():
        positive_int(value, key)


def stage_configs(protocol: dict, profile: dict) -> dict[str, dict]:
    if set(protocol) != {"schema_version", "name", "games", "common", "baseline", "variant", "comparison"}:
        raise ValueError("protocol has missing or unknown top-level fields")
    if type(protocol["schema_version"]) is not int or protocol["schema_version"] != 1 or not isinstance(protocol["name"], str) or not protocol["name"].strip():
        raise ValueError("protocol needs schema_version 1 and a nonempty name")
    games = protocol["games"]
    if not isinstance(games, list) or not games or len(set(games)) != len(games):
        raise ValueError("games must be a nonempty list of distinct games")
    if any(game not in {"kuhn", "leduc", "liars_dice", "goofspiel"} for game in games):
        raise ValueError("unknown game in protocol")
    common = protocol["common"]
    if not isinstance(common, dict) or set(common) - COMMON_KEYS:
        raise ValueError("common may contain only scientific protocol settings")
    for key in ("n_starts", "rounds", "budget", "seeds"):
        positive_int(common.get(key), key)
    configs = {}
    for stage in ("baseline", "variant"):
        overrides = protocol[stage]
        if not isinstance(overrides, dict) or set(overrides) - STAGE_KEYS:
            raise ValueError("stage settings may contain only arms, revise_memory, edit_mode")
        cfg = {**deepcopy(experiment.DEFAULTS), **deepcopy(common), **deepcopy(overrides),
               **deepcopy(profile["generation"]), **deepcopy(profile["execution"]),
               "games": list(games), "client": deepcopy(profile["client"]),
               "start_programs_dir": "starts", "out": stage,
               "cache_dir": "cache", "log_path": f"logs/{stage}_calls.jsonl",
               "cfr_cache": "cfr_cache/reference.json"}
        arms = cfg["arms"]
        if not isinstance(arms, list) or not arms or len(set(arms)) != len(arms) or set(arms) - {"full", "tune_score"}:
            raise ValueError("design stages support distinct full/tune_score arms")
        for key in ("patience", "max_attempts", "k_leaks"):
            positive_int(cfg[key], key)
        experiment.validate_revision_options(cfg)
        configs[stage] = cfg
    changed = [key for key in ("revise_memory", "edit_mode") if configs["baseline"][key] != configs["variant"][key]]
    if len(changed) != 1:
        raise ValueError("comparison must change exactly one of revise_memory or edit_mode")
    comparison = protocol["comparison"]
    if not isinstance(comparison, dict) or set(comparison) != {"baseline_arm", "variant_arm"}:
        raise ValueError("comparison requires baseline_arm and variant_arm")
    for stage in configs:
        if comparison[stage + "_arm"] not in configs[stage]["arms"]:
            raise ValueError(f"comparison arm is absent from {stage}")
    return configs


def preview(configs: dict, profile: dict) -> dict:
    prices = profile_price(profile)
    stages = {}
    for stage, cfg in configs.items():
        calls = len(cfg["games"]) * cfg["n_starts"] * cfg["rounds"] * len(cfg["arms"])
        retries = calls * cfg["max_attempts"]
        estimate = None if prices is None else retries * (6000 * prices[0] + 7000 * prices[1]) / 1e6
        ceiling = None if prices is None else retries * (6000 * prices[0] + cfg["max_tokens_revise"] * prices[1]) / 1e6
        stages[stage] = {"revision_calls_first": calls, "worst_case_calls": retries,
                         "estimated_cost_usd": estimate, "output_ceiling_estimate_usd": ceiling}
    return {"model": profile["label"], "paid": client_kind_is_paid(profile["client"]),
            "combined_max_cost_usd": profile["client"].get("max_cost_usd"), "price_per_million": prices,
            "stages": stages, "worst_case_calls": sum(stage["worst_case_calls"] for stage in stages.values()),
            "note": "No credentials or network accessed. All revisions assumed uncached; token estimates are not a billing guarantee. One spend counter covers both stages; in-flight calls may overshoot the cap."}


def prepare(protocol_path: Path, profile_path: Path, starts_dir: Path, out: Path, *, cache_dir: Path | None = None) -> dict:
    protocol, profile = read_mapping(protocol_path), read_mapping(profile_path)
    validate_profile(profile)
    configs = stage_configs(protocol, profile)
    out = out.resolve()
    if out.exists():
        raise ValueError("output already exists; choose a new per-model directory")
    if cache_dir is None:
        cache_dir = ROOT / "results/llm_cache"
    cache_dir = cache_dir.resolve()
    inputs: dict[str, bytes] = {}
    panel = {}
    for game in protocol["games"]:
        base = starts_dir / game if (starts_dir / game).is_dir() else starts_dir
        if len(protocol["games"]) > 1 and base == starts_dir:
            raise ValueError("multiple games require a separate starts subdirectory per game")
        panel[game] = []
        for index in range(protocol["common"]["n_starts"]):
            contents = (base / f"sample_{index:03d}.py").read_bytes()
            path = f"starts/{game}/sample_{index:03d}.py"
            inputs[path] = contents
            panel[game].append({"start_index": index, "sha256": digest(contents), "path": path})
    implementation = current_implementation(ROOT)
    panel_identity = {game: [{k: row[k] for k in ("start_index", "sha256")} for row in rows] for game, rows in panel.items()}
    ids = {"protocol_id": digest(canonical(protocol)), "panel_id": digest(canonical(panel_identity)),
           "implementation_id": implementation["implementation_id"], "model_id": digest(canonical(profile))}
    inputs["protocol.yaml"] = yaml.safe_dump(protocol, sort_keys=False).encode()
    inputs["model.yaml"] = yaml.safe_dump(profile, sort_keys=False).encode()
    for stage, cfg in configs.items():
        cfg["cache_dir"] = str(cache_dir)
        cfg["workers"] = experiment.resolve_workers(cfg["workers"], (cfg["tuner_kwargs"] or {}).get("n_jobs", 1))
        cfg["provenance"] = {"design_comparison": {"study": protocol["name"], "stage": stage, **ids},
                             "model_profile": deepcopy(profile["metadata"]), "model_label": profile["label"]}
        inputs[f"configs/{stage}.yaml"] = yaml.safe_dump(cfg, sort_keys=False).encode()
    manifest = {"schema_version": 1, "study": protocol["name"], "protocol": protocol, **ids,
                **implementation, "cache_dir": str(cache_dir), "execution_policy": "current_repository_code",
                "panel": panel, "model_profile": profile,
                "comparison": deepcopy(protocol["comparison"]),
                "files": {"protocol": "protocol.yaml", "profile": "model.yaml", "baseline_config": "configs/baseline.yaml",
                          "variant_config": "configs/variant.yaml"},
                "artifact_sha256": {name: digest(contents) for name, contents in inputs.items()}}
    out.mkdir(parents=True, exist_ok=False)
    for name, contents in inputs.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    write_json(out / "manifest.json", manifest)
    write_json(out / "preview.json", preview(configs, profile))
    return manifest


def verify_bundle(out: Path) -> dict:
    manifest = read_mapping(out / "manifest.json")
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported manifest schema")
    if manifest.get("execution_policy") != "current_repository_code":
        raise ValueError("legacy source-snapshot bundle is outdated; prepare its study data with current code")
    validate_profile(manifest["model_profile"])
    configs = stage_configs(manifest["protocol"], manifest["model_profile"])
    required = {"protocol.yaml", "model.yaml", "configs/baseline.yaml", "configs/variant.yaml"}
    if not required.issubset(manifest["artifact_sha256"]):
        raise ValueError("manifest is missing required input artifact hashes")
    if read_mapping(out / "protocol.yaml") != manifest["protocol"] or read_mapping(out / "model.yaml") != manifest["model_profile"]:
        raise ValueError("manifest protocol/profile disagrees with frozen inputs")
    if manifest.get("comparison") != manifest["protocol"]["comparison"]:
        raise ValueError("manifest comparison arms disagree with protocol")
    if set(manifest["panel"]) != set(manifest["protocol"]["games"]):
        raise ValueError("panel games disagree with protocol")
    for game, rows in manifest["panel"].items():
        if [row["start_index"] for row in rows] != list(range(manifest["protocol"]["common"]["n_starts"])):
            raise ValueError("panel does not contain exactly the planned start indices")
        for row in rows:
            path = f"starts/{game}/sample_{row['start_index']:03d}.py"
            if row["path"] != path or manifest["artifact_sha256"].get(path) != row["sha256"]:
                raise ValueError("panel source hash/path disagrees with input artifacts")
    # Explicit study/profile settings remain fixed. Omitted defaults may have
    # evolved since preparation; execution regenerates them with current code.
    for stage in configs:
        declared = {**manifest["protocol"]["common"], **manifest["protocol"][stage],
                    **manifest["model_profile"]["generation"], **manifest["model_profile"]["execution"],
                    "client": manifest["model_profile"]["client"], "games": manifest["protocol"]["games"]}
        cfg = read_mapping(out / f"configs/{stage}.yaml")
        for key, value in declared.items():
            if key != "workers" and cfg.get(key) != value:
                raise ValueError(f"prepared {stage} config disagrees with explicit {key}")
    for name, expected in manifest["artifact_sha256"].items():
        path = out / name
        if name.startswith(("source/", "src/", "scripts/", "programs/")):
            raise ValueError("prepared inputs must contain study data, not implementation copies")
        if Path(name).is_absolute() or not path.resolve().is_relative_to(out):
            raise ValueError("artifact path escapes prepared directory")
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"prepared input changed: {name}")
    identity_panel = {game: [{k: row[k] for k in ("start_index", "sha256")} for row in rows]
                      for game, rows in manifest["panel"].items()}
    for key, value in (("protocol_id", manifest["protocol"]), ("panel_id", identity_panel),
                       ("implementation_id", manifest["implementation_files"]), ("model_id", manifest["model_profile"])):
        if manifest[key] != digest(canonical(value)):
            raise ValueError(f"invalid {key}")
    if manifest.get("environment_id") != digest(canonical(manifest["environment"])):
        raise ValueError("invalid environment_id")
    return manifest


def complete_pairs(comparison: dict, manifest: dict) -> bool:
    protocol = manifest["protocol"]
    common = protocol["common"]
    expected_protocol = {"budget": common["budget"], "rounds": common["rounds"], "seed_ids": list(range(common["seeds"]))}
    if comparison.get("protocol") != {"baseline": expected_protocol, "variant": expected_protocol, "issues": []}:
        return False
    if set(comparison.get("games", {})) != set(protocol["games"]):
        return False
    for game, panel in manifest["panel"].items():
        rows = comparison["games"][game]
        expected = {row["start_index"]: row["sha256"] for row in panel}
        pairs = rows.get("pairs", [])
        if (rows.get("n_pairs") != len(expected) or rows.get("n_candidates") != len(expected) or rows.get("excluded")
                or len(pairs) != len(expected) or {pair.get("start_index") for pair in pairs} != set(expected)):
            return False
        for pair in pairs:
            for side in ("baseline", "variant"):
                for key in ("source", "round_zero_snapshot"):
                    if pair[side].get(key, {}).get("sha256") != expected[pair["start_index"]]:
                        return False
        stat = rows["final_normalized"]["variant_minus_baseline"]
        ci = stat.get("ci95")
        if stat.get("n") != len(expected) or not finite(stat.get("median")) or not isinstance(ci, list) or len(ci) != 2:
            return False
        if not all(finite(value) for value in ci) or ci[0] > ci[1]:
            return False
    return True


def decision(comparison: dict, manifest: dict) -> dict:
    if not complete_pairs(comparison, manifest):
        return {"verdict": "inconclusive", "reason": "all planned source-matched pairs, complete seed evidence and finite CIs are required"}
    improves = all(game["final_normalized"]["variant_minus_baseline"]["median"] < 0
                   and game["final_normalized"]["variant_minus_baseline"]["ci95"][1] < 0
                   for game in comparison["games"].values())
    return {"verdict": "keep" if improves else "not_adopted",
            "reason": "every game's paired median and CI upper bound are below zero" if improves else
            "the improvement criterion was not met; this does not establish equivalence"}


def save_comparison(path: Path, comparison: dict) -> None:
    write_json(path, comparison)
    path.with_suffix(".md").write_text(render_markdown(comparison))


def call_evidence(out: Path) -> tuple[dict, dict]:
    logs, models = {}, {}
    for stage in ("baseline", "variant"):
        path = out / "logs" / f"{stage}_calls.jsonl"
        if not path.is_file():
            continue
        contents = path.read_bytes()
        logs[stage] = {"path": str(path.relative_to(out)), "sha256": digest(contents)}
        counts = Counter()
        for line in contents.splitlines():
            row = json.loads(line)
            counts[(row.get("model"), row.get("provider"), bool(row.get("cached")))] += 1
        models[stage] = [{"model": model, "provider": provider, "cached": cached, "calls": count}
                         for (model, provider, cached), count in sorted(counts.items(), key=lambda item: str(item[0]))]
    return logs, models


def execution_metadata(out: Path, manifest: dict) -> dict:
    current = current_implementation(ROOT)
    execution = {"schema_version": 1, **current,
                 "prepared_implementation_id": manifest["implementation_id"],
                 "prepared_environment_id": manifest["environment_id"],
                 "code_changed_since_preparation": current["implementation_id"] != manifest["implementation_id"],
                 "configs": {}, "config_changes_since_preparation": {}}
    for stage, cfg in stage_configs(manifest["protocol"], manifest["model_profile"]).items():
        cfg["cache_dir"] = manifest["cache_dir"]
        cfg["workers"] = experiment.resolve_workers(cfg["workers"], (cfg["tuner_kwargs"] or {}).get("n_jobs", 1))
        cfg["provenance"] = {"design_comparison": {"study": manifest["study"], "stage": stage,
            **{key: manifest[key] for key in ("protocol_id", "panel_id", "model_id")},
            "implementation_id": current["implementation_id"], "environment_id": current["environment_id"]},
            "model_profile": deepcopy(manifest["model_profile"]["metadata"]), "model_label": manifest["model_profile"]["label"]}
        relative = f"runtime_configs/{stage}.yaml"
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        execution["configs"][stage] = {"path": relative, "sha256": digest(path.read_bytes())}
        prepared = read_mapping(out / manifest["files"][stage + "_config"])
        execution["config_changes_since_preparation"][stage] = {
            key: {"prepared": prepared.get(key), "executed": cfg.get(key)}
            for key in prepared.keys() | cfg.keys() if prepared.get(key) != cfg.get(key)
        }
    write_json(out / "execution.json", execution)
    return execution


def execute(out: Path, token: str, yes: bool) -> int:
    manifest = verify_bundle(out)
    status = read_mapping(out / "status.json")
    if status.get("state") != "launching" or status.get("token") != token or status.get("launcher_pid") != os.getppid():
        raise ValueError("execution requires a fresh launcher-owned prepared run")
    import capstrat
    if (not Path(capstrat.__file__).resolve().is_relative_to(ROOT)
            or not Path(experiment.__file__).resolve().is_relative_to(ROOT)):
        raise ValueError("execution is not using the current repository implementation")
    profile = manifest["model_profile"]
    if client_kind_is_paid(profile["client"]) and not yes:
        raise ValueError("paid execution requires --yes")
    result = {"state": "failed", "manifest_sha256": digest((out / "manifest.json").read_bytes()),
              "comparison_path": None, "comparison_sha256": None, "reports": {},
              "execution_path": "execution.json", "execution_sha256": None,
              "decision": {"verdict": "inconclusive", "reason": "execution did not finish"}}
    client = None
    execution = None
    try:
        write_json(out / "status.json", {"state": "running", "pid": os.getpid(), "model_id": manifest["model_id"]})
        execution = execution_metadata(out, manifest)
        client = make_client(profile["client"], cache_dir=manifest["cache_dir"])
        for stage in ("baseline", "variant"):
            client.log_path = out / "logs" / f"{stage}_calls.jsonl"
            cfg = read_mapping(out / execution["configs"][stage]["path"])
            experiment.run_experiment(cfg, client, out / stage)
            path = out / stage / "report.json"
            result["reports"][stage] = {"path": f"{stage}/report.json", "sha256": digest(path.read_bytes())}
            if stage == "baseline":
                for arm in cfg["arms"]:
                    checked = compare_reports(path, path, baseline_arm=arm, variant_arm=arm, games=manifest["protocol"]["games"])
                    save_comparison(out / "baseline_checks" / f"{arm}.json", checked)
                    if not complete_pairs(checked, manifest):
                        result.update(state="inconclusive", decision={"verdict": "inconclusive", "reason": f"baseline {arm} lacks complete planned evidence; variant was not run"})
                        return 2
        comparison = compare_reports(out / "baseline/report.json", out / "variant/report.json",
                                     **manifest["comparison"], games=manifest["protocol"]["games"])
        path = out / "comparison/comparison.json"
        save_comparison(path, comparison)
        verdict = decision(comparison, manifest)
        result.update(state="inconclusive" if verdict["verdict"] == "inconclusive" else "complete", decision=verdict,
                      comparison_path="comparison/comparison.json", comparison_sha256=digest(path.read_bytes()))
        return 0 if result["state"] == "complete" else 2
    except Exception as error:
        result["decision"] = {"verdict": "inconclusive", "reason": f"{type(error).__name__}: {error}"}
        return 1
    finally:
        result["spent_usd"] = client.spent_usd if client is not None else 0.0
        result["max_cost_usd"] = profile["client"].get("max_cost_usd")
        try:
            result["call_logs"], result["observed_models"] = call_evidence(out)
        except (OSError, ValueError, TypeError) as error:
            result.update(state="failed", decision={"verdict": "inconclusive", "reason": f"call log evidence is incomplete: {error}"})
        if execution is not None:
            final = current_implementation(ROOT)
            execution.update({"final_" + key: value for key, value in final.items()})
            execution["changed_during_run"] = any(execution[key] != final[key] for key in ("implementation_id", "environment_id"))
            if execution["changed_during_run"]:
                result.update(state="outdated", decision={"verdict": "inconclusive", "reason": "implementation or dependencies changed during execution; rerun with current code"})
            write_json(out / "execution.json", execution)
            result["execution_sha256"] = digest((out / "execution.json").read_bytes())
        else:
            result["execution_path"], result["execution_sha256"] = None, None
        write_json(out / "result.json", result)
        write_json(out / "status.json", {"state": result["state"], "pid": os.getpid(), "decision": result["decision"]})


def run_prepared(out: Path, yes: bool = False) -> int:
    out = out.resolve()
    manifest = verify_bundle(out)
    if client_kind_is_paid(manifest["model_profile"]["client"]) and not yes:
        raise ValueError("paid execution requires --yes; the cap covers both stages together")
    if (out / "result.json").exists():
        raise ValueError("prepared comparison already has a result; refusing re-execution")
    token = uuid.uuid4().hex
    # Exclusive creation also rejects a concurrent launcher or an interrupted run.
    try:
        with (out / "status.json").open("x") as stream:
            json.dump({"state": "launching", "token": token, "launcher_pid": os.getpid()}, stream)
    except FileExistsError:
        raise ValueError("prepared comparison already has execution status; refusing re-execution") from None
    env = dict(os.environ)
    env.update(PYTHONPATH=os.pathsep.join(str(ROOT / folder) for folder in ("src", "scripts")),
               PYTHONNOUSERSITE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, str(ROOT / "scripts/run_design_comparison.py"), "--execute", str(out), "--launch-token", token]
    if yes:
        command.append("--yes")
    try:
        with (out / "execution.log").open("x") as log:
            completed = subprocess.run(command, cwd=out, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        code = completed.returncode
        reason = f"current runner exited {code} without final result evidence; see execution.log"
    except OSError as error:
        code, reason = 1, f"could not launch current runner: {error}"
    if not (out / "result.json").is_file():
        failure = {"state": "failed", "manifest_sha256": digest((out / "manifest.json").read_bytes()),
                   "comparison_path": None, "comparison_sha256": None, "reports": {},
                   "decision": {"verdict": "inconclusive", "reason": reason}}
        write_json(out / "result.json", failure)
        write_json(out / "status.json", {"state": "failed", "decision": failure["decision"]})
    return code if code else (0 if read_mapping(out / "result.json")["state"] == "complete" else 2)


def run_status(out: Path) -> dict:
    out = out.resolve()
    current = current_implementation(ROOT)
    result_path = out / "result.json"
    if not result_path.exists():
        state = read_mapping(out / "status.json").get("state", "prepared") if (out / "status.json").exists() else "prepared"
        return {"state": state, "reason": "no completed result; execution will use current repository code"}
    result = read_mapping(result_path)
    if not result.get("execution_path"):
        return {"state": "outdated", "reason": "legacy result lacks current-code execution evidence; rerun"}
    execution_path = out / result["execution_path"]
    if not execution_path.is_file():
        return {"state": "outdated", "reason": "execution evidence is missing; rerun"}
    execution = read_mapping(execution_path)
    if digest(execution_path.read_bytes()) != result.get("execution_sha256"):
        return {"state": "outdated", "reason": "execution evidence changed; rerun"}
    environment_differences = {key: {"executed": execution.get("environment", {}).get(key), "current": value}
                               for key, value in current["environment"].items()
                               if execution.get("environment", {}).get(key) != value}
    algorithm_dependencies = {"python", "numpy", "cma", "open_spiel", "scipy"}
    stale = (execution.get("changed_during_run") is not False
             or execution.get("implementation_id") != current["implementation_id"]
             or any(execution.get("final_" + key) != execution.get(key) for key in ("implementation_id", "environment_id"))
             or bool(algorithm_dependencies & environment_differences.keys()))
    return {"state": "outdated" if stale else "current", "result_state": result["state"],
            "reason": "implementation/algorithm dependencies differ from completed evidence; rerun" if stale else
            "execution used the current implementation and algorithm dependencies without mid-run drift; SDK differences are recorded separately",
            "environment_differences": environment_differences,
            "executed_implementation_id": execution.get("implementation_id"), "current_implementation_id": current["implementation_id"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--starts-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache-dir", type=Path, help="reusable response cache; default repository results/llm_cache")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--status", type=Path, help="report whether completed evidence matches current repository code")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--launch-token", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.execute:
            return execute(args.execute.resolve(), args.launch_token, args.yes)
        if args.status:
            state = run_status(args.status)
            print(json.dumps(state, indent=2))
            return 2 if state["state"] == "outdated" else 0
        if args.run:
            if args.dry_run or any((args.protocol, args.model_config, args.starts_dir, args.out, args.cache_dir)):
                raise ValueError("--run takes only the prepared directory and optional --yes")
            return run_prepared(args.run, args.yes)
        if not args.dry_run or not all((args.protocol, args.model_config, args.starts_dir, args.out)):
            raise ValueError("preparation requires --protocol, --model-config, --starts-dir, --out and --dry-run")
        prepare(args.protocol, args.model_config, args.starts_dir, args.out, cache_dir=args.cache_dir)
        print((args.out / "preview.json").read_text())
        print(f"Prepared {args.out.resolve()}; run later with --run {args.out}.")
        return 0
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        print(f"Comparison blocked: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
