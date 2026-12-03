"""Compare frozen design effects across models, keeping starts as the units.

Models and games are never pooled into extra bootstrap observations. Input
hashes, protocol/panel/implementation IDs, and saved paired evidence are checked
before any cross-model conclusion is produced.
"""

from __future__ import annotations

from copy import deepcopy
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path

import yaml

from .paired import bootstrap_median, compare_reports
from .provenance import current_implementation
from capstrat.llm.anthropic_client import DEFAULT_MODEL, supports_server_fallback
from capstrat.llm.openai_compat import OLLAMA_BASE_URL, OPENROUTER_BASE_URL

BOOTSTRAP = {"unit": "starting program", "resamples": 10_000, "seed": 0, "confidence": 0.95}
ALGORITHM_DEPENDENCIES = ("python", "numpy", "cma", "open_spiel", "scipy")
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock", ".python-version")
ROOT = Path(__file__).resolve().parents[3]


def effective_model_identity(profile: dict) -> dict:
    """Request-affecting settings, excluding cosmetic/accounting identifiers.

    Profile labels, claimed parameter counts, credential variable names,
    prices/caps and worker counts cannot manufacture a second model condition.
    Client defaults mirror the implementations covered by implementation_id.
    """
    cfg, metadata = profile["client"], profile.get("metadata", {})
    kind = cfg["client"]
    if kind == "fake":
        client = {"client": kind, "responses": cfg.get("responses", [])}
    elif kind == "anthropic":
        model = cfg.get("model", DEFAULT_MODEL)
        client = {"client": kind, "model": model, "effort": cfg.get("effort", "high"),
                  "thinking": "adaptive", "fallbacks": bool(cfg.get("fallbacks", True)) and supports_server_fallback(model)}
    elif kind in ("openai_compat", "openrouter", "ollama"):
        extras = {}
        if cfg.get("provider_order"):
            extras["provider"] = {"order": list(cfg["provider_order"]), "allow_fallbacks": False}
        extras.update(cfg.get("extra_body") or {})
        default_url = OPENROUTER_BASE_URL if kind == "openrouter" else OLLAMA_BASE_URL if kind == "ollama" else ""
        client = {"client": kind, "model": cfg["model"], "base_url": cfg.get("base_url", default_url).rstrip("/"), "extra_body": extras}
    else:
        raise ValueError(f"unsupported effective client kind: {kind}")
    declared = {key: metadata[key] for key in ("model_revision", "revision", "tokenizer_revision", "quantization", "dtype",
                                              "max_model_len", "context_length", "thinking", "effort", "server", "server_version") if key in metadata}
    return {"client": client, "generation": profile.get("generation", {}), "declared_model_settings": declared}


def _canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mapping(path: Path, *, yaml_file=False) -> dict:
    value = yaml.safe_load(path.read_text()) if yaml_file else json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping: {path}")
    return value


def _path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError(f"artifact path must be relative: {relative!r}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"artifact path escapes run directory: {relative}")
    return path


def _verified(root: Path, relative: str, expected: str) -> Path:
    path = _path(root, relative)
    if not isinstance(expected, str) or len(expected) != 64 or _hash(path) != expected:
        raise ValueError(f"artifact hash mismatch: {path}")
    return path


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _verify_manifest(root: Path, manifest: dict) -> tuple[dict, dict]:
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported manifest schema_version")
    protocol, profile = manifest["protocol"], manifest["model_profile"]
    for key, value in (("protocol_id", protocol), ("model_id", profile), ("implementation_id", manifest["implementation_files"]),
                       ("environment_id", manifest["environment"])):
        if manifest.get(key) != _canonical(value):
            raise ValueError(f"manifest {key} does not match its contents")
    if manifest.get("study") != protocol.get("name") or manifest.get("comparison") != protocol.get("comparison"):
        raise ValueError("manifest study/comparison differs from its protocol")
    common, games = protocol["common"], protocol["games"]
    if (not isinstance(games, list) or not games or len(set(games)) != len(games)
            or any(type(common.get(key)) is not int or common[key] < minimum
                   for key, minimum in (("n_starts", 1), ("budget", 1), ("seeds", 1), ("rounds", 0)))):
        raise ValueError("invalid planned games/starts/budget/seeds/rounds")
    artifacts = manifest["artifact_sha256"]
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("manifest lacks input artifact hashes")
    legacy_source = manifest.get("files", {}).get("source_root")
    for relative, expected in artifacts.items():
        if legacy_source and relative.startswith(legacy_source.rstrip("/") + "/"):
            continue  # Historical code copies are neither needed nor executed.
        _verified(root, relative, expected)
    required = set()
    panel = manifest["panel"]
    if set(panel) != set(games):
        raise ValueError("panel games differ from protocol")
    panel_identity = {}
    for game in games:
        rows = panel[game]
        if [row.get("start_index") for row in rows] != list(range(common["n_starts"])):
            raise ValueError(f"panel {game} does not contain all planned indices in order")
        if any(type(row["start_index"]) is not int for row in rows) or len({row["path"] for row in rows}) != len(rows):
            raise ValueError(f"panel {game} has invalid indices or duplicate paths")
        panel_identity[game] = [{"start_index": row["start_index"], "sha256": row["sha256"]} for row in rows]
        for row in rows:
            if artifacts.get(row["path"]) != row["sha256"]:
                raise ValueError("panel source lacks its matching input hash")
            required.add(row["path"])
    if manifest.get("panel_id") != _canonical(panel_identity):
        raise ValueError("manifest panel_id does not match its contents")
    files = manifest["files"]
    for key, value in (("protocol", protocol), ("profile", profile)):
        required.add(files[key])
        if _mapping(_path(root, files[key]), yaml_file=True) != value:
            raise ValueError(f"saved {key} differs from manifest")
    implementation = manifest["implementation_files"]
    if not isinstance(implementation, dict) or not implementation:
        raise ValueError("manifest lacks implementation files")
    for relative, expected in implementation.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"invalid implementation evidence path: {relative}")
        if relative not in DEPENDENCY_FILES and (path.parts[0] not in ("src", "scripts", "programs") or path.suffix != ".py"):
            raise ValueError(f"unexpected implementation path: {relative}")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("invalid implementation hash evidence")
    if not set(DEPENDENCY_FILES).issubset(implementation):
        raise ValueError("implementation lacks frozen Python/dependency specification files")
    configs = {}
    for stage in ("baseline", "variant"):
        relative = files[stage + "_config"]
        required.add(relative)
        cfg = _mapping(_path(root, relative), yaml_file=True)
        for key, value in {**common, **protocol[stage], "games": games, "client": profile["client"],
                           **profile.get("generation", {}), **profile.get("execution", {})}.items():
            if key not in cfg or cfg[key] != value:
                raise ValueError(f"saved {stage} config differs from frozen protocol/profile: {key}")
        arm = manifest["comparison"][stage + "_arm"]
        if arm not in cfg["arms"]:
            raise ValueError(f"comparison arm absent from {stage} config")
        configs[stage] = cfg
    if not required.issubset(artifacts):
        raise ValueError("manifest lacks required input artifact hashes")
    return protocol, configs


def _execution(root: Path, manifest: dict, result: dict, current: dict) -> tuple[dict | None, dict, list[str]]:
    """Verify actual pre/post code evidence; preparation-time code is history."""
    if not result.get("execution_path"):
        return None, {}, ["legacy result has no verified execution fingerprint; rerun using current repository code"]
    execution = _mapping(_verified(root, result["execution_path"], result.get("execution_sha256")))
    for prefix in ("", "final_"):
        for identity, contents in (("implementation_id", "implementation_files"), ("environment_id", "environment")):
            if execution.get(prefix + identity) != _canonical(execution[prefix + contents]):
                raise ValueError(f"invalid execution {prefix + identity}")
    if (execution.get("prepared_implementation_id") != manifest["implementation_id"]
            or execution.get("prepared_environment_id") != manifest["environment_id"]):
        raise ValueError("execution evidence names a different prepared study")
    drift = (execution["implementation_id"] != execution["final_implementation_id"]
             or execution["environment_id"] != execution["final_environment_id"])
    if type(execution.get("changed_during_run")) is not bool or execution["changed_during_run"] != drift:
        raise ValueError("execution drift flag contradicts its pre/post fingerprints")
    configs = {}
    for stage in ("baseline", "variant"):
        identity = execution.get("configs", {}).get(stage)
        if not identity:
            raise ValueError(f"execution lacks {stage} runtime config evidence")
        configs[stage] = _mapping(_verified(root, identity["path"], identity["sha256"]), yaml_file=True)
        expected = {**manifest["protocol"]["common"], **manifest["protocol"][stage],
                    "games": manifest["protocol"]["games"], "client": manifest["model_profile"]["client"],
                    **manifest["model_profile"].get("generation", {}), **manifest["model_profile"].get("execution", {})}
        if any(configs[stage].get(key) != value for key, value in expected.items()):
            raise ValueError(f"execution {stage} config differs from frozen protocol/profile")
    reasons = []
    if drift:
        reasons.append("code or dependencies changed during execution")
    if execution["implementation_id"] != current["implementation_id"]:
        reasons.append("execution used an older or different implementation; rerun using current repository code")
    if any(not execution["environment"].get(key) or execution["environment"].get(key) != current["environment"].get(key)
           for key in ALGORITHM_DEPENDENCIES):
        reasons.append("execution Python/numerical dependencies differ from current environment")
    return execution, configs, reasons


def _semantic_comparison(comparison: dict) -> dict:
    """Relocating a frozen directory may change paths, but never its evidence."""
    result = deepcopy(comparison)
    for side in ("baseline", "variant"):
        result.get(side, {}).pop("report", None)
    for game in result.get("games", {}).values():
        for pair in game.get("pairs", []):
            for side in ("baseline", "variant"):
                for key in ("source", "round_zero_snapshot"):
                    pair.get(side, {}).get(key, {}).pop("path", None)
    # Explanatory prose is not measurement evidence and can improve over time.
    return {key: result.get(key) for key in ("bootstrap", "protocol", "baseline", "variant", "games")}


def _game_result(comparison: dict | None, game: str, panel: list, common: dict, *, result_complete: bool) -> dict:
    data = (comparison or {}).get("games", {}).get(game, {})
    pairs = data.get("pairs", [])
    stat = data.get("final_normalized", {}).get("variant_minus_baseline", {"n": 0, "median": None, "ci95": None})
    expected = {row["start_index"]: row["sha256"] for row in panel}
    ci, median = stat.get("ci95"), stat.get("median")
    protocol = (comparison or {}).get("protocol", {})
    wanted = {"budget": common["budget"], "rounds": common["rounds"], "seed_ids": list(range(common["seeds"]))}
    complete = (result_complete and protocol.get("issues") == [] and protocol.get("baseline") == wanted
                and protocol.get("variant") == wanted and data.get("n_pairs") == len(expected)
                and data.get("n_candidates") == len(expected) and not data.get("excluded")
                and len(pairs) == len(expected) and {pair.get("start_index") for pair in pairs} == set(expected)
                and stat.get("n") == len(expected) and _finite(median)
                and isinstance(ci, list) and len(ci) == 2 and all(map(_finite, ci)) and ci[0] <= ci[1])
    if complete:
        complete = all(pair.get(side, {}).get(key, {}).get("sha256") == expected[pair["start_index"]]
                       for pair in pairs for side in ("baseline", "variant") for key in ("source", "round_zero_snapshot"))
    direction = "unavailable" if not complete else "improvement" if ci[1] < 0 and median < 0 else "worsening" if ci[0] > 0 and median > 0 else "uncertain"
    verdict = "inconclusive" if not complete else "keep" if direction == "improvement" else "not_adopted"
    return {"planned_starts": len(expected), "n_pairs": data.get("n_pairs", 0), "complete": bool(complete),
            "decision": verdict, "supported_direction": direction, "paired_effect": stat,
            "per_start_differences": [{"start_index": pair["start_index"], "source_sha256": expected[pair["start_index"]],
                                       "variant_minus_baseline": pair["variant"]["final_normalized"] - pair["baseline"]["final_normalized"]}
                                      for pair in sorted(pairs, key=lambda p: p["start_index"])] if complete else [],
            "excluded": data.get("excluded", []),
            "reason": "all planned starts and a finite CI verified" if complete else "complete result and all planned source-matched pairs with a finite CI are required"}


def _load_model(root: Path, current: dict) -> tuple[dict, dict]:
    manifest_path, result_path = root / "manifest.json", root / "result.json"
    manifest, result = _mapping(manifest_path), _mapping(result_path)
    if result.get("manifest_sha256") != _hash(manifest_path):
        raise ValueError(f"result manifest hash mismatch: {root}")
    protocol, configs = _verify_manifest(root, manifest)
    if result.get("state") not in ("complete", "inconclusive", "failed", "outdated"):
        raise ValueError(f"run has not reached a terminal result: {root}")
    execution, runtime_configs, outdated_reasons = _execution(root, manifest, result, current)
    if runtime_configs:
        configs = runtime_configs
    reports, identities = {}, {}
    for stage, identity in result.get("reports", {}).items():
        if stage not in ("baseline", "variant"):
            raise ValueError(f"unexpected report stage: {stage}")
        path = _verified(root, identity["path"], identity["sha256"])
        report = _mapping(path)
        recorded = report.get("meta", {}).get("config", {})
        if any(recorded.get(key) != value for key, value in configs[stage].items()):
            raise ValueError(f"{stage} report differs from its frozen runtime config")
        reports[stage], identities[stage] = path, identity
    comparison = None
    if result.get("comparison_path") is not None:
        path = _verified(root, result["comparison_path"], result.get("comparison_sha256"))
        comparison = _mapping(path)
        if comparison.get("bootstrap") != BOOTSTRAP:
            raise ValueError("saved comparison does not use the registered start bootstrap")
        if set(reports) != {"baseline", "variant"}:
            raise ValueError("comparison present without both frozen reports")
        fresh = compare_reports(reports["baseline"], reports["variant"], **manifest["comparison"],
                                baseline_root=root, variant_root=root, games=protocol["games"])
        if _semantic_comparison(fresh) != _semantic_comparison(comparison):
            raise ValueError("saved paired comparison differs from source-verified reports")
        comparison = fresh
    elif result.get("comparison_sha256") is not None:
        raise ValueError("comparison hash present without its path")
    games = {game: _game_result(comparison, game, manifest["panel"][game], protocol["common"],
                                result_complete=result["state"] in ("complete", "outdated")) for game in protocol["games"]}
    complete = all(value["complete"] for value in games.values())
    verdict = "inconclusive" if not complete else "keep" if all(value["decision"] == "keep" for value in games.values()) else "not_adopted"
    if result["state"] == "complete" and not complete:
        raise ValueError("complete result lacks all planned source-matched pairs and finite CIs")
    expected_verdict = verdict if result["state"] == "complete" else "inconclusive"
    if result.get("decision", {}).get("verdict") != expected_verdict:
        raise ValueError("saved model decision contradicts verified paired evidence")
    is_current = not outdated_reasons and result["state"] != "outdated"
    if result["state"] == "outdated" and not outdated_reasons:
        outdated_reasons.append("runner marked execution outdated")
    for value in games.values():
        value["historical_decision"] = value["decision"]
        if not is_current:
            value["decision"] = "inconclusive"
    profile = manifest["model_profile"]
    observed = {}
    for stage, identity in result.get("call_logs", {}).items():
        if stage not in ("baseline", "variant"):
            raise ValueError(f"unexpected call-log stage: {stage}")
        path = _verified(root, identity["path"], identity["sha256"])
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        counts = Counter((row.get("model"), row.get("provider"), bool(row.get("cached"))) for row in rows)
        observed[stage] = [{"model": key[0], "provider": key[1], "cached": key[2], "calls": count}
                           for key, count in sorted(counts.items(), key=lambda item: str(item[0]))]
    if result.get("observed_models", {}) != observed:
        raise ValueError("observed model summary differs from verified call logs")
    effective = effective_model_identity(profile)
    return manifest, {"run_directory": str(root), "model_id": manifest["model_id"], "label": profile.get("label", manifest["model_id"]),
                      "effective_model_id": _canonical(effective), "effective_model_configuration": effective,
                      "result_state": result["state"], "complete": complete, "decision": verdict if is_current else "inconclusive", "games": games,
                      "historical_decision": verdict, "current": is_current, "current_status": "current" if is_current else "outdated",
                      "outdated_reasons": outdated_reasons, "implementation_id": execution["implementation_id"] if execution else manifest["implementation_id"],
                      "environment": execution["environment"] if execution else manifest["environment"],
                      "environment_id": execution["environment_id"] if execution else manifest["environment_id"],
                      "model_metadata": profile.get("metadata", {}),
                      "request_settings": {"client": profile["client"], "generation": profile.get("generation", {}),
                                           "execution": profile.get("execution", {})},
                      "observed_models": observed,
                      "evidence": {"manifest_sha256": _hash(manifest_path), "result_sha256": _hash(result_path),
                                   "reports": identities, "comparison_sha256": result.get("comparison_sha256"),
                                   "execution_sha256": result.get("execution_sha256"),
                                   "call_logs": result.get("call_logs", {})}}


def _label(models: list[dict], game: str) -> str:
    if len(models) < 2:
        return "insufficient_models"
    values = [model["games"][game] for model in models]
    if not all(value["complete"] for value in values) or not all(model["current"] for model in models):
        return "mixed_or_inconclusive"
    directions = {value["supported_direction"] for value in values}
    if directions == {"improvement"}:
        return "consistent_improvement"
    if {"improvement", "worsening"}.issubset(directions):
        return "opposing_effects"
    return "mixed_or_inconclusive"


def _flatten(mapping: dict, prefix="") -> dict:
    result = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else key
        result.update(_flatten(value, name) if isinstance(value, dict) and value else {name: value})
    return result


def compare_design_models(run_directories: list[str | Path], *, interactions: bool = True, current_root: str | Path = ROOT) -> dict:
    """Verify model runs and compare effects; never treats seeds as replications.

    One model is accepted for inspection but yields insufficient_models. A
    terminal incomplete run remains inconclusive and prevents a global robust
    conclusion. Identity/hash contradictions raise ValueError instead.
    """
    if not run_directories:
        raise ValueError("at least one prepared run directory is required")
    current = current_implementation(Path(current_root))
    loaded = [_load_model(Path(path).resolve(), current) for path in run_directories]
    manifests, models = zip(*loaded)
    models = list(models)
    for key in ("protocol_id", "panel_id"):
        if len({manifest[key] for manifest in manifests}) != 1:
            raise ValueError(f"mismatched studies: {key} differs across model runs")
    if len({manifest["model_id"] for manifest in manifests}) != len(manifests):
        raise ValueError("model_id must be distinct across model runs")
    if len({model["effective_model_id"] for model in models}) != len(models):
        raise ValueError("duplicate effective model/request configurations; labels, prices/caps, credentials and workers are not independent model conditions")
    algorithm_environment_matches = all(
        all(isinstance(model["environment"].get(key), str) and model["environment"][key] for model in models)
        and len({model["environment"][key] for model in models}) == 1 for key in ALGORITHM_DEPENDENCIES
    )
    environment_differences = {}
    for key in sorted(set(ALGORITHM_DEPENDENCIES).union(*(set(model["environment"]) for model in models))):
        values = [{"model_id": model["model_id"], "value": model["environment"].get(key)} for model in models]
        if len({json.dumps(value["value"]) for value in values}) > 1 or any(value["value"] is None for value in values):
            environment_differences[key] = values
    protocol = manifests[0]["protocol"]
    games = {}
    for game in protocol["games"]:
        comparisons = []
        if interactions:
            for left, right in itertools.combinations(models, 2):
                a, b = left["games"][game], right["games"][game]
                environment_matches = all(left["environment"].get(key) == right["environment"].get(key)
                                          and isinstance(left["environment"].get(key), str) and left["environment"][key]
                                          for key in ALGORITHM_DEPENDENCIES)
                available = a["complete"] and b["complete"] and environment_matches and left["current"] and right["current"]
                values = []
                if available:
                    indexed_b = {row["start_index"]: row["variant_minus_baseline"] for row in b["per_start_differences"]}
                    values = [row["variant_minus_baseline"] - indexed_b[row["start_index"]] for row in a["per_start_differences"]]
                comparisons.append({"model_a": left["model_id"], "model_b": right["model_id"], "available": bool(available),
                                    "difference": "(variant-baseline)_A minus (variant-baseline)_B",
                                    "effect": bootstrap_median(values),
                                    "reason": "matched starting-program blocks" if available else "both runs need every planned pair, current stable code, and matching known algorithm dependencies"})
        medians = [model["games"][game]["paired_effect"].get("median") for model in models if model["games"][game]["complete"]]
        game_label = _label(models, game)
        if len(models) >= 2 and not algorithm_environment_matches:
            game_label = "mixed_or_inconclusive"
        games[game] = {"label": game_label, "directional_disagreement": any(value < 0 for value in medians) and any(value > 0 for value in medians),
                       "interactions": comparisons}
    labels = {value["label"] for value in games.values()}
    all_complete = all(model["complete"] and model["current"] for model in models)
    label = ("insufficient_models" if len(models) < 2 else "mixed_or_inconclusive" if not all_complete or not algorithm_environment_matches
             else "opposing_effects" if "opposing_effects" in labels
             else "consistent_improvement" if labels == {"consistent_improvement"} else "mixed_or_inconclusive")
    settings = [_flatten(model["request_settings"]) for model in models]
    differences = {}
    for key in sorted(set().union(*(set(value) for value in settings))):
        values = [{"model_id": model["model_id"], "present": key in value, "value": value.get(key)} for model, value in zip(models, settings)]
        if len({json.dumps({k: v for k, v in value.items() if k != "model_id"}, sort_keys=True) for value in values}) > 1:
            differences[key] = values
    return {"schema_version": 1, "study": manifests[0]["study"], "label": label, "n_models": len(models),
            "protocol_id": manifests[0]["protocol_id"], "panel_id": manifests[0]["panel_id"],
            "implementation_id": current["implementation_id"], "current_environment_id": current["environment_id"],
            "implementation_mismatch": len({model["implementation_id"] for model in models}) != 1,
            "protocol": protocol, "bootstrap": BOOTSTRAP,
            "models": models, "games": games, "request_setting_differences": differences,
            "algorithm_environment_matches": algorithm_environment_matches, "environment_differences": environment_differences,
            "notes": ["Every per-model effect is variant minus baseline; negative normalized exploitability favors the variant.",
                      "Bootstrap observations are matched starting programs. Tuning seeds, models, and games are never pooled as independent observations.",
                      "Interactions pair the two model effects at each common start before bootstrapping. No multiplicity correction is applied to exploratory interactions.",
                      "Not adopted or a CI containing zero does not establish equivalence. Incomplete models prevent a cross-model robust conclusion.",
                      "Outdated results retain historical effects, but current decisions are inconclusive. Rerun with current repository code; historical code copies are never executed.",
                      "Unknown or differing algorithm dependencies prevent cross-model robust conclusions and corresponding model interactions. SDK version differences are reported as service confounds.",
                      "Consistent improvement describes only these models, this panel and this protocol; it is not a universal claim.",
                      "Distinct effective request configurations need not represent distinct model weights. Profile labels and declared parameter counts alone are not model identity evidence.",
                      "Observed response aliases/providers are shown separately for cached and uncached calls. Cached observations describe historical responses, not a newly verified service.",
                      "Different families, sampling/context settings and serving implementations confound model-size causal claims. Same-family size comparisons are more informative but still need these controls."]}


def render_markdown(result: dict) -> str:
    def stat(value):
        if value.get("ci95") is None:
            return f"unavailable (n={value.get('n', 0)})"
        low, high = value["ci95"]
        return f"{value['median']:.6g} [{low:.6g}, {high:.6g}] (n={value['n']})"

    lines = ["# Design effects across models", "", f"Study: `{result['study']}`. Assessment: **{result['label']}**.", "",
             "| Model | Game | Paired effect median [95% CI] | Current decision | Code status | Supported direction |", "|---|---|---:|---|---|---|"]
    labels = {model["model_id"]: model["label"] for model in result["models"]}
    for model in result["models"]:
        for game, value in model["games"].items():
            lines.append(f"| {model['label']} | {game} | {stat(value['paired_effect'])} | {value['decision']} | {model['current_status']} | {value['supported_direction']} |")
    for game, value in result["games"].items():
        lines += ["", f"## {game}", "", f"Assessment: {value['label']}; opposite median directions: {value['directional_disagreement']}."]
        if value["interactions"]:
            lines += ["", "| Models A − B | Paired interaction median [95% CI] |", "|---|---:|"]
            for item in value["interactions"]:
                lines.append(f"| {labels[item['model_a']]} − {labels[item['model_b']]} | {stat(item['effect'])} |")
    lines += ["", "## Request-setting differences", "", "```json", json.dumps(result["request_setting_differences"], indent=2), "```",
              "", "## Observed response models/providers", "", "```json",
              json.dumps({model["label"]: model["observed_models"] for model in result["models"]}, indent=2), "```",
              "", "## Runtime differences", "", f"Algorithm dependencies match: {result['algorithm_environment_matches']}.", "",
              "```json", json.dumps(result["environment_differences"], indent=2), "```",
              "", "## Interpretation", "", *[f"- {note}" for note in result["notes"]], ""]
    return "\n".join(lines)
