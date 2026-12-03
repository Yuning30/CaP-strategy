"""The process pipeline changes scheduling, not cached sources or seed results."""

import json
import re
from pathlib import Path

from capstrat.games import get_adapter
from capstrat.gen.generate import generate_many
from capstrat.gen.prompts import build_prompt
from capstrat.llm import make_client
from capstrat.llm.base import LLMResponse, Message


ROOT = Path(__file__).resolve().parents[1]


def test_cached_program_pipeline_matches_every_serial_seed(tmp_path, monkeypatch, capfd):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_e1

    client_cfg = {"client": "fake", "responses": [], "name": "pipeline-equivalence", "max_cost_usd": 0}
    cache = tmp_path / "cache"
    serial_client = make_client(client_cfg, cache, tmp_path / "serial_calls.jsonl")
    parallel_client = make_client(client_cfg, cache, tmp_path / "parallel_calls.jsonl")
    sources = [(ROOT / "programs/kuhn" / f"{name}.py").read_text()
               for name in ["soft_threshold", "equilibrium_family"]]
    system, user = build_prompt(get_adapter("kuhn"))
    for index, source in enumerate(sources):
        key = serial_client.cache_key(system, [Message("user", user)], 16000, index)
        serial_client._store(
            serial_client._path(key),
            LLMResponse(f"```python\n{source}```", "fake", "fake", cost_usd=0, stop_reason="end_turn"),
        )
    cfg = {
        **run_e1.DEFAULTS, "client": client_cfg, "games": ["kuhn"], "tuner": "cma",
        "budget": 36, "seeds": 2, "workers": 1, "llm_workers": 1, "max_attempts": 1,
        "cache_dir": str(cache), "tuner_kwargs": {"n_jobs": 1},
    }
    serial_dir, parallel_dir = tmp_path / "serial", tmp_path / "parallel"
    serial_gens = {"kuhn": generate_many(serial_client, "kuhn", 2, serial_dir, workers=1, max_attempts=1)}
    serial_runs = run_e1.tune_all(serial_gens, cfg)
    capfd.readouterr()
    parallel_gens, parallel_runs = run_e1.generate_and_tune(
        parallel_client, {**cfg, "workers": 2, "pipeline": True}, {"kuhn": parallel_dir}, 2
    )
    output = capfd.readouterr().out
    assert [gen.sample_index for gen in parallel_gens["kuhn"]] == [0, 1]
    assert serial_gens["kuhn"][0].expl_init != serial_gens["kuhn"][1].expl_init
    for index, (serial, parallel) in enumerate(zip(serial_gens["kuhn"], parallel_gens["kuhn"], strict=True)):
        assert serial.valid and parallel.valid
        left = {key: value for key, value in serial.to_dict().items() if key not in {"code_path", "meta_path"}}
        right = {key: value for key, value in parallel.to_dict().items() if key not in {"code_path", "meta_path"}}
        assert left == right
        expected = parallel_dir / f"sample_{index:03d}.py"
        assert Path(parallel.code_path) == expected
        assert expected.read_bytes() == sources[index].encode()
        assert json.loads(expected.with_suffix(".json").read_text())["code_path"] == str(expected)
        first, second = serial_runs[serial.code_path], parallel_runs[parallel.code_path]
        assert [run["seed"] for run in second] == [0, 1]
        assert all(run["budget"] == run["n_evals"] == 36 for run in second)
        for baseline, candidate in zip(first, second, strict=True):
            # Wall time and output location are operational; every retained
            # numerical result, seed, parameter and validity field must agree.
            assert {key: value for key, value in baseline.items() if key not in {"program_path", "wall_time_s"}} == {
                key: value for key, value in candidate.items() if key not in {"program_path", "wall_time_s"}
            }
    tags = re.findall(r"^\s*tuned kuhn (sample_\d{3}\.py) s(\d+): expl_tuned_norm=([0-9.]+)$", output, re.MULTILINE)
    assert sorted((name, seed) for name, seed, _ in tags) == [
        ("sample_000.py", "0"), ("sample_000.py", "1"), ("sample_001.py", "0"), ("sample_001.py", "1")
    ]
    rows = [json.loads(line) for line in parallel_client.log_path.read_text().splitlines()]
    assert len(rows) == 2 and all(row["cached"] for row in rows)
    assert parallel_client.spent_usd == serial_client.spent_usd == 0
    assert serial_client.inner.calls == parallel_client.inner.calls == 0
