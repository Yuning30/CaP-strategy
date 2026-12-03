"""Program workers use real spawn processes; no external API calls."""

import json
import multiprocessing
import threading
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from capstrat.games import get_adapter
from capstrat.gen.generate import check_program
from capstrat.gen.prompts import build_prompt
from capstrat.llm import make_client
from capstrat.llm.base import LLMResponse, Message


ROOT = Path(__file__).resolve().parents[1]
CODE = '''PARAMS = {"p": {"init": 0.5, "low": 0.0, "high": 1.0}}

def policy(obs, theta):
    actions = obs.legal_actions
    total = theta["p"] + len(actions) - 1
    if total <= 0:
        return actions[0]
    return {a: (theta["p"] if i == 0 else 1) / total for i, a in enumerate(actions)}
'''


@pytest.fixture
def runners(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_e1
    import run_experiment
    monkeypatch.setattr(run_experiment, "REFERENCE_ITERATIONS", (1,))
    return run_e1, run_experiment


def store_reply(client, game, index, code, *, messages=None):
    system, user = build_prompt(get_adapter(game))
    messages = messages or [Message("user", user)]
    response = LLMResponse(
        text=f"```python\n{code}```", model="fixture", provider="fake",
        input_tokens=10, output_tokens=10, cost_usd=0.0,
    )
    client._store(client._path(client.cache_key(system, messages, 16000, index)), response)


def fake_config(tmp_path):
    return {
        "client": {"client": "fake", "name": "pipeline-fixture", "responses": [], "max_cost_usd": 0},
        "games": ["kuhn"], "n_starts": 4, "rounds": 0, "arms": ["full"],
        "budget": 12, "seeds": 2, "workers": 1, "llm_workers": 2,
        "tuner": "cma", "tuner_kwargs": {"n_jobs": 1}, "max_attempts": 1,
        "max_repair_frac": 0.05, "cache_dir": str(tmp_path / "cache"),
        "log_path": str(tmp_path / "calls.jsonl"), "cfr_cache": str(tmp_path / "cfr.json"),
    }



def _observe_program_job(job, completed):
    """Picklable probe around the real child implementation, not a fake tuner."""
    import run_e1
    assert threading.current_thread() is threading.main_thread()
    assert multiprocessing.get_start_method() == "spawn"
    result, runs = run_e1._program_job(job)
    assert [run["seed"] for run in runs] == list(range(job[7]))
    assert all("error" not in run for run in runs)
    assert result.valid
    completed.set()
    return result, runs


@contextmanager
def local_endpoint(reply):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code = reply(request)
            body = json.dumps({
                "id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"```python\n{code}```"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_program_finishes_tuning_while_other_game_reply_is_pending(tmp_path, runners, monkeypatch):
    e1, _ = runners
    monkeypatch.setenv("PIPELINE_FIXTURE_KEY", "unused-local-fixture")
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        completed = manager.Event()
        second_pending = threading.Event()
        requests = []
        failures = []
        lock = threading.Lock()

        def reply(request):
            with lock:
                index = len(requests)
                requests.append(request)
            if index == 0:
                if not second_pending.wait(30):
                    failures.append("second program did not start its API call")
            elif index == 1:
                second_pending.set()
                if not completed.wait(60):
                    failures.append("no program completed tuning while the second reply was held")
            else:
                failures.append("unexpected extra API request")
            return CODE

        with local_endpoint(reply) as url:
            client_cfg = {"client": "openai_compat", "base_url": url, "model": "fixture",
                          "api_key_env": "PIPELINE_FIXTURE_KEY", "paid": False, "max_cost_usd": 1.0}
            cfg = {**fake_config(tmp_path), "client": client_cfg, "games": ["kuhn", "leduc"],
                   "workers": 2, "llm_workers": 2, "n_starts": 1, "tuner": "random",
                   "tuner_kwargs": {}, "pipeline": True}
            client = make_client(client_cfg, cfg["cache_dir"], cfg["log_path"])
            monkeypatch.setattr(e1, "_program_job", partial(_observe_program_job, completed=completed))
            gens, runs = e1.generate_and_tune(
                client, cfg, {game: tmp_path / game for game in cfg["games"]}, 1
            )
        assert not failures
        assert len(requests) == 2 and completed.is_set()
        assert list(gens) == ["kuhn", "leduc"]
        assert all([item.sample_index for item in samples] == [0] for samples in gens.values())
        assert len(runs) == 2 and all([run["seed"] for run in seed_runs] == [0, 1] for seed_runs in runs.values())
        assert all(len(request["messages"]) == 2 for request in requests)  # system + initial user; no scores/retries


def test_final_saved_valid_attempt_is_used_and_failed_seeds_are_kept(tmp_path, runners, monkeypatch):
    e1, _ = runners
    cfg = fake_config(tmp_path)
    client = make_client(cfg["client"], cfg["cache_dir"], cfg["log_path"])
    unused = CODE.replace('PARAMS = {', 'PARAMS = {"unused": {"init": 0.5, "low": 0.0, "high": 1.0}, ')
    system, user = build_prompt(get_adapter("kuhn"))
    checked = check_program(unused, get_adapter("kuhn"))
    assert checked.valid and checked.feedback
    store_reply(client, "kuhn", 0, unused)
    messages = [Message("user", user), Message("assistant", f"```python\n{unused}```"), Message("user", checked.feedback)]
    client._store(client._path(client.cache_key(system, messages, 16000, 0)), LLMResponse(
        text="no code in this retry", model="fixture", provider="fake", cost_usd=0.0,
    ))
    monkeypatch.setattr(e1, "_PROGRAM_CLIENT", client)
    monkeypatch.setattr(e1, "_PROGRAM_PRINT_LOCK", threading.Lock())
    job = ("kuhn", 0, str(tmp_path / "final"), 2, 16000, "missing_tuner", 12, 2, "{}", 0.05)
    result, runs = e1._program_job(job)
    assert result.valid and result.final_attempt == 1 and result.attempts == 2
    assert Path(result.code_path).read_text() == unused
    assert json.loads(Path(result.meta_path).read_text())["final_attempt"] == 1
    assert [run["seed"] for run in runs] == [0, 1]
    assert all("unknown tuner" in run["error"] for run in runs)


def test_unsupported_pipeline_client_fails_before_outputs(tmp_path, runners):
    _, experiment = runners
    cfg = fake_config(tmp_path)
    client = make_client(cfg["client"], cfg["cache_dir"], cfg["log_path"])
    del client.factory_config
    output = tmp_path / "not_created"
    with pytest.raises(ValueError, match="matching serializable client config"):
        experiment.run_experiment({**cfg, "pipeline": True}, client, output)
    assert not output.exists() and client.inner.calls == 0
