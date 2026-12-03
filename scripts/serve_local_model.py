"""Preview or launch the Task 0 Qwen3.5-27B-FP8 server and record its provenance.

    uv run python scripts/serve_local_model.py --gpu 0
    uv run python scripts/serve_local_model.py --gpu 0 --launch

The preview never installs packages, downloads weights or initializes CUDA.
The launch requires an existing isolated vLLM environment and an allocated GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from datetime import datetime, timezone

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs/e1_vllm_smoke.yaml"


def checked_cuda_env(server_python: Path, gpu_index: str, gpu_uuid: str) -> dict[str, str]:
    """Use vLLM 0.19's numeric device convention only after checking its UUID."""
    env = os.environ.copy()
    # vLLM 0.19's NVML lookup converts CUDA_VISIBLE_DEVICES entries to int.
    # PCI order alone does not prove that CUDA and NVML indices agree.
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = gpu_index
    actual_uuid = subprocess.check_output(
        [str(server_python), "-c",
         "import torch; print(torch.cuda.get_device_properties(0).uuid)"],
        env=env, text=True,
    ).strip()
    if actual_uuid.removeprefix("GPU-") != gpu_uuid.removeprefix("GPU-"):
        raise ValueError(
            f"CUDA/NVML GPU mapping mismatch: requested {gpu_uuid}, "
            f"but numeric device {gpu_index} resolves to {actual_uuid}; refusing to launch"
        )
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, help="one allocated GPU index or GPU UUID")
    parser.add_argument("--venv", type=Path, default=ROOT / "results/.venv-vllm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    parser.add_argument("--out", type=Path, default=ROOT / "results/task0/local")
    parser.add_argument("--smoke-config-out", type=Path, help="default: <out>/smoke.yaml")
    parser.add_argument("--launch", action="store_true", help="start the server; may download weights")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", args.gpu):
        parser.error("--gpu must identify one allocated GPU (index or GPU UUID)")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if args.max_model_len < 32768:
        parser.error("--max-model-len must be at least 32768 for E1 generation")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization must be between 0 and 1")

    cfg = yaml.safe_load(BASE_CONFIG.read_text())
    planned = cfg["provenance"]
    model = planned["model_id"]
    revision = planned["model_revision"]
    venv = args.venv.resolve()
    out = args.out.resolve()
    server_python = venv / "bin/python"
    command = [
        str(venv / "bin/vllm"), "serve", model,
        "--revision", revision, "--tokenizer-revision", revision,
        "--served-model-name", model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--tensor-parallel-size", "1", "--dtype", "bfloat16",
        "--language-model-only", "--reasoning-parser", "qwen3",
        "--max-model-len", str(args.max_model_len), "--max-num-seqs", "2",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--generation-config", "vllm",
    ]
    print(f"Selected physical GPU: {args.gpu}; CUDA mapping will be verified before launch.", flush=True)
    print(shlex.join(command), flush=True)
    if not args.launch:
        print("Preview only. --launch starts serving on the explicitly allocated GPU.")
        print(f"Launch will write provenance.json and smoke.yaml under {out}.")
        return
    if not server_python.is_file() or not Path(command[0]).is_file():
        parser.error(f"vLLM environment missing at {venv}; see docs/LOCAL_MODELS.md")
    try:
        version = subprocess.check_output(
            [str(server_python), "-c", "import importlib.metadata; print(importlib.metadata.version('vllm'))"],
            text=True,
        ).strip()
        packages = subprocess.check_output(
            [str(server_python), "-c",
             "import importlib.metadata,json; print(json.dumps({d.metadata['Name']: d.version for d in importlib.metadata.distributions()}, sort_keys=True))"],
            text=True,
        ).strip()
        gpu = subprocess.check_output(
            ["nvidia-smi", "-i", args.gpu,
             "--query-gpu=index,uuid,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        parser.error(f"could not inspect serving environment: {error}")

    gpu_fields = [field.strip() for field in gpu.split(",")]
    gpu_index, gpu_uuid = gpu_fields[:2]
    total_mib, free_mib = map(float, gpu_fields[3:5])
    if free_mib < total_mib * args.gpu_memory_utilization + 8192:
        parser.error("not enough free GPU memory for the requested allocation plus 8 GiB headroom")
    try:
        env = checked_cuda_env(server_python, gpu_index, gpu_uuid)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        parser.error(f"could not verify the selected CUDA device: {error}")

    # Hash the serving setup into the client name: changing the model revision,
    # package set, context window or launch flags cannot reuse an old response.
    provenance = {
        **planned,
        "server_version": version,
        "server_command": command,
        "server_packages": json.loads(packages),
        "cuda_visible_devices": gpu_index,
        "cuda_device_order": env["CUDA_DEVICE_ORDER"],
        "verified_gpu_uuid": gpu_uuid,
        "requested_gpu": args.gpu,
        "gpu_before_launch": gpu,
        "max_model_len": args.max_model_len,
        "max_num_seqs": 2,
    }
    # Available GPU memory changes between restarts; it is evidence, not a
    # generation setting. Keep it out of the identity used for cached responses.
    cache_settings = {k: v for k, v in provenance.items() if k != "gpu_before_launch"}
    fingerprint = hashlib.sha256(json.dumps(cache_settings, sort_keys=True).encode()).hexdigest()[:16]
    provenance["prepared_at_utc"] = datetime.now(timezone.utc).isoformat()
    provenance["state"] = "prepared; verify /health before running experiments"
    cfg["provenance"] = provenance
    cfg["client"]["name"] = f"vllm:{model}:{fingerprint}"
    cfg["client"]["base_url"] = f"http://127.0.0.1:{args.port}/v1"
    cfg["out"] = str(out / "experiment")
    cfg["cache_dir"] = str(ROOT / "results/llm_cache_vllm")
    cfg["log_path"] = str(out / "calls.jsonl")
    smoke_path = args.smoke_config_out.resolve() if args.smoke_config_out else out / "smoke.yaml"
    out.mkdir(parents=True, exist_ok=True)
    smoke_path.parent.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    smoke_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Prepared smoke config: {smoke_path}", flush=True)
    env["HF_HOME"] = str(ROOT / "results/huggingface")
    env["VLLM_CACHE_ROOT"] = str(ROOT / "results/vllm_cache")
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
