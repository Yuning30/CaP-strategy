# Local models on the lab A100

Task 0 setup, researched 2026-10-22. The user selected **Qwen/Qwen3.5-27B-FP8** for the first smoke run.
Its official FP8 block128 checkpoint is approximately 28.7 GiB before runtime
and cache overhead, making a shared 80 GiB A100 plausible with a 36 GiB vLLM memory target. Actual available memory and kernel compatibility must be checked
at launch; a model card is not a completed local smoke run.

## Model choices and evidence

| Role | Exact model ID | Weights and one-A100 assessment |
|---|---|---|
| First smoke | `Qwen/Qwen3.5-27B-FP8` | Official FP8 block128 checkpoint. On Ampere, vLLM uses Marlin W8A16 (BF16 activations); actual fit and speed are measured in the smoke run. |
| Small | `Qwen/Qwen3.5-9B` | BF16; approximately 18 GiB of checkpoint tensors before cache/runtime overhead. Use the post-trained model, not `-Base`. Text-only serving avoids loading the vision encoder. |
| Strong, first candidate | `openai/gpt-oss-120b` | Native MXFP4 MoE weights. vLLM now explicitly documents a single A100 80 GB with Triton attention and Marlin MXFP4 MoE. Reserve an entire GPU before testing this candidate. |
| Strong fallback | `Qwen/Qwen3.6-35B-A3B` | BF16; approximately 67 GiB of checkpoint tensors before overhead. The official card recommends vLLM >=0.19.0; its example uses eight GPUs at full context, so single-A100 capacity at our reduced context remains to be measured. |
| Strong fallback with more memory headroom | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | BF16; approximately 57 GiB of checkpoint tensors before overhead. Non-thinking model. Test a reduced context and concurrency on an otherwise available A100. |

The [official 27B FP8 card](https://huggingface.co/Qwen/Qwen3.5-27B-FP8) describes
its quantization. The lab startup selected `MarlinFP8ScaledMMLinearKernel`
on the A100, confirming the serving path. [Qwen deployment documentation](https://qwen.readthedocs.io/en/latest/deployment/vllm.html)
confirms block-wise FP8 Marlin support on Ampere since vLLM 0.9.0.
The pinned [vLLM 0.19 FP8 documentation](https://docs.vllm.ai/en/v0.19.0/features/quantization/fp8/)
also documents Ampere W8A16 support.
The [27B serving recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-27B) requires vLLM >=0.17.0.
The memory estimates above are calculations from the public Hugging Face
repository tensor counts, not measured peak allocations. Sources: the official
[Qwen3.5-9B card](https://huggingface.co/Qwen/Qwen3.5-9B),
[Qwen3.6-35B-A3B card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), and
[Qwen3-Coder card](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct).
[OpenAI's model documentation](https://developers.openai.com/api/docs/models/gpt-oss-120b)
states single-H100 capacity; the A100 claim comes specifically from the
[vLLM GPT-OSS recipe](https://github.com/vllm-project/recipes/blob/main/OpenAI/GPT-OSS.md#A100).
The absence of native MXFP4 on A100 does not by itself rule out this model,
because the documented Marlin path handles its quantized weights.

Public repository revisions observed on 2026-10-22:

| Model | Immutable revision |
|---|---|
| Qwen3.5-27B-FP8 | `97f5941bf617e31c5e237364a8602ce3f03a551a` |
| Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| gpt-oss-120b | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` |
| Qwen3.6-35B-A3B | `995ad96eacd98c81ed38be0c5b274b04031597b0` |
| Qwen3-Coder-30B-A3B-Instruct | `b2cff646eb4bb1d68355c01b18ae02e7cf42d120` |

Revisions were retrieved from each repository's public `/api/models/<model-id>`
metadata endpoint without downloading weights. Revisit model choices only after
recording actual fit, generation validity, throughput and exploitability. The
additional roadmap families are optional; this setup does not assume they have
been validated on the lab machine.

## Isolated server environment

Keep vLLM/PyTorch out of the research package environment. The initial server
candidate is the pinned stable release **vLLM 0.19.0**. This meets Qwen3.6's stated
minimum and includes Qwen3.5 support; it is a reproducible starting point, not a
claim that the newest recipe's every kernel path has been validated on that
release. See the [release](https://github.com/vllm-project/vllm/releases/tag/v0.19.0),
[Qwen serving recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html),
and [GPU installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).

From the repository root:

```bash
uv venv --python 3.12 results/.venv-vllm
UV_CACHE_DIR=results/.cache/uv uv pip install \
  --python results/.venv-vllm/bin/python 'vllm==0.19.0' --torch-backend=auto
```

Before launching, inspect memory and select the GPU allocated for this work.
On 2026-10-22 all eight A100s already had running workloads; sharing remaining
memory was explicitly authorized. Do not terminate existing workloads.

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv
uv run python scripts/serve_local_model.py --gpu 0
```

The second command only previews the launch. Substitute the selected GPU index
or UUID, then start the server:

```bash
uv run python scripts/serve_local_model.py --gpu 0 --launch
```

The launcher uses one GPU, binds `127.0.0.1:8000`, pins model/tokenizer revisions,
skips the vision encoder, allows two concurrent sequences, and sets vLLM's
memory-utilization target to 0.45 of the GPU (36 GiB on an 80 GiB A100). It refuses
to launch unless the current free memory exceeds that target by 8 GiB.
On this installed vLLM 0.19 build, its NVML lookup requires numeric
`CUDA_VISIBLE_DEVICES`. The launcher sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
checks the selected device's CUDA UUID against the requested physical GPU
before serving; it refuses a mismatched mapping.
This is a vLLM budget rather than a driver-enforced hard cap, so observe peak
memory during loading and generation. The default
32768-token context accommodates the E1 generation request's 16000 output tokens
plus its initial prompt. Later contract retries may accumulate long responses;
if the server reports a context error, increase `--max-model-len` with adequate
memory or use a separately recorded smaller output limit. A 65536-token context
is preferable when headroom allows, particularly for outer-loop revisions whose
output limit is 32000. Do not silently truncate the rules or previous program.

Model and server caches are under `results/huggingface` and
`results/vllm_cache`. Package installation and model loading are separate steps;
`--launch` downloads missing weights. There is no automatic fallback to a paid
endpoint or to a different model. GPU compute contention can make generation
slow even when memory is available.

## Two-program E1 smoke and provenance

Launch writes `results/task0/local/provenance.json` and a generated
`results/task0/local/smoke.yaml` with the actual installed server version,
package versions, GPU/driver information, model revision, quantization and exact
launch arguments. The metadata describes the prepared launch; readiness must be
checked separately. `--smoke-config-out` changes the generated YAML destination.
The generated client name includes a serving-setup fingerprint, so changing
versions, revisions or serving settings does not reuse an old response cache.

After the server reports ready, use another terminal:

```bash
curl --fail http://127.0.0.1:8000/health
export VLLM_API_KEY=local
uv run python scripts/run_experiment.py --config results/task0/local/smoke.yaml --dry-run
uv run python scripts/run_experiment.py --config results/task0/local/smoke.yaml
```

`VLLM_API_KEY=local` is a dummy for this unauthenticated loopback server; actual
credentials belong only in the environment. The local client has `paid: false`
and a positive $0.01 cap: a zero cap would block all uncached calls, including
free ones. The server itself is not exposed to the network.

The template [configs/e1_vllm_smoke.yaml](../configs/e1_vllm_smoke.yaml) uses the
unified runner, two starts, no outer rounds, two concurrent LLM requests, one
tuning seed and 3000 evaluations. Thinking is explicitly disabled for this
integration smoke; sampling settings are explicit and included in cache keys.
Two starts and one seed verify the complete pipeline; research E1 comparisons
still need more starts and multiple seeds as required by the roadmap.

Use the generated YAML for actual experiments: its provenance is carried into
`report.json` and rendered in `report.md`. Record the resulting report, validity,
wall time, GPU peak memory and conclusion in `docs/EXPERIMENTS.md`. A successful
server launch alone does not satisfy Task 0's two-program E1 criterion.

The 2026-10-22 lab smoke confirmed this serving configuration on an A100:
28.0 GiB for the loaded model, 5.41 GiB KV cache budget, and 35622 MiB
(34.79 GiB) maximum observed engine allocation across ten-second samples.
These are observations from a shared GPU, not an exclusive-GPU throughput
benchmark or an exact memory peak. The server was stopped after the smoke;
its logs, readiness evidence and memory summary remain under
`results/task0/local/`. See `docs/EXPERIMENTS.md` for program-validity and
exploitability results.
