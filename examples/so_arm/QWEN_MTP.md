# Qwen3.8-27B with HEI, SO-101 and π0.5

## Offline dual-camera MTP check

Run from the PEAR checkout on a free 48 GiB GPU. Use a separate Python 3.11
environment with vLLM 0.18.0. The example uses the checkpoint's own draft head
and the same global and wrist frames in every run. It sends no motor commands
and does not change the live planner. Supply your local model directory and two
RGB frames. The paths below are examples. Weights and frames are external assets.

```bash
uv venv --python 3.11 /tmp/pear-q38-vllm
uv pip install --python /tmp/pear-q38-vllm/bin/python vllm==0.18.0 'numpy<2.3' 'pillow<13' 'setuptools<82'
frames=../_assets/runs/so101-upper-wrist-20261209
for draft in 0 1 3 4; do
  CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 \
    uv run --no-project /tmp/pear-q38-vllm/bin/python examples/so_arm/qwen_mtp.py \
    --model ../_assets/models/Qwen3.8-27B-FP8 --draft "$draft" \
    --global-image "$frames/global-black-mat-170.png" --wrist-image "$frames/upper-wrist-170.png" \
    --prompt 'First image is global, second wrist. Task: place the green bottle on the black mat and release it. Is the gripper visibly clear of the bottle? Do not claim completion if uncertain. Return only JSON with keys released (yes/no/unknown), next (continue_place/observe_again/complete_step), reason (one short sentence).' \
    --output "q38-draft-$draft.json" || exit 1
done
```

`--draft 0` disables MTP. Values 1, 3 (default) and 4 set the number of
draft tokens per round. Longer drafts reuse the same prediction layer.
Divide accepted tokens by drafted tokens for the acceptance rate, or by
draft rounds for the mean accepted length. Counters include the cold request.

Use a new output path per run. Each report contains one cold request, three
warm requests, output token IDs and cumulative speculative decoding counters.
Compare warm medians only after checking output length and content. Thinking,
prefix caching and multimodal processor caching are disabled. The engine uses
eager mode with a 4096-token context and a GPU memory budget of 83%.

## Closed-loop planner and visual verifier

Start the service from the PEAR checkout in the vLLM environment. For HEI,
the default checkpoint is `/fast_data2/data/xingyu-robotics-models/Qwen3.8-27B-AWQ-INT4`.
The engine uses its own tokenizer and MTP head, three draft tokens, a 24,576-token
context and a fixed 3 GiB KV cache. Thinking is off unless requested.
The HEI runner requires this capacity or greater. The default 512-token reply
leaves 24,064 tokens for all text and expanded images. See the
[local capacity check](../../docs/superpowers/specs/2026-12-29-hei-context-budget.md).

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 \
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  uv run --no-project /tmp/pear-q38-vllm/bin/python examples/so_arm/serve_qwen_mtp.py
curl -fsS http://127.0.0.1:5599/health  # from a second terminal
```

Use `--model` for another local copy with the same checkpoint directory name.
The HEI client expects W4A16 (compressed-tensors, 4-bit integer weights and
16-bit activations), `kv_cache_memory_bytes=3221225472`, `draft=3` and matching
thinking modes. The KV budget excludes weights, encoder buffers and other
workspaces. Fixed KV allocation takes precedence over proportional cache sizing.
The shared HEI service stays on physical GPU 1 between episodes. The server
disables CPU weight offload, KV offload and sleep mode. Check `/health` for
`cpu_offload_gb=0`, `kv_offloading_size=null` and `enable_sleep_mode=false`.
Reuse the running service across clients. Stopping an episode closes only its
simulator, leaving the model and KV allocation on the GPU. A host restart
requires relaunching the service.

The 3 GiB KV setting fixes only the KV allocation. In the HEI long-prompt
replay, the process grew by 10,672 MiB as the allocator retained larger
temporary buffers. Active tensor memory stayed nearly flat. A separate
22-length replay with `PYTORCH_ALLOC_CONF=expandable_segments:True` ended
at 26,520 MiB versus 36,270 MiB for the default allocator. This was an
offline short-output comparison. The launch command above keeps the default
allocator. Record prompt length, active allocations, reserved memory and
process memory together before changing the service.

For the SO-101 FP8 experiment below, select its original checkpoint explicitly.
This keeps proportional cache sizing and the SO-101 launch parameters.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 \
  uv run --no-project /tmp/pear-q38-vllm/bin/python examples/so_arm/serve_qwen_mtp.py \
  --model ../_assets/models/Qwen3.8-27B-FP8 --port 5599 --max-model-len 6144
```

For [HEI restocking](../hei_rebot/README.md), use the AWQ service above.
Optional low-effort reasoning requires `--thinking` on both the service and
the HEI runner. With the default `--max-model-len 24576`, the 5,120-token output
budget includes reasoning and leaves 19,456 input tokens. HEI passes
`answer_reserve=512`. For that request the first
decode ends on the model delimiter or at the 4,607-token limit. At the limit,
the service appends the delimiter before JSON decoding and records
`thinking_end="budget"`. A natural delimiter records `thinking_end="model"`.
Only complete JSON code can execute. Other requests omit `answer_reserve`
and retain their original total budget.

The simulation runner below uses the local campaign assets and Python
environment. Run it from the workspace containing both PEAR and `_assets`.
Choose a fresh output directory and a separate GPU for π0.5.

```bash
export CUDA_VISIBLE_DEVICES=2 PEAR_PLANNER_BACKEND=vllm-qwen3.8-27b-fp8-mtp3
launcher=_assets/runs/pi05-vivi-full-bc-20261208/launch.sh
runner=../so101-upper-wrist-20261209/run_closed_loop
out="$PWD/_assets/runs/mtp3-eval"
bash "$launcher" "$runner" run --out "$out" \
  --planner-url http://127.0.0.1:5599/sample \
  --direct-bc "$PWD/_assets/runs/so101-pi05-30k/fit/step-2000.safetensors" &&
  bash "$launcher" "$runner" audit --out "$out"
```

The planner and visual verifier share one engine. Each POST to `/sample`
includes a JSON schema and labeled inline PNGs. The verifier can compare
previous and current global/wrist pairs. The harness sends the selected
skill instruction to π0.5 and executes up to ten controls before reassessment.
The audit checks the physical trajectory separately from mission completion.

### Combined observation and planning

To try one Qwen request per fresh observation, add `--single-planner` to
the runner's `run` command and use a new output directory. The response
contains `evidence` and `decision`. The harness validates the evidence
before applying the decision. A rejected action can require another
decision at the same tick. In this mode the separate `vision` list stays
empty. Check the total planner requests and control ticks in each row.

Both modes expose current and previous measured joint angles and gripper
opening, the last sent target and a `motor_window` summary when available.
The opening series lists targets actually sent after control constraints.
The changes compare measurements at the two window boundaries. Tracking
errors use the current measurement minus the last applied target. Arm
values use degrees and gripper differences use percentage points (`pp`).
These signals can suggest resistance or lag. They cannot establish contact,
lift, alignment or release by themselves.
