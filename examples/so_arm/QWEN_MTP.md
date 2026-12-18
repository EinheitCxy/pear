# Qwen3.8-27B-FP8 with SO-101 and π0.5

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

Start the service from the PEAR checkout in the same vLLM environment.
It binds to loopback and defaults to MTP-3 with thinking disabled.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 \
  uv run --no-project /tmp/pear-q38-vllm/bin/python examples/so_arm/serve_qwen_mtp.py \
  --model ../_assets/models/Qwen3.8-27B-FP8 --port 5599 --max-model-len 6144
```

Check `curl -fsS http://127.0.0.1:5599/health` from another terminal.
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
