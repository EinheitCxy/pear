# Offline Qwen3.8-27B-FP8 dual-camera MTP check

Run from the PEAR checkout on a free 48 GiB GPU. Use a separate Python 3.11
environment with vLLM 0.18.0. The example uses the checkpoint's own draft head
and the same global and wrist frames in both runs. It sends no motor commands
and does not change the live planner. Supply your local model directory and two
RGB frames. The paths below are examples. Weights and frames are external assets.

```bash
uv venv --python 3.11 /tmp/pear-q38-vllm
uv pip install --python /tmp/pear-q38-vllm/bin/python vllm==0.18.0 'numpy<2.3' 'pillow<13' 'setuptools<82'
frames=../_assets/runs/so101-upper-wrist-20261209
for draft in 0 1; do
  CUDA_VISIBLE_DEVICES=0 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 \
    uv run --no-project /tmp/pear-q38-vllm/bin/python examples/so_arm/qwen_mtp.py \
    --model ../_assets/models/Qwen3.8-27B-FP8 --draft "$draft" \
    --global-image "$frames/global-black-mat-170.png" --wrist-image "$frames/upper-wrist-170.png" \
    --prompt 'First image is global, second wrist. Task: place the green bottle on the black mat and release it. Is the gripper visibly clear of the bottle? Do not claim completion if uncertain. Return only JSON with keys released (yes/no/unknown), next (continue_place/observe_again/complete_step), reason (one short sentence).' \
    --output "q38-draft-$draft.json" || exit 1
done
```

Use a new output path per run. Each report contains one cold request, three
warm requests, output token IDs and cumulative speculative decoding counters.
Compare warm medians only after checking output length and content. Thinking,
prefix caching and multimodal processor caching are disabled. The engine uses
eager mode with a 4096-token context and a GPU memory budget of 83%.
