<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pear_logo_dark.png">
    <img alt="PEAR" src="docs/assets/pear_logo_light.png" width="360">
  </picture>
</p>

<h3 align="center">
a Post-training Engine for Agentic Robotics
</h3>

<p align="center">
| <a href="https://mit-han-lab.github.io/pear-blog/"><b>Blog</b></a> | <a href="https://mit-han-lab.github.io/pear-blog/paper.pdf"><b>Paper</b></a> | <a href="https://huggingface.co/collections/mit-han-lab/pear"><b>Model</b></a> | <a href="docs/README.md"><b>Documentation</b></a> |
</p>

---

## About

PEAR is a post-training engine for agentic robotics: it trains reasoning models to natively use robots, with
reinforcement learning in simulation.

PEAR is the training infrastructure behind
[Training Reasoning Models in Simulation to Natively Use Real Robots](https://mit-han-lab.github.io/pear-blog/), where
an open 27B reasoning model learns to use real robots entirely in simulation, with zero demonstrations.

PEAR trains with:

- Fully asynchronous RL on [veRL](https://github.com/volcengine/verl)
- GRPO, dynamic sampling, and Score Centering
- FSDP and sequence parallelism for long-context training
- Memory-efficient training with gradient checkpointing and activation offloading
- Prefix caching across rounds, with [LMCache](https://github.com/LMCache/LMCache) offloading the KV cache to CPU
  memory
- Optimized kernels for H100, H200 and GB300
- Simulators on the same Ray cluster: MuJoCo on CPUs, Isaac Sim on GPUs

PEAR evaluates with:

- Robotic benchmarks: LIBERO, LIBERO-Plus, LIBERO-Pro, RoboDojo and RoboLab-120
- General benchmarks: nine reasoning, coding and vision benchmarks through [EvalScope](https://github.com/modelscope/evalscope)

PEAR deploys with:

- A [model server](examples/models/qwen3_8_27b_pear/deploy/README.md): vLLM server on one RTX 5090 or GB300, with decode megakernels
- A [robot station](examples/models/qwen3_8_27b_pear/deploy/README.md#drive-a-robot): the agent loop that drives a YAM or an SO-101 robot
- An [MLX-VLM station client](examples/models/qwen3_8_27b_mlx/deploy/README.md) for the community Qwen3.8-27B-4bit checkpoint

## Getting Started

Install PEAR and everything a LIBERO run needs, on a GPU node:

```bash
git clone https://github.com/mit-han-lab/pear.git && cd pear
export WORK_DIR=<a directory every node sees>   # the model, the environments and the runs go here
bash scripts/install.sh libero_run              # installs the model, LIBERO and the training environment
```

Then start a Ray cluster and launch your first run:

- [Installation](docs/getting_started/installation.md)
- [Quick Start](docs/getting_started/quickstart.md)
- [Recipes](examples/README.md)

## Supported Models

| Model | Recipes |
| --- | --- |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | [train](examples/models/qwen3_8_27b_pear/train), [deploy](examples/models/qwen3_8_27b_pear/deploy) |
| [Qwen3.8-27B-4bit (MLX)](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | [station inference](examples/models/qwen3_8_27b_mlx/deploy/README.md) |

## Supported Environments

| Environment | Robot | Simulator | Used for |
| --- | --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Franka | MuJoCo | training, evaluation |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Franka | MuJoCo | evaluation |
| [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) | Franka | MuJoCo | evaluation |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | dual-arm ARX | Isaac Sim | training, evaluation |
| [RoboLab-120](https://github.com/NVlabs/RoboLab) | Franka with a Robotiq gripper | Isaac Sim | evaluation |

## RetailEye on HEI ReBot Lift

[Work journal](journal.md) · [Architecture](knowledge/hei_architecture.md) · [Latest evaluation](knowledge/hei_restock_results.md) · [Grasp comparison](knowledge/hei_grasp_comparison.md) · [Physics profile](knowledge/hei_mujoco_contacts.md)

The student chooses between upright catalog grasps and front RGB-D proposals
for tilted or unknown bottles and cans. Both return candidates. Motion requires
separate calls from the student's program. The latest fixed-image tests cover
proposal selection. End-to-end autonomous restocking remains unverified.

The [HEI example](examples/hei_rebot/) covers tabletop pick-and-place, mobile MuJoCo commands
and retail inventory programs. The tabletop experiments keep the chassis and lift stationary.
The [retail interface](examples/hei_rebot/README.md#retail-tools) registers 17 tools on a mobile
inspection station. A separate vacuum fixture exposes suction. The
[supermarket scene](examples/hei_rebot/README.md#supermarket-aisle) adds dense aisles and
an HEI walkthrough. The visual inventory tool sends carton RGB and a product description
to SAM 3.1. The policy estimates available stock from the resulting image.
The [HEI project](https://github.com/lipengdong/hei-rebot-lift#-quick-setup) reports a working simulation
pipeline for recording demonstrations, training ACT and rolling out policies. The RetailEye agent has
not yet been validated on physical HEI hardware.

[Single-bottle restocking](examples/hei_rebot/README.md#single-bottle-restocking-with-python-cells)
defaults to local Qwen3.8-27B-AWQ-INT4 (W4A16, 3 GiB KV cache, MTP-3).
It chooses actions from three RGB views, an optional
focus crop, a one-item order with SKU, product name, catalog height and maximum
CAD diameter, measured and target
motor values and the previous cell's receipts. Episode context summarizes the last
six cells and retains the queried shelf region, visited viewpoints, search
evidence and model-written notes for this order. Base and lift receipts report
requested and measured travel. Arm and gripper receipts compare target and
measured motor changes in radians. Each frame carries its size and calibrated field
of view when available. Qwen thinking is opt-in on both the service and runner.
Its 15 tools include `get_planogram`, optional SAM 3.1 text-guided proposals through
`find_object`, `pixel_to_world`, `propose_grasps`, individual motion
commands and read-only `recall`. The model selects a matching carton item and a
vacancy in the requested half of the middle shelf. The [order evaluator](examples/hei_rebot/evaluation/order.py)
scores the actual placement. With `--history RUN_DIR`, the model
can inspect measured MuJoCo keyframes from that run before deciding how to move.
An unavailable match returns `None`. The query never moves the robot.

Both Astra modes require explicit selection. `--teacher-sft` uses the student interface.
`--teacher-data` uses a designated bottle and point, privileged measurements and
tools for planning and executing named segments. The independent `--script` control can use `--memory` for numeric
corrections. These corrections stay private to the script.

### Agent and robot architecture

The embedded control loop uses [RPent](https://github.com/RLinf/RPent) for skill dispatch and reviewed
memory. [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) provides the robot interface and call
ledger. The agent writes short programs that the [bounded interpreter](examples/hei_rebot/cells.py)
executes through [registered skills](examples/hei_rebot/backend.py). After each program, the agent
observes the cameras, measured positions, last commands and execution feedback before deciding what to do next.

```text
Astra teacher or Qwen student
  → RPent harness and memory
  → PyRUA call ledger and observation feedback
    → inventory skills → transfer and FIFO verification
    → motion tools → bounded IK and HEI MuJoCo execution
```

The [simulator](examples/hei_rebot/sim.py) uses the HEI robot model and contact scene.
The hardware integration will use HEI's LeRobot fork for calibration, camera capture, motor I/O and recording.
In the upstream setup, `lerobot5` names the Conda environment. The inspected
[package metadata](https://github.com/lipengdong/hei-rebot-lift/blob/dd2bf18f6704697530ea13adf55da66ffee019d3/software/lerobot-hei-rebot-lift/pyproject.toml)
declares version `0.6.2`.

### Observation and action format

Keep RGB views in the order `front`, `left_wrist`, `right_wrist`. An optional `focus` crop follows all three.
Store measured state and commanded
targets separately using the same 18-channel order for each.

| Channels (1-based) | Quantity | Units |
| --- | --- | --- |
| 1–7 | Right arm joints 1–6 and gripper | rad |
| 8–14 | Left arm joints 1–6 and gripper | rad |
| 15–17 | Chassis x, y and yaw velocities | m/s, m/s, rad/s |
| 18 | Lift position | mm |

### Training data

- **Agent SFT** — Collect demonstrations with [`gpt-6.3-astra`](examples/hei_rebot/astra.py)
  at low reasoning effort for the tabletop or medium for inventory decisions.
  Store the task, three RGB views, robot feedback and recent program history in `body`, with the teacher's
  next program in `code`. Admit demonstrations after successful replay and retain failures separately.
  [PEAR training](examples/hei_rebot/learning.py) supervises the generated response and end token.
- **Restocking SFT** — Build the [primary dataset](examples/hei_rebot/README.md#physical-order-sft)
  from orders run by Astra 6.3 Medium starting with the first observation. Require
  independent sensor replay and a stable physical finish. Hold out whole episodes.
  Separate Qwen-to-Astra recoveries as auxiliary examples. The [demo](http://127.0.0.1:5191/hei-loaded/sft-demo.html)
  illustrates the sensor input, the program to learn and the subsequent receipt.
- **Motor trajectories** — Record synchronized images, measured states and commands in LeRobotDataset
  for low-level policy training and execution analysis. A single program can span many motor commands.

The proposed order-level GRPO stage would compare student programs from identical resets.
The current desktop GRPO loop does not train on supermarket orders. Keep simulator-only
object poses and contact signals in the evaluator. Score lift, transfer, release and stable placement
independently of the agent's completion claim.

## Supported Embodiments for Deployment

| Robot | Arms | Used for |
| --- | --- | --- |
| [YAM](https://github.com/i2rt-robotics/i2rt) | two, with grippers | deployment |
| [SO-101](https://github.com/TheRobotStudio/SO-ARM100) | one, with a gripper | deployment |

## Supported Hardware

| Platform | Hardware |
| --- | --- |
| NVIDIA Blackwell | GB300, RTX 5090 (the model server) |
| NVIDIA Hopper | H100, H200 |

## Acknowledgment

PEAR is built upon [veRL](https://github.com/volcengine/verl) and [LMCache](https://github.com/LMCache/LMCache), and
uses [vLLM](https://github.com/vllm-project/vllm), and [Ray](https://github.com/ray-project/ray).
