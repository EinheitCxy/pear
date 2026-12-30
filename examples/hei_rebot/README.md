# RetailEye on HEI ReBot Lift

For the supermarket order loop, start with [sensor-based restocking](#single-bottle-restocking-with-python-cells)
and [Nav2 setup](navigation/README.md#补货接线和回放). The inventory task has a
separate visual program and dataset. The fixed tabletop fixture is offline only.

Read the [HEI architecture and training design (中文)](../../knowledge/hei_architecture.md) or its [offline HTML edition](../../knowledge/hei_architecture.html) for the four-framework synthesis, camera evidence, policy, simulation, memory, exploration and evaluation plan.

This simulation recipe uses [RPent](https://github.com/RLinf/RPent) for toolkit scheduling and structured feedback. [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) records calls via RobotBase. The local Cells interpreter supports assignments, indexed results, arithmetic, comparisons and bounded loops. It exposes no file access or arbitrary Python. A motion returning `execution_failed` ends the current cell. The optional `navigate` call returns a receipt that the current cell can inspect and branch on. The next turn receives new camera views, robot feedback, the task and recent receipts.

## Evidence and limits

**Whole-body motion checks, 30 December.** The supermarket station now checks
the swept HEI CAD before arm, gripper and lift commands. With a measured map it
also checks shelf geometry during base motion and each Nav2 velocity interval.
Read the [collision and recovery rules](navigation/README.md#整机运动防碰撞).
An earlier run tagged `hei-sdk-v3` may predate these checks. Its trajectories and
success rates should be compared separately. The motor model did not change.

**Historical experiments are out of date for lift control.** The bus simulation
now records `hei-sdk-v3` in `episode.json` and `report.json`. Keep runs with
older or missing profiles separate when comparing motion, contact, placement or
latency. See the [paired recovery test](../../knowledge/hei_restock_results.md#lift-v3).

[December 29 navigation, contact, recovery and training audit (中文)](../../knowledge/hei_order_audit.md)
describes the fixed RetailMJCF friction, the bus drive model and the independent neighbor check.
Treat the earlier studies below as historical results under their original physics and scoring.

[December 28 sensor experiments (中文)](../../knowledge/hei_restock_results.md#loaded-navigation) · [Task loop](../../knowledge/hei_task_loop.md) · [Hardware gaps](../../knowledge/hei_real_execution_review.md)

| Question | What was measured |
| --- | --- |
| Where do the pads meet? | On 12 tilted or horizontal Coke375 views with reference boxes, mean contact-centre error fell from 95.96 to 4.01 mm. Upright CAD remained more accurate with an exact base centre. |
| Can the model choose the right interface? | On 18 development images with SAM 3.1 results, Qwen chose the expected query 18 times. Four queries returned no candidates. No motion ran in this test. |
| Can a loaded robot park and place? | In two further groups of six starts, Qwen selected the parking pose. Controlled manipulation completed 12/12 orders with the same source bottle. Eleven passed every physical stop sample. |
| Can it keep holding? | After 120 s at rest, the original sequence placed 0/8. A controlled wrist change, renewed visual measurement and adjustment placed 8/8 on the same starts. Four matched repeats used only existing ARIs for the adjustment. |
| Can a horizontal approach work? | The bottle stayed upright during pickup. One arm grasped the cap from the side and delivered 6/6 orders. With an extra 120 s at the shelf, it dropped 2/2 bottles. In a separate controlled run, changing hands to the middle of the bottle and waiting 120 s delivered 6/6. [Compare the motions](http://127.0.0.1:5191/hei-loaded/horizontal.html#both). |
| Can Qwen do the entire task? | The first three autonomous trials and two repeats all failed. The [research dataset](#physical-order-sft) contains 198 decisions from six complete teacher orders. A subsequent geometry audit found crossed arm surfaces in five orders. Student checkpoints remain offline. |

Use [the same read-only ARI](#read-only-grasp-proposals) for either input.
Keep candidate fields together across calls. Verify the approach in a new view
before deciding whether to close or reposition. Simulator contacts belong to the
[evaluator](evaluation/order.py) and offline diagnostics.

**Separate checks for geometry and recovery.** The standard 0.92 m bay obstructs
the old single-arm insertion path. The static obstruction test keeps that result.
The offline 1.20 m high bay exercises realignment and retry. Its vertical
clearance test uses a joint-space path from Cartesian waypoints after the
test lift, before moving the base. It does not count as a supermarket order.
See [validation notes](../../knowledge/hei_restock_results.md).

## Project layout

Keep using `uv run --no-project python -m examples.hei_rebot.<command>` from the
workspace root. The modules at the package root expose commands and the main
Python APIs. Import shared logic directly from its owning package.

| Area | Start here | Shared code |
| --- | --- | --- |
| Tool execution | [Agent](agent.py), [Bridge](backend.py), [Cells](cells.py) | [Schemas](ari/schemas.py), [dispatch and feedback](ari/dispatch.py), [views](ari/views.py) |
| Observations | [SAM 3.1 service](sam31_api.py), [carton masks](carton.py) | [Camera format](perception/camera.py), [registered depth](perception/spatial.py), [grasp fitting](perception/grasp.py), [shelf markers and localization](perception/shelf.py), [HTTP client](perception/client.py) |
| Policies | [Inventory teacher](stock_teacher.py), [Student](student.py) | [Code response format](agents/protocol.py), [sensor loop](restocking/online.py) |
| Simulation | [Station](sim.py), [retail export](retail.py), [supermarket](supermarket.py) | [IK](robot/kinematics.py), [scene builder](scenes/retail.py), [shared geometry](scenes/geometry.py) |
| Stock planning | [Planner](stock_program.py), [verifier](inventory.py) | [Public services](tasks/services.py), [prompts](tasks/prompts.py), [scenarios and brief](scenes/scenarios.py) |
| Single-bottle restocking | [Runner](restock.py), [online loop](restocking/online.py) | [Sensor inputs](navigation/_mapped.py), [student prompt](restocking/decision.py), [episode context](restocking/context.py), [station](restocking/station.py), [sensor order verification](training/sensor_orders.py) |
| Data and learning | [Teacher](stock_teacher.py), [replay](stock_dataset.py), [training](learning.py) | [Inspection capture](scenes/inspection.py), [trainable policy](training/policy.py) |
| Evaluation and playback | [Reach](reach.py), [playback](stock_playback.py), [store tour](store_view.py) | [Physical probe](evaluation/probe.py), [image encoding](visualization/media.py), [HTML templates](visualization/templates/) |

[Resource paths](resources.py) resolve package configuration and templates relative
to the source tree. The external photographs, RetailMJCF packages and SAM 3.1 weights stay in `_assets/`.
The [store display assets](store_assets/) stay beside `supermarket.py`.

## Reproduce

Use Python 3.11. From the directory containing pear, prepare these sibling sources:

- RPent at 2ffeb847beb4f9f55ace11f27e6005efa4e33c8f
- PyRUA-Lean at 793606715c5c95c16f10a071f3b4e9b718df1461
- [hei-rebot-lift](https://github.com/lipengdong/hei-rebot-lift) at dd2bf18f6704697530ea13adf55da66ffee019d3. The local subset includes the HEI URDF, meshes, scene assets, simulation, physics and protocol modules. Use the upstream MuJoCo 3.5.0 pin with unmodified scene sources.

```bash
export HEI="$PWD/hei-rebot-lift/software/lerobot-hei-rebot-lift/examples/hei_rebot_lift/VR_mujoco_ik/mujoco_ik"
export PYTHONPATH="$PWD/pear:$PWD/RPent:$PWD/PyRUA-Lean/src:$HEI"
export MUJOCO_GL=egl
uv venv --python 3.11 .venv-hei
source .venv-hei/bin/activate
uv pip install mujoco==3.5.0 scipy numpy pillow opencv-python-headless pydantic PyYAML imageio packaging pytest torch transformers pymongo==4.20.3
uv run --no-project python -m pytest -q pear/tests/examples/test_hei*py
```

## Agent–robot interface

### Retail tools

The [RGB tools](ari/views.py) and [typed dispatch](ari/dispatch.py) are shared by the inventory and motion programs.
Tools are registered by capability. The mobile inspection station below exposes 17 operations.
Suction runs in a separate vacuum fixture. No camera calibration tool is exposed.

| Area | Calls | Behavior |
| --- | --- | --- |
| Observation | `state`, `image`, `show` | Read motor feedback on the station or hand state in planning. Capture a frame and optionally sample a pixel. Request a single full image or crop for the next turn. |
| Inspection vision | `segment`, `locate` | Find visible marker polygons and locate tagged facings. |
| Student restocking vision | `find_object`, `pixel_to_world` | Find candidates in all three RGB views. Use the front camera for metric package and surface positions. |
| Inventory | `get_planogram`, `get_inventory`, `get_sku`, `scan_sku` | Read the store plan, request raw carton RGB, request a prompted visual hint, or scan a selected facing from front RGB. |
| Grasp geometry | `propose_grasps` | Query an upright CAD profile or fit a visible bottle or can in the restocking student's front RGB-D frame. Both queries are read-only. |
| HEI motion | `move_pose`, `move_delta`, `set_gripper`, `home` | Move the selected arm or return it to the initial joint targets while keeping the gripper command. |
| Mobile model | `move_base`, `set_lift` | Apply XY and yaw deltas or a lift height in mm. Online restocking uses map axes for displacement. |
| [Controlled Nav2](navigation/README.md) | `navigate(x=...,y=...,yaw=...)` | Choose a chassis centre in the surveyed map. Use `move_base` for fine adjustment. The [sensor experiment](#single-bottle-restocking-with-python-cells) measures its start from front RGB-D. |
| Restocking history | `recall` | Only offline replay can attach a trajectory archive. Online queries return `None`. |
| Offline restocking diagnostics | `tune_segment`, `execute_segment` | Plan a named interval and execute it once. |
| Vacuum fixture | `set_suction` | Activate or vent one simulated cup in a standalone contact experiment. |
| Completion | `finish` | Submit an inventory finding or end a motion episode. Independent checks decide acceptance. |

Use [the mobile station](sim.py) for offline cell execution and camera inspection.
Only sensor-based restocking can call `Agent.request()`. Inventory programs
receive the [public job and three RGB views](scenes/inspection.py) directly.

`image(camera="front", pixel_xy=[320,145])` returns a frame ID, dimensions and the requested RGB value.
Pass the ID to `segment` or `show` with the same camera to reuse that frame. A newer capture
expires the earlier ID for that camera. Full pixels stay outside the interpreter's JSON locals.
`show` uses an optional end-exclusive XYXY box and appends a fourth image labeled `focus`.

The task supplies the SKU and shelf or stock source. In the first cell the model reads
the planogram. In the second it selects a lane ID and requests the carton image.
The final cell submits transfers. The scanner requires an explicit ID. It finds
the cyan or magenta tag on the shelf edge in front RGB, then checks the facing
above it. Tags exchange sides across scenes. Missing or ambiguous tags yield
unknown. Regenerate old stock requests with the new brief and tagged renders.
Historical single-facing scores below describe the previous fixture.

The scanner recognizes purple, gray, yellow and red tops on the calibrated 640×480 sparse fixture.
It can confuse similar packaging or miss an occluded item. `locate` returns a nominal slot cap center,
not a measured grasp pose. Unknown scans have a null count. A conflicting slot, nonunique location
or missing view cannot authorize a pose. Moving the chassis or lift out of calibration disables
slot lookup until the viewing pose is restored. Contact and object state stay outside the policy.

Chassis translation is bounded to 0.5 m and yaw to π/2 per call. Smooth ramps cap speed at
0.30 m/s, π/6 rad/s and 180 mm/s. The lift uses the URDF range [−700, 0] mm. Motion checks the
500-tick budget and mobile paths against the fixed fixture at control boundaries. This sampled
check does not cover dynamic obstacles. The prescribed chassis velocities are channels 15–17.
`base_xyyaw` holds the separate simulated pose. Retail movement is an instrumentation path
without a physical restock verifier. A success claim alone cannot earn reward.

```python
from examples.hei_rebot.suction import VacuumFixture

cup = VacuumFixture("can")
cup.execute("robo.set_suction(enabled=True)")
cup.execute("robo.set_suction(enabled=False)")
```

### Offline tabletop

The fixed [tabletop simulator](sim.py) retains its original ground, pose and
motion primitives for local diagnostics. Its ideal TCP poses, camera transforms
and motion receipts cannot enter a policy request or training example.
The tabletop collector, online evaluator, note publisher and dataset converter
have been removed. Archived photographs, commands and scores remain evidence
of their original experiment.

## Student policy

The training entry point reads a raw **inventory** collection. For each case
[`verified_program`](stock_dataset.py) checks the public task, camera triplet,
teacher metadata, every request and the independently executed program.
Only accepted cases in the training split contribute examples. The separate
audit contains evaluator data and never enters the model.

```bash
uv run --no-project python -m examples.hei_rebot.learning \
  --stock-root runs/stock --model "$MODEL" --out runs/stock.pt
```

The decoder and vision encoder stay frozen. Torch trains a rank-16 residual
immediately before the vocabulary projection. SFT scores the code JSON and
EOS. Local Torch sampling and token scoring use the same code schema,
camera order (including an optional focus image), and thinking-off Qwen
template as the sensor SFT encoder and the MTP service. Sampling parameters
and model arithmetic can still differ. The GRPO objective is a library
function with synthetic decoder tests.
The physical task has a separate sensor-order importer. Order GRPO remains unimplemented.

Tiny decoder tests exercise gradients, parameter updates, probability replay and reload.
The local student uses Qwen3.8-27B-AWQ-INT4 (W4A16), a 3 GiB KV cache and
MTP-3 with thinking off by default. The shared service on GPU 1 keeps the
model and KV cache resident, with CPU offload and sleep mode disabled.
The training process uses a separate copy of the checkpoint.

### Physical order SFT

The primary dataset uses full Astra 6.3 Medium orders. The first request has
zero elapsed robot ticks and no program history. Every decision is an original
teacher response. Keep Qwen-prefix takeovers separate as auxiliary data.
Neither set includes privileged inputs. In both sets, select usable teacher
cells only after the complete order passes. End-to-end describes who executed
the trajectory. Training still predicts one Python response from each observation.
See the [text-first demo](http://127.0.0.1:5191/hei-loaded/sft-demo.html),
[student actions on held-out observations](http://127.0.0.1:5191/hei-loaded/sft-demo.html#decisions)
and [paired wrist views](http://127.0.0.1:5191/hei-loaded/wrist.html).

For Coke375, the sensor-order importer checks the entire trace before it
exports a label. Every proposal must enter from the side at constant height.
Every completed close, including a regrasp or handover, must have a measured
horizontal approach axis. The angular tolerance corresponds to 2 mm of
vertical drift over the 70 mm entry. At least one close must show positive
nominal jaw clearance. The independent final placement check still determines
success. A close with missing orientation stays in the archive for review.
These checks apply to training admission only. The
[12-order comparison](http://127.0.0.1:5191/hei-loaded/feedback.html#side12)
uses independent episodes for evaluation, with no training or deployment.

The December 28 collection contains three left-zone and three right-zone
orders after deduplication. It retains 198 of 202 teacher responses. Nine
need the separate 16,384-token offline setting to preserve the 512-token
response allowance. All six start with the right hand and transfer to the
left. See the [experiment journal](../../journal.md) for exclusions, held-out
seeds and changes to the experiments.

The archived collection predates the supermarket self-contact fix. An offline replay checked
81 pairs of robot parts at each recorded step. Five of the six orders
contained at least one crossing in the original HEI meshes. The
[review by turn](http://127.0.0.1:5191/hei-loaded/sft-demo.html#armReview)
is separate from sensor inputs, program targets and the original score.
These archives reproduce the old simulation study. Keep them out of new
training and deployment decisions until the physical trajectory has been
validated. In an [isolated collision replay](http://127.0.0.1:5191/hei-loaded/feedback.html#contact),
only one of the six archived teacher control streams passed the same final
order checks. The controlled horizontal transfer passed at five of the same
six starts immediately and four after a 120 s wait. These figures use the
archived gripper forces. The 19:35 snapshot also passed only one of six
teacher streams with gripper feedback recomputed at the logged bus timing.
No model changed its actions in these replays. [Grip traces](http://127.0.0.1:5191/hei-loaded/feedback.html#grip)
separate the encoder gap from object height, which is offline evidence only.

Two disjoint takeover orders provide 70 held-out decisions. Of these, 61
fit the online reply budget. Given the teacher prefix, the frozen model
predicted 1,822 of 2,280 executable-code tokens correctly. The left-zone
adapter predicted 1,825. The mixed adapter predicted 1,835 at the same
98 updates and 1,846 over all 198 updates. Both hand and gripper preference
scores stayed flat. The [free generation comparison](http://127.0.0.1:5191/hei-loaded/sft-demo.html#decisions/71)
shows individual actions and their measured effects. Full-order autonomous
improvement remains unverified.

Both held-out histories also contain inter-arm mesh crossings. As a
post-hoc check, restrict the evaluation to the 25 decisions before the
first affected motion in each order. This leaves 977 executable tokens.
The frozen, left-only, mixed 98-step and mixed 198-step models scored
789, 792, 794 and 800 respectively. The four preselected free generations
all follow a crossing. The left-zone turn 64 observation itself still
contains intersecting parts. Use these cases for decision diagnosis only.

The earlier [horizontal grasp simulations](http://127.0.0.1:5191/hei-loaded/horizontal.html)
were controlled branches with separate physical scoring. The first cap
experiment combined two proposals. Current Coke375 orders compute a complete
horizontal pose from a single CAD band or fitted RGB-D surface. Keep all
scripted trajectories, solved contacts and scoring fields out of teacher
labels, policy inputs and online memory.

At the six paired starts the new handoff aimed the two horizontal approaches
150–165 degrees apart. Both immediate placement and placement after a
120-second hold passed all six orders and withdrew. One delayed trial had
a single 2 ms sample with one pad in contact. Full HEI convex hulls gave a
22.97 mm lower bound on cross-arm separation at the sampled poses. This
excludes cables, same-arm interference, payload clearance, mounting errors
and motion between samples. See the [paired runs](http://127.0.0.1:5191/hei-loaded/horizontal.html#both).

Run from the PEAR root in a training environment with the HEI modules and
Qwen multimodal dependencies. Supply an original sensor-only Astra order and
a separate, freshly executed physics replay. The [acceptance checks](training/sensor_orders.py)
read both raw directories. They compare the task, sensor source, actor
boundary, public requests, executed code, receipts and final continuous
0.5 s order window. The source must include the original teacher responses.
An inventory example, a video, an interrupted order or an unverified JSONL
file cannot establish success. See the [local collection and replay protocol](../../../_assets/runs/hei-carry-20261227/assess/teacher.md).

```bash
CUDA_VISIBLE_DEVICES="$TRAIN_GPU" uv run --no-project python -m examples.hei_rebot.training.sensor_sft \
  --order "$ORDER" --replay "$REPLAY" --model "$MODEL" --out "$NEW_CHECKPOINT_DIR"
```

Repeat the `--order` and `--replay` pair to train on several full orders at
once. Each order must have a distinct episode seed. The nth replay must
reproduce the nth order. The batch result records seed, source, replay and
eligible turns per order. Keep the same source seed out of evaluation,
including retries. For an auxiliary takeover experiment use one order and
its verified replay separately.

Use the local asymmetric AWQ model, a new output directory and a separate
GPU with at least 7 GiB free. The [trainer](training/sensor_sft.py) stages
the frozen model in host memory, decompresses the packed layers with their
zero points and runs the forward passes under a 6 GiB allocator cap. Allow
host RAM for the decompressed 27B weights. This job does not reconfigure
vLLM. Only the rank-16 residual is updated for one epoch. Inputs follow the
student's multimodal, thinking-off format. Targets contain the teacher's
public code JSON and EOS. The Qwen prefix, unsuccessful calls, teacher-only
guidance, evaluation data and private reasoning are excluded from targets.

Before allocating GPU memory, training tokenizes every accepted input with
the local multimodal processor and reserves the full reply budget. It also
encodes each teacher cell as code JSON. The label must fit with one final
EOS and contain no generation stops or reserved tokenizer controls inside
the JSON. The observation serializer uses a JSON Unicode escape for a
literal `<|` prefix in text, so a prior program or note cannot insert
extra Qwen image placeholders or message boundaries. JSON readers recover
the original text.
Errors identify the order and turn. Training and AWQ serving share a default
context of 24,576 tokens. The default 512-token reply leaves 24,064 tokens for
the prompt including images. An oversized prompt reports the missing token count.
The HEI service counts the complete rendered request, including expanded camera
tokens and the requested reply budget, before generation. It rejects overflows
without silently trimming the view or history. A health check also verifies
at least 24,576 tokens of advertised capacity. Restart an older service before
using the updated client. A longer limit needs a separate GPU capacity test.
Use `--max-model-len` to match a deliberately configured serving context or
for a separately identified offline experiment. For example, passing
`--max-model-len 16384` to the training command does not change the running
service. An offline fit at that size does not establish online capacity.

The [sensor order reader](training/sensor_orders.py) reconstructs the
observation clock from executed calls and the ordered entries in `ledger.json`.
The source and independent replay each need a ledger. The tick of each
current shelf view must agree with its exposure. History must be causal.
Recovery orders are eligible when both runs verify the placement and restored
merchandise. The reader still selects only eligible teacher code labels.
Each nonzero wait must match the recorded request, elapsed steps, start
and end ticks. Each motion that advances physics must match its tool and
elapsed steps. Navigation also requires the matching goal receipt, including
a zero-step arrival. A navigation argument error before the tool returns
may leave a ledger entry with `ok=false`, exactly zero steps and no summary.
It consumes no observation time and leaves any requested crop intact.
The ledger's `ok` refers to recording an executed
call. Nav2 can still report a failed goal. A request precedes the wait and
the executed cell. A cell that
later raises can still have advanced physics. The reader checks the exact
rendered public observation, view order and notes against that history.
When a crop includes a pixel sampled by the same explicit `image` capture,
its RGB must match the receipt exactly in both archives. The full recaptured
frame is not stored. Pixels outside that crop cannot be checked against it.
The agent reuses a completed, unconsumed request at the same sensor tick
with identical state and an intact camera batch. Retrying it returns a
separate copy without advancing the three frame IDs. A failed batch releases
its frames and restores the previous sequence number. An explicit `image`
in an executed cell still captures a new frame. When an opening has not
yet been confirmed, a `state` reading within the same cell supplies another
measured gap at its recorded tick. A later lift cannot hide that reading.
SFT admission compares the exact encoder sample at a given tick with every
`state` return at that tick, including between cells. An intervening wait
or motion may advance the clock, so the check never equates samples from
different ticks. For a successful closing command, the recorded closure must
match that command's end tick, including inference waits. Admission checks
the measured gap against same-tick motor readings and the pad position
against same-tick hand kinematics. A later sample cannot verify either value.
It also checks the gap against the close command's recorded travel. Both
deltas are rounded to seven decimal places, so two adjacent displayed gaps
can agree with the same record. An out-of-range encoder is reported as unknown.
For every completed move, SFT also checks the measurement source, requested
channels and error arithmetic. A map correction may unwrap visual yaw with
wheel turns. A new absolute fix after losing the start pose cannot supply
the missing map displacement. For a motor command with an independent
end-tick sample, compare tracking with the raw joint target and encoder.
Use the requested height for the lift because the driver may stop within
tolerance at a different setpoint.
During fine base motion an invalid arm encoder is reported as unavailable
motor feedback, separately from a failed front capture.
A completed `finish` must be the last executed call of the final cell.
The reader rejects unreachable statements after a guaranteed `finish`,
including constant branches and bounded loops. It uses the Cell expression
rules for assignments and keeps sensor-dependent alternatives. A statement
that ran during an earlier iteration can precede a later terminal call.
The reader checks that point queries, SKU candidates
and grasps match their public sensor and request. CAD results must include
the nominal IK arms, closing axis and, for side grasps, the tilt and TCP
offset. Wrist RGB alone cannot yield a world position.
A surviving `show` must supply the next
request's focus image. When the source is archived, each recording must
match its own exact crop. An explicit in-cell recapture stores dimensions
but no full frame. In that case only the camera, frame, bounds, size and
independent replay can be checked.
At a shared tick it accepts an encoder display rounded for several grasp
proposals only when rendering the same sample reproduces that display.
A navigation pose error is a measurement. A navigation label requires a
confirmed stop and a reached pose under the controller's own tolerances.
Invalid initial shelf occupancy prevents scoring. Missing contact, velocity
or pose evidence interrupts the final continuous half-second window.
Archived ticks, sample counts and quantity must be integers. Uprightness
and speeds require numeric readings. Booleans cannot stand in for 1 or 0.

`adapter.pt` contains the residual and optimizer state. `result.json`
reports the accepted turns, input lengths, reload result and training-set
metrics. Keep all branches of one source episode on the same side of a
train/evaluation split. A change in training loss does not measure autonomous
order success. The training command does not deploy a checkpoint.

### Student inference on saved shelf observations

Use the [existing vLLM service](../so_arm/QWEN_MTP.md#closed-loop-planner-and-visual-verifier).
The service exposes its resolved checkpoint path in `/health`. The student reads
that directory's `config.json` and checks the W4A16 format, cache budget, draft
count and thinking mode before sending observations. Health checks share the inference
queue. Both requests use the same client timeout (120 s by default, 600 s with
thinking enabled). From the workspace root, with
the HEI environment above, run the following against a fresh output path.

```bash
uv run --no-project python -m examples.hei_rebot.student \
  runs/stock runs/student-ari --port 5599 --segment-port 5598
```

Only the original prompt, labeled RGB frames, output schema and token limit
go to the model. The evaluator runs the generated program independently, with
no teacher answer in context. It counts incomplete programs as failures.
Use newly collected records with a carton photo and the local segmentation service below.
The following historical runs supplied warehouse allocation directly. Their results and
saved prompts are specific to that earlier task.

The 2026-12-16 unadapted FP8 run in `_assets/runs/hei-qwen38-fp8-20261216/baseline`
passed 3 of the 10 pilot inventory cases. Four findings were wrong, two programs
issued calls after finish and one used the wrong transfer count. Median service
latency was 2.31 s including the first request. This combines both pilot splits.

The 2026-12-16 multi-turn run used Qwen3.8-27B-FP8 with MTP-3, thinking off and no adapter.
See `_assets/runs/hei-qwen38-ari-20261216/combined.json`. Each episode used two calls.
Across the 40 saved views the student passed 32 inventory programs. Median summed model
service time per episode was 5.12 s. Three insufficient-stock cases moved a product first,
three front-misplacement cases staged the wrong blocker and two empty facings went unfilled.
The initial ten were used for prompt iteration (2/10 before execution guidance, 8/10 after).
The remaining 30 passed 24/30. All 40 share the same calibration and task templates.
These figures combine tool, prompt and turn changes. They measure neither model training
nor physical picking. The RGB scanner matched all 40 stored lane sequences on this fixture.

### Pilot verification

The 2026-12-15 run lives in `_assets/runs/hei-astra-minari-20261215` in the workspace.
The four historical teacher folders are left0b, right0b, left1b and right1b.
Earlier runs used a different prompt, color threshold or verifier and are kept separately.
The original Astra inputs are preserved. EGL replay checks exact non-image inputs and
receipts and allows at most one intensity level per changed channel in at most
0.01% of channels per frame. Each 640×480 RGB frame permits 92 such changes.
The report records actual counts. No measurement of student success follows from
teacher acceptance.

## Independent retail scenes

From the workspace root, with the environment above, put the original photos at
`_assets/datasets/hei-retail/drinks.jpg` and `_assets/datasets/hei-retail/pegboard.jpg`.
The private photos supply label textures. The rigid products and shelves are generated in 3D.
Use the original framing and EXIF orientation.

```bash
uv run --no-project python -m examples.hei_rebot.retail --compact --out _assets/runs/hei-retail-stock
```

Compact exports rebuild the geometry from the same fixtures and images. Omit `--compact` to also save a standalone MuJoCo 3.5.0 scene.mjb. Each folder includes settled.npz with qpos,
qvel and ctrl, front and both wrist views, a robot view, a shelf overview with
the robot hidden, and report.json. Use `Station("left", model=build("drinks"))`
or `Station("right", model=build("pegboard"))` for the fixed-base controller.
The exported binary alone does not include the Python controller. The retail
start uses zero lift, both arms at [0, −0.6, −0.6, 0.6, 0, 0] rad and closed fingers.
The table color detector and cube reward are disabled. Collection commands
above still operate on cubes only.

Edit [fixtures.json](configs/fixtures.json) in metres. Each bay uses a [nominal store rack size](https://www.whhjcs.com/supermarket-store-rack)
of 0.90 × 0.45 × 1.80 m. The shelf front is at x = 0.49 m. Layer heights,
merchandise dimensions, mass, friction, clutter and lighting are estimates.
Drinks uses three rows per level on five levels. Pegboard has three shelves,
five trays, fixed cartons and cups, free standing and fallen products.
The exporter compares robot and solver fields against the upstream physics
builder, then checks product displacement after 500 substeps. This only tests
static settling. HEI compensates robot gravity and suppresses coarse arm mesh
collisions. The gripper closes at a bounded rate without an object spring. Actual mass, camera calibration,
motor response, VR cadence and shelf reach still require hardware measurements.

The pilot above predates this change and used MuJoCo 3.3.7 with a simplified
gripper. Its 22-tick closure and results should be kept separate from new
55-tick demonstrations. Regenerate demonstrations before training with the new controller.

### Portable scene viewer

After exporting all six scenes, run from the workspace root with EGL and Pillow WebP support.

```bash
uv run --no-project python -m examples.hei_rebot.viewer _assets/runs/hei-retail-stock
uv run --no-project python -m http.server 5187 --bind 127.0.0.1 --directory _assets/runs/hei-retail-stock/viewer
```

Open http://127.0.0.1:5187/ or copy the generated viewer/index.html to open offline.
The page embeds 72 azimuths per scene, an overhead view, the unobstructed shelf
and three camera images at the saved pose. Drag to rotate, zoom with the
wheel and drag to pan when zoomed. The viewer has no live robot connection.

### Supermarket aisle

The `supermarket` layout surrounds the work bay with 23 shelving units, two promotional
displays, price cards, repeated packaging, strip lights and occlusions. The approximate
1.2 m modules, 2.08 m wall racks and 1.55 m low racks follow RGB-D samples in
`3D_Recognization/fd-videos/lidar-videos` (33e44638, 6e04b276, b1569241, b9ef8a88).
The aisle layout is procedural. It has no surveyed registration to an entire store.
The HEI model and onboard cameras come from the same simulator as the smaller fixtures.
New supermarket builds disable the camera headlight. A warm spotlight below the
ceiling strip casts shadows in the work bay. Two cooler
directional lights approximate the surrounding aisles. Offscreen product meshes
culled by the onboard renderer cannot cast shadows into the frame. Lighting is
an approximation, without measured store photometry. Rebuild saved scenes and
regenerate static viewer exports to see these changes.
The viewer uses case 35 with three Coca-Cola bottles in the inspection lane and
three in the stock carton. The 224 mm contour bottle reuses the local shelf photo
and an estimated profile shared with the collision meshes. Inspection rows now use 90 mm pitch to clear the hanging tray.
The two adjacent racks use six levels of grouped facings based on IMG_0186.JPG (drinks.jpg). The 12 by 3 display has 24 original and 12 zero sugar bottles. These facings use independent rigid bodies. The inspection and carton SKU sets are unchanged.
[Steel shelves and scanned coffee and cereal packages](store_assets/README.md)
use separate deck colliders for steel shelving and convex mesh contact for scanned products.
The cross aisle includes a 12-crate fresh island, two checkout counters and
four hinged cooler doors on two beverage bays. Five [Poly Haven produce meshes](store_assets/README.md)
share textures across instances. Seeds rotate the six pairs of bins and vary fruit yaw.
Screens, belts, crate walls, shelf rails and the room have fixed contact surfaces.
The four cooler doors and their handles rotate about vertical hinges (0–90 degrees).
Door masses, damping, fruit masses (180 g) and boxed goods (500 g) are estimates.
The compact layout draws on [Walmart](https://corporate.walmart.com/news/2026/12/rapid-remodel),
[ALDI UK](https://www.aldi.co.uk/corporate/property/typical-store-layout) and
[FairPrice](https://www.fairpricegroup.com.sg/our-group/cheers-fairprice-xpress/).
It represents one fictional shop. The Coca-Cola packaging still uses local photography.

With seed 0 and case 35 there are 2,893 movable display products, 12 movable shelf products
and 30 movable carton products. Each display item has a free joint and starts at rest with MuJoCo sleep enabled.
Contact wakes products individually. Task and stock bottles remain awake for support scoring.
New supermarket builds enable robot contact with solid fixtures, doors, stock and other
robot parts, including both wrist cameras, sixth links and moving finger carriages.
MuJoCo retains its rigid assembly and direct parent filtering. The restocking station
uses actuator dynamics. A prescribed viewer pose can still intersect a wall.
The viewer is prerecorded. Vary `seed` for packing and labels and the scenario index for stock.

#### HEI dimensions and contact response

The [hardware assembly and BOM](https://github.com/lipengdong/hei-rebot-lift/tree/dd2bf18f6704697530ea13adf55da66ffee019d3/hardware)
and the [standard URDF and link meshes](https://github.com/lipengdong/hei-rebot-lift/tree/dd2bf18f6704697530ea13adf55da66ffee019d3/software/lerobot-hei-rebot-lift/examples/hei_rebot_lift/VR_mujoco_ik/mujoco_ik/model/HEI_robot_urdf)
define the nominal model. The local STEP, BOM Markdown, URDF and 30 STL files matched
that revision. Dimensions below are measured from the URDF meshes in millimetres.
The long-gripper variant and as-built tolerances have not been checked.

| Measurement | Nominal value |
|---|---|
| Base housing, length × width × height | 520 × 520 × 110 |
| Base plan including four wheels at zero rotation | 568.04 × 567.92 |
| Wheel diameter | 152 nominal, 152.20 vertical mesh span |
| Arm mounting centre separation | 460 |
| Lift joint | −700 to 0 in the URDF and host settings. The BOM specifies an 800 mm screw |
| Complete home pose, lift at top, jaws closed, yaw zero | 639.31 × 644.07 × 1,345.17 |

The [contact builder](robot/collision.py) splits disconnected STL shells on the carriage,
links 2, 3, 4, 6 and finger assemblies. This leaves the opening above the shoulder beam clear.
The 125 collision shapes retain the original visual meshes and link inertias.
Each shell remains convex for contact, so local recesses can still be filled.
At the URDF zero the two jaw faces overlap by 0.055 mm. Each rack starts 0.028 mm
out from zero with the original close command. Pad-to-pad forces remain active.
Only contacts between opposing pads on the same gripper are omitted from the
unrelated-pad-contact counter.

For a local dynamics check, the A order supplied 1,000 commands at 2 ms from index
39,100. The initial base and openings came from the archived measurements, arm
and lift angles from the first command. Velocities and stock used the fresh scene.
This checks contact response around the crossing and does not replay the order prefix.
The peak below is the largest solved normal force at one cross-arm contact point.

| Housing time constant and initial/final impedance | Max cross-arm penetration | Peak normal force | Max arm-to-carriage penetration |
|---|---:|---:|---:|
| 20 ms, 0.90 / 0.95 | 7.39 mm | 107.7 N | 0.366 mm |
| 8 ms, 0.95 / 0.99 (default) | 2.57 mm | 208.8 N | 0.235 mm |
| 4 ms, 0.95 / 0.99 | 5.28 mm | 823.9 N | 0.104 mm |

The 8 ms setting gave the least cross-arm penetration of these three trials.
These are simulated forces. No grip assist, automatic rerouting or model-visible
contact signal was added. Rebuild stored models and re-evaluate old trajectories
before using them as evidence for the new scene. The fixed tabletop and standalone
fixture experiments retain their own contact settings.

```bash
uv run --no-project python -m examples.hei_rebot.store_view --seed 0 --out _assets/runs/hei-retail-stock/viewer/supermarket.html
```

Open `supermarket.html` in the local viewer. The 41-frame tour and twelve external views
are for inspection. The six robot frames show the three cameras before and after
turning to the box. These are recorded views. The web controls do not drive the robot.

### Parametric beverage geometry and physical measurements

All retail layouts use [25 SKU profiles](scenes/cola.py) by default. The same SI
dimensions generate revolved STEP solids (mm), display meshes and movable
32-sided convex collision sections with mass distributed by exterior volume.
Static aisle stock remains visual. [Exports](store_assets) include cola/zero
(224 × 62 mm, 520 g), sprite (224 × 64 mm, 520 g), fanta (219 × 66 mm,
525 g) and four can sizes (can, redcan, lager, qoo). These are nominal
approximations, some shared across SKUs. Fanta uses a synthetic label.
No threads, cavity, PET compliance or fluid motion. Exterior volume cannot be
used as capacity. The large jug is a visual proxy with an undersized envelope.
Images from earlier cylinder fixtures will differ on replay.

Copy [the blank measurement sheet](configs/measurements.template.json) and
keep only sampled SKUs. For each sealed product record at least three loaded
mass readings in grams. Record [height above base, outside diameter] in mm
at bottom (z=0), waist, shoulder, neck, cap and top, in increasing order.
For each surface separately, use at least three [steady tangential pull N,
normal load N] pairs using the same contact material and representative load.
Test the base against a shelf sample and the sidewall against a single finger
pad sample. Exclude rolling, tipping and the initial breakaway peak.
The median force ratio sets effective sliding friction for that material pair.
Explicit pairs bypass MuJoCo's default maximum mixing. Carton friction,
torsional and rolling coefficients remain nominal.

The imported RetailMJCF store uses a fixed sliding coefficient of 0.30 on
PET hulls and 0.49 on the finger pads. Equal-priority mixing gives 0.49
at pad–PET contacts. These are [literature proxies, Table 1](https://doi.org/10.5937/fme2601174o)
pending measurements of this gripper and packaging. The pad value also
participates in mixing against other surfaces. Neither `bottles` nor
`randomize` samples a friction value.

From the PEAR root, CAD dependencies are only needed for STEP export.

```bash
uv run --no-project --python 3.11 --with-requirements pear/examples/hei_rebot/configs/constraints.txt python -m examples.hei_rebot.export_cola runs/sprite.step --sku sprite
uv run --no-project --python 3.11 --with-requirements pear/examples/hei_rebot/configs/constraints.txt python -m examples.hei_rebot.scenes.measurements readings.json --step-dir runs/measured
```

Use build("supermarket", products=load_products("readings.json")) with
load_products from scenes.measurements. Missing SKUs retain nominal values.

### HEI offline control and observation checks

[channels.py](robot/channels.py) assembles a complete 18-channel target from a
measured initial state and subsequent absolute patches. Unspecified positions
hold their previous targets. Base velocities require a fresh command each tick.
Keep host targets separate from motor-space driver receipts. The nominal
`host_velocity` and `world_velocity` conversions use the default SDK signs and
PEAR yaw scale. Supply an independently measured yaw in radians. Wheel saturation,
slip and non-default calibration require hardware measurements.

`observation(state, frames, now=..., max_age=..., max_skew=..., yaw=..., sample_times=...)`
validates 18 host readings, heading and three 640×480 RGB arrays. Supply one
timestamp per channel, camera and yaw in a common monotonic clock (seconds).
Do not substitute the packet arrival time for missing sensor timestamps.
The current driver snapshot alone cannot provide this evidence.

[DryRun](robot/dry_run.py) operates in memory only. Initialize it from the
18 measured host channels and a fresh session ID. Run `run(queue, stop_event,
record)` in a dedicated thread with a fast recorder. Enqueue absolute patches
with `session`, increasing integer `sequence`, `observed_at`, `expires_at` and
`patch`. Times use the consumer's monotonic clock. The loop records proposed
targets at up to 30 Hz and rejects duplicate, expired and wrong-session updates.
It has no transport, physical limits, trajectory planner or hardware feedback.
Never use these synthetic targets as measurements.

### HEI arm tracking

The passive recorder needs the HEI protocol on PYTHONPATH. In an existing
acquisition loop, log feedback at cycle k and the applied target for k to k+1.
Use monotonic seconds, synchronized 18-channel STATE_NAMES dictionaries and
arm angles in radians. The recorder never issues hardware commands.

```python
from examples.hei_rebot.robot.tracking import TrackingLog

with TrackingLog("real.jsonl") as log:
    for time_s, applied_target, feedback in synchronized_cycles:
        log.record(time_s, applied_target, feedback)
```

```bash
uv run --no-project python -m examples.hei_rebot.robot.fit_tracking real.jsonl --max-lag 10 > fit.json
uv run --no-project python -m examples.hei_rebot.reach --sku cola --measurements readings.json --tracking fit.json --out runs/calibrated
```

Uniform sampling tolerance is 1%. For jittered 50 Hz recordings pass
--resample-dt 0.02 to hold commands and interpolate feedback. Gaps longer
than two periods fail. Excite every joint during both the first 70% and last
30%. Each joint fits a delay and first-order response. Station(tracking_path="fit.json")
requires all 12 held-out rollout errors to beat direct tracking. The delay is
additional to a single update. Gains are converted to the 2 ms simulation step.
The model prescribes arm positions and velocities. It does not identify
torques, finger dynamics, base or lift. Without a fit, tracking is ideal.

### DM4310 gripper

All HEI Station, reach and restock episodes use contact only. Object springs,
contact-triggered preload, payload feedforward and the noslip override have been removed.
External force arrays must stay zero. Only the two finger joints on each hand are
coupled. The separate suction experiment is outside this robot.

[HEI position-force encoding](https://github.com/lipengdong/hei-rebot-lift/blob/dd2bf18f6704697530ea13adf55da66ffee019d3/software/lerobot-hei-rebot-lift/src/lerobot/motors/damiao_u2can/dm_can.py#L203-L224)
sets a speed ceiling of 1000/100 rad/s and current limit of 500/10000 times
the driver's power-on maximum. The [Seeed B601 DM BOM](https://github.com/Seeed-Projects/reBot-DevArm/blob/main/hardware/reBot_B601_DM/readme_zh.md#L111-L143)
and HEI STEP (5-GEAR-1M16C, 2-RACK-1M) give pitch radius r = 8 mm.
Shaft range −4.5 to 0 rad gives 36 mm travel per rack and 72 mm change in
aperture. The upstream boxes left a 13.6 mm gap at zero. The current
collision model uses the convex hull of each of the four HEI finger STL
meshes distal to local z = 6.1 mm, excluding the rack. The inward face
at |x| = 19.8275 mm tapers from 39.21 mm wide to a narrow tip at z =
70.91 mm. With 19.8 mm joint offsets the nominal faces overlap by 0.055 mm
at zero. There is no separately identified fingertip rubber solid in the
assembly. Friction (3, .05, .005) and compliance remain uncalibrated proxies.
The trace opening column measures one rack's travel in metres.

[Controller](robot/gripper.py) uses a proportional position loop, speed clamp,
proportional speed loop and symmetric current saturation every 2 ms.
Output torque = signed phase current × output Kt, including the reducer once.
Each rack receives opposite force of magnitude efficiency × |torque| / (2r).
This predicts balanced static pad force. Individual transient contact forces
depend on constraints and geometry. reach trace.csv records commanded phase A,
output Nm, closing force per rack N and both measured contact normals N at 50 Hz.
restock controls.npz gripper contains signed rack forces in N.

The [V1.2 manual mirror](https://wiki.aifitlab.com/damiao-docs/dm-j4310-2ec-v12-motor-instruction-manual)
provides a proxy at 24 V. Assume Imax equals peak phase current 20 A and
approximate output Kt by rated 3.5 Nm / 4.9 A. The Seeed BOM lists V4.
Firmware, phase-current convention, inertia, gains, zero offset and losses
are unverified. Ideal efficiency yields 1 A, 0.714 Nm, 44.64 N per finger.
These limits are simulation assumptions. The actual current may be lower.

Use --drive with a JSON object of Drive fields for reach or restock.
For static calibration, supply readings.json with imax_a from the driver
and rows containing at least three distinct positive closing phase currents.
Each row is [measured phase A, independent gearbox output torque Nm,
single compression load cell N between parallel pads] at steady state,
zeroed and within the linear operating range. Supply current and commanded
limit do not substitute for measured phase current. A load cell alone identifies
only the combined gain. The fit assumes zero intercept and reports in-sample
residuals. Validate with separate readings. Dynamic gains remain nominal.

```bash
uv run --no-project python -m examples.hei_rebot.robot.fit_gripper readings.json --out drive.json
uv run --no-project python -m examples.hei_rebot.reach --drive drive.json --driver-limits --out runs/bench-cola
```

### Read-only grasp proposals

Qwen chooses the form of `robo.propose_grasps` from the current view. In the sensor experiment, all world coordinates below refer to the surveyed map.

| Current target | Preferred form | Inputs |
|---|---|---|
| Known, upright product with a reliably located bottom centre | CAD | `sku` and `bottom_xyz` in world metres |
| Tilted, fallen or unknown bottle or can | Front RGB-D | Current front `frame_id` and a tight `box_xyxy` around one item |

After a drop, check the current axis even for a known SKU. If localization is
uncertain, get a better measurement before using CAD. The model can select a
front box directly for an unknown item. Both forms return proposals only.

For grasp geometry, use the original `robo.propose_grasps` output. The order
policy selects one candidate and keeps the original object `g` across cells.
Save the return value in a separate statement. Reuse the actual variable name
shown in the recent code and use that candidate's full-precision poses and
quaternion together. The prompt fields `prior` and `episode_context` have no
automatic Python bindings. The rounded history is for review. If the result is
unavailable, the item moves, the alignment is off or the query
returns no suitable pose, reobserve and query again. The model writes all moves
and judges the result from fresh measurements.

When the last cell returns more than three grasp candidates, the next prompt
shows approach poses, closing axes, quaternions, tilts and motor vectors to
seven decimal places to fit the context. `contact_xyz` and both gripper channels
retain full precision. Rounding either gripper angle before converting it to
millimetres can change a training sample's reconstructed opening by 0.01 mm.
The saved candidate, executed arguments and receipts retain the original values.
For these compact requests only, the corresponding entry in `turns.json`
contains `observation_motors`. This is the exact public sample read before
inference. The model still receives the compact display in `requests.jsonl`.
Order verification checks that sample against the independent replay, its
displayed values and the exposure tick. It uses the original values to rebuild
the repeat count even when inference advances the clock. A compact request
without that evidence can be reviewed offline but cannot be used for SFT.
If multiple proposals precede a move, the context links the executed pose
to a unique matching arm, position and orientation. Ambiguous matches remain
unassigned.

The CAD form of [the planner](robot/grasps.py) borrows candidate generation and
perturbation testing from [Dex-Net 2.0](https://arxiv.org/abs/1703.09312). It
uses a nominal upright package profile, the supplied SKU and an estimated
map bottom centre in metres. The online planner uses the supplier CAD, catalog
mass estimate and nominal HEI pad force. It cannot inspect the episode's
physics settings. The RGB-D form uses a front frame and a box. For RGB-D pass the chosen
candidate's `g["arm"]` in both moves and align the contacts with the fitted axis.

For live CAD requests, `nominal_ik_arms` lists the arms with a sequential
pre-grasp and closing solution from the current encoders. Requery after moving
the base, arm or lift. To mark an earlier all-negative result as belonging
to a different posture, the context checks the measured net change in map
translation, wrapped heading, lift and each arm's six joints. Reversing a
move can cancel it. A missing measurement or an intervening navigation
call leaves that comparison unresolved. `closing_axis` is the map direction
across the fingers.
A solution says nothing about a collision with the other arm or a shelf.

**Coke375 orders use horizontal side grasps throughout.** This applies to both
teachers and students, including handovers and picking up a dropped bottle.
Omitting `approach`, choosing `auto` or requesting `side` gives horizontal
entries only. Explicit `top` is an invalid proposal request for this SKU.
The CAD planner evaluates the straight mid-body and cap-wall bands independently.
Omit `yaw_rad` for headings derived from the measured front camera and arm mounts.
Passing zero explicitly fixes the approach along map −Y. The pre-grasp and
closing TCP are 70 mm apart at the same height. RGB-D fits use a horizontal
direction across the observed cylinder. An empty IK list means the solver
found no solution for that posture. Recheck after adjusting the stance.
The policy writes each command and can still make mistakes.

Other SKUs retain their existing approach options. For their explicit
`side` requests, 25° and 30° entries may follow a horizontal candidate if
they pass the profile, clearance and sequential IK checks.
Use `tilt_rad` and `tcp_offset_m` to identify the angle and the distance
along the approach axis from the TCP to the contact centre. Use the returned
`pre_xyz`, `xyz` and `quaternion_xyzw` together. The model decides whether
to attempt a handover and when to release. Counts in `passed/total` describe
geometry and friction perturbations, never a physical grasp probability.

#### Front RGB-D for tilted, fallen or unregistered packages

In a restocking student Cell, select **one** item in the current full front
image. For example, with a matching first detection in `h` from this exposure,

```python
h = robo.find_object(camera="front", query="Coke375")
if h["count"] > 0:
    result = robo.propose_grasps(frame_id=h["frame_id"], box_xyxy=h["objects"][0]["box_xyxy"], top_k=3)
```

Keep the whole visible sidewall inside the box. A crop can exclude part of the
wall and leave its points in the clearance check. Inspect the outline again
if a query returns `blocked`. Nearby items can also obstruct the fingers.
For a manual selection, get the cached frame ID at the box centre. These
example pixels refer to the fourth 640×480 carton view in the
[paired comparison](../../knowledge/hei_grasp_comparison.md).

```python
f = robo.pixel_to_world(camera="front", pixel_xy=[159, 398])
result = robo.propose_grasps(frame_id=f["frame_id"], box_xyxy=[125, 340, 194, 456], arm="left", top_k=1)
```

Use integer full-image bounds `[left, top, right, bottom]` with exclusive
right and bottom edges. Each online decision captures three new views,
so an ID in the previous receipt is historical. Fetch the ID and call the
consumer in the same Python cell. Movement and recapture expire the ID.
An expired request returns an error and never binds the box to another frame.
Omit `arm` to consider both arms. The tool fits a visible cylindrical band,
checks local points against a swept open gripper and solves joint-limited IK
for the approach and closing TCP in sequence, using the saved motor reading.
Each candidate includes its arm. The response records the exposure, unsigned
world `axis_xyz` and body-wall `fit_residual_mm` when a fit succeeds.
The residual measures surface fit. It cannot predict grasp success.
For other orders that offer axial insertion, the fitted end must have a resolved face or visible
depth beyond the rim. The check projects wall samples just past the rim
into the full depth frame, including pixels outside the crop. Missing depth
and a crop cutting through a continuing wall cannot establish the end of the
object. A resolved wider cap uses its own measured radius for the selected
depth component within the 24 mm insertion band and 2 mm sweep margin.
A separate foreground patch stays in the clearance check. Depth continuity
alone does not establish that a surface belongs to the bottle. Within the
selected component, nine or more connected samples can identify a raised
patch. A sample qualifies if the radial excess exceeds both 2 mm and twice
the fit residual, or if the local 3×3 weighted mean of signed excess
(clipped to ±7 mm) exceeds 2 mm. Isolated spikes surrounded by wall inliers
are tested with a larger neighbourhood when the fit is noisy. These are
image-space tests, so thin features can still be missed at low resolution.
Side approaches still use the visible band independently. A point
one pixel outside a box counts as a continuation of its curved wall only
when both it and the adjacent selected pixel fit the same radius within
3.5 mm and their optical depths differ by at most 12 mm. This does not
expand the fit or establish an end face.

An empty list has a `reason` of `no_depth`, `uncalibrated_view`,
`insufficient_geometry`, `too_wide`, `blocked` or `unreachable`.
A malformed box, stale frame, wrist frame or mixed CAD/RGB-D arguments
raise an input error. Check the item and occluded space before acting.
This check cannot see hidden geometry, test the whole arm path or infer
mass and friction. It never closes the gripper or switches to CAD.

#### CAD for an upright package

Example for a reachable, upright item with an estimated `bottom` and an open
left hand. The example selects index 0 after a nonempty CAD result.

```python
result = robo.propose_grasps(sku="Coke375", bottom_xyz=bottom, approach="side")
if result["count"] > 0:
    g = result["candidates"][0]
    robo.move_pose(arm="left", xyz=g["pre_xyz"], quaternion_xyzw=g["quaternion_xyzw"])
```

After a successful approach, inspect the new view. If the same candidate
remains aligned, use it again in the next cell.

```python
robo.move_pose(arm="left", xyz=g["xyz"], quaternion_xyzw=g["quaternion_xyzw"])
```

The caller verifies the lift separately. For an upright package, `contact_xyz`
is the intended midpoint between the two pad contacts, in world metres. Aim
halfway up the straight sidewall of the cap or body. The two contacts should
be at equal height on opposite sides, with their connecting line passing
through the bottle axis. A rim, a sloping shoulder or an off-centre pinch
can create torque or squeeze the bottle out. Friction must still support the weight.
Use `pre_xyz` for approach and `xyz` for the closing TCP pose in `move_pose`.
`width_m` is the expected diameter across the contact band. Yaw rotates
about world Z. For SKUs with both approaches, auto prefers lateral access
in a tie. `top_k` is the number of candidates requested, from 1 to 3.
Optional obstacles are up to 32 world boxes [xmin,ymin,zmin,xmax,ymax,zmax]
excluding the target. An expanded open-jaw box sweeps the straight approach.
Missing boxes leave clutter unchecked. Actual joint interpolation, IK, wrist
clearance and final stability require downstream validation.

The planner evaluates parallel bands, rejects wider intervening features on
top insertion and checks width and static friction. `passed` counts combinations
of ±2 mm or zero height and centering errors and friction 0.2, nominal,
0.6 (27 combinations). Centered contact must pass at the SKU's nominal value
(0.49 for RetailMJCF, 0.4 for an unspecified profile). This deterministic
ranking sweep leaves the simulator coefficients fixed. The count
does not predict success probability, torque stability or measured normal
forces. A valid call with no feasible candidate returns count=0.

For example, relative to a Coke375 bottom centre, the nominal cap contact
is 194.0 mm high and 32 mm wide. Its top approach TCP is 245.5 mm high.
The side contact is 111.2 mm high and 56 mm wide. Its TCP is offset laterally.
These are CAD estimates. Compare the wrist images and measured finger gap
after a short test lift and during transport. A narrowing gap or a shifting
label can signal slip even with a nonzero gap. A tilted or fallen bottle
requires a fresh estimate of its axis.

The order policy keeps the latest grasp query in each of the last six cells,
even if three later tools ran in that cell. Each candidate keeps its zero-based
index, approach, `contact_xyz` (metres, rounded to 0.1 mm) and `width_mm`.
A single candidate also retains its TCP poses and rotation. After closure,
`since_close_mm[arm].proposal_before_close` can retain a uniquely matched
candidate from the model's last grasp command. A new observation or query
does not erase a pose already commanded. After a pre-grasp, the original
candidate can still match a subsequent grasp pose by the same arm at its exact
XYZ and quaternion. A conflicting source, an intervening base or lift motion,
or a pre-grasp alone cannot establish that match. The turn and contact point
describe the command's source. Use current sensors to check the object.
A single proposal can also be kept without a matching index. Neither confirms
which object was contacted.
Actual contact forces are available only in offline analysis.

#### Tracking a bottle after closing

The sensor-map loop adds `sensors.bottle_pose[arm]` to each new decision view
after a unique commanded grasp matches the arm, pad position and quaternion.
Both `propose_grasps` forms use the same [estimator](perception/in_hand.py).
The CAD query supplies a signed upright prior. A front-box query starts with
an unsigned axis and tests both ends against the ordered package profile.
`profile_sku` identifies the shape assumption. It cannot authenticate a SKU.
With no known profile the local RGB-D grasp still works and the base is unknown.

| Source | What the estimate means |
|---|---|
| `front_rgbd` | The current depth fitted the package near the measured pads. The encoder mask removes the arm. A wide flat patch is excluded near the shelf. `residual_mm` measures the profile fit. |
| `rigid_prediction` | The last depth fit moved with the measured hand for one observation, at most 1,000 ticks later. The rack clearance changed by at most 2 mm and the wrist patch remained similar. |
| `unavailable` | The position fields are null. Read `reason` and the new images. Opening ends the track. |

`bottom_xyz` is the centre of the base in map metres. `axis_xyz` points
toward the cap. `tilt_deg` measures deviation from upright. `lowest_z_m`
uses the entire tilted CAD profile and can lie below the centre of the base.
Check shelf overlap in XY before interpreting the height difference.
`reference_tick` identifies the depth measurement behind either estimate.
The wrist signal compares a textured RGB patch projected from the intended
contact with nominal HEI wrist calibration. A change can also reflect lighting
or occlusion. These estimates neither verify contact nor command motion.
Qwen still chooses the arm, poses, release timing and `navigate(x, y, yaw)`.

The SFT check compares independently replayed requests and reconstructs the
hand history from the public depth fits, wrist images and encoder samples.
The compact log alone cannot reproduce a fit without the original depth.

After a successful query the next observation can also show the exact Python
references, such as `poses["candidates"][0]` and `poses["candidates"][1]`.
For saved RGB-D candidates the same note shows how to reuse `g["arm"]` with
the pose and quaternion. The CAD form leaves arm selection to the model.
References come from the last cell's assignments and receipts. An unsaved return,
ambiguous control flow, reassignment or a failed cell cannot supply a reliable
reference. The policy can always make a fresh query.

In `_assets/runs/hei-proposals-aiAyZQ` four first-choice top heights were
tested with the privileged driver-limited reach probe, using its own XY and
a 170 mm descent. Final rises for cola, sprite and fanta were 216.79,
216.75 and 217.38 mm. Without wall input the red can hit the carton.
With the left wall supplied the API rejects that case and preserves all three
bottle TCP targets. Of 25 catalog entries 17 returned a top candidate at that
location. Only those four heights were physically probed.

### CAD finger contact experiments

From the PEAR root with the HEI environment above, run the following.

```bash
uv run --no-project python -m examples.hei_rebot.reach --driver-limits --out runs/jaw/neck
uv run --no-project python -m examples.hei_rebot.reach --driver-limits --approach-z .417 --out runs/jaw/shoulder
uv run --no-project python -m examples.hei_rebot.reach --driver-limits --prescribed --out runs/jaw/prescribed
uv run --no-project python -m examples.hei_rebot.evaluation.height_sweep --out runs/jaw/bench
uv run --no-project python -m examples.hei_rebot.restock --script --out runs/jaw/restock
uv run --no-project python -m examples.hei_rebot.visualization.grasp runs/jaw neck shoulder prescribed bench/{neck,shoulder,middle,lower} restock
```

Open runs/jaw/grasp.html locally. The nominal cola outline is an upright
reference. Contact and force arrows use world axes relative to the package
origin. The CSV stores every active contact at solver time before the next
forward computation. Positions are in metres, n and t are normal and
tangential forces on the package in N, v is jaw minus package point velocity,
s followed by an axis denotes its tangential component in m/s and u is
the unit normal. The first column is seconds. The peak downward load sums
max(0, −nz) across contacts per step before taking the maximum. Opposing
forces never cancel this diagnostic. Zero contacts cannot establish a grasp.

For the top pick probe, --approach-z sets world TCP height in metres at
the −480 mm lift command. At .430 the final descent to −650 mm targets a
260 mm TCP above ground. The tip reaches the neck ring. The arm and lift
track native MuJoCo actuator targets from descent onwards. --prescribed
restores pose overwrites for comparison. The separate reach transfer
modes (--place, --open-bay, --straight) and tracking-log mode retain their
prescribed paths. --driver-limits uses the HEI lift command profile.
--dt selects .002, .001 or .0005 s. --ratio sets elliptic impratio (default
10). --firm selects pad solref .004 1 and solimp .99 .999 .001 .5 2,
including explicit pairs. The default is .01 1 and .90 .95 .001 .5 2.

Nominal single-case results in `_assets/runs/hei-jaw-v1`, relative to spawn.
The solver sweep uses the same driver-limited top pick and final 0.5 s hold.

| dt (ms) | Default lift (mm) | Firm lift (mm) |
|---|---:|---:|
| 2 | 216.800 | 221.121 |
| 1 | 216.798 | 221.120 |
| 0.5 | 216.782 | 221.099 |

At 2 ms the neck trial peaked at 0.000485 N downward. The shoulder trial
reached 207.895 mm with 43.59 N downward. With prescribed poses at the neck
the peak rise was only 3.02 mm. Setting impratio back to 1 with native
actuators lost the bottle after 171.51 mm. Keep the original compliance
until the pad is measured.

Height sweep uses an isolated 400 mm stand and horizontal open-jaw starts
because the 160 mm carton wall blocks lower grasps. Targets are millimetres
above the support. These evaluate closure and lift only.

| Target | Final rise (mm) | Peak downward (N) |
|---|---:|---:|
| Neck 196 | 205.405 | 42.569 |
| Shoulder 176 | 189.436 | 55.918 |
| Middle 122 | 208.913 | 0.0218 |
| Lower 45 | 196.458 | 13.273 |

The historical accelerated restock script used .419 m at −480 mm, descended to
−637 mm and settled for 0.6 s before closing. The initial .417 m trial
without that pause failed the original stability test. In restock3 all five
checks passed with 1.438 mm slot error and 0.009171 N peak downward load.
The nominal regression test checks <0.01 N, not mathematical zero. The
same sweep failed stability at .420 and .421 m. No robustness or hardware
success estimate follows from this run.

### Historical rectangular pads

In _assets/runs/hei-dm4310 the nominal cola probe rose 106.55 mm with accelerated
lift and 1.16 mm with driver limits, relative to spawn. Both lost the bottle.
The restock script lost contact at test_lift after 94.02 mm peak rise.
Peak applied external force was zero in each run.

### Historical floor-carton baseline before DM4310

The retired controller used contact-triggered preload. --cylinders selects
the old sparse cola geometry with the current controller.
The fixed pick trajectory requires two pads and 20 cm lift after a 0.5 s hold.
Nominal MuJoCo 3.5.0 runs in _assets/runs/hei-contact-v2 used one identical
carton slot per SKU, no motor fit and noslip_iterations=0.

| SKU | Peak rise (mm) | Result |
|---|---:|---|
| cola | 21.47 | slipped |
| sprite | 26.58 | slipped |
| fanta | 19.24 | slipped |
| redcan | 0.80 | no bilateral contact |
| can | 0.84 | no bilateral contact |

All five had zero injected force. The assisted cola control reached 225.89 mm
with 10.11 N peak applied force. The cylinder control slipped at 28.41 mm.
The separate straight-route CAD cola run lost contact during lift at 13.72 mm
peak. The two shorter cans share the bottle approach height in this control.
These fixtures test a fixed controller, with no real-world calibration or policy inference.

### Public HEI settings control

[HEI hardware](https://github.com/lipengdong/hei-rebot-lift/tree/dd2bf18f6704697530ea13adf55da66ffee019d3/hardware)
provides the BOM and assembly STEP. MuJoCo continues to load the upstream
URDF. See [driver defaults](https://github.com/lipengdong/hei-rebot-lift/blob/dd2bf18f6704697530ea13adf55da66ffee019d3/software/lerobot-hei-rebot-lift/src/lerobot/robots/hei_rebot_lift/config_hei_rebot_lift.py)
and [simulation profile](robot/driver.py).

```bash
uv run --no-project python -m examples.hei_rebot.reach --driver-limits --sku cola --out runs/driver-cola
```

This comparison checks the probe's left-arm IK against the software limits
and replaces the accelerated lift trajectory with the nominal position loop.
The 10 mm/rev lead and 18 rad/s limit imply 28.65 mm/s. The controller
updates every 17 physics steps (34 ms, host ceiling 30 Hz), starting at rest,
with an ideal shaft response, 30 rad/s² acceleration bound and 1 mm tolerance.
The approach peaks at 0.9 rad/s, below all six limits. Chassis tracking stays
prescribed. Arm KP_APR, ACC and DEC remain reference values.

In hei-contact-v2/driver-cola the 51.298 s simulation failed the hold.
At 38.44 and 39.88 s both pads contacted the bottle. Over that interval
the lift advanced 23.0 mm while the object center rose only 0.018 mm.
The initial free-body settling shift accounts for almost all the reported
0.86 mm peak relative to spawn. No hardware observations were used.

### Visual stock and SAM 3.1

The service and offline carton trial use SAM 3.1 on CUDA. Install the SAM 3.1
`sam3` package with its BPE vocabulary and place the multiplex checkpoint at
`_assets/models/sam3.1_multiplex.pt`. Both commands accept `--sam31-weights PATH`
and `--device` (default `cuda:0`). Both endpoints use just the SAM 3.1 detector.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  uv run --no-project python -m examples.hei_rebot.sam31_api --port 5598 --warmup
```

The `sam31_api` module runs single-image inference on the current RGB frame.
It passes the product text directly to the detector, keeps masks in descending
SAM score order and suppresses nested proposals. No past image or mask is reused.
The score describes a text match. Check the label, size and source in the live views.

Reuse the warm SAM 3.1 process across episodes. With the command above,
its local `cuda:0` maps to physical GPU 2. The current host keeps Qwen on GPU 1.
The [SAM deployment check](../../../_assets/runs/hei-carry-20261227/README.md#sam31)
records the tested runtime and original RGB requests.
For an independent MuJoCo run, use `MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=2` with the
NVIDIA EGL provider and `--optical-backend mujoco` on this host. Verify the
physical device in `nvidia-smi` because EGL enumeration is independent of CUDA.
The CLI creates and closes a station per episode. A separate interactive
station stays open until it is run or explicitly closed.

The vision port defaults to 5598 and is independent of Qwen's port. If you
choose another port, set the restocking command's `--segment-port` to match.
With `--warmup`, the service runs SAM 3.1 on a blank 640×480 frame before
printing the checkpoint path, CUDA device and `SAM 3.1 ready`.

Restart the service after updating. Both loopback routes require
`"model": "SAM 3.1"`, `image` (an inline 640×480 RGB PNG data URL) and `prompt`
(nonempty text) in the request JSON. The clients set `model` automatically.
Older services reject this field before inference. `POST /v1/segment` passes
the text directly to SAM 3.1 and returns the prompt and a pixel outline from
the first mask that passes the area filter. An empty outline means there was
no candidate. A candidate can still be a false match.

The offline `examples.hei_rebot.carton_trial ROOT` command writes paired
`rgb/` and `sam31/` cases under a fresh output root. It uses the class
prompt `bottle` and saves the mask metrics alongside each annotated case.

```python
# Cell 1
plan = robo.get_planogram()

# Cell 2, after reading the receipt for a spring request
if plan["lanes"]["A"] == "spring":
    row = robo.scan_sku(lane="A")
else:
    row = robo.scan_sku(lane="B")
product = robo.get_sku(sku="spring", prompt="purple cap")
```

The high-level tools use [RetailServices](tasks/services.py). The plan lookup resolves
the public plan ID against [fixture records](configs/catalog.json) and validates its products.
SKU lookup combines the package description with an optional extra prompt and sends
the query with RGB to [SAM 3.1](sam31_api.py). In stock programs the fourth
image shows the full carton with the candidate outlined. In motion programs it shows
the live front view. `get_inventory()` requests an unmarked carton photo and reports
unknown when there is no snapshot. Request only one focus image per turn.

With the [local SKU classifiers](#food-and-beverage-classification) enabled,
`get_sku` adds a prediction for the outlined box. `get_inventory` supplies the
unmarked image and up to 32 candidates with pixel boxes and classification hints.
No stock count, lot, device state or simulator label goes to the classifier.
The physical carton camera still needs field validation.

The policy estimates the requested SKU count in `finish(visible_stock=..., finding=...)`.
An unknown estimate cannot pass verification. The inventory evaluator separately reports
`decision_ok` for the logical transfer program. Only a correct estimate and a valid
program together qualify a visual episode for training. Offline export reuses recorded
prompts and polygons in `segments.json`. It needs no live inference service.

The 2026-12-16 pilot used the earlier detector and Qwen3.8-27B-FP8
with MTP-3 and thinking off. These historical results predate the switch to SAM 3.1. For each of
four SKUs, lane A held one item and the mixed carton held zero, one, two or three matching units.
The two original input modes used the same requests. The text version changed the
tool call and planning prompt as well. The supermarket subset used four layouts.

| Input | Correct count | Correct logical program | Both |
| --- | ---: | ---: | ---: |
| Sparse, raw RGB | 8/16 | 6/16 | 2/16 |
| Sparse, all filtered outlines | 9/16 | 3/16 | 1/16 |
| Sparse, text prompt | 4/16 | 6/16 | 1/16 |
| Supermarket, text prompt | 0/4 | 1/4 | 0/4 |

See the December 16 pilot's `pairs/summary.json` and `carton.html` on
the local viewer. All-mask proposals matched 453 of 480 visible objects at mask
IoU ≥ 0.5 with one-to-one assignment. There were 2,124 candidate masks, including
background and bottle parts. Only the evaluator uses the simulator's object ID image.
These numbers measure proposal coverage, counting and planning on a small fixture.
This inventory pilot did not execute physical restocking.

### Food and beverage classification

[SAM 3.1](#visual-stock-and-sam-31) finds packaging on port 5598. The
[SKU client](perception/sku.py) sends one RGB PNG and the boxes to the chosen
local Harbor model using BSON `POST /api`. The service crops and preprocesses
the image. The classifier sees neither the product query nor the expected label.
Each domain has its own weights and taxonomy. Choose the domain before scanning.

Use the authorized beverage image for project 1 on port 5597 and the snack
image for project 213 on port 5596. Set `BEVERAGE_IMAGE` and `SNACK_IMAGE`
to the respective registry references. Keep the weights paired with their
original service. The images, weights and SKU master remain local.

Before scanning beverages, generate `examples/hei_rebot/configs/sku_packages.csv`
from an authorized master workbook and the RetailMJCF supplier catalog.
Review the generated table locally before replacing an existing copy.

```bash
uv run --no-project --with openpyxl python -m examples.hei_rebot.build_sku_packages \
  /path/to/sku-maindata.xlsx /tmp/sku_packages.csv
```

Run from the workspace root with the HEI environment active and SAM 3.1
running. Use PyMongo's BSON codec. The standalone `bson` distribution
has a different API. Classified restocks check the codec before creating the
episode directory or starting decisions. This local check never contacts the service.

```bash
uv pip install pymongo==4.20.3
export PYTHONPATH="$PWD/pear${PYTHONPATH:+:$PYTHONPATH}"
docker run -d --rm --name pear-hei-beverage --gpus device=2 --cap-drop ALL \
  --security-opt=no-new-privileges -p 127.0.0.1:5597:80 "$BEVERAGE_IMAGE"
docker run -d --rm --name pear-hei-snack --gpus device=2 --cap-drop ALL \
  --security-opt=no-new-privileges -p 127.0.0.1:5596:80 "$SNACK_IMAGE"
uv run --no-project python -m examples.hei_rebot.sku_scan _assets/IMG_0186.JPG --domain beverage --prompt bottle
uv run --no-project python -m examples.hei_rebot.sku_scan "$FOOD_PHOTO" --domain snack --prompt "bag of chips"
```

[Photo scanning](sku_scan.py) fits the image into 640×480 for SAM, then classifies
the corresponding original pixels. The boxes use the upright image after EXIF
orientation, with exclusive right and bottom edges. A single prompt returns
at most 32 regions. Use separate views for dense shelves. Beverage and snack
scores have no common calibration.

Online `restock` uses the mainland beverage classifier on port 5597 by default.
Pass `--sku-port 5597` for a matching classified `--cells` replay. The separate
`student` inventory pilot also accepts this flag. The photo scanner and inventory
tools expose the original classification and its catalog binding for inspection.
The online robot policy gets a single selected target or an empty result. A score
below 0.8, a negative label or a multi-pack leaves single-item identity unknown.
Service errors and malformed responses fail the call.

The local package table matches the domestic SKU ID **and** full name.
`spec_match` indicates the same variant and nominal volume. `variant_only`
can distinguish Zero from regular cola without establishing the bottle size.
[Local sightings](navigation/README.md#独立查询本单的货架记忆) retain other valid IDs.
The robot policy does not receive the classifier table or company IDs.

### Stock decisions and physical probes

Each layout includes an open 460 × 560 × 160 mm ground carton containing 30 movable
products from eight SKUs. The drinks rack has 99 facings repeated at depths 84, 206
and 328 mm. Other presets are pegboard, restock, fallen, occluded and sparse.
Use the stock button to inspect the box. This inspection camera does not enter SFT.

The pilot uses a separate parametric sparse fixture. Each group of ten indices covers
empty, one or two remaining, wrong SKU in front or behind, full, insufficient replenishment,
store order, warehouse order and unavailable order. Groups 0 and 2 use water and juice
as target SKUs for training. Groups 1 and 3 use lager and cola for validation.
The same ten task templates are reused across groups. The teacher sees the three robot
views, a plan ID and packaging rules. HEI then turns by −1.38 rad, shifts by 0.15 m
and lowers the lift to −650 mm to capture the independent front view of the carton.
The physical carton and logical SKU stock share one scenario. The evaluator keeps
lot values private, with shelf stock assumed older. No expiry dates are inferred.
No substitute is allowed. Do not treat these decisions as motor commands.

### PyRUA-style teacher programs

The collector asks Astra medium for up to three bounded Python cells from three simulated
views and the inventory brief. PEAR owns the loop and the Cells interpreter. Both
motion and inventory use RPent Toolkit scheduling and structured feedback with
PyRUA RobotBase call recording. The stock planner uses the five observation and vision
tools, four inventory tools, logical `pick` and `place` skills, and `finish`.
Inspection receipts are returned before execution. Assignments persist between cells.
Use literal ranges up to 32 or data-dependent integer counts from 0 to 3. The interpreter
charges both branches and the maximum dynamic iteration count against a 32-call limit.
The final cell must perform all transfers and finish with an empty hand. The initial
RGB snapshot cannot be reused as a post-transfer observation. The logical hand cannot
move the HEI. The evaluator checks transfer order, tool choice and final inventory.
Neither path registers a native RPent robot or launches its sandboxed CodeSession.

The first command below collects all ten task types once. Use a new directory.
The collector queries the account's weekly Codex window before each request and
stops when usage reaches 49% or the reading fails after retries. Run sequentially
to reduce quota lookup contention. Keep failures. Export replays every decision, checks
the CLI response and includes only accepted rows in SFT. The optional HTML includes all attempts.

```bash
uv run --no-project python -m examples.hei_rebot.stock_teacher --layout supermarket --seed 0 runs/stock 2 14 7 18 0 11 3 15 6 19
uv run --no-project python -m examples.hei_rebot.stock_dataset runs/stock runs/stock-sft --viewer runs/stock-sft
uv run --no-project python -m examples.hei_rebot.reach --out runs/reach
uv run --no-project python -m examples.hei_rebot.reach --place --out runs/place
```

Open runs/stock-sft/programs.html to inspect the three images, source, expanded calls and lots.
The export keeps account quota and token usage in report.json and omits them from programs.html.
Each case saves the original Astra response, a PyRUA ledger and RPent receipts.
The exporter checks the original code and split, then runs the cell again and
verifies the paired transfers independently. Accepted cells appear verbatim under
programs/ and as code targets in train.jsonl or validation.jsonl. Each row includes the
exact prompt and preceding feedback for that turn. Replay all cells in order.

```bash
uv run --no-project python - <<'PY'
import json
from pathlib import Path
from examples.hei_rebot.carton import load_carton
from examples.hei_rebot.stock_dataset import replay_segments
from examples.hei_rebot.stock_program import decide

folder = Path("runs/stock/case-0002")
case = json.loads((folder / "case.json").read_text())
body = json.loads((folder / "request.json").read_text())
programs = iter(json.loads(line)["code"] for line in (folder / "turns.jsonl").read_text().splitlines())
result, turns = decide(case, body, lambda request: next(programs),
                       carton=load_carton(folder), segment=replay_segments(folder))
print(result["trace"])
PY
```

The 2026-12-16 multi-turn Astra sample in `_assets/runs/hei-stock-ari-20261216-final`
passed two logical episodes (2 and 14). Its sibling directory ending in `-sft`
contains two training and two validation turns, with eight logical transfers in total.
The earlier one-cell pilot in `_assets/runs/hei-stock-code-medium` produced ten
accepted programs, 18 inventory transfers and 46 calls including finish. The
export in `_assets/runs/hei-stock-code-sft` contains five water training cases
and five lager validation cases on different task templates. This is a small
demonstration set. It measures neither trained policy performance nor grasp success.
Inventory runs and replay both use `stock_program.decide` with the original three views.
The evaluator scores completed pick/place pairs with `inventory.verify_moves`.
The old JSON decision and observation-free pilots are historical results only.

The placement probe uses privileged object locations and moves the simulated base and lift.
Its outcomes are separate from logical replay. The suction module tests an idealized
standalone cup. It is not a tool on the stock HEI robot.

### Single-bottle restocking with Python cells

The [real-robot readiness review](../../knowledge/hei_real_execution_review.md)
traces the current student interface, the hardware gaps and the evidence from the archived aisle runs.

Run from the workspace root in the HEI environment. [Online restocking](restock.py)
uses local Qwen3.8-27B-AWQ-INT4 (W4A16), 3 GiB KV cache, MTP-3 and thinking
off by default. Start the [loopback model](../so_arm/QWEN_MTP.md#closed-loop-planner-and-visual-verifier),
[SAM 3.1 service](#visual-stock-and-sam-31) and [mainland beverage classifier](#food-and-beverage-classification).
Their ports default to 5599, 5598 and 5597 (`--port`, `--segment-port`, `--sku-port`). Prepare the
[Nav2 image, map template and independent RGB-D survey](navigation/README.md#补货接线和回放).
Use your own matching survey files in place of the example paths and a fresh
output directory for each run.

```bash
uv run --no-project python -m examples.hei_rebot.restock \
  --sensor-survey surveys/aisle.npz --navigation-config surveys/aisle.json \
  --optical-backend mujoco --out runs/cola
```

Online runs require both files. The JSON template must have `"initial": null`.
The runner enables `wheels` and `bus` and matches a stationary front RGB-D
exposure against the independent survey at tick zero. It records the fix in
`measured-map.json` and diagnostics in `localization.json`. In this
experiment the MuJoCo sensor adapter selects the requested camera before
updating the rendering scene. This keeps the floor rendering independent
of the previous lens without an extra exposure or a physics step. The
ordinary simulator and externally supplied cameras are unchanged. A declined fix
ends the run before model inference or movement. Every episode measures its
own start. A model error ends the run and preserves the available evidence.
This entry point does not invoke a teacher or export training samples.

In `sensors.operation_frame="map"`, all world positions and deltas in the
tools refer to the surveyed map, including `world_xyz`, pad poses, arm
orientations, grasp candidates and `move_base`. Positive yaw runs
counterclockwise from map +X. The model reads the current chassis pose,
static samples and measured shelf geometry in `sensors.navigation`. It
decides whether to use `navigate`, which accepts an absolute chassis pose.
Reaching a station has no effect on the order acceptance criteria.
`nearest_visible_obstacle_from_base_m` is the minimum horizontal distance
from the base origin to an unmasked depth return within the obstacle height
and depth bands. It uses the full front exposure. For this single distance,
an interior pixel is excluded if all eight neighbors have valid, unmasked
depth more than 30 mm farther away. Smaller jumps, missing neighbors and
image edges keep their original readings. This can miss an isolated one-pixel
object. It leaves the raw depth, shelf occupancy and Nav2's subsampled cloud
unchanged. This distance does not measure footprint clearance or hidden surfaces.

If a **later** motion loses the fix, the model may request an in-place turn
with `robo.move_base(dyaw=...)`. No automatic turn is issued. A new stationary
front RGB-D exposure must match the survey to restore map coordinates. A local
visual change in `tracking.visual_start_body` may show slip, but cannot restore
global position. Unavailable measurements stay null. See the [navigation
contract](navigation/README.md#失去定位后如何恢复).

For online reasoning, launch the MTP service with `--thinking` (the AWQ default context is 24,576)
and pass `--thinking` to `examples.hei_rebot.restock`. The service runs low-effort
reasoning until the closing marker. A second decode on the same images and
token prefix constrains the entire answer to the JSON schema. It reprocesses
the visual prompt, so compare end-to-end cell latency as well as token counts.
The HEI request allocates 5,120 tokens in this mode. It reserves at least 512
for the final JSON and one for the closing delimiter. If Qwen reaches 4,607
reasoning tokens, the service supplies the delimiter and records
`thinking_end="budget"`. A natural close records `thinking_end="model"` and
leaves all unused tokens for code. The service counts only sampled tokens in
`generated_tokens`. Restart the local MTP service after updating it. The remaining
19,456 context tokens must fit the text and visual input. HTTP timeout is 600 seconds
for reasoning requests and health probes because this server queues requests. The runner
checks the service mode and records token counts and the complete final answer.
Incomplete JSON, early interruption and malformed reasoning boundaries cannot enter
the cell interpreter. A budget transition does not supply code or retry the request.
The default stays at 512 output tokens with thinking off. Compare runs with the
same configuration when attributing changes to the feedback.

Each Qwen turn includes front, left-wrist and right-wrist RGB, per-camera depth
sources, an optional `focus` crop, the [work order](restocking/order.py),
the 18 measured and target motor channels, control ticks and a bounded
summary of the previous cell's receipts. The model chooses the actions, parameters,
retries and when to finish. Simulator object poses, contacts, support and scoring
details stay out of the student input. Building the request again preserves
the focus crop until the next program executes. A failed multi-camera
capture discards partial frames before the next attempt.

The front camera transform, displayed motor channels and RGB-D grasp calculation
use the same encoder sample for that exposure. A new `image(camera="front")`
takes a fresh sample even if the clock has not advanced. A mismatched image and
motor tick invalidates the observation. Each Cartesian command uses a fresh
motion-start sample for both inverse kinematics and the tracking receipt.
The endpoint is measured separately. An expired encoder sample cannot
supply the arm pose for IK, a CAD reach estimate or the front camera transform
during base motion. If motor feedback expires during a drive, the receipt
retains the executed steps and any available wheel measurement.

Each request includes the previous cell's detailed `prior` and an
[`episode_context` object](restocking/context.py).

| Field | Meaning |
|---|---|
| `recent` | Last six executed cells, oldest first. After leading comments, each keeps up to 100 code characters or up to 512 for a cell with grasp proposals. Longer cells show only the last confirmed proposal assignment. An ambiguous name is reported as unknown. Errors and the last three calls have separate summaries of up to 160 characters each, except for grasp results which keep complete coordinate vectors. Motion summaries compare requested and measured changes. A successful pixel query retains the camera, pixel, tick and visible surface in world metres. During a repeated observation after a close, only a standalone crop with the same camera and box inside the unchanged window may lose its code echo. Other views, assignments and raw receipts remain intact. |
| `planogram` | Starts as `null`. A successful `get_planogram()` query makes the public region available until the episode ends. |
| `unchanged_observations` | Consecutive transitions with matching RGB in all three views, identical motor targets and motor measurements equal to within one unit of floating-point roundoff at 1.0 (2.22e−16 in each channel's native units). Each comparison uses the first observation of the streak. Raw readings retain full precision. Starts at zero. Ticks, frame IDs and optional focus crops are excluded. |
| `turns_without_motion_call` | Consecutive cells without a recorded arm, gripper, base or lift command. A failed motion receipt also resets this count. |
| `exploration` | Current turn, number of searches, the six most recent distinct viewpoints with observation counts, and up to six past search findings with camera, turn, frame and available geometry. |
| `model_notes` | Leading `# hypothesis: ...` and `# pending: ...` comments supplied by the model. Each field retains its latest value up to 120 characters. |
| `last_reach_mm` | World XYZ request, measured pad displacement and difference between two observations for a single successful translational `move_pose` or `move_delta`. Includes mount movement and inference delay. Multiple motions, unavailable calibration or no translation request give `null`. |
| `since_close_mm` | Per hand, gap after the first closing cell, current gap and net pad displacement in world XYZ (mm). Repeated close commands keep the original measurement until reopening. No calibrated baseline means no entry. Neither a gap nor hand travel confirms object motion. |

When a brief open and an immediate reclose both report the same opening,
a reading on the closing tick cannot settle whether the jaws opened. The next
fresh measured gap is checked against the pre-open value. Evidence of widening
retires the previous closure baseline. A new close then starts a new measurement.

A hand tracked since closure may have a positive rack reading but no nominal
space between the two pads. The HEI URDF places the racks at ±19.8 mm.
The original finger meshes extend 19.827532 mm inward, so nominal clearance
is total rack travel minus 0.055 mm, clamped to zero. At zero clearance a
text block follows the images, preserves the encoder reading and includes
the matched or single proposal width when available. The same diagnostic
applies after a single arm translation with the hand commanded closed.
Unknown readings never count as zero. An approach compares nominal clearance
with the selected proposal width. A translation alone creates no closure
history. These estimates do not identify the object or confirm contact.
No action is generated or disabled by this measurement.

After a successful Cell whose only calls were `robo.state()`, a short note
after the images points to the latest readings in `robot`. This read changes
no camera pose. The model chooses its next call. Motion, mixed queries and
failed Cells do not receive this reminder. The finger-gap note takes priority.

Each view is compared with the first exposure of the current streak. Different
PNG encodings of the same pixels match. In each view at most 0.2% of pixels may
change, by at most two levels per RGB channel. At 640×480 that allows 614
changed pixels. A larger RGB difference, a measured channel changing by
more than 2.22e−16 (one unit of roundoff at 1.0), or any motor target
change starts a new streak at zero. This handles sparse rendering
noise without accumulating slow drift. The count describes the three base
views only. A new crop or depth sample can still supply new information.

A single successful front `find_object` for the order SKU can show the
horizontal distance from each possible carton fit to both arm mounts, in mm.
The inputs are the estimated bottle axis and the current `sensors.arm_fk`.
For Coke375, the nominal upper bound is 739 mm to the TCP, or 772 mm
to the estimated bottle axis including the 32.5 mm offset and rounding up.
These bounds cannot confirm reachability, SKU or support. A front `show` immediately after
the search can also show distances for candidate pixels inside that crop and
its native pixel dimensions. The capture tick must still match the current
motor tick. A later crop, a wrist crop, a missing mount estimate or a recorded
closure omits the distance note. The model chooses any subsequent command.
For a recent front carton estimate outside both applicable reach bounds, the
observation can give signed XY offsets to the two mounts in the map frame.
They refer to a past fit and expire after six turns. The chassis and lift
change the view differently. When the lift's encoder and target are both
within the 1 mm driver tolerance of an end stop, the residual is not shown
as a usable millimetre of camera travel.

After a successful front `show` (optionally followed by `image` calls), the
message can instead flag a changed viewpoint. It compares the measured XY,
heading and lift of the latest stored front finding for the ordered SKU to
the current view. Both poses must be known, with no active closure record.
The message gives the requested box and full image size. It asks what in the
new image could refresh the target and its 3D location. It does not
track the region, issue a search or reuse the old range. The policy can
still choose the same crop.

When the preceding measurements do not already supply a note, repeated front
queries can add one fact after the images. The last successful cell must
repeat a front crop with the same pixel bounds or return the same ordered
list of candidates for the requested SKU. Image reads can accompany this
query. A repeated search is compared with the most recent front search
for the same SKU, even when that search followed a recapture. An empty or
changed result prevents matching an older fit. Crops and unlocated results
use at most six cells within the matching observation streak. Located
positions can match across those six cells only at the same capture tick.
An active closure record suppresses repeated object-search notes. The note reports
the previous crop or the number of candidates and usable 3D fits. In the
sensor experiment a repeated crop also explains which observations could
supply new depth or RGB. Repeated successful fits from the current exposure
show their pixel, estimated bottom and support hint. Old fits remain historical.
The model remains free to repeat its request.

After a Cell containing `move_base`, the same final text position can show
up to three base requests and measured outcomes from the last six Cells.
This comparison uses world X/Y in mm and yaw in degrees for readability.
Commands and the raw tracking receipt still use metres and radians. The
comparison is omitted if the last drive has no odometry. A zero-clearance
note takes precedence. If a hand has a closing record and a measurable
positive gap, the note compares opening at closure and now, net XYZ travel
of the pads and package height. A hand or carried item can also obstruct a
turn. No contact verdict, obstacle identity or route is supplied.

After a Cell without motion calls, up to three successful `pixel_to_world`
measurements from `prior` can be compared with previous `possible_floor_carton`
bottom fits for the same SKU query. The text compares each surface's height
above those possible supports with the ordered package height. A measurement
can be on a wall or shelf. An earlier fit can refer to another item. No new
bottom is inferred from an arbitrary pixel. A zero-gap note takes precedence.

The counters describe observations and commands. Neither counter triggers motion
or stops the episode. All fields reset for a new run.

`sensors.cameras` gives full-frame width, height and horizontal/vertical
`fov_deg` for each image. Unknown calibration yields `null`. Crop endpoints
are exclusive. Four wheel speed readings yield body-frame translation and
yaw rates through the HEI drive matrix. These form the three velocity
channels in `robot.measured`. The [odometer](navigation/_encoders.py) samples
at 30 Hz, including during inference waits. The latest sample tick appears
in `sensors.wheel_sample_tick`. `sensors.base_from_start_m_rad` reports the
change in map X, Y and yaw from the initial fix. The agent groups map poses
by 5 cm base and lift bins and 15° heading bins, retaining counts for up to
64 bins. Wrist articulation can change a view in the same bin.

Both ends of a fine adjustment can fall between two wheel readings. The
immediate receipt uses the available wheel speed. Once the next reading
arrives, the odometer resolves the start of each such adjustment and applies
the relative camera motions in order. An independent map fix replaces the
pending chain. This changes future pose estimates only. The raw wheel
integral, previous receipts and sent commands remain available as recorded.

For calibrated depth, `floor_view` gives the camera height in metres, its
normalized horizontal direction `forward_xy` in world axes, and `bottom_ray_m`,
the horizontal distance to the bottom centre ray's intersection with Z=0
ignoring obstacles. With off-centre intrinsics that ray can lie to one side of
`forward_xy`. Its range applies only to that ray. `low_surface_m` is the fifth percentile of observed world
heights from sampled live depth. These values can be null. Each recent view
retains that last measured percentile and, when available, `last_search`
(turn, camera, SKU, counts and support hints, including empty searches).
View bins count revisits. A search is carried forward only at the recorded XY,
heading and lift reading. A later recapture can be located using a matching
sensor tick on the next observation. With no such sample, keep the finding
unlocalized and suppress a conflicting old search summary.
The 5 cm bins group robot viewpoints only. Within one exposure, same-SKU
candidates remain separate. Repeating a query on the same camera exposure
counts each search, but only the last complete list for that SKU, including
an empty list, updates the six-entry history. Across exposures, a fit replaces at most the
nearest prior fit within 10 mm from the same camera, query and support hint.
The six-entry history provides past estimates and does not establish identity.
`unseen_bearings_deg` samples eight headings outside recorded horizontal fields
of view at the same position and lift. Each retained bucket keeps the
union of its observed bearings, even when a revisit at a slightly different
angle replaces its displayed view. Search results stay at their measured
poses. Headings use map +X as zero. Coverage uses the calibrated front
optical direction when available, with half the reported horizontal field
on either side. This is an approximation for off-centre optics. A vertical
optical axis has no map heading and yields an unknown bearing list.
`yaw_deg` stays the measured chassis yaw. A covered bearing can still have
occluded floor or a near blind spot.

`move_base` and `set_lift` return `tracking` with `requested`, `measured` and
`error` (request minus measurement) for each command, including in multi-call cells.
The base uses map XY in metres and yaw in radians. The front RGB-D exposures
before and after `move_base` measure motion independently of the wheels.
Translations lasting at least 0.4 s also acquire one intermediate exposure,
or two if the simultaneous turn reaches 45°. Only missing endpoint matches
can trigger a sequence of shorter matches. Each link and the composition must
pass bidirectional and depth checks. The audit record includes
`rgbd.intermediate_ticks` and `rgbd.segments`. `tracking.wheel` is the wheel
estimate at exposure time, `tracking.visual` is the accepted RGB-D increment
or null, and `tracking.source` names the estimate used. `visual_reason`
records a refused match. The latest decision is in `sensors.last_fine_motion`.
Endpoint images measure yaw modulo one revolution. When the continuous
wheel path implies a different winding, `yaw_cycles_from_wheels` reports the
signed full turns added to the principal visual angle in `tracking.measured`.
Missing coverage leaves a marked wheel estimate. Contradictory geometry
invalidates the map pose. No corrections occur during an active Nav2 action.
A gap in encoder samples makes odometry unavailable. Lift changes use the
encoder in mm relative to its reading just before the command.
When the same lift target is reissued, the decision note counts consecutive
attempts in the last six cells with less than 0.01 mm encoder travel each.
It reports the remaining error if each receipt and the latest encoder still
miss the requested height by at least 1 mm and the motor target agrees.
Intervening queries do not count as retries. Another motion resets the count.
This note does not diagnose contact, change the receipt or block retries.

When the map pose, RGB-D shelf view and motor tick agree, the observation also
checks the carriage's downward sweep against the measured decks. It projects
the HEI URDF carriage onto each shelf's width and depth, with half a map cell
of margin. A warning gives the estimated front gap, crossing height and
outward direction in map XY. For an unfinished descent with a matching fresh
lift receipt, it reconstructs the starting encoder height as the requested
height minus the requested delta. A rise beyond this point is unverified.
During a warning the model still sees reach
measurements but does not receive a competing suggestion to move closer.
Only the model chooses a motion. A missing warning does not establish a clear
path. This check covers the carriage, not the arms, payload or moving objects.

Every three-camera request uses the motor tick of that observation. A
failed batch invalidates all three cached frames. A crop from an older
exposure during inference carries its own `frame_id` and `capture_tick`.
Compare depth and pad positions only at a shared tick. In particular,
`since_close_mm` is cumulative and cannot measure a bottle's current
clearance. See the [turn 65 measurements](http://127.0.0.1:5191/hei-loaded/feedback.html).

Read `executed_steps` even for an `execution_failed` motion. An encoder
timestamp mismatch at either end of an arm, lift or gripper command or a
post-motion read error preserves the receipt ID. Missing deltas are null.
The execution clock determines the age of a crop independently of the
encoder sample. If RGB-D capture or registration fails, the fine-motion receipt
keeps any available wheel estimate and identifies the failure. A local
camera or camera-to-base registration error during Nav2 execution still
requests retirement of the active goal. If a local sensor fails or the
transport cannot be created before the first Nav2 exchange, there is no
goal to cancel. A measured stop then returns the
base for a model-chosen retry. A missing reply after sending a goal does not
qualify for this exception. Inspect the separate stop confirmation
before interpreting the outcome. A failed motion assigned to a variable replaces
its previous value with the failure receipt before the cell stops. The recent
history includes any executed steps on that failure.

A closing command records `close_sample` with its exact tick, gap in mm,
pad position and `approach_axis` from encoder FK in the map. The last two
fields are null when localization is unavailable. A later lift in the same cell contributes
to `since_close_mm`. Reasserting closure keeps the first sample until a
measured reopening. If a short open takes effect during reclosure, the
direct encoder gap at closure takes precedence over rounded motion deltas.
When an opening command has run but the final motor sample is missing,
the old closure baseline is invalidated. An unexecuted request preserves it.
Neither this signal nor a `moved` receipt establishes object contact.
When a lift target reaches the driver limit, residual encoder error alone does
not imply another increment of available travel.
After turning, forward motion of `d` metres uses `d * forward_xy` in the world frame
when a calibrated horizontal direction is available. In the offline vertical reference on
level ground the HEI link lengths bound the horizontal distance from `mount_xyz`
to at most 0.543 m. For a downward tool the terminal roll axis is nearly
vertical. Joint 5 cannot increase the vertical projection of the preceding
link's X axis. The [URDF test](../../tests/examples/test_hei_restock_observation_on_cpu.py)
bounds the horizontal terms for both arms, including the IK position and
orientation tolerances, and rounds up to a millimetre.
It does not apply to inclined grasps or guarantee a solution. The package
checks `passed/total` do not evaluate arm reach or guarantee a grasp. The model
chooses the arm and issues all commands.

For each [grasp candidate](#read-only-grasp-proposals), `recent` keeps its index,
approach, intended contact midpoint and nominal width. A single proposal also
keeps its pad pose, orientation and pre-grasp position. Use the original candidate
in the model's assigned variable for both moves.
Omitting `quaternion_xyzw` preserves the previous wrist orientation. A nonzero
finger gap near the proposed width after closing is ambiguous. The policy may
compare images across a small lift to check whether the selected item moves.
At closure a unique match to the commanded `xyz`, `quaternion_xyzw` and arm
retains the candidate index, approach, nominal width and intended contact
midpoint. Moving to `pre_xyz` alone cannot establish this match. The
[bottle estimate](#tracking-a-bottle-after-closing) supersedes the upright
offset when tracking is active, including when the estimate is unavailable. Later
queries do not rewrite the reference for a closed hand. Lift feedback compares
encoder travel, pad displacement and the gap with the proposed local width.
The conditional bottle height and shelf distance require positive nominal
clearance in the matched hand. When no recorded hand has positive clearance,
the agent still reports measured lift and pad travel but omits the release question.

After a planogram request and a grip with positive nominal clearance, the agent can
compare the measured mount and pad to a common surveyed shelf front. A mount
more than 739 mm outside that plane cannot put the pad on that edge. This
is a whole-chain upper bound before joint limits. Being closer gives no
guarantee of IK, clearance, contact or support. The model chooses its stance.

For translations of at least 20 mm, the recent drive summary compares
signed progress along each requested map direction from verified front
RGB-D and from the wheels. If progress is below 10% of the requested
length, it shows the signed values and the total displacement magnitude
even after closing a hand. Sideways travel does not count as forward
progress. The latest single-motion distance reminder still uses the
displacement magnitude. Consecutive equivalent drive code
can be omitted from the short reminder while all receipts and original code
remain in the run log. No action or retry is triggered by the comparison.

When the arm requests an upward move directly from the recorded closing pose,
the next observation can compare measured pad rise and catalog bottle height.
This requires a positive measured rise and positive nominal pad clearance. The comparison
asks the model to assess clearance during turns and check for slip. It supplies
no object pose or contact state. Zero nominal clearance takes precedence.
For a stationary pixel query with an active closing record and positive clearance,
the note reports the distance from the measured surface to each such hand's
pad centre. The distance and tilt summary uses only the exposure tick shared
with the current encoder readings. For an empty hand, comparisons using
earlier pixels identify their camera, frame and tick, including a single
query followed by a recapture. Searches
on separate cameras after a wait can share a measured pose if all exposure
ticks agree. An earlier frame never inherits a later pose. Pixels can land on
the gripper, the item or the shelf. No contact or placement label is supplied.

With no recorded closure, the note can compare a measured pixel with low
fits from the same SKU query in this episode. It gives each fit's turn,
appearance rank and horizontal distance from the measured surface to the
estimated upright axis. Compare this with half the catalog maximum diameter.
A different item, a moved package or a poor fit can all explain a large offset.
Use the live images to check the hypothesis. No candidate is selected by distance.

Wheel odometry can drift when the robot slips or is blocked. Verify travel
against fresh views. Hardware needs calibrated, synchronized wheel, lift,
arm and RGB-D measurements.

`move_pose`, `move_delta` and `home` report the selected arm's six motor channels
followed by the gripper, all in radians. `set_gripper` reports only that finger
motor. For these commands, `tracking.requested` is the commanded joint target
minus the starting encoder value. `measured` is the final minus initial reading.
The gripper
reads about −4.5 rad open and 0 rad closed. A repeated close can give zero travel.
The lift moves both arm mounts and the front camera together. Moving its
absolute height toward 0 raises the whole carriage while maintaining joint
and gripper commands. An arm-only motion may be out of reach at one carriage
height. The model can change that height and remeasure before deciding what
to do next. Compare lift encoder travel with pad travel in the world frame.

If the local IK solve fails for a requested pose, the error reports the
trial's translation and rotation residuals (mm, degrees) and active joint
bounds. These are solver diagnostics from the measured start and calibrated
arm geometry. They do not measure executed motion or prove a pose impossible.
That failed request sends no movement. Earlier commands in the same cell
may already have run.

`sensors.gripper_gap_mm` converts both hands' measured and target angles into
total rack travel (0–72 mm) using the two racks and 8 mm pinion radius.
The original readings stay at 0.01 mm precision even when the estimated
nominal clearance is zero.
Out-of-range inputs yield `null`. Finger flex and contact are not measured here.
A brief open request may end before an encoder change. When the hand was
commanded to widen but the measured gap did not increase, the previous close
reference survives. A subsequent wider observation or a wider reading at
either end of the next close resets that reference. This comparison uses public motor
readings only. The baseline includes the rounding uncertainty of the recorded
motor angle so a stationary rack cannot clear the reference at a rounding boundary.
This comparison neither confirms a grasp nor retries a command.

With calibrated front pose, `sensors.arm_fk` combines the HEI URDF and motor
readings to estimate `mount_xyz`, finger pad centre `pad_xyz` in world metres
and the unit `approach_axis` pointing toward the fingertips for each hand.
`target_error_mm` compares the target and measured arm joint configurations
at the same current mount, in world XYZ millimetres. This excludes chassis
and lift tracking errors, compliance and camera calibration errors. The field
is `null` without a calibrated front pose. Verify object motion in the images.

`find_object` reports `visible_z_m` (10th and 90th percentiles of world height
inside the RGB candidate, at least 32 valid points). With floor Z at zero,
a fitted bottom from −2 to 4 cm suggests `possible_floor_carton`, at least
7 cm suggests `likely_shelf`. Without a fit, a visible lower percentile at
or above 40 cm gives `elevated`. Other cases give `unknown`. These heuristic
labels can be wrong on low shelves and raised cartons. Local ranking prefers
a possible carton fit. Check the surrounding carton walls before moving.

The sensor experiment exposes `state`, `image`, `show`, `find_object`, `pixel_to_world`,
`get_planogram`, `propose_grasps`, `navigate`, `move_base`, `set_lift`, `move_pose`,
`move_delta`, `home`, `set_gripper` and `finish`. A `recall` query has no attached
trajectory and returns `None`. [Grasp proposals](#read-only-grasp-proposals) accept a current front
frame and box or a known SKU and bottom centre. The model chooses the motion. A cell can issue multiple
commands. New views arrive on the next turn.

For example, the public `task` for the default SKU is

```json
{"task":"restock","sku":"Coke375","quantity":1,"product":"Coca-Cola Zero Cola 375ml","package_height_m":0.2105,"max_diameter_mm":59.0,"source":"floor carton"}
```

`package_height_m` comes from the public SKU catalog. For an upright bottle,
compare it with the measured height between cap and support. A similar label
on a larger bottle or a point on the side wall can mislead the estimate.
`max_diameter_mm` uses the outer envelope of the public package CAD used
by grasp proposals. A 59 mm bottle body may stop the fingers well before
the 32 mm opening proposed for its neck. The gap alone cannot identify a bottle.

During the approach, the feedback compares the measured opening with
the width of the uniquely matched candidate. A nonzero gap can still
be narrower than the proposed span. The comparison uses the current
encoder reading, keeps the intended `contact_xyz` separate from the
commanded pad pose and never opens or closes a hand.

Use `print(robo.get_planogram())` to inspect the planned region. The query takes
no arguments. A standalone `print(robo.method(...))` executes one registered call
once. Restocking records its text in `turns.json` under `feedback.stdout`.
If a later tool raises a device error or the cell is interrupted, the log
retains the validated calls, prior prints and inference time for this cell.
The runner propagates the failure. A nonfinite return cannot enter the
list of completed calls. The
next turn receives the usual structured receipt in `prior` without a second
copy of the text. A single literal such as `print("moving")` only writes to
stdout. It cannot confirm motion. You can print several values together,
such as `print("estimated bottom", bottom_est)`. A tool call must be the sole
argument when printed directly. The cell allows 4,096 characters of computed
text. Direct tool echoes do not consume that allowance. Even when queries or
motions share the cell, `prior` includes up to 512 characters of non-duplicate
printed text, with the latest structured receipt kept last when no error
followed it. If an earlier receipt was dropped for space, its printed
measurement remains eligible for that budget. Oversize saved grasp records
can use compact JSON with all original coordinates. Remaining overflow
is marked `[output truncated]` at a line boundary to keep numbers intact.
When a saved visual candidate is printed in a later cell,
the printed model copy omits the query SKU. The saved value and raw output
are unchanged. A candidate pixel stays inside the SAM outline. If the box
centre falls outside a concave shape, the tool chooses an interior pixel.
With calibrated depth it also avoids missing-depth pixels when a valid
sample exists in that outline. This pixel does not indicate the object's
3D centre.

Cell arithmetic supports `+`, `-`, `*` and `/`. Use `dx*dx + dy*dy` when
comparing squared distances. Imports, functions such as `math.sqrt`,
exponentiation and f-strings are outside the interpreter's syntax.

Assign the result to a variable to use it in later cells.

```python
plan = robo.get_planogram()
print(plan)
items = robo.find_object(query="Coke375", camera="front")
if items["count"] > 0:
    obj = items["objects"][0]
    if obj["bottom_xyz"] is not None:
        grasps = robo.propose_grasps(sku="Coke375", bottom_xyz=obj["bottom_xyz"])
# Illustrative full-frame shelf pixel selected by the policy.
surface = robo.pixel_to_world(camera="front", pixel_xy=[356, 218])
```

The plan describes the central shelf, middle level, front half of its depth and
the left or right half of its width as viewed facing the shelf. It supplies no
empty-space claim, carton index, instance ID or target XY. Check the scene again
when the carton or shelf edges are out of view. A price label alone cannot identify the SKU.

### Spatial queries in student cells

All three views supply RGB. Only `front` supplies aligned metric depth.
For the simulated sensor experiment the front pose is estimated from the
initial RGB-D fix, wheel motion, lift encoder and public HEI URDF. The
runner does not read the simulator camera pose for localization, run DA3
or complete depth. Online requests expose the sensor modalities as
`{"front":"rgbd","left_wrist":"none","right_wrist":"none"}`. The raw
source in `report.json` identifies rendered depth as `sim_rgbd`. A depth
channel on either wrist is rejected in this experiment.
The model receives RGB images and queries measurements through the two tools.

Use wrist images to inspect the label and gripper alignment. Each wrist
`find_object` candidate keeps its 2D box and returns `center_xyz=None`,
`bottom_xyz=None` and `reason="no_depth"`. Wrist `pixel_to_world` returns
`status="unlocated"`, `reason="no_depth"` and `None` for both `camera_xyz` and
`world_xyz`. For a 3D measurement, locate the item or select a pixel in the
front image. Pixel coordinates are specific to each view.

A saved Cell replay with camera queries captures
the same three views before any recorded inference wait. Sensor replays
require rendering even for motion-only cells. Both tools read the latest exposure
of the specified camera. Their receipts include `frame_id`, `capture_tick`
and `depth_source`.
An inference delay preserves the original exposure. A motion expires it.
Wait for the next request or call `robo.image(camera=...)` to refresh. Pass the
optional `frame_id` to either tool or `show` to require that exact exposure.
For example, after moving in the same cell for a Coke375 order, run
`f = robo.image(camera="front")` and then
`h = robo.find_object(query="Coke375", frame_id=f["frame_id"])`.
An expired query leaves earlier motion in effect. Check its receipt before retrying.
For a depth pixel, height comparisons use the receipt from that exposure
and eligible earlier fits. A later recapture cannot supply an earlier
support estimate, even if exploration merges nearby fits. Pixels from
different exposures are compared separately.

- Online `find_object` asks [SAM 3.1](#visual-stock-and-sam-31) for up to 32
  `bottle` outlines on the selected camera via `POST /v1/objects`. The domestic
  classifier receives the same RGB exposure and all boxes in one batch. PEAR
  compares valid predictions with the order locally. It prefers a plausible
  carton source, then a fitted bottom, then a matching nominal size. SAM order
  breaks ties. The policy receives zero or one candidate with its match level
  and available geometry. It decides how to move, including all three arguments
  of `robo.navigate(x=..., y=..., yaw=...)`. Nav2 handles routing and obstacle avoidance.
  Other front detections remain available to local memory. The raw candidate's
  `sku` repeats the geometry query. The next prompt omits this redundant field.
  When the latest search for the ordered SKU has no low fit, a visible
  top can be compared with earlier possible support levels from searches
  for that SKU in the same episode. The camera measured the top. A fitted
  bottom assumes the requested height. The package and support may differ
  between views. This comparison is a note to the model only.
  A miss can result from occlusion or classification uncertainty. Try a fresh view.
  An upright [package fit](perception/bottle.py) uses cap and wall points,
  returning world `bottom_xyz` and `center_xyz` or `None` with a reason.
  The cap height band excludes the influence of a single high outlier
  even on masks with fewer than 101 depth samples. Wall points within 5 mm
  of the public package profile must support both the required vertical span
  and the curvature. A good geometric fit does not establish SKU identity.
  If only a cap-shaped patch is measured, `cap_patch_xyz` gives its centre
  in world metres. The candidate stays `unlocated` and the axis, bottom and
  fit residual stay unset. For an upright item verified in RGB, the model can
  hypothesize a bottom by subtracting `package_height_m` from the patch Z.
  The patch may belong to a different product. RGB-only views cannot supply it.
- `pixel_to_world` uses zero-based full RGB pixels from the top left.
  With a calibrated depth patch it can also report `surface_tilt_deg`.
  The angle is relative to horizontal in the world frame (0° horizontal,
  90° vertical). A small local plane fit uses the same exposure. Its angle
  is omitted at unresolved or discontinuous patches and without world
  calibration. A label can have the height of a nearby cap. Compare the
  slope and the current image before inferring a cap or a shelf surface.
  The angle cannot identify a product or confirm free space.
  `camera_xyz` points right, down, forward. `world_xyz` uses the map
  axes with Z up. Both use metres. A surface point alone cannot certify a vacancy.
  Missing depth leaves both positions unset. Without a world pose only the
  camera point is available. The neighbourhood median absolute deviation
  `depth_mad_mm` and 80th percentile `fit_residual_mm` describe consistency.
  `uncertainty_mm` stays null until calibrated against independent measurements.

Create the [RGB-D survey](navigation/README.md) from a separate acquisition.
Register reference images using measured motion or optical registration. Keep the floor,
shelves and camera references in the same frame. The archive binds the measured decks
as well as the static grid. Recordings with unbound decks or poses inferred from simulator
world velocities are for offline diagnostics only.

For a custom sensor feed, pass `capture(camera)` to
`restock.run(..., sensor_survey=archive, navigation_config=template, capture=capture)`
on a simulation station with `wheels` and `bus`. Return a synchronized
[Frame](perception/spatial.py) with uint8 RGB, tick and rectified pinhole
matrix `K` (pixel centres at i+0.5). Use `world_from_camera=None` for all
views. For the front, supply floating-point optical Z in metres with
`source="rgbd"` or `"sim_rgbd"`. Both wrists are RGB-only. The sensor
experiment rejects predicted depth and supplied world poses. This entry
point does not start a hardware driver.

#### Inference timing and offline replay

By default the simulator pauses during inference. With `--inference-physics`,
the runner advances physics by the measured policy latency before applying
each returned cell. The chassis receives zero velocity while arm, gripper and
lift targets persist. Contacts and independent scoring continue. The cell
still sees the original exposures. Rendering and framework overhead are
excluded. The ledger records waits even for failed requests.

With the sensor survey enabled, each nonzero `inference_wait` record in
`ledger.json` includes the encoder gap on both hands in
`summary.before.gap_mm` and `summary.after.gap_mm`, their sample ticks,
`gap_delta_mm` (after minus before) and the physical `duration_s`. A missing
or stale sample has an `unavailable` reason. Invalid angles and unknown
deltas are null. Before admitting an order, compare available readings in
both ledgers with one another and with request or `state` encoders at the
same tick. Check the physical duration and gap change for every recorded
wait. These readings are independent of the requested aperture.
They do not establish contact or item identity. The log does not alter the
cell, its camera exposure, or any motion. See the [matched delay trials](../../../_assets/runs/hei-carry-20261227/assess/teacher.md#单次等待会改变交接结果).

```bash
uv run --no-project python -m examples.hei_rebot.restock \
  --sensor-survey surveys/aisle.npz --navigation-config surveys/aisle.json \
  --optical-backend mujoco --episode-seed 0 --inference-physics --out runs/timed
uv run --no-project python -m examples.hei_rebot.restock \
  --sensor-survey surveys/aisle.npz --navigation-config surveys/aisle.json \
  --optical-backend mujoco --episode-seed 0 --inference-physics \
  --cells runs/timed/turns.json --navigation-replay runs/timed/navigation.jsonl \
  --out runs/replayed
```

- Timed replay reads `code` and nonnegative integer `wait_steps` from each
  completed turn. Without `--inference-physics`, `--cells` expects a JSON array
  of code strings. Use the same scene, drive, rendering, survey and seed.
  `--navigation-replay` applies and checks the recorded controls without
  starting ROS. Omitting it replans any navigation requests. Saved cells
  bypass Qwen. A `find_object` call still requires SAM 3.1. For classified
  runs also start the same beverage service and specify its `--sku-port`.
- `--replay-teacher` only runs saved privileged cells with `--cells`.
  `--script` runs deterministic diagnostics. Neither uses the sensor
  experiment or navigation. Prior trajectory archives (`--history`), named
  demonstrations (`--demo`) and script corrections (`--memory`, `--develop`)
  are restricted to offline work. Offline `recall` requires movement of the
  recorded device (base, lift, arm joints or jaw opening) during its own
  receipt. Drift of another device does not count. Keyframes preserve the
  first and last samples and include a measured excursion if the uniform
  samples alone would appear stationary.

#### Reproduce a task draw

The default task requests Coke375 in the [mixed supermarket aisle](http://127.0.0.1:5187/coke375-tour.html#aisle)
(`supermarket`, `retail_pet=True`, scene seed 0). The embedded pick clip and older 520 g
trials use different scenes. Their outcomes do not establish success in this aisle.

In the simulator scene frame, each episode samples starting chassis X (−300 to −50 mm) and Y (−75 to 275 mm)
on a 1 mm grid with zero yaw. The student's plan independently samples the left or
right half of the middle shelf. Draws can repeat. The carton layout stays fixed.
Either carton Coke375 is eligible. The model chooses the actual item and vacancy.
Privileged controls retain the station's random designated bottle and point
(X 535 mm, Y −160 to 160 mm). Those diagnostics have no effect on order scoring.

The runner writes `episode.json` before the first decision and copies it to
`report.json` under `episode`. Reuse its `seed` with `--episode-seed` to reproduce
the task draw in the same scene. The top-level `report.json` seed is the scene seed.
An explicit `--slot-y-mm` overrides only the designated-point diagnostic. It does
not select a student region. The sampled object and chassis coordinates stay
in the diagnostic archive. The model localizes in the measured map. Replaying
the draw does not fix model output.

```bash
uv run --no-project python -m examples.hei_rebot.restock \
  --sensor-survey surveys/aisle.npz --navigation-config surveys/aisle.json \
  --optical-backend mujoco --episode-seed 732142759 --out runs/cola-repeat
```

Set `--sku` to a RetailMJCF product key or `random`. Reuse the selected SKU
and episode seed to reproduce the draw. Keep `--scene-seed` (display layout)
and `--upper-z` (upper shelf height in metres, 0.90–1.22, default 0.92) fixed
between comparisons. The middle shelf stays at 0.50 m. A seed-0, slot Y 130 mm
Coke375 trial with only two carton bottles and the local fixture hit the upper
shelf at 0.92 m. At 1.20 m the same motion passed all five physical checks.
This isolated test measures clearance in that fixture.

The [sensor rig](navigation/_mapped.py) transforms requested map deltas
into a sequence of body velocity commands. The [drive](restocking/drive.py)
limits speed and acceleration in wheel space to 9 rad/s and 8 rad/s².
A common scale on velocity changes keeps the planar twist realizable.
The host clips each wheel separately. The simulation uses a delayed motor
bus and [four driven wheels](restocking/wheels.py) with estimated slip and
traction. The robot may travel less than requested. There is no absolute
position servo in the sensor experiment. Physical traces, contact and force
logs are for independent diagnostics only.

#### Online execution and scoring

Restock has no episode-wide cell or physics-step cap. Repeated observations or
failed motions may keep requesting the model until interrupted.
Interrupting while waiting for the model saves
completed actions and re-raises the interrupt. The last request may have no reply.
Individual cells and STT resampling remain bounded. The simulation advances
by 2 ms per physical step by default.

The [restocking physics loop](restocking/physics.py) uses MuJoCo 3.5.0
[split stepping](https://github.com/google-deepmind/mujoco/blob/3.5.0/src/engine/engine_forward.c#L1350-L1402)
with the store's implicitfast integrator. After each integration, `mj_step1`
updates poses and contact geometry for scoring and prepares the next tick.
Only actuator targets change before `mj_step2` solves and integrates.
The contact log samples forces immediately after `mj_step2`, before
`mj_step1` replaces the contact list. Use the log for solved forces and
the refreshed contacts for support checks. A diagnostic that writes positions
or velocities between ticks must refresh the derived state with `mj_forward`
before continuing. Ordinary restocking commands only update controls.

The [RetailMJCF importer](scenes/retail_mjcf.py) builds display bottles in
small groups and attaches them in order. Each bottle retains its free joint
and collision hulls. Resting displays still wake on impact.

For a store built or copied by this episode, [DisplayBroadphase](restocking/physics.py)
refreshes kinematics before collision detection. It keeps every moving body
and checks the bounds of independently sleeping displays against those bodies.
It also keeps their immediate neighbours for the
[second collision pass on wake-up](https://github.com/google-deepmind/mujoco/blob/3.5.0/src/engine/engine_forward.c#L179-L182).
The candidate cache allows 25 mm of motion per face for moving bodies and
1 mm for sleepers. A wake or sleep transition, a change in island membership
for a screened product, or a face moving beyond its allowance invalidates the
cache. Rotation counts even when a door hinge stays fixed. These allowances
never change the contact margins.

Only during `mj_step1` does the filter clear the body masks of distant sleepers.
It restores them before returning, including on error. Individual geom masks,
free joints, contact forces and the scorer are unchanged. Keep the station's
own model private while stepping it. Passing an existing model without a
per-episode copy keeps MuJoCo's native broad-phase for shared use.

On episode-owned models the station also turns off the
[BVH debug overlay](https://mujoco.readthedocs.io/en/3.5.0/XMLreference.html#visual-global-bvactive).
Set `station.model.vis.global_.bvactive = 1` before the next step to inspect
active bounding volumes. The tree traversal, all convex pieces, collision
iterations and Newton solver settings stay enabled at their original values.
The [performance report](../../knowledge/hei_mujoco_contacts.md) separates
the default changes from an isolated experiment on MuJoCo's island builder.

The model can keep acting after release. `finish` ends the episode even when
the model claims success too early. The [student evaluator](evaluation/order.py)
checks the last 0.5 s, including any integrated inference waits. Both the order
and designated-point evaluators require 250, 500 or 1,000 consecutive samples at
2, 1 or 0.5 ms respectively.
Every step requires exactly one carton item supported directly by the middle
shelf. The same matching bottle must remain upright (cosine > 0.98), clear of both
hands' pads and below 0.01 m/s and 0.10 rad/s. Its bottom centre must remain in
the requested front region. The dividing line belongs to the left half. The
footprint must avoid initially occupied spaces, approximated by shelf-aligned
collision boxes. This approximation can be conservative at the edges.

Student reports use `scoring="order"`, `order`, `planogram`, and `order_score`.
`order_score.placement_success` covers the target alone. The full order also
requires `checks.neighbors_restored`. Inspect `order_score.neighbors` for
`clean`, `contact_only`, `restored`, `unresolved` or `incomplete` and per-item
events. The last two fail. After a touch or shift, the same item must be
upright, within 10 mm of its initial center, supported, settled and free of
robot and transfer contact for 0.5 s. A failed order can also list unassigned
matching carton items. The model sees only public visual and motor evidence.
`order_score.matched_object` identifies a verified placement. `order_window.json`
records the supported carton items at each step and the measurements when one
matching item has support. This evidence stays out of student requests. The original
`episode` draw, `designated_diagnostics`, `contacts.csv`, object columns of
`trace.csv`, event object measurements and `controls.npz`'s `verification` still
describe the diagnostic bottle. Privileged runs use `scoring="designated"`
and the original five checks, including distance under 35 mm from the selected point.
Compare `claim`, `physical_success` and `claim_matches_physics` in `report.json`.
Overall success requires a success claim and a physical pass. The online log
`requests.jsonl` contains images and prompts. Qwen replies are recorded before
parsing in `responses.jsonl`. `report.json` records `sensor_experiment` and
`navigation`. Inspect `navigation.jsonl` for base commands, timing and stop
measurements. The `nav2.log` file captures the native nodes when started.

A malformed, empty or truncated Qwen code reply gets one new request before
execution. No partial answer runs. A second bad reply, a transport error or
a service configuration error ends the online call. With `--inference-physics`,
a successful retry stores `attempt_wait_steps` alongside the total `wait_steps`.
Replay the timed `turns.json` to reproduce each exposure and wait.

#### Script control and numeric corrections

The offline `--script` controller uses named motion segments and host
verification. `--demo` can supply a registered trajectory. These diagnostics
use a designated bottle and slot, separate from the model’s order.

To exercise numeric memory with a controlled 18 mm shelf-depth calibration error,
use the explicit script control with two distinct development slots, then freeze
the file by omitting `--develop`. This comparison runs without a model service.
Only a successful correction and a second successful episode using it can publish
an active version. A failed development use disables it. Evaluation is read-only.

```bash
uv run --no-project python -m examples.hei_rebot.restock --script --episode-seed 0 --registration-mm 18 --slot-y-mm 130 --memory runs/params.json --develop --out runs/discover
uv run --no-project python -m examples.hei_rebot.restock --script --episode-seed 0 --registration-mm 18 --slot-y-mm 134 --memory runs/params.json --develop --out runs/confirm
uv run --no-project python -m examples.hei_rebot.restock --script --episode-seed 0 --registration-mm 18 --slot-y-mm 142 --memory runs/params.json --out runs/frozen
```

#### Inspect a run

In `events.json`, `measurements.object` identifies the designated diagnostic
bottle. A different box item may satisfy the order. For an arm or gripper
action, `opening_m` is the specified hand's single rack travel. The logged
`opening_arm` identifies the scalar channel (left for base and lift).
`measurements.hands.left` and `.right` each give the full nominal gap
`gap_m` and the longest run of zero pad contacts with that reference bottle
during the action. Navigation records both runs in `max_zero_pad_steps_by_arm`.
These contact counters cannot establish that a particular bottle was dropped.
When the simulated bus is enabled, `command_bus.sampled` counts packets
captured during a primitive and `applied_by_end` indicates whether any had
reached the driver by its end. Both stay in the host log.

Exit status 1 denotes an unsuccessful episode. Check `report.json` for the
physical verdict, `events.json` for stage evidence, `ledger.json` and `turns.json`
for calls and code, and the script's `memory.json` for actual parameter use. `trace.csv` samples
every ten substeps. `controls.npz` stores the arm and lift targets, finger forces,
right-arm and gripper channels (`right_arm_gripper`),
and the terminal window in support, release, upright, in-slot, linear speed and
angular speed order. `attempts.json` stores measured transfer paths.
`segments.json` exports only commanded robot paths from successful, unretried
intervals of a successful run. An interrupted or corrected interval stays diagnostic.

### Recorded pilot and motion replay

The 40 medium-effort decisions in `_assets/runs/hei-stock-medium` yielded 72 inventory
transfers across 20 training and 20 validation examples in `_assets/runs/hei-stock-sft`.
This measures replay of constrained decisions on four product/layout groups. The
teacher did not command the motors. Expiry recognition and teacher-controlled shelf execution
remain unverified.

For a separate controller experiment, the straight route adds two prescribed chassis
translation joints so contact dynamics see base velocity. It first clears the carton
laterally. Both straight and open-bay experiments raise the upper shelf to 1.31 m.
The baseline --place uses the original 0.92 m upper shelf. Use the default solver for
the recorded straight run. Report --release-offset separately when changing release height.

```bash
uv run --no-project python -m examples.hei_rebot.reach --straight --out runs/straight
uv run --no-project python -m examples.hei_rebot.stock_playback runs/straight _assets/runs/hei-retail-stock/viewer
```

Open /physical.html. The recorded straight6 probe uses known target coordinates
and spring assistance. It achieved shelf contact, release, upright pose and slot
accuracy. Final half-second peak linear and angular speeds of 0.01389 m/s and
0.13094 rad/s exceeded 0.01 m/s and 0.10 rad/s. The probe failed the stability
criterion and is excluded from the teacher positives.

## RetailMJCF 2 bottles

See [SKU fidelity rules](rules.md) for the 11 Dutch PET variants, material references and calibration checks.

Keep the package at `robotics/_assets/RetailMJCF 2`, including its catalog and per-SKU directories.
Run from the configured HEI environment using the same MuJoCo 3.5.0 setup as above.

```bash
uv run --no-project python -m examples.hei_rebot.retail --layout retail_mjcf --compact --out _assets/runs/hei-retail-mjcf-v1
uv run --no-project python -m examples.hei_rebot.reach --sku Coke375 --driver-limits --approach-z 0.423459 --out _assets/runs/hei-retail-mjcf-v1/pick375
```

The opt-in layout uses five shelves three bottles deep (189 bottles) and 12 loose bottles in the floor carton.
Use `build("retail_mjcf")` for simulation. Each instance has an independent free joint.
The importer shares meshes and textures by SKU, shifts geometry and inertia together to a mid-height body frame,
and keeps the package's estimated mass, contact settings and 32 hulls per bottle. The HEI solver still runs at 2 ms.
After recalibration restart the process to refresh cached geometry.

Use catalog IDs verbatim with `robo.propose_grasps(sku="Coke375", bottom_xyz=bottom, approach="side")`.
Supply a world-frame bottom estimate and visible obstacles. The scorer approximates the hulls with a rotational
envelope sampled at 1 mm and rounded outward to 0.5 mm. Local slopes and noncircular sections can differ.
Only simulation uses the full collision meshes. The separate reach probe uses known XY and a sparse fixture
with 3 × 4 mixed stock. The example adds 0.170 m of carriage travel to the candidate TCP z for the default
pick trajectory. Its success measures a two-finger lift and hold, without testing perception or shelf placement.

For a mixed supermarket, use `build("supermarket", mobile=True, retail_pet=True)`.
This variant uses a 12-bottle RetailMJCF carton and keeps the central pick lanes clear.
The 70 mm background slots use Coke375 and two 500 ml Fanta variants with the same mass, inertia and 32 collision hulls per bottle as the carton. Cans and other products remain mixed in.
It does not use labeled inspection scenarios. The default inspection layout is unchanged.

```bash
uv run --no-project python -m examples.hei_rebot.store_view --retail-pet --out _assets/runs/hei-retail-mjcf-v1/supermarket.html
```

Add `--pick-replay _assets/runs/hei-retail-mjcf-v1/pick375/Coke375.mp4` to embed
the separately rendered pick experiment in the offline tour when the MP4 is available.

### Optional restocking simulation experiments

Keep the same scene seed, episode seed, controller and drive for comparisons.
The sensor experiment always enables `wheels` and `bus`. Repeat `--simulate` to
combine additional effects. Student RGB defaults to CUDA Mitsuba with OptiX. These
are simulation estimates. No option enables grasp assistance or changes policy permissions.

```bash
uv run --no-project python -m examples.hei_rebot.restock --episode-seed 0 --scene-seed 0 \
  --sensor-survey surveys/aisle.npz --navigation-config surveys/aisle.json \
  --optical-backend mujoco --simulate depth --simulate bottles --simulate randomize \
  --out runs/hei-perturbed
```

- `wheels` integrates four motor speeds with viscous slip, finite motor torques
  and equal traction limits. The host rolling matrix maps their reactions to
  chassis forces and yaw torque through MuJoCo actuators. The model retains a
  planar chassis, fixed normal loads and static wheel meshes. In `controls.npz`,
  `wheels[t]` contains target, post-step speed, pre-step slip (rad/s), motor
  torque and traction torque (Nm), each ordered RF, RR, LR, LF.
- `bus` samples base, lift, arm and gripper references at 30 Hz and holds the
  last delivered packet. Delay is uniform over 5–11 ms rounded up to a physics
  tick. Local feedback still runs every tick. `command_sent_s` records the send
  time of the applied packet, with -1 for initial hold. This operates separately
  from `--inference-physics`. It does not simulate packet loss or a watchdog.
  The `hei-sdk-v3` simulation profiles arm position references, uses encoder
  feedback for lift velocity and limits individual wheel commands with `wheels`.
  The simulated lift converts velocity to a position reference. It can advance
  ahead of the encoder by at most one full-speed braking interval of travel
  (28.65 mm/s × 0.60 s ≈ 17.19 mm). External displacement never snaps the
  reference to the encoder. This simulation assumption limits sustained servo
  loading during a stall. Hardware stall force has not been calibrated.
  In `controls.npz`, `drive_trace[t]` holds four rows for host target, received
  target, drive reference and post-step measurement. Each row has six left
  and six right joints (rad), then lift (m). `lift_motor_rad_s` records the
  motor velocity command. These diagnostics are private to the simulator.
- `depth` applies a 0.15–5 m range, 1 mm quantization, range-dependent noise
  and missing returns at PET/liquid surfaces, bright highlights and depth
  edges. Material masks remain internal. Front depth uses MuJoCo optical Z,
  including when rendering RGB with Mitsuba. Both wrists stay RGB-only.
- `bottles` rebuilds carton PET stock at 45–90% fill with adjusted mass,
  center of mass, inertia and contact compliance. Two passive slides move
  15% of liquid mass laterally. The visual fill mesh stays fixed. Flexible
  contact does not model permanent crushing. Shelf displays keep rigid contents.
- `randomize` varies product body mass and inertia together by ±5%,
  camera mounts by ±3 mm and ±1° per axis, lighting channels
  by ±20% and label texture channels by ±8%. The sensor rig still uses nominal
  URDF mounts. Perturbations can cause localization to fail or drift.
- Student RGB uses 640 × 480 CUDA path tracing at 8 spp with OptiX by default,
  including when other physics or depth options are selected. Install both
  packages below and select an available GPU. Use `--optical-backend mujoco`
  for the fast rasterizer or `--optical-backend scalar_rgb` for CPU path tracing.
  Explicit `--simulate mitsuba` selects raw output unless combined with
  `--simulate denoise`. Depth corruption remains opt-in.

```bash
uv pip install mitsuba==3.9.1 meshoptimizer==0.2.30a0
uv run --no-project python -m examples.hei_rebot.restock \
  --sensor-survey surveys/aisle.npz --navigation-config surveys/aisle.json \
  --episode-seed 0 --simulate depth \
  --optical-spp 8 --out runs/hei-cuda
```

The CUDA renderer caches the scene across physical ticks. Each exposure uses
the current camera pose. Moving objects update their material batches, including
interactively displaced shelf goods. The floor, textures and lights are fixed
after initialization. Carton stock is batched separately from shelf displays.
For batches with at least 100 copies of a mesh above 4,000 triangles, meshoptimizer
targets 4,000 triangles with a relative error setting of 0.003. This affects
visual detail only. Original assets, MuJoCo depth and contact geometry are unchanged.
The CUDA and scalar images can differ, especially on fine labels. GPU startup
includes mesh preparation and potential shader compilation. Benchmark several
distinct simulation ticks and report the initial observation separately.

Episode metadata records enabled features and seed. For replay, pass the same
flags, drive and seeds. For measured DM4310 transfer, provide JSON with
`imax_a` and `rows` containing zeroed [phase A, output Nm, one pad N] readings
at three or more distinct positive currents. Average repeats at each current.
Check the increasing torque and nondecreasing force curve against held-out
measurements. The CLI reports in-sample residuals. Opening mirrors closing,
and current is limited by both the firmware setting and the last measurement.

```bash
uv run --no-project python -m examples.hei_rebot.robot.calibration readings.json --out measured.json
uv run --no-project python -m examples.hei_rebot.restock \
  --sensor-survey surveys/aisle.npz --navigation-config surveys/aisle.json \
  --optical-backend mujoco --episode-seed 0 --drive measured.json --out runs/hei-curve
```

### Offline Mitsuba 3 supermarket snapshots

From the PEAR root with the HEI simulator environment and RetailMJCF assets available,
install the CUDA renderer dependencies and render the initial episode (seed 0).

```bash
uv pip install mitsuba==3.9.1 meshoptimizer==0.2.30a0
uv run --no-project python -m examples.hei_rebot.optics runs/optics --width 640 --spp 128
uv run --no-project python -m examples.hei_rebot.optics runs/optics --camera front --controls --width 320 --spp 128
```

Offline snapshots default to `cuda_ad_rgb`. Add `--backend scalar_rgb` for CPU or
`--denoise` to also save OptiX output. Pass `--model path/to/supermarket.mjb` for a compiled HEI mixed PET supermarket.
The preview uses front, left_wrist and right_wrist at 640 × 480 by default.
For an existing episode, select Mitsuba
`scalar_rgb`, call `geometry(model, data)` after forward kinematics and pass the
result to `render(scene, model, data, "front")` before advancing physics.
Rebuild geometry after motion. This offline path does not replace online RGB or depth.

The path image uses up to 12 path vertices and seven 144 mm wide ceiling emitters.
With `--controls`, compare opaque PET, direct lighting (two vertices, also truncates
refraction paths), and narrow 12 mm strips at equal total flux. Use more samples
per pixel to reduce noise. Timing per image includes loading the Mitsuba scene.
The PET dielectric uses the supplied mesh boundaries and an estimated index of 1.57.
Separate RetailMJCF `*_drink` meshes use dielectric refraction (estimated IOR 1.333).
The offline `volpathmis` integrator tracks distance inside each closed liquid mesh.
Cola absorbs light. Fruit drinks also scatter light isotropically. The coefficients
are visual estimates for the 11 registered materials; see [rules.md](rules.md)
before adding a new `*_drink` material. Use `--clear-water` to remove both absorption
and scattering while keeping refraction, packaging and physics fixed.
Single-piece photo bottles
retain their opaque packaging. Textures are limited to 1024 pixels per side.
Lighting, materials and geometry are approximations. This does not simulate RGB-D
sensor errors on transparent surfaces.

For a denoised offline preview, use an NVIDIA GPU with OptiX for denoising.
Path tracing runs on CPU. The raw PNG is retained alongside each `-clean.png`.
Use the raw output for noise analysis. Denoising may smooth label details.

```bash
uv run --no-project python -m examples.hei_rebot.optics runs/tinted --spp 48 --denoise
uv run --no-project python -m examples.hei_rebot.optics runs/water --spp 48 --denoise --camera front --clear-water
```
