# RetailEye on HEI ReBot Lift

Read the [HEI architecture and training design (中文)](../../knowledge/hei_architecture.md) or its [offline HTML edition](../../knowledge/hei_architecture.html) for the four-framework synthesis, camera evidence, policy, simulation, memory, exploration and evaluation plan.

This simulation recipe uses [RPent](https://github.com/RLinf/RPent) for toolkit scheduling, structured feedback and reviewed memory. [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) records calls via RobotBase. The local Cells interpreter supports assignments, indexed results, arithmetic, comparisons and bounded loops. It exposes no file access or arbitrary Python. A failed motion stops the rest of its cell. The next turn receives new camera views, robot feedback, the task and recent receipts.

## Evidence and limits

[December 24 report (中文)](../../knowledge/hei_restock_results.md) · [Task loop](../../knowledge/hei_task_loop.md) · [Hardware gaps](../../knowledge/hei_real_execution_review.md)

| Question | What was measured |
| --- | --- |
| Where do the pads meet? | On 12 tilted or horizontal Coke375 views with reference boxes, mean contact-centre error fell from 95.96 to 4.01 mm. Upright CAD remained more accurate with an exact base centre. |
| Can the model choose the right interface? | On 18 development images with SAM 3.1 results, Qwen chose the expected query 18 times. Four queries returned no candidates. No motion ran in this test. |
| Did the order pass? | An earlier Astra takeover batch used seven challenging starts and one paired variant. None of the eight routes passed. No rows qualified for order SFT. |

Use [the same read-only ARI](#read-only-grasp-proposals) for either input.
Keep candidate fields together across calls. Verify the approach in a new view
before deciding whether to close or reposition. Simulator contacts belong to the
[evaluator](evaluation/order.py) and offline diagnostics.

**Known validation failure, 2026-12-24.** The repeated-insertion test expects
the first insert to succeed in the standard 0.92 m bay at Y = 0.130 m. That
assertion failed before the retry checks ran. A separate static probe confirmed
elbow interference on the nominal path. [Validation notes](../../knowledge/hei_restock_results.md#发布前验证)
distinguish this case from the high-bay script.

## Project layout

Keep using `uv run --no-project python -m examples.hei_rebot.<command>` from the
workspace root. The modules at the package root expose commands and the main
Python APIs. Import shared logic directly from its owning package.

| Area | Start here | Shared code |
| --- | --- | --- |
| Tool execution | [Agent](agent.py), [Bridge](backend.py), [Cells](cells.py) | [Schemas](ari/schemas.py), [dispatch and feedback](ari/dispatch.py), [views](ari/views.py) |
| Observations | [SAM 3.1 service](sam31_api.py), [carton masks](carton.py) | [Camera format](perception/camera.py), [registered depth](perception/spatial.py), [grasp fitting](perception/grasp.py), [shelf markers and localization](perception/shelf.py), [HTTP client](perception/client.py) |
| Policies | [Astra](astra.py), [Student](student.py), [run](run.py) | [Code response format](agents/protocol.py), [motion episode](agents/episode.py) |
| Simulation | [Station](sim.py), [retail export](retail.py), [supermarket](supermarket.py) | [IK](robot/kinematics.py), [scene builder](scenes/retail.py), [shared geometry](scenes/geometry.py) |
| Stock planning | [Planner](stock_program.py), [verifier](inventory.py) | [Public services](tasks/services.py), [prompts](tasks/prompts.py), [scenarios and brief](scenes/scenarios.py) |
| Single-bottle restocking | [Runner](restock.py), [online loop](restocking/online.py) | [Student and teacher observations](restocking/decision.py), [episode context](restocking/context.py), [station](restocking/station.py), [SFT export](restocking/samples.py) |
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
uv pip install mujoco==3.5.0 scipy numpy pillow opencv-python-headless pydantic PyYAML imageio packaging pytest torch transformers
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
| Mobile model | `move_base`, `set_lift` | Apply world-frame XY and yaw deltas or a lift height in mm. |
| Restocking history | `recall` | Look up measured keyframes from one archived run. Available to both students and teachers on RestockStation. |
| Privileged restocking | `tune_segment`, `execute_segment` | Plan a named interval and execute it once. |
| Vacuum fixture | `set_suction` | Activate or vent one simulated cup in a standalone contact experiment. |
| Completion | `finish` | Submit an inventory finding or end a motion episode. Independent checks decide acceptance. |

Start a mobile station from the workspace root with the environment above.

```python
import json
from contextlib import closing
from examples.hei_rebot.agent import Agent
from examples.hei_rebot.retail import build
from examples.hei_rebot.sim import Station
from examples.hei_rebot.scenes.scenarios import brief, scenario

case, scene = scenario(14)
model = build("sparse", inspection=scene, mobile=True)
with closing(Station("left", model=model, records=json.loads(brief(case)))) as sim:
    agent = Agent(sim)
    print(agent.execute("plan = robo.get_planogram()"))
    print(agent.execute('row = robo.scan_sku(lane="B")'))  # Case 14 maps lager to B.
    print(agent.execute('robo.show(camera="front", box_xyxy=[255,0,385,337])'))
    body = agent.request()  # Three HEI views and the requested focus crop.
    print(agent.execute("robo.move_base(dx=-0.02, dyaw=0.03)"))
    print(agent.execute("robo.set_lift(height_mm=-25)"))
    print(agent.execute('robo.home(arm="left")'))
```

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

### Fixed tabletop

[Lento 1.0](https://lento-1.github.io/) defines the five capabilities. This binding supports named parameters, metres, world XYZ (+x forward, +y left, +z up), xyzw quaternions and radians. Each episode permits one selected arm with stationary lift at −100 mm and zero chassis speed. Use the following forms in separate cells as indicated by observations.

```python
cube = robo.ground(query="blue cube", camera="front")
goal = robo.ground(query="yellow target", camera="front")
```
```python
robo.move_pose(arm="left", xyz=[cube["xyz"][0], cube["xyz"][1], 0.905])
robo.move_delta(arm="left", dxyz=[0, 0, -0.084])
robo.set_gripper(arm="left", gripper=1, steps=55)
robo.move_delta(arm="left", dxyz=[0, 0, 0.084])
```
After transfer, opening with −1, withdrawal and visual verification, use
`robo.finish(status="success", summary="Cube released on the target.")`. A stuck episode uses status `stuck`.
The program can ground and offset a surface with move_pose target={query, camera, offset_xyz}.
See [agent.py](agent.py) for the motion prompt and [schemas](ari/schemas.py) for argument constraints.

Grounding matches red, blue and yellow in front RGB at four calibrated table sites. It returns surface XYZ and pixel coordinates or fails on ambiguity. It uses neither depth nor object state. This is a restricted color detector, with no MolmoPoint weights. Contact scoring and object poses stay inside the simulation. Both wrist views are available to the policy. The wrist FOV and gripper calibration are simulated. No serial, network robot or VR bridge is activated.

## Collect and replay

With an authenticated Codex CLI and EGL, use a fresh output directory. Each call sends the three simulated images and observation text to gpt-6.3-astra at low reasoning effort. Each run permits seven teacher calls by default.

```bash
for side in left right; do
  for variant in 0 1; do
    uv run --no-project python -m examples.hei_rebot.run collect --out "runs/$side$variant" --side "$side" --variant "$variant" || exit 1
  done
done
uv run --no-project python -m examples.hei_rebot.dataset --out runs/sft runs/left0 runs/right0 runs/left1 runs/right1
```

The dataset builder checks teacher metadata and code, resets each simulation, and compares replay receipts and full input including images. A single initial state cannot be repeated. Variant 0 goes to train and variant 1 to validation. Failed cells remain in subsequent context and are excluded from supervision. Raw events, turns, ledger, motor traces and verifier results stay in the episode directory. Motor arrays use [tick, measured/target, 18] with the upstream STATE_NAMES ordering. Each tick runs ten 2 ms physics steps. The fixed fixture and prompted motion heights make this a pilot for code generation and visual feedback.

HEI uses coupled dynamic fingers, free objects and kinematic arm tracking. Scoring requires bilateral lift over 35 mm, held transfer over 25 mm high, then release within 25 mm of the target center. For 15 ticks the cube must rest on any face within 1 mm position and 0.5 degree rotation drift, with table contact on at least 10 ticks. Only an explicit success claim plus the final physical score earns reward.

Specify --memory PATH to read reviewed notes. Add --draft-tag TAG on collect to save a successful replay as an inbox draft. Review it before running `uv run --no-project python -m examples.hei_rebot.memory publish --root PATH --tag TAG --reviewed`. The dataset builder above expects a clean memory corpus. Keep validation episodes out of training memory.

## Student policy

Use a local Hugging Face decoder-only multimodal model with a chat template and an ordinary output projection. The model and its vision encoder stay frozen. Torch trains a rank-16 residual immediately before the vocabulary projection. SFT scores the current code JSON plus EOS. One GRPO invocation samples same-reset groups, filters constant rewards and applies PEAR group advantages to generated tokens, including invalid completions. There is no update without a mixed group.

```bash
uv run --no-project python -m examples.hei_rebot.learning --sft runs/sft/train.jsonl --model "$MODEL" --out runs/sft.pt
uv run --no-project python -m examples.hei_rebot.run grpo --model "$MODEL" --checkpoint runs/sft.pt --side left --out runs/grpo
uv run --no-project python -m examples.hei_rebot.run eval --model "$MODEL" --checkpoint runs/grpo/adapter.pt --side right --variant 1 --out runs/eval
```

Tiny decoder tests exercise gradients, parameter updates, probability replay and reload.
The local student uses Qwen3.8-27B-AWQ-INT4 (W4A16), a 3 GiB KV cache and
MTP-3 with thinking off by default. The shared service on GPU 1 keeps the
model and KV cache resident, with CPU offload and sleep mode disabled.
Training precision is unchanged. Training with this deployment stack is unverified.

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
The supermarket enables the HEI chassis and arm collision meshes against fixtures and products.
The coarse wrist and wrist camera collide with fixtures while CAD fingers handle grasp contact.
Prescribed base or joint trajectories can still drive through obstacles. Contact does not override
commands or guarantee that tracking stops. The viewer is prerecorded. Vary `seed` for packing and labels and the scenario index for stock.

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

Qwen and Astra choose the form of `robo.propose_grasps` from the current view.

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

The CAD form of [the planner](robot/grasps.py) borrows candidate generation and
perturbation testing from [Dex-Net 2.0](https://arxiv.org/abs/1703.09312). It
uses a nominal upright package profile, the supplied SKU and an estimated
world bottom centre in metres. The station supplies its configured pad force
limit. The RGB-D form uses a front frame and a box. For RGB-D pass the chosen
candidate's `g["arm"]` in both moves and align the contacts with the fitted axis.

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
right and bottom edges. Frame IDs expire on motion or a new front exposure.
Omit `arm` to consider both arms. The tool fits a visible cylindrical band,
checks local points against a swept open gripper and solves joint-limited IK
for the approach and closing TCP in sequence, using the saved motor reading.
Each candidate includes its arm. The response records the exposure, unsigned
world `axis_xyz` and body-wall `fit_residual_mm` when a fit succeeds.
The residual measures surface fit. It cannot predict grasp success.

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
result = robo.propose_grasps(sku="Coke375", bottom_xyz=bottom, approach="top")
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
`width_m` is the expected diameter across the contact band. With yaw_rad=0, top points down and
side points toward −Y. Yaw rotates about world Z. The default auto mode
ranks both approaches and prefers lateral access in a tie. top_k is 1–3.
Optional obstacles are up to 32 world boxes [xmin,ymin,zmin,xmax,ymax,zmax]
excluding the target. An expanded open-jaw box sweeps the straight approach.
Missing boxes leave clutter unchecked. Actual joint interpolation, IK, wrist
clearance and final stability require downstream validation.

The planner evaluates parallel bands, rejects wider intervening features on
top insertion and checks width and static friction. `passed` counts combinations
of ±2 mm or zero height and centering errors and assumed friction 0.2, 0.4,
0.6 (27 combinations). Nominal centered contact at 0.4 must pass. The count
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
`since_close_mm[arm].proposal_before_close` preserves the last single proposal's
full `contact_xyz` in metres and width in millimetres until the hand reopens.
A multi-candidate query leaves the choice to the policy. This history records
proposals and encoder readings. Actual contact forces are available only in offline analysis.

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
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  uv run --no-project python -m examples.hei_rebot.sam31_api --port 5598 --warmup
```

The `sam31_api` module runs single-image inference on the current RGB frame.
It passes the product text directly to the detector, keeps masks in descending
SAM score order and suppresses nested proposals. No past image or mask is reused.
The score describes a text match. Check the label, size and source in the live views.

Reuse the warm SAM 3.1 process across episodes. With the command above,
its local `cuda:0` maps to physical GPU 1. MuJoCo can share the same GPU
for rendering. Use `MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1` with the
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

- [ ] **Deployment task for `get_inventory()`** Integrate the SKU classifier on
  product regions from the real carton camera. Supply candidate SKUs and confidence
  alongside the image so the policy can judge available stock. Keep uncertain
  matches unknown and exclude simulator counts and lot IDs from policy inputs.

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
The older /decisions.html and JSON-list pilot below remain separate.

The placement probe uses privileged object locations and moves the simulated base and lift.
Its outcomes are separate from logical replay. The suction module tests an idealized
standalone cup. It is not a tool on the stock HEI robot.

### Simulating inference latency

By default the simulator pauses during model calls. With `--inference-physics`,
the runner integrates the measured policy latency at the existing timestep before
applying each returned cell. It holds the previous position and grip targets,
updates contacts and scoring, and expires cached views. The returned cell
still acts on the earlier observation. Integration runs after the call and
adds wall time. It excludes rendering and other framework overhead.

```bash
uv run --no-project python -m examples.hei_rebot.restock --episode-seed 0 --inference-physics --out runs/timed
uv run --no-project python -m examples.hei_rebot.restock --episode-seed 0 --inference-physics --cells runs/timed/turns.json --out runs/replayed
```

Use identical scene, drive and episode settings. Add `--replay-teacher` only
for privileged teacher turns. Timed replay reads `code` and integer `wait_steps`
from each completed turn. The report includes total wait steps. The ledger
also counts waits on failed requests, which have no completed cell to replay.
The script controller has no model latency.

### Single-bottle restocking with Python cells

The [real-robot readiness review](../../knowledge/hei_real_execution_review.md)
traces the current student interface, the hardware gaps and the evidence from the archived aisle runs.

Run from the workspace root in the HEI environment. Use fresh output directories.
[Single-bottle restocking](restock.py) uses local Qwen3.8-27B-AWQ-INT4 (W4A16),
3 GiB KV cache, MTP-3 and thinking off by default. Start the
[loopback service](../so_arm/QWEN_MTP.md#closed-loop-planner-and-visual-verifier) first.
Restart any older FP8 service before using the updated HEI client. Use
`--port` to change port 5599. A model error ends the run with diagnostic files.
The runner never switches to Astra or a script on failure.

```bash
uv run --no-project python -m examples.hei_rebot.restock --out runs/cola
uv run --no-project python -m examples.hei_rebot.restock --history runs/cola --out runs/cola-next
```

For online reasoning, launch the MTP service with `--thinking` (the AWQ default context is 12,288)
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
7,168 context tokens must fit the text and visual input. HTTP timeout is 600 seconds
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
details stay out of the student input.

Qwen and `--teacher-sft` share the same [episode context](restocking/context.py).
Each request includes the previous cell's detailed `prior` and an `episode_context` object.

| Field | Meaning |
|---|---|
| `recent` | Last six executed cells, oldest first. After leading comments, each keeps up to 100 code characters or up to 512 around the latest grasp query to retain the assigned name. Errors and the last three calls have separate summaries of up to 160 characters each, except for grasp results which keep complete coordinate vectors. Motion summaries compare requested and measured changes. A successful pixel query retains the camera, pixel, tick and visible surface in world metres. |
| `planogram` | Starts as `null`. A successful `get_planogram()` query makes the public region available until the episode ends. |
| `unchanged_observations` | Consecutive transitions with matching RGB in all three views and identical measured motors and targets. Starts at zero. Ticks, frame IDs and optional focus crops are excluded. |
| `turns_without_motion_call` | Consecutive cells without a recorded arm, gripper, base or lift command. A failed motion receipt also resets this count. |
| `exploration` | Current turn, number of searches, the six most recent distinct viewpoints with observation counts, and up to six past search findings with camera, turn, frame and available geometry. |
| `model_notes` | Leading `# hypothesis: ...` and `# pending: ...` comments supplied by the model. Each field retains its latest value up to 120 characters. |
| `last_reach_mm` | World XYZ request, measured pad displacement and difference between two observations for a single successful translational `move_pose` or `move_delta`. Includes mount movement and inference delay. Multiple motions, unavailable calibration or no translation request give `null`. |
| `since_close_mm` | Per hand, gap after the first closing cell, current gap and net pad displacement in world XYZ (mm). Repeated close commands keep the original measurement until reopening. No calibrated baseline means no entry. Neither a gap nor hand travel confirms object motion. |

If a hand being tracked since closure reads exactly 0 mm at encoder precision,
or a single arm translation ends with zero measured and target gaps on that hand,
the user message ends with a text block after the three views and any focus crop.
It explains the nominal space between the pads and includes the most recent
single proposal width when available. Positive or unknown gaps do not trigger
the note. A translation alone creates no closure history. The observation
never asserts an object identity or a grasp outcome.
No action is generated or disabled by this measurement. Astra receives the
same text with its image list. SFT export checks and preserves the exact note.

After a successful Cell whose only calls were `robo.state()`, a short note
after the images points to the latest readings in `robot`. This read changes
no camera pose. The model chooses its next call. Motion, mixed queries and
failed Cells do not receive this reminder. The finger-gap note takes priority.

Each view is compared with the first exposure of the current streak. Different
PNG encodings of the same pixels match. In each view at most 0.2% of pixels may
change, by at most two levels per RGB channel. At 640×480 that allows 614
changed pixels. A larger difference in any view or any change in measured
motors or targets starts a new streak at zero. This handles sparse rendering
noise without accumulating slow drift. The count describes the three base
views only. A new crop or depth sample can still supply new information.

A single successful front `find_object` for the order SKU can show the
horizontal distance from each possible carton fit to both arm mounts, in mm.
The inputs are the estimated bottle axis and the current `sensors.arm_fk`.
The 613 mm span is a nominal upper bound for a vertical top grasp. It cannot
confirm reachability, SKU or support. A single front `show` immediately after
the search can also show distances for candidate pixels inside that crop and
its native pixel dimensions. The capture tick must still match the current
motor tick. A later crop, a wrist crop, a missing mount estimate or a recorded
closure omits the distance note. The model chooses any subsequent command.
Both policy and teacher see the same note, which is rebuilt during SFT export.

After a successful front `show` (optionally followed by `image` calls), the
message can instead flag a changed viewpoint. It compares the measured XY,
heading and lift of the latest stored front finding for the ordered SKU to
the current view. Both poses must be known, with no active closure record.
The message gives the requested box and full image size. It asks what in the
new image could update the product identity and 3D location. It does not
track the region, issue a search or reuse the old range. The policy can
still choose the same crop. SFT checks this message against the saved
measurements and calls, just like the range note.

When the preceding measurements do not already supply a note, repeated front
queries can add one fact after the images. The last successful cell must
repeat a front crop with the same pixel bounds or return the same ordered
list of candidates for the requested SKU. Only trailing image reads can
accompany the query. The comparison is limited to the last six cells within
the matching observation streak, before a gripper closure. The note reports
the previous crop or the number of candidates and usable 3D fits. It does
not select a command or block a repeated query. SFT recomputes the same note.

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

The counters describe observations and commands. Small image changes, including
sensor noise, reset the first counter. Neither counter triggers motion or stops
the episode. All fields reset for a new run, including runs with `--history`.

`sensors.cameras` gives full-frame width, height and horizontal/vertical
`fov_deg` for each image. Unknown calibration yields `null`. Crop endpoints
are exclusive. `sensors.base_from_start_m_rad` integrates the three measured
world velocity channels at each step, including optional inference waits.
The initial position and heading are zero in this relative frame. The agent
groups viewpoints by 5 cm base and lift bins and 15° heading bins, retaining
counts for up to 64 bins. Wrist articulation can change a view in the same bin.

For calibrated depth, `floor_view` gives the camera height in metres, its
normalized horizontal direction `forward_xy` in world axes, and `bottom_ray_m`,
the horizontal distance to the bottom centre ray's intersection with Z=0
ignoring obstacles. `low_surface_m` is the fifth percentile of observed world
heights from sampled live depth. These values can be null. Each recent view
retains that last measured percentile and, when available, `last_search`
(turn, camera, SKU, counts and support hints, including empty searches).
Searches on a recapture after motion are never attached to the pre-motion view.
`unseen_bearings_deg` samples eight headings outside recorded horizontal fields
of view at the same position and lift. Angles are relative to the initial
heading. A covered bearing can still have occluded floor or a near blind spot.

`move_base` and `set_lift` return `tracking` with `requested`, `measured` and
`error` (request minus measurement) for each command, including in multi-call cells.
The base uses world XY in metres and yaw in radians. A gap in velocity samples
makes odometry unavailable. Lift changes use the encoder in mm relative to its
reading just before the command. A `moved` receipt alone cannot establish travel.
After turning, forward motion of `d` metres uses `d * forward_xy` in the world frame
when a calibrated horizontal direction is available. For a vertical top grasp on
level ground the HEI link lengths bound the horizontal distance from `mount_xyz`
to the pad centre to at most 0.613 m. The bound combines the fixed axial
offset at wrist joint 5 with the preceding link before summing lengths.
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
When the last query before closing returned exactly one grasp, `since_close_mm`
retains its turn, SKU when supplied, intended contact midpoint and nominal width
as `proposal_before_close`. A proposal
might refer to a different item. Later queries never rewrite this reference.

When the arm requests an upward move directly from the recorded closing pose,
the next observation can compare measured pad rise and catalog bottle height.
This requires a positive measured rise and a nonzero finger gap. The comparison
asks the model to assess clearance during turns and check for slip. It supplies
no object pose or contact state. A zero-gap measurement takes precedence.
For a stationary pixel query with an active closing record and nonzero gap,
the note reports the distance from the measured surface to each such hand's
pad centre. Pixels can land on the gripper, the item or the shelf. No contact
or placement label is supplied. The student exporter reconstructs the note
from the same public inputs.

With no recorded closure, the note can compare a measured pixel with low
fits from the same SKU query in this episode. It gives each fit's turn,
appearance rank and horizontal distance from the measured surface to the
estimated upright axis. Compare this with half the catalog maximum diameter.
A different item, a moved package or a poor fit can all explain a large offset.
Use the live images to check the hypothesis. No candidate is selected by distance.

Simulation velocity readings are idealized. Real hardware needs calibrated wheel
velocity and independent heading with synchronized timestamps.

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

`sensors.gripper_gap_mm` converts both hands' measured and target angles into
nominal opening estimates (0–72 mm) using the two racks and 8 mm pinion radius.
Out-of-range inputs yield `null`. Finger flex and contact are not measured here.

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
labels can be wrong on low shelves and raised cartons. Always compare the
image, carton walls and label. No hint selects or rejects a candidate.

The 15 student tools are `state`, `image`, `show`, `find_object`, `pixel_to_world`, `get_planogram`, `propose_grasps`,
`recall`, `move_base`, `set_lift`, `move_pose`, `move_delta`, `home`, `set_gripper` and
`finish`. [Grasp proposals](#read-only-grasp-proposals) accept a current front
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

Use `print(robo.get_planogram())` to inspect the planned region. The query takes
no arguments. A standalone `print(robo.method(...))` executes one registered call
once. Restocking records its text in `turns.json` under `feedback.stdout`. The
next turn receives the usual structured receipt in `prior` without a second
copy of the text. A single literal such as `print("moving")` only writes to
stdout. It cannot confirm motion. You can print several values together,
such as `print("estimated bottom", bottom_est)`. A tool call must be the sole
argument when printed directly. For a cell with no tool calls, `prior` includes up to
512 characters of printed text.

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

Qwen, `--teacher-sft` and visual `--cells` replays use the same default camera setup.
All three views supply RGB. Only `front` supplies aligned simulated depth and an ideal
camera pose. No DA3 inference or automatic depth completion runs. A visual run's
`report.json` records `depth_sources` as
`{"front":"sim_rgbd","left_wrist":"none","right_wrist":"none"}`.
Each Qwen and `--teacher-sft` request includes the sources of the captured
views in the top-level `depth_sources` field, starting with the first turn.
The model receives RGB images and can query measurements through the two tools.
SFT export checks every request against the run report and each spatial receipt.

Use wrist images to inspect the label and gripper alignment. Each wrist
`find_object` candidate keeps its 2D box and returns `center_xyz=None`,
`bottom_xyz=None` and `reason="no_depth"`. Wrist `pixel_to_world` returns
`status="unlocated"`, `reason="no_depth"` and `None` for both `camera_xyz` and
`world_xyz`. For a 3D measurement, locate the item or select a pixel in the
front image. Pixel coordinates are specific to each view.

A saved Cell replay with camera queries captures
the same three views before any recorded inference wait. Motion-only replays
can run without rendering. Both tools read the latest exposure
of the specified camera. Their receipts include `frame_id`, `capture_tick`
and `depth_source`.
An inference delay preserves the original exposure. A motion expires it.
Wait for the next request or call `robo.image(camera=...)` to refresh. Pass the
optional `frame_id` to either tool or `show` to require that exact exposure.

- `find_object` sends RGB and a product description directly to [SAM 3.1](#visual-stock-and-sam-31)
  on `POST /v1/objects`. The prompt for `Coke375` is `Coca-Cola 375ml bottle`.
  Other SKUs use their public product names. The order still shows the full name and dimensions.
  The service accepts `model`, `image`, `prompt` and optional `limit`. It returns only
  `prompt` and `outlines`. No catalog, depth or pose is sent. The client uses
  lossless PNG level 1 for transport and level 6 for model inputs and archives.
  The service returns up to three distinct regions by default. Calibrated RGB-D
  requests up to 32 masks. The client fits geometry locally within each outline
  and uses full-frame pixel coordinates for projection. It presents the first
  plausible floor fit first and preserves SAM order for the remaining suggestions.
  Wrist RGB keeps the detector order. At most three suggestions reach the policy.
  The raw candidate's `sku` repeats the geometry query. The next prompt retains
  `query` and omits the redundant per-box field. Exploration memory keeps each
  observation with its originating view and geometric evidence.
  When the latest search for the ordered SKU has no low fit, a visible
  top can be compared with earlier possible support levels from searches
  for that SKU in the same episode. The camera measured the top. A fitted
  bottom assumes the requested height. The package and support may differ
  between views. This comparison is a note to the model only.
  The model always sees at most three suggestions and selects its own target.
  Check the label, size and source visually. The list can include unrelated
  objects and miss visible merchandise. Service errors end the Cell explicitly.
  An upright [package fit](perception/bottle.py) uses cap and wall points,
  returning world `bottom_xyz` and `center_xyz` or `None` with a reason.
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
  `camera_xyz` points right, down, forward. `world_xyz` points forward,
  left, up. Both use metres. A surface point alone cannot certify a vacancy.
  Missing depth leaves both positions unset. Without a world pose only the
  camera point is available. The neighbourhood median absolute deviation
  `depth_mad_mm` and 80th percentile `fit_residual_mm` describe consistency.
  `uncertainty_mm` stays null until calibrated against independent measurements.

To supply aligned real or predicted metric depth, pass `capture(camera)` to
`Agent(..., capture=capture)` or `restock.run(..., capture=capture)`.
Return a [Frame](perception/spatial.py) with one exposure's uint8 RGB, robot
tick, floating-point optical Z in metres, rectified pinhole matrix `K` (pixel
centres at i+0.5), and the camera-to-world homogeneous transform. Set
`source="rgbd"` or `"predicted"` explicitly. Keep the source fixed per camera.
Provide `world_from_camera=None` when uncalibrated. Relative depth needs metric
scale before use. The adapter never selects another depth source on failure.
This entry point does not start a hardware driver or online depth estimator.

Choose one controller per run. The two explicit Astra modes send observations
to GPT-6.3-Astra medium via Codex CLI. A slow teacher request waits for the
same CLI process, keeping the observation fixed. There is no 120-second cutoff.
A manual interruption stops the child process. Incomplete replies cannot drive
the robot.
The teacher is asked to keep comments specific to the task because its code
enters later observations. Raw replies and executed code remain unedited.
The CLI may finish a WebSocket request over HTTPS. Its transport warning
remains in `events.jsonl`. The collector still requires a completed turn with
one agent message and rejects tool activity or unrelated error events.

- `--teacher-sft` uses the Qwen interface. Only physically successful episodes with
  a matching success claim can export `sft.jsonl`. Each row pairs the original
  request with the teacher's Python code. Failed cells are excluded. Export rejects
  old coordinate orders, requests missing `depth_sources`, and mismatched prompts,
  planograms or placement evidence. It rebuilds episode context from recorded
  views, motor channels and preceding turns, including failed attempts, and rejects
  missing or inconsistent context. It never infers missing sources from the current rig.
  Archived runs also write `teacher-notes.jsonl` for review, including failed and
  interrupted orders. Each executed turn pairs the complete leading `# hypothesis:`
  and `# pending:` notes with the returned code, ARI receipts, response path and
  reported reasoning token count. Missing fields stay null. The count measures
  token usage and does not supply internal reasoning text. The notes file does
  not affect the policy input, order score or eligibility for SFT.
- `--teacher-data` uses privileged diagnostics and 16 tools, including
  `tune_segment` and `execute_segment` for named motions. Its designated-point
  task omits the student's region query. Privileged trajectories are excluded from student export.
- `--cells file.json` executes a JSON list of saved Python strings offline with
  student tools. Add `--replay-teacher` for privileged cells.
- `--script` runs a deterministic diagnostic controller with host verification
  and retry logic. Only this controller uses numeric corrections from `--memory`.

#### Query a previous run

`--history RUN_DIR` makes one archived run available to Qwen and both Astra modes.
The [reader](restocking/history.py) uses `report.json`, `events.json` and `trace.csv`
and checks `episode.json` when present.
The model can query it or ignore it. This cell looks for the latest executed
`insert` for the same SKU and then checks the current motor state.

```python
h = robo.recall(segment="insert")
if h is not None:
    first = h["keyframes"][0]
current = robo.state()
```

The query matches the exact `stage` in `events.json`. For example, use
`robo.recall(segment="move_arm", arm="left")` for a recorded left-arm movement.
The optional `arm` selects a side. The recorded stage for `move_pose`, `move_delta`
and `home` is `move_arm`. Current traces record only left-arm measurements.
An archive containing only raw movements has no `insert` event.

A hit identifies the MuJoCo source, run, SKU, segment, measured arm,
`episode_success`, `receipt_id`, `start_step`, `end_step` and `sample_rows` (inclusive,
zero-based data rows in `trace.csv`). Up to five `keyframes` give the row, `time_s`,
`base_delta_m_rad` (world X, Y and yaw relative to the first sample), `lift_m`,
six joint angles in `q_rad` and the gripper rack opening in `opening_m`. An
interrupted run can supply evidence of movement without establishing success.

Omitting `--history`, a missing match, no measured movement, fewer than two
samples or missing readings for the selected arm yield Python `None` and JSON
`null`. The cell continues. A malformed archive raises an error. The next turn
retains the query receipt.
The lookup advances no time, creates no plan and supplies no default parameters.
The model must issue a separate motion command to move the robot.

#### Reproduce a task draw

The default task requests Coke375 in the [mixed supermarket aisle](http://127.0.0.1:5187/coke375-tour.html#aisle)
(`supermarket`, `retail_pet=True`, scene seed 0). The embedded pick clip and older 520 g
trials use different scenes. Their outcomes do not establish success in this aisle.

Each episode samples starting chassis X (−300 to −50 mm) and Y (−75 to 275 mm)
on a 1 mm grid with zero yaw. The student's plan independently samples the left or
right half of the middle shelf. Draws can repeat. The carton layout stays fixed.
Either carton Coke375 is eligible. The model chooses the actual item and vacancy.
Privileged controls retain the station's random designated bottle and point
(X 535 mm, Y −160 to 160 mm). Those diagnostics have no effect on order scoring.

The runner writes `episode.json` before the first decision and copies it to
`report.json` under `episode`. Reuse its `seed` with `--episode-seed` to reproduce
the task draw in the same scene. The top-level `report.json` seed is the scene seed.
An explicit `--slot-y-mm` overrides only the designated-point diagnostic. It does
not select a student region. Replaying the draw does not fix model output.

```bash
uv run --no-project python -m examples.hei_rebot.restock --episode-seed 732142759 --out runs/cola-repeat
```

Set `--sku` to a RetailMJCF product key or `random`. Reuse the selected SKU
and episode seed to reproduce the draw. Keep `--scene-seed` (display layout)
and `--upper-z` (upper shelf height in metres, 0.90–1.22, default 0.92) fixed
between comparisons. The middle shelf stays at 0.50 m. A seed-0, slot Y 130 mm
Coke375 trial with only two carton bottles and the local fixture hit the upper
shelf at 0.92 m. At 1.20 m the same motion passed all five physical checks.
This isolated test measures clearance in that fixture.

Restock uses actuator commands after reset. The planar traction limits of 25 N
per axis and 4 Nm yaw torque are estimates. A contact can stop the chassis short.
The next relative movement starts at the measured pose. After position feedback,
the simulator limits the chassis command in the measured body frame. The four
implied wheel targets stay within 9 rad/s and 8 rad/s² across segment changes.
Repeated controller evaluations at the same physics time share one acceleration
budget. A common scale on the velocity change keeps the planar twist realizable.
The HEI host clips each wheel separately. This simulation uses ideal planar
traction and does not model individual wheel slip or the host packet cadence.
The control archive
includes `base_velocity` and `base_force`, and the trace contains measured poses.

#### Privileged reference and diagnostic runs

A privileged Astra cell can choose a single named reference and its parameters
independently of any history query. For example, after checking alignment at the
shelf entrance it can request an insertion.

```python
# The bottle appears aligned at the shelf entrance.
p = robo.tune_segment(segment="insert", reference="script", speed_scale=1.0, offset_xyz=[0, 0, 0])
if p["status"] == "ready":
    r = robo.execute_segment(plan_id=p["plan_id"])
```

A new plan or motion invalidates the old plan. The privileged teacher can compare
`object_mm` and `slot_mm` in `robo.state()["restock"]` and choose a revised total
offset in metres. A registered `--demo` supplies an optional `reference="demo"`.
The offline controller selected by `--script` uses detailed host receipts and
fixed retry logic for comparison. See the [walkthrough](../../knowledge/hei_task_loop.md).

The privileged teacher can change the suggested order or repeat completed
segments and adjust alignment based on the latest measurements. `completed`
lists each successful segment once except for `release`. A new miss removes
that name. `retries_used` counts executed corrections without imposing a retry cap.
Raw base, lift, arm and gripper calls do not inherit a task stage. For example,
`robo.set_gripper(arm="left", gripper=-1)` opens the gripper without a withdrawal.
The framework records fixture overlap, contact loss and support without blocking
motion or stopping the episode on those grounds. Underlying actuator and IK
limits still apply. See the [rule inventory](../../knowledge/hei_sim2real_rules.md).

`clear_carton`, `align`, `insert` and `lower` are the four transferable intervals.
Offsets are in metres, XY for carriage and Z for lift, up to 30 mm per axis.
Nominal speed scale is 1. The named `release` reference includes opening,
withdrawal and a 2.5 s observation.

#### Online execution and scoring

Restock has no episode-wide cell or physics-step cap. Repeated observations or
rejected plans may keep requesting the model until interrupted. This also applies
to explicit teacher collection. Interrupting while waiting for the model saves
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
2, 1 or 0.5 ms respectively. Order SFT export checks the sample count using
the fixed physics timestep derived from `elapsed_s / steps` in the report.
Every step requires exactly one carton item supported directly by the middle
shelf. The same matching bottle must remain upright (cosine > 0.98), clear of both
hands' pads and below 0.01 m/s and 0.10 rad/s. Its bottom centre must remain in
the requested front region. The dividing line belongs to the left half. The
footprint must avoid initially occupied spaces, approximated by shelf-aligned
collision boxes. This approximation can be conservative at the edges.

Student reports use `scoring="order"`, `order`, `planogram`, and `order_score`.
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
parsing in `responses.jsonl`, and teacher responses live under `astra/`.

#### Script control and numeric corrections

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

Use catalog IDs verbatim with `robo.propose_grasps(sku="Coke375", bottom_xyz=bottom, approach="top")`.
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
Repeat `--simulate` to combine effects. Student RGB defaults to CUDA Mitsuba with OptiX. These
are simulation estimates. No option enables grasp assistance or changes policy permissions.

```bash
uv run --no-project python -m examples.hei_rebot.restock --episode-seed 0 --scene-seed 0 \
  --simulate wheels --simulate bus --simulate depth --simulate bottles --simulate randomize \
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
- `depth` applies a 0.15–5 m range, 1 mm quantization, range-dependent noise
  and missing returns at PET/liquid surfaces, bright highlights and depth
  edges. Material masks remain internal. Front depth uses MuJoCo optical Z,
  including when rendering RGB with Mitsuba. Both wrists stay RGB-only.
- `bottles` rebuilds carton PET stock at 45–90% fill with adjusted mass,
  center of mass, inertia and contact compliance. Two passive slides move
  15% of liquid mass laterally. The visual fill mesh stays fixed. Flexible
  contact does not model permanent crushing. Shelf displays keep rigid contents.
- `randomize` varies product body mass and inertia together by ±5%, sliding
  friction by ±20%, camera mounts by ±3 mm and ±1° per axis, lighting channels
  by ±20% and label texture channels by ±8%. Projection uses updated calibration.
- Student RGB uses 640 × 480 CUDA path tracing at 8 spp with OptiX by default,
  including when other physics or depth options are selected. Install both
  packages below and select an available GPU. Use `--optical-backend mujoco`
  for the fast rasterizer or `--optical-backend scalar_rgb` for CPU path tracing.
  Explicit `--simulate mitsuba` selects raw output unless combined with
  `--simulate denoise`. Depth corruption remains opt-in.

```bash
uv pip install mitsuba==3.9.1 meshoptimizer==0.2.30a0
CUDA_VISIBLE_DEVICES=1 uv run --no-project python -m examples.hei_rebot.restock \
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
Privileged teacher snapshots and scripted controls retain their original paths.

Episode metadata records enabled features and seed. For replay, pass the same
flags, drive and seeds. For measured DM4310 transfer, provide JSON with
`imax_a` and `rows` containing zeroed [phase A, output Nm, one pad N] readings
at three or more distinct positive currents. Average repeats at each current.
Check the increasing torque and nondecreasing force curve against held-out
measurements. The CLI reports in-sample residuals. Opening mirrors closing,
and current is limited by both the firmware setting and the last measurement.

```bash
uv run --no-project python -m examples.hei_rebot.robot.calibration readings.json --out measured.json
uv run --no-project python -m examples.hei_rebot.restock --episode-seed 0 --drive measured.json --out runs/hei-curve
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
