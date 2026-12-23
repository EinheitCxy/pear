# RetailEye on HEI ReBot Lift

This simulation recipe uses [RPent](https://github.com/RLinf/RPent) for toolkit scheduling, structured feedback and reviewed memory. [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) records calls via RobotBase. The local Cells interpreter supports assignments, indexed results, arithmetic, comparisons and bounded loops. It exposes no file access or arbitrary Python. A failed motion stops the rest of its cell. The next turn receives the new three-view observation, measured and target motor state, task, earlier code and receipts.

## Project layout

Keep using `uv run --no-project python -m examples.hei_rebot.<command>` from the
workspace root. The modules at the package root expose commands and the main
Python APIs. Import shared logic directly from its owning package.

| Area | Start here | Shared code |
| --- | --- | --- |
| Tool execution | [Agent](agent.py), [Bridge](backend.py), [Cells](cells.py) | [Schemas](ari/schemas.py), [dispatch and feedback](ari/dispatch.py), [views](ari/views.py) |
| Observations | [FastSAM service](fastsam_api.py), [carton masks](carton.py) | [Camera format](perception/camera.py), [shelf markers and localization](perception/shelf.py), [HTTP client](perception/client.py) |
| Policies | [Astra](astra.py), [Student](student.py), [run](run.py) | [Code response format](agents/protocol.py), [motion episode](agents/episode.py) |
| Simulation | [Station](sim.py), [retail export](retail.py), [supermarket](supermarket.py) | [IK](robot/kinematics.py), [scene builder](scenes/retail.py), [shared geometry](scenes/geometry.py) |
| Stock planning | [Planner](stock_program.py), [verifier](inventory.py) | [Public services](tasks/services.py), [prompts](tasks/prompts.py), [scenarios and brief](scenes/scenarios.py) |
| Data and learning | [Teacher](stock_teacher.py), [replay](stock_dataset.py), [training](learning.py) | [Inspection capture](scenes/inspection.py), [trainable policy](training/policy.py) |
| Evaluation and playback | [Reach](reach.py), [playback](stock_playback.py), [store tour](store_view.py) | [Physical probe](evaluation/probe.py), [image encoding](visualization/media.py), [HTML templates](visualization/templates/) |

[Resource paths](resources.py) resolve package configuration and templates relative
to the source tree. The external photographs and FastSAM weights stay in `_assets/`.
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
| Vision | `segment`, `locate` | Find visible color marker polygons. Locate a unique visible SKU or specify its zero-based depth index within the tagged facings. |
| Inventory | `get_planogram`, `get_inventory`, `get_sku`, `scan_sku` | Read the store plan, request raw carton RGB, request a prompted visual hint, or scan a selected facing from front RGB. |
| Grasp geometry | `propose_grasps` | Return candidate poses for a caller-localized upright package without moving the robot. |
| HEI motion | `move_pose`, `move_delta`, `set_gripper`, `home` | Move the selected arm or return it to the initial joint targets while keeping the gripper command. |
| Mobile model | `move_base`, `set_lift` | Apply world-frame XY and yaw deltas or a lift height in mm. |
| Single-bottle restocking | `recall`, `tune_segment`, `execute_segment` | Read a frozen hint, plan one interval and execute it once with automatic verification. Only available on RestockStation. |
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
    print(agent.execute('plan = robo.get_planogram()'))
    print(agent.execute('row = robo.scan_sku(lane="B")'))  # Case 14 maps lager to B.
    print(agent.execute('robo.show(camera="front", box_xyxy=[255,0,385,337])'))
    body = agent.request()  # Three HEI views and the requested focus crop.
    print(agent.execute('robo.move_base(dx=-0.02, dyaw=0.03)'))
    print(agent.execute('robo.set_lift(height_mm=-25)'))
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
The student is Qwen3.8-27B. Use its FP8 checkpoint for inference with MTP-3 and
thinking off. This setting does not select the precision for training. The 27B
FP8 deployment stack has not been qualified for training by this recipe.

### Student inference on saved shelf observations

Use the [existing vLLM service](../so_arm/QWEN_MTP.md#closed-loop-planner-and-visual-verifier).
Pass an absolute checkpoint path so the student can read its quantization config
even if the client runs in another directory. From the workspace root, with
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

[The planner](robot/grasps.py) borrows candidate generation and perturbation
testing from [Dex-Net 2.0](https://arxiv.org/abs/1703.09312). It uses the
nominal upright axisymmetric package profiles, without depth, learned GQ-CNN
weights or simulator object state. The caller supplies a known SKU and estimated
world bottom center in metres. Passing a pixel coordinate is invalid. The
station provides its configured pad force limit. No grasp prompt or macro is
installed. Proposals do not restrict the order of restocking actions.

Example bounded cell for a general motion station with an already localized
target. This example assumes the base, lift and arm are in range.

```python
p = robo.propose_grasps(sku="cola", bottom_xyz=[0.50,0.23,0.40], approach="top", top_k=2)
if p["count"] > 0:
    g = p["candidates"][0]
    robo.set_gripper(arm="left", gripper=-1)
    robo.move_pose(arm="left", xyz=g["pre_xyz"], quaternion_xyzw=g["quaternion_xyzw"])
    robo.move_pose(arm="left", xyz=g["xyz"], quaternion_xyzw=g["quaternion_xyzw"])
    robo.set_gripper(arm="left", gripper=1)
    robo.move_delta(arm="left", dxyz=[0,0,0.03])
```

The caller verifies the lift separately. `contact_xyz` is the intended midpoint
between contacts. `xyz` and `pre_xyz` are TCP targets. `width_m` is the expected
contact diameter, not a motor command. With yaw_rad=0, top points down and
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
uv run --no-project python -m examples.hei_rebot.restock --out runs/jaw/restock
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

### Visual stock and the FastSAM-x interface

Install [Ultralytics FastSAM](https://docs.ultralytics.com/models/fast-sam/) and its CLIP dependency
in the HEI environment. Put the official `FastSAM-x.pt` in `_assets/models/` or use
`--weights PATH`. Text prompts use OpenAI ViT-B/32 under the Ultralytics
`weights_dir/clip` directory. The first inference needs the weights available locally
or access to the official download.

```bash
uv pip install 'ultralytics==8.4.90' 'git+https://github.com/ultralytics/CLIP.git'
uv run --no-project python -m examples.hei_rebot.fastsam_api --device 0 --port 5598
```

The loopback endpoint `POST /v1/segment` takes JSON with `image` (an inline 640×480 RGB
PNG data URL) and `prompt` (nonempty text). It returns the prompt and a pixel outline.
Ultralytics selects the best matching mask for each text query using CLIP. A false
match is possible even with no target present. An empty outline conveys no candidate.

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
the query with RGB to [FastSAM-x](fastsam_api.py). In stock programs the fourth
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

The 2026-12-16 pilot used Qwen3.8-27B-FP8 with MTP-3 and thinking off. For each of
four SKUs, lane A held one item and the mixed carton held zero, one, two or three matching units.
The two original input modes used the same requests. The text version changed the
tool call and planning prompt as well. The supermarket subset used four layouts.

| Input | Correct count | Correct logical program | Both |
| --- | ---: | ---: | ---: |
| Sparse, raw RGB | 8/16 | 6/16 | 2/16 |
| Sparse, all filtered outlines | 9/16 | 3/16 | 1/16 |
| Sparse, text prompt | 4/16 | 6/16 | 1/16 |
| Supermarket, text prompt | 0/4 | 1/4 | 0/4 |

See `_assets/runs/hei-fastsamx-20261216/pairs/summary.json` and `carton.html` on
the local viewer. All-mask proposals matched 453 of 480 visible objects at mask
IoU ≥ 0.5 with one-to-one assignment. There were 2,124 candidate masks, including
background and bottle parts. Only the evaluator uses the simulator's object ID image.
These numbers measure proposal coverage, counting and planning on a small fixture.
Physical restocking remains untested.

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

### Single-bottle restocking with Python cells

Run from the workspace root in the HEI environment. Use fresh output directories.
[Single-bottle restocking](restock.py) defaults to local Qwen3.8-27B-FP8, MTP-3,
thinking off. Start the [loopback service](../so_arm/QWEN_MTP.md) first. Use
`--port` to change port 5599. A model error ends the run with diagnostic files.
The runner never switches to Astra or a script on failure.

```bash
uv run --no-project python -m examples.hei_rebot.restock --out runs/cola
uv run --no-project python -m examples.hei_rebot.restock --registration-mm 18 --out runs/cola-bias
uv run --no-project python -m examples.hei_rebot.restock --script --upper-z 1.20 --episode-seed 0 --slot-y-mm 130 --out runs/cola-transfer
```

The default Qwen policy and offline `--cells file.json` (a list of Python strings)
receive a work order with SKU, carton row/column and shelf XY, measured and target
motor channels, control ticks, three RGB views and public tool feedback. They can
request a crop, segmentation, CAD grasp proposals and individual motion commands.
The evaluator keeps object poses, contacts, named trajectories and scores private.

Choose one controller per run. The two explicit Astra modes send observations
to GPT-6.3-Astra medium via Codex CLI.

- `--teacher-sft` uses the Qwen interface. Only physically successful episodes with
  a matching success claim can export `sft.jsonl`. Each row pairs the original
  request with the teacher's Python code. Failed cells are excluded.
- `--teacher-data` uses privileged diagnostics and named segments. Replay these
  cells with `--cells file.json --replay-teacher`. Privileged trajectories are
  excluded from student export.
- `--script` runs a deterministic diagnostic controller with host verification
  and retry logic. Demo and motion memory references are privileged.

The default task requests Coke375 in the [mixed supermarket aisle](http://127.0.0.1:5187/coke375-tour.html#aisle)
(`supermarket`, `retail_pet=True`, scene seed 0). The embedded pick clip and older 520 g
trials use different scenes. Their outcomes do not establish success in this aisle.

Each episode independently samples the starting chassis X (−300 to −50 mm) and
Y (−75 to 275 mm), a matching bottle already in the carton, and
the target Y (−160 to 160 mm) on the middle shelf. Coordinates use a 1 mm grid.
Yaw stays zero, shelf X stays at 535 mm, and height comes from the shelf and
bottle. Sampling is with replacement. Selecting the same bottle twice is valid.
The task names the selected bottle. Observations, contact logs, motion anchors
and the independent score all refer to that bottle. Motion memory is scoped
to the source bottle in this version.

The runner writes `episode.json` before the first decision and copies it to
`report.json` under `episode`. Reuse its `seed` with `--episode-seed` to reproduce
the task draw in the same scene. The top-level `report.json` seed is the scene seed.
An explicit `--slot-y-mm` overrides just the destination. Repeat that override
when replaying a run that used it. Replaying the draw does not fix model output.

```bash
uv run --no-project python -m examples.hei_rebot.restock --episode-seed 732142759 --out runs/cola-repeat
```

Set `--sku` to a RetailMJCF product key or `random`. Reuse the selected SKU
and episode seed to reproduce the draw. Keep `--scene-seed` (display layout)
and `--upper-z` (upper shelf height in metres, 0.90–1.22, default 0.92) fixed
between comparisons. The middle shelf stays at 0.50 m. A seed-0, slot Y 130 mm
Coke375 trial with only two carton bottles and the local fixture hit the upper
shelf at 0.92 m. At 1.20 m the same motion passed all five physical checks.
This is an isolated clearance test, not a full supermarket success rate.

Restock uses actuator commands after reset. The planar traction limits of 25 N
per axis and 4 Nm yaw torque are estimates. A contact can stop the chassis short.
The next relative movement starts at the measured pose. The control archive
includes `base_velocity` and `base_force`, and the trace contains measured poses.

#### Privileged reference and diagnostic runs

A segment name is a string argument. For example, a cell can use an available
demonstration and a parameter hint as follows.

```python
h = robo.recall(segment="insert")
p = robo.tune_segment(segment="insert", reference=h["reference"],
                      speed_scale=h["speed_scale"], offset_xyz=h["offset_xyz"])
if p["status"] == "ready":
    r = robo.execute_segment(plan_id=p["plan_id"])
```

A new plan or motion invalidates the old plan. A cell may chain several calls.
New camera views arrive on the next turn. It can compare `object_mm` and
`slot_mm` in `robo.state()["restock"]` and choose a revised total offset in metres.
The live model receives no correction vector, prescribed next action or score.
The single-segment reference named `script` is available to privileged controllers.
The offline controller selected by `--script` uses detailed host receipts and
fixed retry logic for comparison. See the [walkthrough](../../knowledge/hei_task_loop.md).

The online segment sequence is a suggestion. The model can repeat completed
segments and adjust alignment based on the latest measurements. `completed`
contains each successfully completed name once. A new miss removes that
name. `retries_used` records executed corrections without imposing a retry cap.
Raw base, lift, arm and gripper calls do not inherit a task stage. For example,
`robo.set_gripper(arm="left", gripper=-1)` opens the gripper without a withdrawal.
The framework records fixture overlap, contact loss and support without blocking
motion or stopping the episode on those grounds. Underlying actuator and IK
limits still apply. See the [rule inventory](../../knowledge/hei_sim2real_rules.md).

Restock has no episode-wide cell or physics-step cap. Repeated observations or
rejected plans may keep requesting the model until interrupted. This also applies
to explicit teacher collection. Interrupting while waiting for the model saves
completed actions and re-raises the interrupt. The last request may have no reply.
Individual cells and STT resampling remain bounded.
The simulation advances by 2 ms per physical step. The four transferable
intervals are clear_carton, align, insert and lower. Offsets are in metres, XY for
carriage and Z for lift, up to 30 mm per axis. Nominal speed scale is 1.
The named `release` reference includes opening, withdrawal and a 2.5 s observation.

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

For a store built by this episode, [DisplayBroadphase](restocking/physics.py)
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
own model private while stepping it. Passing an existing model keeps MuJoCo's native broad-phase for shared use.

On episode-owned models the station also turns off the
[BVH debug overlay](https://mujoco.readthedocs.io/en/3.5.0/XMLreference.html#visual-global-bvactive).
Set `station.model.vis.global_.bvactive = 1` before the next step to inspect
active bounding volumes. The tree traversal, all convex pieces, collision
iterations and Newton solver settings stay enabled at their original values.
The [performance report](../../knowledge/hei_mujoco_contacts.md) separates
the default changes from an isolated experiment on MuJoCo's island builder.

The model can keep acting after release. Any new motion invalidates the previous
score. `finish` ends the episode even when the model claims success too early.
Passing requires a complete 250-sample window that satisfies all five checks.
Compare `claim`, `physical_success` and `claim_matches_physics` in `report.json`.
Overall success requires a success claim and a physical pass. The online log
`requests.jsonl` contains images and prompts. Qwen replies are recorded before
parsing in `responses.jsonl`, and teacher responses live under `astra/`.

To exercise numeric memory with a controlled 18 mm shelf-depth calibration error,
use the explicit script control with two distinct development slots, then freeze
the file by omitting `--develop`. Use `--teacher-data` for privileged online adjustments.
Only a successful correction and a second successful episode using it can publish
an active version. A failed development use disables it. Evaluation is read-only.

```bash
uv run --no-project python -m examples.hei_rebot.restock --script --episode-seed 0 --registration-mm 18 --slot-y-mm 130 --memory runs/params.json --develop --out runs/discover
uv run --no-project python -m examples.hei_rebot.restock --script --episode-seed 0 --registration-mm 18 --slot-y-mm 134 --memory runs/params.json --develop --out runs/confirm
uv run --no-project python -m examples.hei_rebot.restock --script --episode-seed 0 --registration-mm 18 --slot-y-mm 142 --memory runs/params.json --out runs/frozen
```

Exit status 1 denotes an unsuccessful episode. Check `report.json` for the
physical verdict, `events.json` for stage evidence, `ledger.json` and `turns.json`
for calls and code, and `memory.json` for actual parameter use. `trace.csv` samples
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
