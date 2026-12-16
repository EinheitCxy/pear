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
Tools are registered by capability. The mobile inspection station below exposes 16 operations.
Suction runs in a separate vacuum fixture. No camera calibration tool is exposed.

| Area | Calls | Behavior |
| --- | --- | --- |
| Observation | `state`, `image`, `show` | Read motor feedback on the station or hand state in planning. Capture a frame and optionally sample a pixel. Request a single full image or crop for the next turn. |
| Vision | `segment`, `locate` | Find visible color marker polygons. Locate a unique visible SKU or specify its zero-based depth index within the tagged facings. |
| Inventory | `get_planogram`, `get_inventory`, `get_sku`, `scan_sku` | Read the store plan, request raw carton RGB, request a prompted visual hint, or scan a selected facing from front RGB. |
| HEI motion | `move_pose`, `move_delta`, `set_gripper`, `home` | Move the selected arm or return it to the initial joint targets while keeping the gripper command. |
| Mobile model | `move_base`, `set_lift` | Apply world-frame XY and yaw deltas or a lift height in mm. |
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

Grounding matches red, blue and yellow in front RGB at four calibrated table sites. It returns surface XYZ and pixel coordinates or fails on ambiguity. It uses neither depth nor object state. This is a restricted color detector, with no MolmoPoint weights. Contact scoring, object poses and the grasp spring stay inside the simulation. Both wrist views are available to the policy. The wrist FOV and gripper calibration are simulated. No serial, network robot or VR bridge is activated.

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

The simulation uses HEI's contact pads, kinematic arm tracking and a local implementation of the bilateral-contact spring capped at 12 N and 0.01 Nm. The object remains a free body. The spring releases on opening or displacement over 3 cm. Scoring requires bilateral lift over 35 mm, held transfer over 25 mm high, then release within 25 mm of the target center. For 15 ticks the cube must rest on any face within 1 mm position and 0.5 degree rotation drift, with table contact on at least 10 ticks. Only an explicit success claim plus the final physical score earns reward.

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

Use a local vLLM service on port 5599 with the Qwen checkpoint described above.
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
collisions. The gripper uses bilateral contact, closure rate limiting and
spring assistance updated at physics frequency. Actual mass, camera calibration,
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
and the existing cylindrical collision proxies. Its shape is approximate.
The two adjacent racks use six levels of grouped facings based on IMG_0186.JPG (drinks.jpg). The 12 by 3 display has 24 original and 12 zero sugar bottles. These additional packaging variants are visual distractors only. The inspection and carton SKU sets are unchanged.
[Steel shelves and scanned coffee and cereal packages](store_assets/README.md)
are visual meshes. The first five decks align with the collision shelves.
With seed 0 and case 35 there are 2,753 fixed display products, 12 movable shelf products
and 30 movable carton products. Racks have contact geometry. Background merchandise
is visual only. Vary `seed` for packing and labels and the scenario index for stock.

```bash
uv run --no-project python -m examples.hei_rebot.store_view --seed 0 --out _assets/runs/hei-retail-stock/viewer/supermarket.html
```

Open `supermarket.html` in the local viewer. The 41-frame tour and six external views
are for inspection. The six robot frames show the three cameras before and after
turning to the box. These are recorded views. The web controls do not drive the robot.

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

- [ ] **Deployment TODO for `get_inventory()`** Integrate the SKU classifier on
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
uv run --no-project python -m examples.hei_rebot.reach --no-assist --out runs/reach-control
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

### Recorded pilot and motion replay

The 40 medium-effort decisions in `_assets/runs/hei-stock-medium` yielded 72 inventory
transfers across 20 training and 20 validation examples in `_assets/runs/hei-stock-sft`.
This measures replay of constrained decisions on four product/layout groups. The
teacher did not command the motors. Expiry recognition and unassisted shelf execution
remain unverified.

For a separate controller experiment, the straight route adds two prescribed chassis
translation joints so contact dynamics see base velocity. It first clears the carton
laterally. Both straight and open-bay experiments raise the upper shelf to 1.31 m.
The baseline --place uses the original 0.92 m upper shelf. Use the default solver for
the recorded straight run. The optional --noslip and --release-offset change physics
and release height respectively and must be reported separately.

```bash
uv run --no-project python -m examples.hei_rebot.reach --straight --out runs/straight
uv run --no-project python -m examples.hei_rebot.stock_playback runs/straight _assets/runs/hei-retail-stock/viewer
```

Open /physical.html. The recorded straight6 probe uses known target coordinates
and spring assistance. It achieved shelf contact, release, upright pose and slot
accuracy. Final half-second peak linear and angular speeds of 0.01389 m/s and
0.13094 rad/s exceeded 0.01 m/s and 0.10 rad/s. The probe failed the stability
criterion and is excluded from the teacher positives.
