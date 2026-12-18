# HEI 怎样完成一次补货任务

> 本文记录历史实验。具名轨迹和物体真值仅用于特权教师或脚本诊断。当前 Qwen 与 Astra 学生接口、动力学和回放方式见 [补货入口](../examples/hei_rebot/README.md#single-bottle-restocking-with-python-cells)。

*2026-12-17 · PEAR 工作区 · MuJoCo 3.5.0 · 旧版测量使用左臂搬运一瓶 520 g 可乐*

**后续业务场景默认以 [Coke375 卖场过道](http://127.0.0.1:5187/coke375-tour.html#aisle) 为目标。** RestockStation 默认入口已指向 `supermarket`、`retail_pet=True`、`seed=0`，Coke375 的 398 g 为估计质量。环境由外部提供和维护。下文只更新 Agentic framework 的在线决策与评测说明，已核对入口与页面的布局参数及商品数量，尚无新场景端到端通过记录或真机标定结果。

**当前任务每轮随机选择机器人起点、取货瓶和中层放置货位。** 底盘 X 在 −300 至 −50 mm、Y 在 −75 至 275 mm 间采样，初始朝向固定。框架从箱内两瓶 Coke375 中等概率选一瓶，连续两轮可能抽到同一瓶。货位 X 固定在 535 mm，Y 在 −160 至 160 mm 间采样，高度取自中层层板和瓶身尺寸。抽签不会移动箱内商品。下文旧版实测使用最近的可乐和固定起点。

第一轮模型请求前写入 `episode.json`。用 `--episode-seed` 指定其中的 `seed` 可复现任务初态。显式指定 `--slot-y-mm` 时，复现也要提供相同覆盖值。场景布局的种子仍为 0。观测中的 `object_mm` 跟踪选中的瓶子，`slot_mm` 是其目标。默认入口让本地 **Qwen3.8-27B-FP8** 每轮看现场、写 Python、判断上一步是否达标、决定要不要修正，最后独立声明结果。只有显式采集教师数据才调用 **GPT-6.3-Astra**。

下文第 2 至 6 节保留的时间表、代码和五组测量来自 **`--script` 脚本对照**。这条对照中，瓶子最高抬起 **506.0 mm**，最终水平误差 **1.438 mm**，五项验收全部通过，仿真用时 **30.598 秒**。脚本回合没有调用模型。在线与对照都使用仿真真值，包括目标瓶和货位的位置、夹指接触和层板支撑。夹爪靠接触和摩擦搬运自由运动的瓶子，未开启抓取辅助。真实相机识别缺货和真机执行仍待验证。

**阅读导航**　[任务从哪里来](#entry) · [一次决策怎样驱动机器人](#cell) · [14 段实测时间表](#steps) · [放稳验收](#score) · [偏差与恢复](#recovery) · [示范与经验](#memory) · [复现与查日志](#replay)

<a id="entry"></a>

## 1. 从任务到执行，哪些步骤已经连接

以“把缺的可乐补上”为例，先要判断货架缺什么、箱里有没有货，再要把一瓶可乐实际搬到指定位置。今天的项目用不同入口测试这些能力。下表三行是独立入口，程序不会自动按行接力。

| 想知道什么 | 输入和决策 | 执行动作与结束条件 |
|---|---|---|
| 货架缺什么，应搬多少 | [库存决策](../examples/hei_rebot/stock_program.py#L132)读取保存的图片、SKU 和陈列图，可由 [Qwen Student](../examples/hei_rebot/student.py#L59) 生成 Cell，默认最多 3 轮 | 记录逻辑上的来源、去向和工具，交给库存规则评分。初始图片不会随逻辑转移变化，拿货或转移后禁止继续用旧画面观察 |
| 看过新图片后，模型会怎么做 | [桌面运动](../examples/hei_rebot/agents/episode.py#L11)每轮请求最新图像和状态，让策略生成 Python | 在桌面方块场景执行，结果进入下一轮，直到声明结束或用完预算 |
| 机器人能否把指定的瓶子放稳 | [单瓶补货](../examples/hei_rebot/restock.py#L55)直接获得目标瓶和货位，默认由本地 Qwen 逐轮生成 Cell。脚本与回放需显式选择 | 在同一 MuJoCo 场景内分段移动，检查抓取、对位和放稳，最后核对完成声明。下面全程跟踪这一条 |

因此，看到库存程序里的 `pick`、`place`，只能说明策略记录了库存转移。物理补货没有这两个宏。若要让前两行参与本次补货，还需要把识别出的具体瓶子和货位交给执行端，再把执行后的新画面送回策略。当前默认命令从目标已经确定的地方开始。

### 默认在线运行的主线

先按 [HEI 环境](../examples/hei_rebot/README.md#reproduce)配置工作区，启动[本机推理服务](../examples/so_arm/QWEN_MTP.md)。运行器在 `127.0.0.1:5599` 检查模型名、FP8 配置、MTP-3 和关闭 thinking 的设置。可用 `--port` 指定本机其他端口。每次使用新的输出目录。

```bash
uv run --no-project python -m examples.hei_rebot.restock --out runs/qwen-cola
uv run --no-project python -m examples.hei_rebot.restock --registration-mm 18 --out runs/qwen-bias18
```

1. **建场与读取经验。** 主机选定商品和货位，冻结本轮可读的示范版本与数值经验。初始时没有已完成的运动。
2. **获取观察。** [Agent.request](../examples/hei_rebot/agent.py)取前视和左右腕三张 RGB，附上末端、升降柱、瓶子、货位、支撑、速度、接触、已完成的运动、已用纠偏次数和上一轮的简短回执。正常执行后不回填整段代码，发生解释错误时保留出错片段。输入含仿真测量，不能据此推断纯视觉能力。
3. **让模型决定。** [在线循环](../examples/hei_rebot/restocking/online.py)每轮请求一次模型。模型写一个受限 Python Cell，可只观察，也可选择运动、调用 `recall`、自行选择参数、请求规划并执行。轨迹名作为 `segment` 参数传入。单段的 `reference="script"` 指内置参考轨迹，整轮仍由模型控制。
4. **选择动作。** [在线提示](../examples/hei_rebot/restocking/decision.py)区分两类调用。原始动作直接控制底盘、升降柱、左右臂和夹爪，例如 `move_base`、`set_lift`、`move_delta`、`move_pose`、`home` 和 `set_gripper`。命名段通过 `recall`、`tune_segment`、`execute_segment` 选择参考轨迹并执行。模型可以跳过或重复命名段，原始动作无需匹配阶段。`completed` 记录过去的结果，当前姿态要看测量。
5. **决定何时再看图。** 一个 Cell 可以连续发起多段运动。[Bridge](../examples/hei_rebot/backend.py)在物理步推进后清除旧图缓存。模型在 Cell 返回后的下一轮才能看到新图。正常情况下 `prior` 仅摘要上一轮最后一次调用，不能据此重建整轮动作。需要逐项核对时查看调用账本。
6. **决定何时结束。** 松爪后可以继续行动，也可以根据最新观测和可用的 `last_500ms` 决定结束。模型可提前调用 `finish`，框架登记声明并结束本轮任务，独立评分按实际状态判断。提前报成功并不保证通过验收。
7. **保存分歧与经验。** `report.json` 中的 `claim` 是模型声明，`physical_success` 是独立验收，`claim_matches_physics` 记录两者是否一致。只有声明成功且物理验收通过，`success` 才为真。完整请求和原始回复分别保存在 `requests.jsonl` 和 `responses.jsonl`，对照 `turns.json` 与 `events.json` 能看到模型写了什么、哪些运动实际发生。推理服务失败会保存诊断并抛出异常，不会更换策略或降级已存经验。

**另外三个互斥选项**分别为 `--teacher-data`、`--script` 和 `--cells path.json`。只有第一个会把现场图像与任务信息发给 GPT-6.3-Astra 采集教师轨迹，原始回复存放在 `astra/`。后两个离线运行，分别用于固定脚本对照和给定 Python 字符串列表回放。单瓶任务入口不启动训练。

### 在线框架保留哪些限制

在线补货撤销 A1、A2 两项流程拦截，模型自行决定动作顺序、是否重做和何时提交结果。A3 不再在两次纠偏后强停，A4 不再强制每轮只动一次，A5 不再把原始动作锁在某个阶段，A6 不再限制整轮模型请求数或累计物理步数。纠偏次数只供观察与分析。

框架不根据仿真碰撞、失持或松手条件拦截模型动作。底层驱动自身的约束、单个 Cell 的解释器限制和独立评分仍保留。环境如果返回失败信号，[在线循环](../examples/hei_rebot/restocking/online.py)仍会退出。仿真等待模型时暂停，重复请求可能持续消耗推理时间而没有物理进展。

[旧版 A4 两组重复请求的逐轮复核](../../_assets/runs/hei-restock-cases-20261217-674365/loop-details.md)保留了原始代码和拒绝反馈。当时提前声明会收到 `unverified_finish`，放手规划可能收到 `release_requires_support`。两组均由人工中断，不能据此推断新框架的恢复能力。

### 取消前置顺序和整轮上限之前的本机 Qwen 仿真记录

2026-12-17 在同一目标货位，使用本地 Qwen3.8-27B-FP8、MTP-3、关闭 thinking、无适配器。每轮提供三张 RGB 和仿真测量。无示范、无跨轮经验文件、无抓取辅助。当时的版本跑了两个完整回合。表中给出末帧水平误差，模型总结里的最大误差取自整个末窗。

| 条件 | 请求数 | 仿真步数 | 插入误差 | 放稳后水平误差 | 末窗峰值 mm/s、rad/s | 模型声明与物理验收 |
|---|---:|---:|---:|---:|---:|---|
| [无偏差](../../_assets/runs/hei-llm-restock-20261217-518903/default-checked/report.json) | 17 | 15,299 | 2.490 mm | 1.438 mm | 8.839、0.07872 | 一致，成功 |
| [深度偏差 +18 mm](../../_assets/runs/hei-llm-restock-20261217-518903/bias18-checked/report.json) | 19 | 15,665 | 15.491 → 0.652 mm | 0.858 mm | 8.839、0.07870 | 一致，成功 |

[偏差回合逐轮代码](../../_assets/runs/hei-llm-restock-20261217-518903/bias18-checked/turns.json)与[物理执行记录](../../_assets/runs/hei-llm-restock-20261217-518903/bias18-checked/events.json)给出了每次判断和真实运动的区别。

| 第几轮 | 模型提交 | 执行端实际发生的事 |
|---|---|---|
| 5、6 | 还没完成瓶颈对准就要求下降 | 两次预检都拒绝，仿真时间不变。第 7 轮模型选择 `approach` |
| 14 | 按默认参考插入 | 目标 X 为 535 mm，测量约为 550.49 mm。首次插入偏差超出下降条件，已用纠偏为 0 |
| 15 | 仍提交原终点 | 预检返回 `unchanged_endpoint`，已用纠偏仍为 0 |
| 16 | 模型自行给出总偏移 `[-0.01549, -0.00002, 0]` 米 | 保持原有夹持，在同一场景修正。插入水平误差降至 0.652 mm，已用纠偏为 1 |
| 17、18 | 下放、松爪并上撤 | 运动库执行固定等待，收集末尾 250 个样本 |
| 19 | 根据新画面和末窗测量声明成功 | 只记录声明。独立物理验收五项通过，末帧水平误差 0.858 mm |

两轮末尾 250 个采样均持续接触层板、脱离两指。无偏差回合最大抬升 506.0 mm，仿真内耗时 30.598 秒。两个回合分别累计等待模型约 114 和 135 秒，含本地服务排队时间。等待期间仿真暂停，不能用仿真时间估算真机执行时长。

### 调试中为什么保留独立评分

早期[无偏差](../../_assets/runs/hei-llm-restock-20261217-518903/default-v3/report.json)与[偏差回合](../../_assets/runs/hei-llm-restock-20261217-518903/bias18-v3/report.json)各执行了 17 和 18 轮，均通过。其中偏差回合用 −15 mm 的单轴调整将插入误差降至 0.163 mm，末帧误差为 1.337 mm。此时的重试字段仍有计数歧义。

[重试计数修正后的回合](../../_assets/runs/hei-llm-restock-20261217-518903/bias18-final/report.json)说明为什么需要单独评测。Qwen 重发了原终点，旧版本在没有位移时推进了 1 个物理步。模型下一次给水平插入附加了 Z 偏移，规划被拒绝。随后它提交了有效的 −15 mm 水平修正。松爪后瓶子位置误差仅 1.349 mm，但速度峰值为 13.051 mm/s 和 0.11580 rad/s，两项都超限。模型声明成功，独立评分拒绝。不能把失败归因于这单独 1 步，样本量不足以判断原因。

针对这次误判，把松爪后的观察单独交给 Qwen，要求它在总结中逐项比较两项速度与上限。用同一批已存图像和测量[重测终局](../../_assets/runs/hei-llm-restock-20261217-518903/observation-check.jsonl)，它对超速样本给出 `stuck`，对稳定样本给出 `success`。这两次是静态复核，没有重新驱动机器人。

**已见的失败也保留在[本机记录](../../_assets/runs/hei-llm-restock-20261217-518903/verification.json)中。** 初版提示下模型尝试调用不存在的 `robo.settle()`，没有产生运动。下一版在无偏差任务中反复要求横移，直到第 24 轮才完成判断。偏差任务中模型曾沿错误方向调整 +10 mm，误差扩大到 25.343 mm，并因重试计数歧义过早声明放弃。当前输入只在代码异常时带回出错片段，同时区分首次未达标和后续修正。这些场景用于调试，不能据此估计泛化成功率。模型总结也可能把可乐说成纸箱，实际对象身份要查 `report.json` 的 `object` 和接触记录。

### 旧版脚本对照的启动条件

[RestockStation](../examples/hei_rebot/restocking/station.py#L47) 创建带移动底盘的稀疏货架场景。上层板调到 1.31 m，为中层操作留出空间。主机从箱内商品中按初始 XY 距离选出最近的一件，检查它确实是可乐。本次对象为 `hei_object_stock_cola_7`，初始参考点约为 `(−7.6, −533.3, 121.0) mm`，目标货位中心为 `(535, 130) mm`。

后面会看到三类高度。**升降平台目标**以机器人自身零点为基准，可以为负。**TCP** 是手指之间用于规划的抓取中心。**瓶子 Z** 是商品刚体参考点的世界高度。升降指令、夹爪位置和瓶子位置需要分开看，三者的差值能帮助发现跟踪偏差和滑移。

<a id="cell"></a>

## 2. 一个 Cell 怎样变成真实的仿真动作

一次任务尝试称为一个 **Episode**。从场景初始化到终局打分，瓶子和机器人一直留在同一份仿真状态里。以本次脚本对照为例，可以从四种计数理解它。

| 计数对象 | 本次数量 | 含义 |
|---|---:|---|
| Python Cell | 15 | 前 14 个分别处理一个阶段，最后一个提交完成声明。模型调用次数为 0 |
| ARI 调用 | 43 | 14 次查询、14 次规划、14 次执行、1 次 `finish` |
| 运动阶段 | 14 | 某个阶段可包含多个小动作。例如 `release` 包含张开、撤离、等待 |
| 物理步 | 15,299 | 每步 0.002 秒，只有真正推进仿真的动作才增加步数 |

旧版脚本对照每个阶段最多两次纠偏。以下表格和代码保留当时的离线行为，当前在线策略可以在同一个 Cell 内执行多次运动。

### 谁写代码，谁检查，谁执行

1. **策略提供代码。** 在线默认由 Qwen 看图后返回 Python。[脚本对照](../examples/hei_rebot/restock.py)按阶段生成短程序，`--cells` 则从 JSON 字符串列表读取。这两种离线模式直接调用 `Agent.execute()`。
2. **解释器检查代码。** [Cells](../examples/hei_rebot/cells.py#L160)允许变量、字典、四则运算、条件和有界循环。同一 Episode 的局部变量可以跨 Cell 保留。每个 Cell 最多 4096 字节、32 次已注册的具名调用。解释器拒绝任意导入或直接读写仿真对象。
3. **Bridge 分发调用。** [Bridge](../examples/hei_rebot/backend.py#L11)按当前设备能力注册工具，[RPent 工具层](../examples/hei_rebot/ari/dispatch.py#L26)校验参数并调度，PyRUA-Lean 记录每次调用及步数。实际发生运动后，之前缓存的相机快照和局部放大图失效。
4. **Station 决定能否运动。** 它检查阶段、接触、速度和路径，用一个计划编号绑定本次轨迹。执行中持续检查接触和碰撞，段末检查目标是否真的达到，再把结果交回 Python。`robo.state()["restock"]` 可查离线当前阶段和重试次数。

### 跟一次具体调用走，以第 12 段插入为例

下面是本次第 12 个 Cell 的正常路径节选。失败分支见第 5 节。

```python
h = robo.recall(segment="insert")
p = robo.tune_segment(
    segment="insert",
    reference="script",
    speed_scale=h["speed_scale"],
    offset_xyz=h["offset_xyz"]
)
if p["status"] == "ready":
    r = robo.execute_segment(plan_id=p["plan_id"])
```

| 顺序 | 这一层做什么 | 本次实测结果 |
|---|---|---|
| 1. `recall` | 查本轮开始时选定的参数，查询本身不驱动机器人 | 没有匹配经验，速度倍率 1.0，偏移 `[0, 0, 0]`，参考源为 `script` |
| 2. `tune_segment` | 从当前位置生成轨迹，检查当前阶段、双指接触、运动范围、速度、关节限位、货架间隙 | 返回 `ready`，计划编号 12，预计 980 步。规划占用 0 个物理步 |
| 3. `execute_segment` | 消耗一次性计划，移动底盘，持续检测夹持。完成时检查瓶子 XY 距离 | 实际执行 980 步，即 1.960 秒。瓶子距离目标 2.490 mm，小于 14 mm，允许下一步下降 |
| 4. 回到 Cell | 解释器将回执写入 `r`，Agent 把代码和调用结果加入历史 | `verified=true`、`allowed_next="lower"`。此时 `supported=false`，仍不能松爪 |

重新规划或发生运动后，旧计划就不能再用。`plan_id` 表示准许执行的轨迹，`receipt_id` 表示已经发生的执行记录。判断成功要看回执和物理结果，单看 `ready` 不够。

[规划和执行](../examples/hei_rebot/restocking/station.py#L162) · [路径预检](../examples/hei_rebot/restocking/motion.py#L213) · [本轮代码与回执](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/default/turns.json)

<a id="steps"></a>

## 3. 14 段运动实测时间表

时间从本轮仿真开始计算。每行对应一次 `execute_segment`。读表时先看机器人改变了什么，再看什么证据允许它进入下一段。列出的动作参数来自[轨迹生成器](../examples/hei_rebot/restocking/motion.py#L130)，判断条件来自[阶段验证器](../examples/hei_rebot/restocking/station.py#L298)，数值来自[逐段记录](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/default/events.json)。

### 3.1 把左臂送到瓶颈上方

| 步骤 | 起止时间（秒） | 物理步数 | 实际动作 | 继续执行的依据 |
|---|---:|---:|---|---|
| 01 `settle` | 0.000–0.300 | 150 | 保持初始姿态，给箱内商品时间落到支撑面 | 固定等待完成且未触发碰撞错误。此段没有单独的静止速度判据 |
| 02 `base_x` | 0.300–1.992 | 846 | 沿世界 X 轴移动底盘，让瓶子位于底盘前方 500 mm | 底盘 X 目标与初始瓶位推算值相差不超过 1 mm |
| 03 `base_y` | 1.992–4.538 | 1,273 | 横移底盘，让瓶子位于底盘左侧 230 mm | Y 目标偏差不超过 1 mm，为左臂提供合适的工作位置 |
| 04 `ready` | 4.538–6.938 | 1,200 | 升降平台从零位到 −480 mm | 平台指令目标进入 1 mm 允许范围 |
| 05 `approach` | 6.938–9.964 | 1,513 | 张开夹爪，逆运动学求出左臂六个关节目标，抓取中心朝下，移动到瓶子初始 XY、世界高度 419 mm | TCP 位置误差不超过 2 mm，姿态误差不超过 0.01 rad |

这里的底盘运动按指定位置和速度推进。`approach` 使用[逆运动学求解器](../examples/hei_rebot/robot/kinematics.py#L9)把目标末端位姿换算为关节角。阶段 02～04 检查的是底盘或升降目标，不能据此推断真机跟踪精度。

### 3.2 从接触瓶子到确认能带走

| 步骤 | 起止时间（秒） | 物理步数 | 实际动作 | 继续执行的依据 |
|---|---:|---:|---|---|
| 06 `descend` | 9.964–11.350 | 693 | 平台目标从 −480 降到 −637 mm，下降 393 步后再等 300 步，即 0.600 秒 | 升降目标误差不超过 1 mm。名义抓取高度为 419 − 157 = 262 mm |
| 07 `close` | 11.350–12.300 | 475 | 闭合 0.950 秒，瓶子仍在箱内。单侧齿条开度从约 36.00 mm 变为 16.41 mm | 两个指爪都接触目标瓶，准许试提。这里还没有证明瓶子能随夹爪上升 |
| 08 `test_lift` | 12.300–14.718 | 1,209 | 平滑抬到 −407 mm 指令位置，最后保持 0.500 秒 | 双指仍接触，瓶子相对初始参考点抬高 222.57 mm，超过 200 mm 要求 |
| 09 `clear` | 14.718–17.078 | 1,180 | 继续抬升至 −124 mm 指令位置，给后续横移留空间 | 瓶子参考点 Z 达 626.28 mm，满足至少 625 mm 的要求，双指仍接触 |

**第 06 段是控制方式的分界。** 从下降开始，手臂和升降平台改由 MuJoCo 的关节执行器跟踪目标，负载和接触会影响实际运动。底盘仍按给定轨迹推进。指爪始终受电机和接触动力学驱动，瓶子保持自由刚体状态。[切换位置](../examples/hei_rebot/restocking/motion.py#L258) · [控制实现](../examples/hei_rebot/evaluation/probe.py#L26)

每个 2 ms 物理步内，控制器读取指爪位置和速度，用 DM4310 近似模型计算限速后的目标速度、电流和输出扭矩，再把扭矩换算成两侧齿条方向相反的驱动力。MuJoCo 计算瓶子受到的接触力和运动。系统记录接触点、法向力、切向力和相对滑动速度。电机参数仍需真机标定，`opening_m` 表示单侧齿条行程，不能直接当作两指之间的净距离。

从 `test_lift` 到 `lower`，每段结束都要求双指接触且瓶子抬升至少 200 mm。运动中若连续 6 个物理步完全失去接触，即 12 ms，就触发 `lost_contact`。本次这六段共有 **7,524 步**，每步均记录双指接触。接触点滑动速度已写入日志，当前停止条件仍以接触丢失、段末高度等为主。

[夹爪控制](../examples/hei_rebot/robot/gripper.py#L66) · [每步监测](../examples/hei_rebot/restocking/physics.py#L87) · [接触记录](../examples/hei_rebot/evaluation/contacts.py#L23)

### 3.3 把瓶子送进货位，交给层板承重

| 步骤 | 起止时间（秒） | 物理步数 | 实际动作 | 继续执行的依据 |
|---|---:|---:|---|---|
| 10 `clear_carton` | 17.078–22.606 | 2,764 | 保持夹持，底盘沿 Y 横移，让瓶子离开补货箱并对准货道 | 瓶子 Y 达 130.12 mm，距目标 Y 约 0.12 mm，允许偏差 14 mm |
| 11 `align` | 22.606–25.170 | 1,282 | 底盘沿 X 向货架前方靠近，为插入留出直线路径 | 瓶子 X 达 297.34 mm，与预备点 300 mm 相差约 2.66 mm，允许偏差 14 mm |
| 12 `insert` | 25.170–27.130 | 980 | 继续移动底盘，把瓶子送到货位上方 | 瓶子 XY 约为 (532.51, 130.02) mm，误差 2.490 mm，进入 14 mm 范围 |
| 13 `lower` | 27.130–27.348 | 109 | 平台目标从 −124 降到 −150 mm，让瓶底接触中层货架 | 层板支撑出现，双指仍接触，XY 误差 1.194 mm，Z 为 613.64 mm，姿态符合释放条件 |
| 14 `release` | 27.348–30.598 | 1,625 | 张开夹爪，上撤，等瓶子自行稳定 | 末段 250 个采样全部通过，`allowed_next="done"` |

搬运时主要由底盘负责水平移动，升降平台负责垂直移动。这里的 `align` 通过只说明到达货架前方，`insert` 通过只说明水平对准，`lower` 通过才表示瓶子已经有支撑。三者分别决定接下来能否插入、下降和松爪。

<a id="score"></a>

## 4. 瓶子放下后，为什么还要再等 3.25 秒

`lower` 结束时，机器人和层板可能同时承担瓶子的重量。手还夹着瓶子时，即使瓶子完全不动，也无法判断撤手后能否站稳。

**松爪前**，[释放检查](../examples/hei_rebot/restocking/station.py#L152)要求两指仍接触目标、目标接触指定层板、水平误差不超过 14 mm、瓶子参考点 Z 在 612 ± 12 mm 内、瓶子自身竖轴与世界竖轴的点积大于 0.98。任一条件不满足都不能直接张开。

**松爪后**，执行器连续完成以下三个动作，期间不再请求下一个 Cell。

| 仿真时间（秒） | 步数 | 行为 |
|---|---:|---|
| 27.348–27.798 | 225 | 原地张开夹爪，归一化开度目标为 0.9 |
| 27.798–28.098 | 150 | 保持张开，升降目标从 −150 mm 上撤至 −90 mm |
| 28.098–30.598 | 1,250 | 继续推进物理仿真 2.5 秒，保留最后 250 个采样，即末尾 0.5 秒 |

[终局评分](../examples/hei_rebot/restocking/physics.py#L133)检查整个末尾窗口。四项布尔条件必须在 250 个采样上始终成立，两个速度用窗口内的**最大值**判断。只看最后一帧会漏掉瓶子晃动的过程。

| 检查 | 判据 | 脚本对照实测 |
|---|---|---|
| `supported` | 瓶子持续接触指定中层板 | 250/250 通过 |
| `released` | 两个指爪都已离开瓶子 | 250/250 通过 |
| `upright` | 竖轴点积大于 0.98 | 250/250 通过 |
| `in_slot` | 瓶子与货位中心的 XY 距离小于 35 mm | 250/250 通过，最后一帧误差 1.438 mm |
| `stable` | 线速度峰值低于 10 mm/s，且角速度峰值低于 0.10 rad/s | 8.839 mm/s 与 0.07872 rad/s，均通过 |

**为什么有 14 mm 和 35 mm 两个距离？** 14 mm 用在夹持过程中，决定是否可下降、可松爪。35 mm 用在松爪撤离后，决定失去夹爪约束的瓶子是否一直留在目标货位。

最后，第 15 个 Cell 才调用 `robo.finish(status="success", summary="Shelf placement verified.")`。这次调用消耗 0 个物理步。若提前声明成功，Station 返回 `unverified_finish`。[Agent.success](../examples/hei_rebot/agent.py#L113) 同时要求策略声明成功、Station 到达 `done` 且物理验收通过。

<a id="recovery"></a>

## 5. 偏了怎么办，跟踪一次真实纠偏

第二次运行保留同一货位，在插入规划时给货架深度额外加上 **18 mm**。验收端仍按原始货位计算距离。机器人没有回到初始位，也没有重新抓取。

| 顺序 | 执行过程 | 观测与下一步 |
|---|---|---|
| 1 | 第 12 个 Cell 查询默认参数，执行计划 12，耗时 1,055 步 | 实际 XY 偏差 15.491 mm，超过 14 mm。仍有双指接触，保持 `insert` 阶段 |
| 2 | Station 用目标 XY 减去瓶子当前 XY，按毫米取整 | 返回 `needs_recovery`、`misaligned` 和修正量 `[−0.015, 0, 0]` 米 |
| 3 | 同一 Cell 把修正量加到原来的总偏移，申请新计划 13 | 从当前姿态补走剩余距离，282 步，0.564 秒 |
| 4 | 执行器再次验证 | 插入误差降至 0.163 mm，允许 `lower`，之后正常释放并放稳，最终误差 1.337 mm |

**为什么给了 18 mm 偏差，只修正 15 mm？** 18 mm 是人为加在规划目标上的误差。夹爪与瓶子之间存在相对位置变化，实际测得的偏差是 15.491 mm。代码按实测偏差取整。本次修正发生在放下之前，0.163 mm 和松爪后测得的 1.337 mm 属于不同时间点。

下面是[内置策略](../examples/hei_rebot/restock.py#L27)针对 `misaligned` 的分支，保留实际参数，调整了排版。其中 `h` 是最初读出的建议，`r` 是第一次执行的回执。

```python
if r["reason"] == "misaligned":
    v = h["offset_xyz"]
    d = r["correction_xyz"]
    p = robo.tune_segment(
        segment="insert", reference="script",
        offset_xyz=[v[0] + d[0], v[1] + d[1], 0]
    )
    if p["status"] == "ready":
        r = robo.execute_segment(plan_id=p["plan_id"])
```

在[这次 Cell 记录](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/bias18/turns.json)里，第一次执行是第 3 次调用，重新规划与执行是第 4、5 次调用。这解释了为什么本轮仍然是 15 个 Cell，却有 15 次运动执行和 45 次 ARI 调用。

### 脚本对照中，失败时谁来决定下一步

| 反馈 | 系统做了什么 | 脚本对照的选择 |
|---|---|---|
| `rejected` | 规划预检未过，例如超速、越界、阶段错误。未移动 | 首次规划被拒时声明 `stuck` |
| `needs_recovery / misaligned` | 保留现场，给出位置修正量 | 调整插入总偏移，重新规划一次 |
| `uncertain / support_unknown` | 尚未确认货架支撑，保持夹持 | 在原 Z 偏移上再降低 3 mm，重新规划一次 |
| `needs_recovery / empty_grip` | 抓空但瓶子还在箱内，Station 允许受限地重新张开并返回准备阶段 | 脚本没有写重抓分支，未验证就声明 `stuck` |
| `execution_failed / lost_contact` | 运动中持续失去接触，锁定本轮失败，记录已执行步数 | 当前 Cell 中断，停止后续动作 |
| `execution_failed / shelf_verification_failed` | 松爪后五项检查至少一项失败 | 结束本轮，查看 `checks` 和 `tail_peak` |

旧版离线 Station 允许每段最多两次修正，脚本 Cell 只为插入、下降各写了一次重试。离线阶段与剩余纠偏次数通过 `state()` 查看，验证由 `execute_segment()` 自动完成，重试由 Python 分支控制。物理补货没有额外的 `progress()`、`verify_segment()` 或 `recover()` 调用。

<a id="memory"></a>

## 6. 下一轮能复用什么

### 6.1 示范提供一条运动路径

只有 `clear_carton`、`align`、`insert`、`lower` 四段允许使用示范。脚本对照用 `script` 生成参考路径，成功后把无需纠偏的可复用段写入 `segments.json`。传入 `--demo` 时，脚本对文件中有记录的阶段改用 `demo`，在线模型可以自行决定是否采用。抓取、试提和松爪仍由各自的脚本生成。

每段保存相对时间 `times[N]`、抓取中心位姿 `poses[N,7]`、货位参考坐标系 `anchor[7]` 和归一化夹爪指令 `gripper[N]`。位姿由 XYZ 米坐标和 XYZW 单位四元数组成。`attempts.json` 保留实际测得的路径，`segments.json` 保存根据底盘或升降指令重建的参考路径，避免把接触引起的指爪变形重复加到下一次运动中。

[STT 分段迁移](../examples/hei_rebot/stt.py#L50)先求每个示范点相对原货位的位置，再套用当前货位的坐标系和局部偏移，从当前实测姿态接入，按物理时钟重新采样。搬运段允许调整 XY，下降段只允许调整 Z，各轴最多 30 mm，速度倍率为 0.5～1.2，还要通过实际速度限制。当前补货执行器拒绝在这四段里改变夹爪指令或旋转手腕。

**本次实际复用**把目标 Y 从 130 mm 改到 134 mm，并加载默认任务导出的示范。[执行记录](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/demo134/events.json)里四段均为 `reference="demo"`。整个 Episode 没有重试，最后误差 1.448 mm，放稳通过。

### 6.2 数值经验提供某一段的参数建议

[RestockMemory](../examples/hei_rebot/restock_memory.py#L120)保存速度倍率与位置偏移。它在每次启动时选定快照，检查任务、夹爪、商品、脚本或示范版本、感知条件、标定偏差及仿真设置是否一致。它不会修改模型权重。若不传 `--memory`，默认示例也会写本轮诊断日志，但不自动把建议带到下一次启动。

1. 在开发模式下，同一阶段确有一次 `needs_recovery`，随后换参数执行并通过，整轮也成功，修正才有资格成为 `trial` 候选。
2. 另一个初始状态实际使用这一候选，相关执行和整轮都通过，才晋升为 `active`。只读评估只能使用已启用的版本。
3. 如果开发回合使用该参数后未通过验证，系统将其标记为 `disabled`。这条规则偏保守，终局失败本身不能证明失败由这条参数引起。

本次真实经过是 **候选 → 复验失败 → 停用**。带偏差的 130 mm 货位产生了 `insert` 的 −15 mm 修正。换到 134 mm 货位后，程序确实用了 `v1`，插入通过，但释放后速度超标。随后在 142 mm 货位执行只读评估，`recall` 返回 `default`，再次现场纠偏。此次没有启用新经验。

### 6.3 五条记录怎样对照

下表的 XY 误差均在撤手后计算。后两列速度均为末尾 0.5 秒峰值，限值分别为 10 mm/s 和 0.10 rad/s。点击运行名称可打开工作区原始结果。

| 运行 | 货位 Y / 深度偏差（mm） | 实际路径 | 最终 XY 误差（mm） | 线速度（mm/s） | 角速度（rad/s） | 结果 |
|---|---|---|---:|---:|---:|---|
| [default](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/default/report.json) | 130 / 0 | 内置脚本，未重试 | 1.438 | 8.839 | 0.07872 | 放稳 |
| [demo134](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/demo134/report.json) | 134 / 0 | 复用四段示范 | 1.448 | 8.844 | 0.07875 | 放稳 |
| [bias18](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/bias18/report.json) | 130 / +18 | 本轮纠偏一次，产生候选 | 1.337 | 8.319 | 0.07413 | 放稳 |
| [confirm134](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/confirm134/report.json) | 134 / +18 | 实际使用候选，未重试 | 1.564 | **15.216** | **0.13469** | 两项速度超标 |
| [frozen142](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/frozen142/report.json) | 142 / +18 | 候选已停用，现场纠偏一次 | 1.341 | **10.881** | 0.09669 | 线速度超标 |

五次运行用来解释不同分支，条件不同，无法据此估计随机任务的成功率。两次失败都通过支撑、脱手、直立和货位检查。仅看最终照片或坐标，很容易把它们判为成功。

**与先前试提滑脱记录的关系。** 本次工作区使用 `cola-cad-neck-262-v2`。与先前抬升约 111.64 mm 后失去接触的版本相比，当前名义抓取高度已从 239 mm 改到 262 mm，接近时夹爪全开，下降后多等待 0.6 秒，从下降开始由关节执行器跟踪，接触求解参数 `impratio` 设为 10。多项设置同时变更，本次复跑无法把改善归因于某一项。默认补货使用加速轨迹，与单独执行 `reach --driver-limits` 的测试条件不同。

[本轮经验变更](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/bias18/memory.json) · [候选实际使用与停用](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/confirm134/memory.json) · [只读回合的默认参数](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/frozen142/memory.json)

<a id="replay"></a>

## 7. 复现和读日志

在包含 `pear/`、`RPent/`、`PyRUA-Lean/` 和 `hei-rebot-lift/` 的工作区根目录操作，先按 [HEI 环境说明](../examples/hei_rebot/README.md#reproduce)准备 Python 3.11、MuJoCo 3.5.0 和 `PYTHONPATH`。每次运行要求新的输出目录。以下命令显式选择脚本对照，只启动 CPU 仿真，无需模型服务。

### 7.1 从零跑一瓶，再把示范移到相邻货位

```bash
mkdir -p _assets/runs
run_dir=$(mktemp -d "$PWD/_assets/runs/hei-walkthrough.XXXXXXXX")
uv run --no-project python -m examples.hei_rebot.restock --script \
  --out "$run_dir/default"

uv run --no-project python -m examples.hei_rebot.restock --script \
  --demo "$run_dir/default/segments.json" --slot-y-mm 134 \
  --out "$run_dir/demo134"
```

第一条任务成功导出 `segments.json` 后才能运行第二条。每条命令启动一个独立 Episode，不会在上一轮剩下的场景里继续。

### 7.2 在同一终端复现候选经验的建立、复验和只读评估

```bash
uv run --no-project python -m examples.hei_rebot.restock --script \
  --registration-mm 18 --slot-y-mm 130 \
  --memory "$run_dir/development.json" --develop --out "$run_dir/bias18"

uv run --no-project python -m examples.hei_rebot.restock --script \
  --registration-mm 18 --slot-y-mm 134 \
  --memory "$run_dir/development.json" --develop --out "$run_dir/confirm134"

uv run --no-project python -m examples.hei_rebot.restock --script \
  --registration-mm 18 --slot-y-mm 142 \
  --memory "$run_dir/development.json" --out "$run_dir/frozen142"
```

建议逐条执行。程序正常写出报告后，退出码 0 表示任务成功，1 表示任务未通过。本次最后两条都写出了报告并返回 1。最后一条省去 `--develop`，只读取可用参数，不修改共享经验文件。

### 7.3 从一份结果还原全过程

本次五组输出位于 `_assets/runs/hei-task-loop-20261217.fRisvX9F/`。下表链接依赖当前工作区目录，单独复制 Markdown 后仍可直接阅读正文中的时间表和回执数据。

| 想回答的问题 | 首先打开 | 重点看哪里 |
|---|---|---|
| 最后成功了吗 | [report.json](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/default/report.json) | `success`、`claim`、`stage`、`reason`、`checks`、`tail_peak` |
| 第几步开始出问题 | [events.json](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/bias18/events.json) | 找第一个 `verified=false`，查看同一阶段下一次执行的参数与位置 |
| 谁决定重试 | [turns.json](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/bias18/turns.json) | 对照该 Cell 的代码与 `feedback.call_results`，确认调用顺序 |
| 实际执行了多少步 | [ledger.json](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/default/ledger.json) | 按 `env_steps` 统计，和报告的 `steps` 核对。规划和声明不推进物理时间 |
| 夹爪移动时瓶子有没有跟上 | [trace.csv](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/default/trace.csv) | 每 10 步采样一次。对照升降目标 `lift`、商品位置 `obj_z`、单侧开度和接触指数量 |
| 瓶子和指爪在哪滑动 | `contacts.csv` | 每个接触点一行。`n*`、`t*` 为法向及切向力，`sx/sy/sz` 为切向相对速度 |
| 最后为何没放稳 | `controls.npz` | `verification` 的 250 行依次记录支撑、脱手、直立、在位、线速度和角速度。先查布尔列，再查峰值 |
| 这段动作能否再用 | `attempts.json`、`segments.json` | 前者保存测得的搬运路径，后者保存成功回合中未重试的参考段。`bias18` 的 `insert` 纠偏过，因此该段未导出 |
| 下次会读到什么经验 | [memory.json](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/confirm134/memory.json) 和 [development.json](../../_assets/runs/hei-task-loop-20261217.fRisvX9F/development.json) | 前者记录本轮实际采用的参数和状态变化，后者存放跨回合版本 |

**最快的排查顺序**是先看 `report.json` 确认终局，再到 `events.json` 找第一段异常，回到 `turns.json` 查看策略如何响应。只有当这三份记录还解释不了失败时，才需要逐步检查轨迹和接触力。
