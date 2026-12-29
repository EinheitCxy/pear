# HEI 单机补货的常驻 Nav2 与三层地图

2026-12-25 · 已确认受控仿真与三层地图 · [运行说明](../../../examples/hei_rebot/navigation/README.md) · [架构总览](../../../knowledge/hei_architecture.md#nav2)

## 决策

建议按 HEI 的控制接口接入原生 ROS 2 Navigation2。Nav2 管一次底盘目标的路径、跟踪和局部重规划。PEAR 管整机命令、地图数据来源、任务上下文及过程记录。Qwen 通过 Code as Policy 选站位、商品、抓法、恢复动作及何时结束。Astra 只在明确采集教师数据时使用同一套公开观测和 ARI。

首版范围为 **PEAR 接口、原生 Nav2 隔离集成和三层地图的受控仿真闭环**，对应文末第 1–4 项。先做不连接设备的测试，再接现有仿真可提供的传感器和控制接口。保持现有启动命令、双腕 RGB、前置 RGB-D、SAM 3.1、独立订单评分及旧轨迹可读。显式开启导航才启用新路径。不会改写 HEI 驱动、Nav2 上游、MuJoCo 场景或物理参数，不新增仿真任务保护、自动抓放、默认历史轨迹或自动重试整单。独立实地测绘与重定位、真机带电运行、增购传感器、启动教师或训练另行决定。

| 方案 | 收益与取舍 |
|---|---|
| **保留 HEI 主控，Nav2 常驻，近架保留精调** | 符合本轮最大程度复用现有接口的方向。增加一个明确的导航调用，需要验证速度来源切换和时间同步 |
| 所有移动都改为发送 Nav2 目标 | 入口更少。改变厘米级调整、原地转向和旧轨迹回放的含义。当前示例容差不适合这些动作 |
| 在 PEAR 内重写路径规划和避障 | 可以共用 Python 进程，但需长期维护地图、控制器、取消与恢复，不符合本轮复用目标 |

## 依据及边界

### 实际移动

复核 12 月 23 日纯 SAM 3.1 教师接管。按归档 `chain.recoveries()` 选择各路线最后一个前缀核验通过的日志，仅计已执行的教师回执。按轮号核对请求起点 tick 与回执终点减执行步数。排除了 Qwen 前缀、重复续跑和未执行请求。8 条路线来自 7 个断点，统计是历史动作分布，不能推断 Nav2 收益。

| 旧运行记录 | 结果 | 设计影响 |
|---|---:|---|
| 543 次教师执行中的移动 | 170 次，含 28 次纯旋转 | 保留精调，区分路径到达与请求位移 |
| 平移 ≤ 0.25 m 且转角绝对值 ≤ 0.25 rad | 85/170 | 已落在示例两项容差内。是否结束还取决于路径和目标检查器 |
| 平移位移误差 > 50 mm | 43/142 | 用请求与速度积分之差的平面范数。中位 14.87 mm，P90 138.26 mm。受阻、接触等原因待分解 |
| 首个运动为平移时，请求方向与前视地面朝向夹角大于 27.405° | 83/132 | 以仿真前视水平视场 54.81° 的一半作筛查。排除同一 Cell 前面已有运动的 10 次平移。不是遮挡率或碰撞原因 |
| 观测中底边中心射线与地面的水平交距 | 中位 0.681 m | 从相机投影点起算。升降、手臂及瓶子会改变可见范围，不能据此确定可通行区 |
| 前置相机的曝光高度 | 0.612–1.310 m，中位 1.017 m | 396/543 轮处于示例体素网格上界 0.80 m 或更高。原样套用该网格可能无法清除已移走的障碍 |
| 末窗稳定放置 | 0/8，合格 SFT 0 条 | 当前结论限于接口可行性。抓稳、带瓶到架、放稳分别统计 |

例如 `restart-active` 第 50 轮请求世界 Y 方向 550 mm，积分测到 Y 方向 2.26 mm、X 方向 −3.20 mm，状态仍为 `moved`。它只说明执行结束。导航到位应依据终态和停车后的新测量。逐条证据在工作区 `_assets/runs/hei-nav2-review-20261225/astra-moves.csv`，原始日志在 `_assets/runs/hei-astra-sam31-20261223-1440/`。

### 技术选型

| 组件 | 可复用能力 | 需要先证明的事 |
|---|---|---|
| Qwen3.8-27B AWQ、Astra、Code as Policy | 多视图、命名参数、公开回执和同一控制面 | LLM 的秒级回复与车端控制周期分离。Qwen 离线选对 18/18 种查询，只有 14/18 返回候选，不能推出抓稳率 |
| SAM 3.1、前置 RGB-D、双腕 RGB | 文字找物与当前帧米制定位 | 分割文本匹配不保证容量与 SKU。HEI 随附配置仅有 3 路 640×480 MJPG，深度、内参、时间与升降外参需另行接入 |
| DA3、空间记忆 | 离线几何候选与历史观测 | 24 对移动视图经理想平移基线校正，整帧 XYZ 中位误差 16.32 mm，瓶盖 P95 仍有 102.20 mm。先校尺、对齐实测控制点、验收地图，再发布 |
| Nav2、MPPI Omni | 原生目标、规划、障碍层、全向局部控制与生命周期 | 需要带时间戳的定位、运动期间连续更新的观测和可验证的底盘接口。车端运行开销待测 |
| CAD + RGB-D、HEI IK 与驱动 | 已知直立且底面定位可靠用 CAD，倾倒或不确定时用新 RGB-D。保留原候选的手臂、姿态、接触中点与工具目标 | 关节可达性与预抓几何无法证明带载稳定或撤手不碰层板。实际执行 IK 仍依赖仿真模型，真机要实测标定和跟踪 |
| 成功轨迹 SFT、后续 GRPO | 保留原始示范、独立验收和故障复盘 | 只导出整单放稳的教师段，单列其中掉瓶找瓶片段。按断点和场景隔离训练与评测。先验证 SFT，再评估有区分度的任务奖励和 GRPO |

研究参照包括 [Code as Policies](https://code-as-policies.github.io/)、[OK-Robot 的系统集成实验](https://arxiv.org/abs/2401.12202)、[SAM 3.1](https://ai.meta.com/blog/segment-anything-model-3/) 和 [DA3 尺度说明](https://github.com/ByteDance-Seed/Depth-Anything-3)。项目实测见 `_assets/runs/hei-explore-qwen-5jRiaVux-study/benchmark/{REPORT.md,exploration/REPORT.md}` 和 `_assets/runs/hei-astra-sam31-20261223-1440/RESULTS.md`。不同批次分别报告。

## 接入设计

### 一次导航的完整流程

1. 保留现有 `move_base(dx,dy,dyaw)` 的世界系增量语义和 `tracking`。为已启用导航的补货 Cell 只新增 `robo.navigate(x=..., y=..., yaw=...)`，目标为当前地图内 **底盘中心** 的米和弧度。保持命名参数，禁止把商品点当作底盘目标。模型根据当前地图摘要和实测新图决定站位。框架不依据距离自动换控制器。
2. 模型可见的 `sensors.navigation` 给出图名和修订、定位状态、当前底盘估计位姿、可观察的地标和局部通行信息、观测时刻及来源。商品与空位信息来自第三层。仅对通过标定的观测提供地图坐标。订单仅给货架范围，不泄露本局瓶子编号、行列、空位答案或模拟初始位姿。目标系绑定到该次观测的地图版本。
3. PEAR 提交原生 [NavigateToPose](https://api.nav2.org/actions/lyrical/navigatetopose.html)。对模型仍是一次同步调用。内部由 ROS 执行器独立处理 action 和反馈，PEAR 单线程持有仿真对象，推进观测、物理和评分。等待动作结果期间不能阻塞传感器、时钟或驱动。
4. 仅在该次导航持有底盘控制权时接受该来源的速度。结束、取消、超时、失去定位或进程断连后，撤销旧输出并请求停止。确认终态和实测静止后才移交底盘。若状态未知，记录故障，不假报已停止、重发旧目标或静默切到精调。臂、夹爪、升降沿用最近有效目标，未授权底盘速度归零。保留真机固有急停、看门狗与驱动保护。
5. `navigate` 返回 `status`（`reached/failed/canceled/unavailable`）、`reason`、`frame`、`target`、`measured`、`error`、`stopped` 和 `receipt_id`。误差为目标减停车后的估计，角差归一到最短角。缺失测量和不可知停车状态用 null。只有 action 成功、地图版本一致、定位新鲜、实测停车且误差达标才能返回 `reached`。目标拒绝、ROS 终态、错误码、反馈、取消时间及二次测量都留在原始记录。恢复次数和重规划次数分开，未测不填 0。
6. 到位后清除过期图像引用，重新测量货架、瓶子、层板与夹爪。是否精调、再次导航、换抓法或结束由模型选择。Nav2 只在一次目标内重规划，首版使用现成的 `navigate_w_replanning_time.xml`，不套用默认旋转和倒车恢复序列。

### 三层地图与定位

| 层 | 数据与所有权 | 更新、失效与下游 |
|---|---|---|
| L1 静态导航 | 经测量校准的 2D 占据栅格与公开货架地标。Nav2 Map Server、StaticLayer、InflationLayer | 每版具有唯一图名、分辨率、原点、坐标轴和可用区域。首个确定性测试用独立量测的小地图。冻结版本，换图清空旧目标与跨图引用 |
| L2 实时障碍 | 使用曝光时刻 TF，把前置光轴深度按 K 反投影为 PointCloud2。过滤机器人自身与地面，保留低矮物体。局部滚动地图用 VoxelLayer，必要的阻塞同步到全局代价图的动态层 | 运动中独立更新，不能等 Qwen 再拍。明确 marking、clearing、最大高度和有效范围。仅有效视线清除，遮挡、无效深度、过期观测不作空闲证据。持久障碍不能写死在 L1 |
| L3 三维操作语义 | PEAR 使用 SAM 3.1、深度、平面、实测关节与多视角观测。以局部货架为锚记录候选 SKU、支撑面、连续空位和不确定性，关联地图版本、货架层、相机、帧号、时间和来源 | 同层同坐标系内融合。当前占用推翻相交的旧空位，遮挡转未知，未受影响区保留历史来源。最新图证实空位后才作为当前空位报告。重定位后用原观测重投影或标记失效。历史仅供模型参考 |

L1、L2 共用原生 [Costmap](https://docs.nav2.org/rolling/configuration_and_development/first_time_robot_setup_guide/sensors/mapping_localization/)。[VoxelLayer](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/voxel/) 会把三维障碍投影到二维，无法区分货架各层的落点与手肘净空。L3 的空货位不能清掉 L2 的货架障碍。保留手臂、瓶子与货架的三维证据，由模型决定怎么接近。

**体素高度容易漏配。** [Lyrical 示例](https://github.com/ros-navigation/navigation2/blob/f59cf36c42b804cf53faa6233fb27ab0905c7f75/nav2_bringup/params/nav2_params.yaml#L265-L272)用 16 层 × 0.05 m，从地面起覆盖 [0, 0.80) m。[清除射线](https://github.com/ros-navigation/navigation2/blob/f59cf36c42b804cf53faa6233fb27ab0905c7f75/nav2_costmap_2d/plugins/voxel_layer.cpp#L300-L312)会在传感器原点越界时返回。只改 `max_obstacle_height` 不能扩大网格。建议先试 16 层 × 0.10 m 并核对全行程与低矮障碍。PointCloud2 保持正确的相机原点，分别给标障点和清除视线供数。地面点可提供无遮挡的清除射线，不能把地面标成墙。用同一纸箱的出现、搬走、遮挡和相机升降验证，统计残留格和错误清除。以上比例是对历史曝光的配置预检，Nav2 当时未运行。

12 条历史仿真路线中，移动后三视角空位 IoU 为 96.01%。第三帧突然补满，累积所有历史产生 230 列过期空位，12/12 路线误报。全量刷新能消除该组误报，却把只新增一瓶时的 IoU 从 94.42% 降到 71.42%。首版采用局部更新，按上述三种变化分别测。不得把旧实验成绩记在新方案上。

**定位需单独提供。** [Nav2 的坐标约定](https://docs.nav2.org/rolling/getting_started/navigation_concepts/state_estimation/)需要连续里程计及独立的全局定位。使用 `map → odom → base_footprint → base_link → lift_column_link → lift_carriage_link → front_camera_link → front_camera_optical_frame`，按实测关节更新 TF，每条边只有一个发布者。对外的机器人基准、速度和轮廓统一为 `base_footprint`。原 URDF 的 `base_link` 相对此基准绕 Z 转 −90°，平移约 (57.7, 31.9, −42.8) mm。相机随滑台运动，图像和定位须在曝光时刻关联。保持 [Frame](../../../examples/hei_rebot/perception/spatial.py) 的光轴 Z 和像素中心约定。

首版用已知测量起点与合成传感记录验证 ROS 接线，标记为受控测试。实际 HEI 评测只允许独立测绘地图及传感定位。没有有效地图或定位时 `navigate` 返回 `unavailable`。若只有前置深度，先实测视觉重定位。只有取得合格的平面扫描才配置 AMCL Omni。URDF 有 IMU 和雷达节点不代表已有数据流。现有仿真 `capture_sim_rgbd` 提供理想相机世界姿态，`sim.state()` 提供世界速度。理想模式单独标记，不允许从其绝对位姿反推真机等效定位。严禁把评测物体、场景网格或目标真值作为地图。

首版的受控集成用预先定义的起点、测试地图和独立给出的初始变换，之后只积分可读速度。地图用公开测绘的静态几何或测试场的显式平面图，拒绝把未知商场补成空地图。不从随机回合提取起点。未提供外部定位时只报告受控接线和短程漂移，不能作为随机商超自主定位业绩。这类数据不得进入 SFT。第 5 项正式任务对照需先有独立的定位来源。

### HEI 和 Nav2 的交接

- 以本机 `navigation2` 的 `origin/lyrical@f59cf36c4` 为首轮源码基准，保留当前 `main@b00086764` 工作树。[MPPI](https://docs.nav2.org/lyrical/configuration_and_development/configuration_guide/controller_plugins/mppi_controller/configuring_mppic/) 的 `mppi::OmniMotionModel`、`OmniConstraintCritic` 和 `MecanumCritic` 在该 Lyrical 快照均已登记。运行环境须再核对实际加载的插件与配置。当前 Rocky Linux 9.5 未发现系统 ROS 2 或本地 ROS 镜像，建议使用隔离的同版 ROS 容器，PEAR 保留原 Python 进程，走本机受限接口。不要混用主分支参数与不同版本的运行库。
- 尽量复用 [生命周期管理器](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/configuring_lifecycle_manager/)、Map Server、Planner Server、Controller Server、BT Navigator、Velocity Smoother 和原生 action。常驻指节点保持就绪，空闲无车速。先以二维规划器和能包住运输姿态的外接圆为全局基线，局部采用实测姿态轮廓。优先用参数和话题重映射，无自研路径搜索或 MPPI。导航运行时不把每帧速度变成一次 `move_base`。
- 全向模型同步设置横向采样、速度、加减速和反馈阈值。示例平滑器 Y 上下限为 0，控制器 Y 速度阈值 0.5 m/s，大于 PEAR 标称合成速度 0.30 m/s。使用 StoppedGoalChecker，按实测停车与可达误差设定容差，验证纯转与短程有效。轨迹评分和终选轨迹验证都使用完整轮廓。HEI 原版 URDF 在零关节角下，车体与四轮碰撞网格投影约 568 × 568 mm，最远点半径 338 mm。含双臂的零位最远点约 429 mm。示例圆半径 220 mm 太小。运行时从机器人模型、关节和携带物估计更新，零位外形不能代表全部姿态。
- 原生 `TwistStamped` 的前进、左移和转动为机身 SI 量。PEAR 中 [host_velocity](../../../examples/hei_rebot/robot/channels.py) 接受世界速度，机身量不可再按实际偏航旋转一次。HEI 标称主机值为 `(-vx,-vy,wz/(π/6))`。真实比例与方向待标定。`/odom` 位姿在 odom，twist 在底盘系。世界系 `move_base` 的实测增量保持原有定义。不能把硬件发送回执、模拟数据集命令或平滑后的目标当实测里程计。
- 每个 HEI 控制周期只允许一个完整命令写入者。复用 [complete_action](../../../examples/hei_rebot/robot/channels.py)，更新三个底盘字段并保持其余十五个目标。原驱动 `send_action` 对缺失臂通道填零。不要对同一台机器同时运行两套发送器。反馈要区分目标、下发与轮速反算，校验时间新鲜度。驱动读取异常可能被抑制，必须能识别旧读数。
- 以 [driver.py](../../../examples/hei_rebot/robot/driver.py) 为标称值，四轮顺序 RF/RR/LR/LF。合成平移 ≤ 0.30 m/s 且角速度 ≤ π/6 rad/s 时，峰值轮速上界为 `9 × √2 × 0.30 + 3 ≈ 6.82 rad/s`，低于 9 rad/s。轮加速度 8 rad/s² 在 30 Hz 下仅允许每周期变化约 0.267 rad/s。优先测加速度和持瓶制动。MPPI 代价项不能替代驱动约束。麦轮代价参数按各轴独立轮速极限标定，避免把日常限速错误设成轮速饱和点。
- 20 Hz 控制器以 0.05 s 为预测步长起测，HEI Host 上限 30 Hz。由唯一写入者按节拍采样最新有效速度，保留上游产生时间与会话编号。平滑器会更新时间戳，独立检查原始速度流与最终输出流。切换、重连与时间回跳都丢弃旧速度，禁止旧会话迟到命令。对实机，作业级控制与硬件安全独立，[Collision Monitor](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/collision_monitor/configuring_collision_monitor_node/)不能提供安全认证。
- 在仿真中统一 `/clock`、传感器、TF 和 ROS 动作时钟。复用 [observed_step](../../../examples/hei_rebot/restocking/motion.py) 更新每一步里程计和订单评分。模型推理暂停与连续计时模式分别记录。真实断联检测使用单调时钟，不能因仿真暂停给旧命令续期。跨 Episode 清理动态层、语义实例、TF 缓存和在途目标，静态地图按版本复用。
- 受控仿真的速度输入经当前航向转成世界速度，利用已有站点目标与速度通道。注意 [BaseDrive.command](../../../examples/hei_rebot/restocking/drive.py) 还会叠加位置误差反馈。速度模式的参考点要在每步对齐当前底盘测量，防止受阻后积累追赶位移。该读数只在底层执行器内使用。验证含延迟的 bus 模式中停车后没有残余运动。导航采集独立于模型帧缓存，不能悄悄替换模型引用的帧号。

## 交付与验收

| 顺序 | 验证 | 必须看见的证据 |
|---|---|---|
| 1. 接口 | 18 通道、不同偏航、平移加转向、缺测、重复与乱序、20/30 Hz 相位错位、控制权移交 | 无缺省关节归零、重复旋转、旧速度复活、双写或虚报到站。无目标时停车 |
| 2. 原生 ROS | 真正拉起 Lifecycle、地图、规划器、MPPI 和 action，验证前后左右、斜移、转向、绕行、堵塞、取消、重连、时钟停顿、TF 丢失 | 记录 action ID、终态、端点误差、停车距离、各段速度、时钟和首次故障。成功需有实测运动和新定位，模拟客户端测试单独列出 |
| 3. 三层地图 | 交换左右货架、高低层、遮挡、补满、清空、新增单瓶、同 SKU 多实例、升降及重定位 | 不跨图复用，不将未知当空闲，不以空位清除静态货架。按层分报漏检、误报、错层、变化延迟、空位 IoU 和可用率，防止全返未知伪通过 |
| 4. PEAR | 工具注册、`Bridge.STATEFUL_TOOLS`、视图失效、Cell 参数、上下文、教师学生提示、原始日志、回放与 SFT 校验 | 旧命令不引入 ROS 依赖。显式启用时缺依赖报错。回放按已记录速度和时钟，与重新规划分开。保留失败，不把导航成功当作订单成功 |
| 5. 后续任务对照 | 空载和持瓶组固定起点、终点、地图和速度边界，比较现有精调、Nav2 DWB 全向和 MPPI Omni。随机整单各组共用场景种子、商品订单和左右区，保留随机起点及区内空位选择，Qwen 自定站位和是否精调或导航 | 可达和不可达分报。记录停车误差、控制周期 P95、超时、CPU、碰撞、滑脱、持瓶到架、人工接管及全启动订单放稳率。整单是系统比较，不单独归因于控制器。按原末窗连续 0.5 秒标准独立评分 |

设计阶段已对 HEI 原有通道、驱动和轮组执行 25 项 CPU 测试，另对 5 种偏航 × 16 个平移方向 × 2 档速度 × 3 档角速度做了 480 组主机与四轮名义映射核对。首版的原生 ROS 与 CPU 分项实测见[受控验收记录](../../../examples/hei_rebot/navigation/README.md)。真机反馈和带瓶导航仍待验证。任何已知的双写、过期命令、静默坐标错误、旧空位复活或评分泄漏都阻止该版通过验收。
