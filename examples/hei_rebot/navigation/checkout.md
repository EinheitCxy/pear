# HEI 空车到柜前观察

[checkout.py](checkout.py) 保留了一条在移岛商店仿真中跑通过的观察流程。底盘通过非特权 ARI 发出一个 `robo.navigate` 目标，原生 Nav2 负责规划和控制。起点证据不足时允许原地补看。到站后从新曝光独立定位，核对钢面、两条边、柜体和可见空区。此流程只供空车仿真，未验证夹持、精靠、放置或真机控制。

## 输入

按[导航说明](README.md)准备 HEI 仿真、Nav2 及传感器测绘资产，并安装 SciPy。使用独立进程、空的输出目录和初始静止且空手的 RestockStation。两套地图必须在同一坐标系，模板均须 initial=null。reference 是当前场地的 RGB-D Survey 库，entry_reference 是仍适用于入口区域的独立测绘库。两库对同一张曝光定位。更换布局后需复核覆盖与入口有效性。

goal 是测绘得到的观察位字典，xy 为地图米制平面坐标，yaw 为弧度。steel_target 是测得的台面目标三维坐标列表，单位米。这里假定朝向与原店一致、台面约 0.9 米高，候选放置中心相对西南边缘偏移 0.11 和 0.21 米。禁止填入仿真世界真值。地图、商品、私有测片和原始运行日志均需由调用方管理。

在仿真启动决策、尚未推进首拍时调用以下代码。调用方负责物理审计与关闭仿真。

```python
from contextlib import closing
from examples.hei_rebot.navigation import checkout

nav = checkout.localize(
    sim, out, template=template, reference=reference,
    entry_template=entry_template, entry_reference=entry_reference,
)
with closing(nav.session):
    checkout.settle(sim, 0.6)
    checkout.crossing(sim, nav, out, print, goal=goal, steel_target=steel_target)
```

## 如何判断结果

- 查看 explore.jsonl。当前场地定位失败直接停。双解差超过 5 mm 或 5 mrad 即停。只有入口缺视图且存在足够近景冲突才允许尝试补看，并先检查两图和实时深度中的扫掠空间。最多补看两次。
- 查看 navigation.jsonl、ari.json 和 sources.json。核对目标、ARI 回执、ROS action、实际控制和停车。单进程采集器在调用期间临时记录 Nav2.exchange，逐帧存留用于生成点云的传感输入。aligned 只验证时钟序列。独验点云内容还需用标定与编码器重新投影。
- 异常应终止本次尝试并保留已生成文件。只有 crossing 正常返回且 observed_table 成立才记为观察成功。光学与轮计、目标的差值单列，不作为停靠注册。无机械臂动作。

原空车样例用 20.738 仿真秒行驶 4.087 米，净进 3.569 米。末拍有 9 个定位支持视图，距观察目标 12.32 mm。此处提取了控制和复测流程，改为调用方传入地图和目标，增加回执一致性检查，省去实验专用 ROS 旁录和全场评分。提取版复核了原样例三帧、到站几何与 617 次通信。复查可运行 `python -m unittest discover -s tests/examples -p test_hei_checkout_on_cpu.py`，单元测试不启动 ROS。
