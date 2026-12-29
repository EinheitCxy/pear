# HEI 单请求上下文容量

2026-12-29 · 本机 GPU 1 的 5599 服务已启用 24K

## 选择和限制

[Qwen3.8-27B 模型卡](https://huggingface.co/Qwen/Qwen3.8-27B)给出原生 262,144 token。所用 [AWQ 配置](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4/blob/main/config.json)的 `text_config.max_position_embeddings` 相同。模型卡另列通过 RoPE 扩展到 100 万的方案。本机未开启该扩展。

[服务端](../../../examples/so_arm/serve_qwen_mtp.py)、[客户端检查](../../../examples/hei_rebot/student.py)和 [SFT 预检](../../../examples/hei_rebot/training/sensor_sft.py)共用 24,576。输入包括所有相机画面、工具说明、历史和地图。默认预留 512 个回复 token，最多输入 24,064。可选 thinking 预留 5,120，最多输入 19,456。超长时报告差额，不剪裁图片和历史。原有显式参数和其他机器人的默认长度保留。

| 服务窗口 | 单条满长请求估算占用 | 预留块数 |
|---|---:|---:|
| 12,288 | 28 | 29 |
| **24,576** | **43** | **14** |
| 32,768 | 53 | 4 |

本机 vLLM 0.18.0、W4A16、MTP-3 和 3 GiB KV 下，按同一分配器的混合注意力分组核算共 57 块。每块按 800 个 token 的注意力页组织，另有线性注意力状态。表中只算缓存。服务同时把预填充批上限设为窗口长度，图像和中间计算缓冲也会占显存。24K 能覆盖本批请求，且比 32K 留出更多余量。32K 未做在线测试。

## 容量复核

从 9 份归档重建 340 条请求，包括 8 份研究归档的 268 条样本和另外一个失败回合的 72 轮。每轮先恢复当时的三路图片、公开读数与已有历史，再使用学生模板和本机多模态处理器计数。保留默认回复额度时，旧模板有 22 条超过 12,288，当前模板有 27 条。当前最长输入 13,323。24K 下预留 512 或 5,120 均能容纳全部 340 条。此计数不判断训练资格。

确认 5599 空闲后，用原权重、GPU、端口、MTP、GPU 利用率参数 0.70 及 3 GiB KV 重启，关闭 thinking、CPU offload 和睡眠。用 `/health` 核对配置，再通过 `/sample` 验证，未执行生成的代码。

| 输入 | 检查结果 |
|---|---|
| 旧窗口装不下的 27 条及两条短对照 | 29/29 正常停止，输入计数与离线一致，JSON 及 Python 语法可解析。27 条长请求耗时 9.80 至 16.20 秒，中位数 11.15 秒 |
| 三张图加测试文本，输入 24,064，预留 512 | HTTP 200，实际生成 96 个 token，用时 17.36 秒 |
| 同一输入多 1 个 token | HTTP 400，明确提示少 1 个 token |

边界与随后批次采样中，GPU 1 整卡最低空闲 9,874 MiB。采样包括其他作业，不能当作单进程精确峰值。没有测满 512 个生成 token 的极端负载、在线 thinking 模式或订单成功率。

本机结果在 `_assets/runs/hei-context-24k-20261229/` 下，包含 `before.json`、`after.json`、`result.json`、`requests.jsonl`、`boundary.jsonl` 和显存采样。旧容量分析记录在 `_assets/runs/hei-sft-20261228/arch_{finding_budget,context_pressure,kv_budget}.json`。原始数据和权重保留在 Git 外。
