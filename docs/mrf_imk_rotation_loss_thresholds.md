# 普通 MRF IMK 节点转角损失阈值推导

本文档说明普通钢框架（`mrf`）在 `model_variant="imk"` 时，如何把 FEMA P-58 内置钢梁柱节点的层间位移角需求转换为 IMK 梁端节点转角需求。该转换只用于损失分析；IDA 阶段始终记录 8 个 IMK 梁端铰峰值转角 EDP。

## FEMA 源构件

普通 MRF 原先使用 FEMA P-58 内置钢梁柱节点构件：

| 源构件 ID | 含义 | 原需求类型 | 原阈值 |
| --- | --- | --- | --- |
| `B.10.35.021` | Post-Northridge welded steel moment connection, beam one side | Peak Interstory Drift Ratio | 0.03, 0.04, 0.05 |
| `B.10.35.031` | Post-Northridge welded steel moment connection, beams both sides | Peak Interstory Drift Ratio | 0.03, 0.04, 0.05 |

两类源构件的 fragility 均为对数正态分布，DS1--DS3 的中值分别为 0.03、0.04、0.05，对数标准差均为 0.30。维修费用和维修工期继续直接克隆 FEMA P-58 consequence repair 数据，不把带数量区间的后果函数简化为单一均值。

## 转角阈值标定

FEMA P-58 钢梁柱节点构件使用峰值层间位移角（PID）作为损伤需求，而本项目普通 MRF 的 IMK 损失模型使用梁端集中塑性铰转角作为需求。两者不再直接做 $\theta_{\mathrm{IMK}}\approx\gamma$ 的小转角等同，而是通过普通 MRF IMK 模型的正向单调静力推覆进行标定。

标定过程由 `workflow.run_pushover_stage(config)` 自动执行，输出：

- `results/mrf_imk_rotation_pushover_calibration.csv`：逐步记录各层 PID 与 5 个物理 IMK 节点转角。
- `results/mrf_imk_rotation_loss_thresholds.csv`：最终写入 pelicun 自定义 fragility 的转角阈值。

对第 $s$ 层，推覆过程中仍按

$\gamma_s = \dfrac{u_s-u_{s-1}}{h_s}$

计算层间位移角；同时直接从 OpenSees 零长度 IMK 铰读取第 3 自由度 deformation 作为梁端转角。内部节点 `PRA2_PRA3`、`PRA4_PRA5` 和 `PRA6_PRA7` 的转角需求取相邻两侧梁端铰逐层最大绝对值。

对 FEMA 源 PID 阈值 $\gamma_{DS}\in\{0.03,0.04,0.05\}$，程序在每层推覆曲线上查找首次达到该 PID 的步，并线性插值得到对应节点转角 $\theta_{j,s,DS}$。由于 pelicun 中同一位置化构件 ID 当前不再按楼层拆分 fragility，最终采用各楼层转角样本的中位数作为该物理节点位置的阈值：

$\theta_{j,DS}=\mathrm{median}_s\left(\theta_{j,s,DS}\right)$

当前默认配置下，静力推覆标定得到的转角阈值如下：

| 损失 EDP | DS1 (rad) | DS2 (rad) | DS3 (rad) |
| --- | ---: | ---: | ---: |
| `PRA1` | 0.003658 | 0.008235 | 0.020367 |
| `PRA2_PRA3` | 0.008503 | 0.017249 | 0.031639 |
| `PRA4_PRA5` | 0.011088 | 0.020656 | 0.035023 |
| `PRA6_PRA7` | 0.011331 | 0.020714 | 0.035046 |
| `PRA8` | 0.003774 | 0.008326 | 0.020379 |

对数标准差继续取 FEMA 源构件的 0.30；维修费用和维修工期继续克隆 FEMA P-58 consequence repair 数据。

## 8 个铰 EDP 与 5 个物理节点

IDA 记录 4 跨梁左右端共 8 个 IMK 梁端铰转角：

| EDP | 位置 |
| --- | --- |
| `PRA1`, `PRA2` | 第 1 跨左、右端 |
| `PRA3`, `PRA4` | 第 2 跨左、右端 |
| `PRA5`, `PRA6` | 第 3 跨左、右端 |
| `PRA7`, `PRA8` | 第 4 跨左、右端 |

损失分析按 5 个物理梁柱节点建模，避免把内部两侧有梁节点重复计数：

| 自定义构件 ID | 损失 EDP | 需求口径 | FEMA 源构件 |
| --- | --- | --- | --- |
| `CUSTOM.MRF_IMK_NODE.PRA1` | `PRA1` | 外侧单梁端转角 | `B.10.35.021` |
| `CUSTOM.MRF_IMK_NODE.PRA2_PRA3` | `PRA2_PRA3` | `PRA2` 与 `PRA3` 逐层最大绝对转角 | `B.10.35.031` |
| `CUSTOM.MRF_IMK_NODE.PRA4_PRA5` | `PRA4_PRA5` | `PRA4` 与 `PRA5` 逐层最大绝对转角 | `B.10.35.031` |
| `CUSTOM.MRF_IMK_NODE.PRA6_PRA7` | `PRA6_PRA7` | `PRA6` 与 `PRA7` 逐层最大绝对转角 | `B.10.35.031` |
| `CUSTOM.MRF_IMK_NODE.PRA8` | `PRA8` | 外侧单梁端转角 | `B.10.35.021` |

每个方向、每层、每个物理节点的数量为 `components.frame_count_per_direction`。当前默认值为 5，因此每层每方向共有 5 个 IMK 转角节点，和原 FEMA drift-based 节点清单中的 2 个单侧节点加 3 个双侧节点保持一致。

## 适用假设

- 该转换只适用于 `model_variant="imk"` 的普通 `mrf`。
- 转角阈值来自普通 MRF IMK 模型的正向单调静力推覆标定；若模型、截面、构件布置或推覆参数改变，应重新运行 `workflow.run_pushover_stage(config)`。
- 同一物理节点位置在不同楼层共用一组 fragility，中位数聚合用于避免单个楼层控制所有楼层的阈值。
- 启用 `loss.use_mrf_imk_rotation_components` 后，普通 MRF 的钢梁柱节点损失由上述自定义节点构件计算；柱脚和非结构构件处理方式不变。
- 关闭该开关后，损失分析回到原 FEMA P-58 drift-based 钢梁柱节点；IDA 仍会记录 8 个 IMK 梁端转角 EDP。
