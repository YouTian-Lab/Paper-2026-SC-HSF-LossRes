# 普通 MRF IMK 节点转角损失阈值推导

本文档说明普通钢框架（`mrf`）在 `model_variant="imk"` 时，如何把 FEMA P-58 内置钢梁柱节点的层间位移角需求转换为 IMK 梁端节点转角需求。该转换只用于损失分析；IDA 阶段始终记录 8 个 IMK 梁端铰峰值转角 EDP。

## FEMA 源构件

普通 MRF 原先使用 FEMA P-58 内置钢梁柱节点构件：

| 源构件 ID | 含义 | 原需求类型 | 原阈值 |
| --- | --- | --- | --- |
| `B.10.35.021` | Post-Northridge welded steel moment connection, beam one side | Peak Interstory Drift Ratio | 0.03, 0.04, 0.05 |
| `B.10.35.031` | Post-Northridge welded steel moment connection, beams both sides | Peak Interstory Drift Ratio | 0.03, 0.04, 0.05 |

两类源构件的 fragility 均为对数正态分布，DS1--DS3 的中值分别为 0.03、0.04、0.05，对数标准差均为 0.30。维修费用和维修工期继续直接克隆 FEMA P-58 consequence repair 数据，不把带数量区间的后果函数简化为单一均值。

## 转角阈值推导

FEMA P-58 钢梁柱节点构件使用峰值层间位移角作为损伤需求。对第 $i$ 层，小变形层间位移角为

$\gamma_i = \dfrac{u_i-u_{i-1}}{h_i}$

其中 $u_i-u_{i-1}$ 为该层上下楼层水平位移差，$h_i$ 为层高。在小转角和节点区变形集中假定下，梁柱节点相对转角的一阶近似可写为

$\theta_{\mathrm{IMK},i} \approx \gamma_i$

因此，把原 FEMA drift-based 节点构件替换为 IMK 转角节点构件时，损伤状态中值直接取

$\theta_{\mathrm{IMK},DS} = \gamma_{DS}$

得到普通 MRF IMK 节点转角阈值：

| 损伤状态 | 转角阈值（rad） | 对数标准差 |
| --- | ---: | ---: |
| DS1 | 0.030 | 0.30 |
| DS2 | 0.040 | 0.30 |
| DS3 | 0.050 | 0.30 |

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
- 小转角近似用于把 drift-based FEMA 节点阈值转换为 IMK 转角阈值；本次不做推覆或 IDA 数据拟合标定。
- 启用 `loss.use_mrf_imk_rotation_components` 后，普通 MRF 的钢梁柱节点损失由上述自定义节点构件计算；柱脚和非结构构件处理方式不变。
- 关闭该开关后，损失分析回到原 FEMA P-58 drift-based 钢梁柱节点；IDA 仍会记录 8 个 IMK 梁端转角 EDP。
