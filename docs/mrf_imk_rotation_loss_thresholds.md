# 普通 MRF IMK 节点转角损伤阈值推导

本文说明普通钢框架（`mrf`）在 `model_variant="imk"` 时，`CUSTOM.MRF_IMK_NODE.*` 自定义损失构件的 DS1--DS3 转角阈值如何确定。

## 基本原则

普通 MRF 的梁端节点已经由 IMK 集中塑性铰描述，因此节点损伤状态应直接对应 IMK 骨架曲线中的屈服和塑性发展程度，而不是再通过静力推覆把 FEMA P-58 的层间位移角阈值映射到节点转角。

本文采用以下定义：

- DS1：轻微损伤或首次屈服，取屈服转角 $\theta_y$；
- DS2：中等损伤或明显塑性转动，取 $\theta_y+0.5\theta_p$；
- DS3：严重损伤或接近峰值承载力，取 $\theta_y+\theta_p$。

其中 $\theta_y$ 为梁端 IMK 铰的屈服转角，$\theta_p$ 为 IMK 参数中的预峰值塑性转角。

## 计算公式

对每个楼层、每一跨梁端 IMK 铰，先由 IMK 参数计算正负向阈值。以单一加载方向为例：

$\theta_y=\dfrac{|M_y|}{K_e}$

$\theta_{DS1}=\theta_y$

$\theta_{DS2}=\theta_y+0.5\theta_p$

$\theta_{DS3}=\theta_y+\theta_p$

式中，$K_e$ 为 IMK 铰初始转动刚度，$M_y$ 为屈服弯矩，$\theta_p$ 为预峰值塑性转角。正负向可能因为参数回归产生细微差异，程序分别计算正向和负向阈值后，对每个损伤状态取较小绝对值，作为保守的无方向峰值转角阈值。

## 物理节点与 EDP 映射

IDA 阶段记录 4 跨梁左右端共 8 个 IMK 梁端转角 EDP：

| EDP | 位置 |
| --- | --- |
| `PRA1`, `PRA2` | 第 1 跨左端、右端 |
| `PRA3`, `PRA4` | 第 2 跨左端、右端 |
| `PRA5`, `PRA6` | 第 3 跨左端、右端 |
| `PRA7`, `PRA8` | 第 4 跨左端、右端 |

损失评估按 8 个梁端 IMK 节点构件建模。内部两侧都有梁的梁柱节点不再合并为一个物理节点，而是拆成左右两个独立梁端构件：

| 自定义构件 ID | 损失 EDP | 阈值来源 |
| --- | --- | --- |
| `CUSTOM.MRF_IMK_NODE.PRA1` | `PRA1` | 第 1 跨左端 IMK 铰 |
| `CUSTOM.MRF_IMK_NODE.PRA2` | `PRA2` | 第 1 跨右端 IMK 铰，维修费用和工期取 FEMA 两侧梁节点后果函数的 0.5 倍 |
| `CUSTOM.MRF_IMK_NODE.PRA3` | `PRA3` | 第 2 跨左端 IMK 铰，维修费用和工期取 FEMA 两侧梁节点后果函数的 0.5 倍 |
| `CUSTOM.MRF_IMK_NODE.PRA4` | `PRA4` | 第 2 跨右端 IMK 铰，维修费用和工期取 FEMA 两侧梁节点后果函数的 0.5 倍 |
| `CUSTOM.MRF_IMK_NODE.PRA5` | `PRA5` | 第 3 跨左端 IMK 铰，维修费用和工期取 FEMA 两侧梁节点后果函数的 0.5 倍 |
| `CUSTOM.MRF_IMK_NODE.PRA6` | `PRA6` | 第 3 跨右端 IMK 铰，维修费用和工期取 FEMA 两侧梁节点后果函数的 0.5 倍 |
| `CUSTOM.MRF_IMK_NODE.PRA7` | `PRA7` | 第 4 跨左端 IMK 铰，维修费用和工期取 FEMA 两侧梁节点后果函数的 0.5 倍 |
| `CUSTOM.MRF_IMK_NODE.PRA8` | `PRA8` | 第 4 跨右端 IMK 铰 |

每个构件直接使用对应梁端峰值绝对转角作为需求；对应 fragility 阈值也直接来自该梁端 IMK 骨架参数。由于内部节点拆成两个半节点构件，`PRA2` 至 `PRA7` 的维修费用和维修工期均按 FEMA P-58 两侧梁钢节点后果函数乘以 0.5 后使用。

## 楼层聚合

由于当前 pelicun 自定义构件表中，同一位置化构件 ID 在不同楼层共用一组 fragility 参数，程序对 1--6 层逐层计算上述阈值后，取各楼层阈值的中位数作为最终输入 pelicun 的 DS1--DS3 中值：

$\theta_{j,DS}=\mathrm{median}_s\left(\theta_{j,s,DS}\right)$

其中 $j$ 表示 8 个梁端节点构件位置，$s$ 表示楼层。

## 钢材牌号影响

IMK 参数生成函数使用 `materials.main_frame_steel_grade` 对应的屈服强度，因此切换 Q235、Q355 或 Q460 后，屈服弯矩、$\theta_y$、$\theta_p$ 和最终损伤阈值会自动重新计算。

降低屈服强度会降低首次屈服对应的 DS1 阈值，但 IMK 回归模型同时可能给出更大的预峰值塑性转角 $\theta_p$。因此，DS2 和 DS3 不应预设为随屈服强度单调降低，而应以当前 IMK 骨架参数的实际计算结果为准。

## 与 FEMA 后果函数的关系

`CUSTOM.MRF_IMK_NODE.*` 仍然克隆 FEMA P-58 中以下钢梁柱节点构件的维修费用和维修工期后果函数：

| 源构件 ID | 含义 |
| --- | --- |
| `B.10.35.021` | Post-Northridge welded steel moment connection, beam one side |
| `B.10.35.031` | Post-Northridge welded steel moment connection, beams both sides |

新的定义只替换 fragility 的需求类型和阈值：需求由层间位移角改为 IMK 节点转角，DS1--DS3 中值由 IMK 骨架曲线直接计算。对数标准差仍取 0.30。

## 适用假设

- 该方法只适用于 `model_variant="imk"` 的普通 `mrf`。
- 静力推覆滞回分析仍可用于结构整体力-位移响应图和辅助检查，但不再用于校正普通 IMK 节点损伤阈值。
- 如果 IMK 参数生成方法、梁截面、屈服强度或跨长发生变化，阈值会随模型参数自动更新；不需要重新生成 `results/mrf_imk_rotation_loss_thresholds.csv`。
