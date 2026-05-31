# 可更换耗能角钢钢框架地震韧性评估

本项目用于对比 6 层普通钢框架（MRF）、可更换耗能角钢钢框架（Angle-MRF）和
SC angle 框架（`model_SC_angle_mrf`）的 IDA 响应、FEMA P-58 损失、年化风险和
恢复韧性。主流程使用 OpenSeesPy 建模，并通过 MDOFModel 操纵通用 OpenSeesPy
模型完成 IDA 与 pelicun 损失评估。

## 项目结构

- `main.py`：主程序入口，只按研究顺序调用模块。
- `src/resilience_assessment/`：分析程序包，包含模型、地震动、IDA、危险性、损失、风险和绘图模块。
- `data/`：项目运行所需输入数据，地震动已复制到 `data/ground_motions/`。
- `docs/`：中文方法说明和参考资料。
- `tmp/`：项目内部中间文件；MDOFModel 的 OpenSees scratch 文件会放到系统临时目录，以避免中文路径导致 OpenSees 读写失败。
- `results/`：CSV 结果表。
- `figures/`：英文标注的论文图件，优先输出 PDF。

## 环境

当前项目使用当前目录下的 conda 环境：

```powershell
conda activate .\.venv
```

也可以直接调用：

```powershell
.\.venv\python.exe main.py
```

## 完整运行

```powershell
.\.venv\python.exe main.py
```

主流程按以下顺序执行：

1. 模型重力分析和周期校核。
2. IDA 分析：参考 MDOFModel `Example4_GeneralModel_IDA`，用 `GeneralModelWrapper` 和 `IDAAnalysis` 操纵本项目模型。
3. Hazard 分析：作为独立步骤，基于 SLE/DBE/MCE 锚点拟合危险性曲线。
4. 损失与恢复：参考 MDOFModel `Example6_GeneralModel_PelicunLoss_AutoCmp`，用 `PelicunLossAssessment` 读取 IDA CSV 并调用 pelicun。
5. 年化风险和英文论文图件输出。

默认 IDA 规模由 `data/default_config.json` 控制，目前使用 MDOFModel 内置 FEMA P-695 默认远场记录，不限制记录数量；当前 `.venv` 中该默认集为 22 条记录，并使用全部配置的 `Sa(T1)` 强度点。SLE/DBE/MCE 三水准非线性时程分析保留为可选函数，不再是损失/韧性主流程的必要步骤。

默认配置现在包含 3 个结构体系：`mrf`、`angle_mrf` 和 `model_SC_angle_mrf`。其中
`model_SC_angle_mrf` 对应 `6C-4.21-D/1Model.tcl` 转换得到的 OpenSeesPy 模型。
如果 `data/ground_motions/model_SC_angle_mrf/` 不存在，程序会自动回退复用
`angle_mrf`（再不行则 `mrf`）的记录目录。

当前损失评估对 `angle_mrf` 仍启用完整的 `PRA1`--`PRA8` 与 `CUSTOM.REPLACEABLE_ANGLE`
自定义构件。`model_SC_angle_mrf` 则只把最左、最右两跨外侧 4 个角钢节点映射为
`CUSTOM.REPLACEABLE_ANGLE.PRA1`、`PRA2`、`PRA7`、`PRA8`；第 2、3 跨的 SC 节点当前
仍忽略，不建立独立构件损失。普通钢节点 `B.10.35.021` 与 `B.10.35.031` 不再用于 SC 体系。

## 快速验证

只做模型和单条地震动 smoke test：

```powershell
.\.venv\python.exe -c "from resilience_assessment.workflow import load_default_config, run_smoke_check; run_smoke_check(load_default_config())"
```

只测试 MDOFModel IDA 后端：

```powershell
.\.venv\python.exe -c "from resilience_assessment import workflow; from resilience_assessment.ida import run_ida; cfg=workflow.load_default_config(); periods=workflow.check_models(cfg); p=float(periods.loc[periods['system']=='angle_mrf','T1_s'].iloc[0]); print(run_ida(cfg,p,[0.05],max_records=1)[['system','IM_g','success','max_pid']])"
```

## 基于 OSMG 的 IMK 节点辅助模块

项目新增了 `resilience_assessment.models.imk`，只保留两个公开函数：

- `generate_steel_w_imk_parameters(...)`：由 W 形钢截面参数自动生成 `IMKBilin` 参数；
- `build_imk_zero_length_hinge(...)`：根据 IMK 参数在 OpenSeesPy 中定义材料并创建零长度转动铰。

`osmg` 为可选依赖，需在 **Python 3.11+** 环境单独安装：

```powershell
pip install osmg
```

最小示例：

```python
from resilience_assessment.models import (
    build_imk_zero_length_hinge,
    generate_steel_w_imk_parameters,
)

imk = generate_steel_w_imk_parameters(
    d=450.0,
    bf=200.0,
    tf=24.0,
    tw=16.0,
    yield_stress_mpa=460.0,
    element_length_mm=7500.0,
)

build_imk_zero_length_hinge(
    mat_tag=30001,
    element_tag=40001,
    node_i=70001,
    node_j=80001,
    imk_params=imk,
)
```

## 构件数据原则

标准 FEMA P-58 构件的数量、楼层位置和方向由 `data/default_config.json` 中的 `components` 参数控制；易损性、修复费用和修复工期由当前 `.venv` 中的 pelicun/FEMA P-58 数据库提供。只有 `CUSTOM.REPLACEABLE_ANGLE` 这类数据库不存在的新构件在 `custom_angle` 配置块中保存自定义参数，并用于角钢费用/工期敏感性。

MDOFModel 的非结构构件自动生成依赖 NormQtyPact 和 Windows Excel 自动化。如果当前后台会话无法启动 Excel，程序会保留结构构件和自定义角钢损失流程继续运行，并在终端给出警告。

## 独立性说明

代码不从原始临时资料目录读取运行所需资料。地震动 CSV 已复制到 `data/ground_motions/`，OpenSeesPy 模型已纳入 `src/resilience_assessment/models/`，参考 PDF 已复制到 `docs/references/`，以保证项目可独立复现。
