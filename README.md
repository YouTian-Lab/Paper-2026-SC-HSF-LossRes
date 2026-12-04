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

## 在哪里改分析参数

直接修改 `src/resilience_assessment/` 中相应模块顶部的大写常量，下次启动程序即生效：

- `config.py`：结构层高、参与比较的体系、钢材及外侧角钢断裂转角（`SC_ANGLE_FRACTURE_ROTATION_RAD`，单位 rad）。
- `ida.py` 和 `records.py`：IDA 强度序列、记录来源、记录数、并行数、步长，以及本地地震动目录。
  `SC_IDA_RETRY_ENABLED` 默认开启：SC-HSF 的未完成工况按工况并行补算，每个工况先用 0.005 s，若仍未完成再用 0.0025 s。补算进程数不超过 `IDA_NUM_POOL` 和待补算工况数；最终仍未完成的工况按现有规则判为倒塌。
- `pushover.py` 和 `hazard.py`：循环推覆加载方案，以及地震危险性与规范谱参数。
- `components.py`：构件数量及角钢损伤阈值、维修费用和工日；这些损伤阈值不是力学模型的断裂转角。
- `loss.py`：建筑用途、损失评估强度网格、倒塌和不可修复判据、蒙特卡洛样本数和随机种子。

## 环境

本地使用 uv 管理项目目录下的 `.venv`，不需要激活 Conda：

```powershell
uv sync --locked
```

运行分析可双击 `run_main.bat`，或直接调用：

```powershell
.\.venv\Scripts\python.exe main.py
```

## 用 CloudRun 跑 IDA

云端配置使用模板中的上海 24 核 ECS，IDA 默认并行 22 个进程。是否重算由 `main.py` 的 `FORCE_RECOMPUTE_IDA` 控制：`False` 复用已有汇总（没有则续算）、`None` 从 MDOFModel 原生断点续算、`True` 从头重算。调整模型或输入后，请设为 `True`；项目不再通过哈希或版本变化自动切换断点。

本项目使用 CloudRun 自动创建或启动阿里云 ECS。在运行命令的终端设置 `ALIBABA_CLOUD_ACCESS_KEY_ID` 和 `ALIBABA_CLOUD_ACCESS_KEY_SECRET`。用 `cloudrun size` 查看上传范围（不上云）；首次可用 `cloudrun run main.py --cloudrun --check` 检查云端环境，此命令也会启动实例。

检查通过后，执行 `cloudrun run` 提交 IDA，并保持终端跟随。作业结束且文件成功取回后，CloudRun 自动停机（保留实例和断点供下次复用）。云端 `results/` 直接回传到本地 `results/`，覆盖同名文件，不影响 `runs/` 中的归档。如果中途断开跟随或自动流程报错，请检查实例状态；需要时先用 `cloudrun fetch` 取回结果，再用 `cloudrun down` 停机。并行进程数仍由 `ida.py` 中的 `IDA_NUM_POOL` 控制。

本地和云端共用 `main.py` 的分析步骤。`cloudrun run` 默认执行 `python main.py --cloudrun`。云端首次运行时通过 pelicun CLI 从 GitHub 下载固定版本 DLML v2.1.0，后续复用完整的数据库；不上传本地 `cloudrun_assets/`。云端需要能访问 GitHub API 和 raw 文件服务。数据库未下载完整时会在 IDA 开始前报错。

## 完整运行

```powershell
.\.venv\Scripts\python.exe main.py
```

主流程按以下顺序执行：

1. 模型重力分析和周期校核。
2. IDA 分析：参考 MDOFModel `Example4_GeneralModel_IDA`，用 `GeneralModelWrapper` 和 `IDAAnalysis` 操纵本项目模型。
3. Hazard 分析：作为独立步骤，基于 SLE/DBE/MCE 锚点拟合危险性曲线。
4. 损失与恢复：参考 MDOFModel `Example6_GeneralModel_PelicunLoss_AutoCmp`，用 `PelicunLossAssessment` 读取 IDA CSV 并调用 pelicun。
5. 年化风险和英文论文图件输出。

默认 IDA 规模由 `ida.py` 控制，目前使用 MDOFModel 内置 FEMA P-695 默认远场记录，不限制记录数量；当前 `.venv` 中该默认集为 22 条记录，并使用全部配置的 `Sa(T1)` 强度点。SLE/DBE/MCE 三水准非线性时程分析保留为可选函数，不再是损失/韧性主流程的必要步骤。

默认配置现在只对比 2 个结构体系：`mrf` 和 `model_SC_angle_mrf`。其中
`model_SC_angle_mrf` 对应 `6C-4.21-D/1Model.tcl` 转换得到的 OpenSeesPy 模型；`angle_mrf`
模型文件仍保留，但不再进入默认分析和绘图流程。
如果 `data/ground_motions/model_SC_angle_mrf/` 不存在，程序会自动回退复用
`angle_mrf`（再不行则 `mrf`）的记录目录。

当前默认损失评估中，`model_SC_angle_mrf` 只把最左、最右两跨外侧 4 个角钢节点映射为
`CUSTOM.REPLACEABLE_ANGLE.PRA1`、`PRA2`、`PRA7`、`PRA8`；第 2、3 跨的 SC 节点当前
仍忽略，不建立独立构件损失。普通钢节点 `B.10.35.021` 与 `B.10.35.031` 不再用于 SC 体系。

## 快速验证

只做模型和单条地震动 smoke test：

```powershell
.\.venv\Scripts\python.exe -c "from resilience_assessment.workflow import load_default_config, run_smoke_check; run_smoke_check(load_default_config())"
```

只测试 MDOFModel IDA 后端：

```powershell
.\.venv\Scripts\python.exe -c "from resilience_assessment import workflow; from resilience_assessment.ida import run_ida; cfg=workflow.load_default_config(); periods=workflow.check_models(cfg); p=float(periods.loc[periods['system']=='model_SC_angle_mrf','T1_s'].iloc[0]); print(run_ida(cfg,p,[0.05],max_records=1)[['system','IM_g','success','max_pid']])"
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

标准 FEMA P-58 构件的数量、楼层位置和方向由 `components.py` 顶部的构件数量参数控制；易损性、修复费用和修复工期由当前 `.venv` 中的 pelicun/FEMA P-58 数据库提供。只有 `CUSTOM.REPLACEABLE_ANGLE` 这类数据库不存在的新构件在 `components.py` 顶部的 `CUSTOM_ANGLE_*` 常量中保存自定义参数，并用于角钢费用/工期敏感性。

MDOFModel 的非结构构件自动生成依赖 NormQtyPact 和 Windows Excel 自动化。如果当前后台会话无法启动 Excel，程序会保留结构构件和自定义角钢损失流程继续运行，并在终端给出警告。

## 独立性说明

代码不从原始临时资料目录读取运行所需资料。地震动 CSV 已复制到 `data/ground_motions/`，OpenSeesPy 模型已纳入 `src/resilience_assessment/models/`，参考 PDF 已复制到 `docs/references/`，以保证项目可独立复现。
