"""研究流程调度模块。

本模块只负责把模型校核、IDA、危险性、损失、韧性、风险和绘图等阶段串联起来；
具体计算逻辑保留在各自功能模块中，便于论文分析流程复现和后续替换。
"""

from __future__ import annotations

from pathlib import Path
from shutil import copy2

import pandas as pd

from .calibration import run_period_check
from .config import StudyConfig, load_config
from .hazard import build_hazard_curve, write_hazard_outputs
from .ida import run_ida, sc_angle_ida_schema
from .loss import (
    build_loss_intensity_targets,
    filter_ida_for_loss_cases,
    interpolate_ida_to_loss_targets,
    loss_results_are_complete,
    merge_incremental_loss_results,
    missing_loss_case_index,
    reusable_loss_results,
    run_loss_assessment,
    synchronize_recovery_time_with_parallel_repair,
)
from .plots import create_all_figures, create_design_level_figures
from .pushover import run_cyclic_pushover_stage, run_model_plot_stage
from .records import select_seed_records
from .resilience import run_resilience_assessment
from .risk import build_risk_outputs
from .runner import run_time_history_set
from .utils import ensure_project_dirs, project_root


def _stage(message: str) -> None:
    """输出简洁的流程状态信息，便于长流程运行时定位当前阶段。"""

    print(f"[workflow] {message}", flush=True)


def _filter_current_systems(config: StudyConfig, frame: pd.DataFrame) -> pd.DataFrame:
    """按当前配置过滤结构体系，避免复用旧结果时把已移除结构带入后续分析。"""

    if frame.empty or "system" not in frame.columns:
        return frame
    return frame[frame["system"].astype(str).isin(config.systems)].copy()


def _period_results_are_current(config: StudyConfig, periods_path: Path) -> bool:
    """检查周期结果是否覆盖当前体系并采用当前材料配置。"""

    if not periods_path.exists():
        return False
    periods = pd.read_csv(periods_path)
    required = {"system", "material_config_signature"}
    if periods.empty or not required.issubset(periods.columns):
        return False
    current = periods[
        (periods["system"].astype(str).isin(config.systems))
        & (periods["material_config_signature"].astype(str) == config.materials.signature)
    ]
    return set(current["system"].astype(str)) == set(config.systems)


def load_default_config() -> StudyConfig:
    """读取默认研究配置，并创建项目运行所需目录。"""

    _stage("读取默认配置并准备项目目录")
    root = project_root()
    ensure_project_dirs(root)
    return load_config()


def check_models(config: StudyConfig) -> pd.DataFrame:
    """运行重力分析和模态分析，写出模型周期校核结果。"""

    _stage("模型校核：重力分析与模态分析")
    result = run_period_check(config, project_root() / "results" / "model_periods.csv")
    _stage("模型校核完成")
    return result


def run_design_level_response(config: StudyConfig) -> pd.DataFrame:
    """运行可选的 SLE、DBE、MCE 三水准时程分析。

    该函数不属于正式损失和韧性主流程，仅用于需要单独绘制三水准响应包络时调用。
    """

    rows = []
    root = project_root()
    _stage("可选三水准响应分析开始")
    for system in config.systems:
        for level in config.levels:
            _stage(f"三水准响应：{system} / {level}")
            records = select_seed_records(config, system, level=level)
            rows.extend(
                run_time_history_set(
                    config=config,
                    system=system,
                    records=records,
                    output_root=root / "tmp" / "time_history" / system / level,
                    level=level,
                    scale=1.0,
                )
            )
    response = pd.DataFrame(rows)
    response.to_csv(root / "results" / "response_edp.csv", index=False)
    _stage("可选三水准响应分析完成")
    return response


def _angle_frame_period(config: StudyConfig, periods_path: Path) -> float:
    """读取优先参考体系的一阶周期，作为统一 IM 参考周期。"""

    periods = pd.read_csv(periods_path)
    systems = set(periods["system"].astype(str))
    configured_systems = [system for system in config.systems if system in systems]
    for candidate in ("model_SC_angle_mrf", "angle_mrf"):
        if candidate in configured_systems:
            return float(periods.loc[periods["system"] == candidate, "T1_s"].iloc[0])
    if configured_systems:
        system = configured_systems[0]
        return float(periods.loc[periods["system"] == system, "T1_s"].iloc[0])
    if periods.empty:
        raise ValueError("model_periods.csv 为空，无法确定参考周期。")
    return float(periods.iloc[0]["T1_s"])


def _load_ida_results() -> pd.DataFrame:
    """读取 IDA 结果，供后续损失、韧性和风险阶段复用。"""

    ida_path = project_root() / "results" / "ida_results.csv"
    if not ida_path.exists():
        raise FileNotFoundError("请先完成 IDA 分析，再进行损失、韧性或风险评估。")
    return pd.read_csv(ida_path)


def run_ida_stage(config: StudyConfig, force_recompute: bool | None = False) -> pd.DataFrame:
    """按手动选择运行 IDA；config 为分析设置，force_recompute 取 False 复用已有汇总、None 从原生断点续算、True 从头重算。"""

    root = project_root()
    ida_path = root / "results" / "ida_results.csv"
    if force_recompute is False and ida_path.is_file():
        _stage("IDA：按手动设置复用已有汇总表，不检查配置是否变化")
        return _filter_current_systems(config, pd.read_csv(ida_path))

    periods_path = root / "results" / "model_periods.csv"
    if not _period_results_are_current(config, periods_path):
        _stage("IDA 前周期结果缺失或材料配置已变化，先运行模型校核")
        check_models(config)

    periods = pd.read_csv(periods_path)
    period_text = ", ".join(
        f"{row.system} T1={float(row.T1_s):.3f}s"
        for row in periods[periods["system"].astype(str).isin(config.systems)].itertuples(index=False)
    )
    _stage(
        "IDA_2D：开始计算双向记录对，"
        f"MDOFModel 自动按模型 T1 缩放（{period_text}），"
        f"分析步长 DeltaT = {config.ida_analysis_delta_t}"
    )
    ida = run_ida(
        config=config,
        im_values_g=config.ida_im_values_g,
        max_records=config.ida_max_records,
        restart=force_recompute is True,
    )
    ida.to_csv(ida_path, index=False)
    _stage(f"IDA_2D：完成并写出 {len(ida)} 行结果")
    return ida


def run_pushover_stage(config: StudyConfig) -> pd.DataFrame:
    """按 config 运行循环静力推覆，并在成功后同步论文所用的两张 PDF。"""

    _stage("静力推覆：循环滞回分析开始")
    root = project_root()
    manuscript_figures = root / "论文" / "manuscript" / "figs"
    figures = [root / "figures" / f"cyclic_pushover_{panel}_response.pdf" for panel in ("roof", "first_story")]
    previous_mtimes = [path.stat().st_mtime_ns if path.is_file() else None for path in figures]
    result = run_cyclic_pushover_stage(config)
    if manuscript_figures.is_dir():
        # 两个体系都完成且两张 PDF 都重新写出时，才用新图替换论文图。
        if result.empty or not result["success"].all():
            _stage("静力推覆：分析未全部完成，保留原论文图")
        elif not all(path.is_file() and path.stat().st_mtime_ns != old for path, old in zip(figures, previous_mtimes)):
            _stage("静力推覆：未生成两张新 PDF，保留原论文图")
        else:
            for path in figures:
                copy2(path, manuscript_figures / path.name)
            _stage("静力推覆：已替换 LaTeX 引用的两张滞回图")
    _stage("静力推覆：完成")
    return result


def plot_model_stage(config: StudyConfig) -> None:
    """绘制结构模型图和模态振型图。"""

    _stage("模型图与模态图：开始绘制")
    run_model_plot_stage(config)
    _stage("模型图与模态图：完成")


def run_hazard_stage(config: StudyConfig) -> pd.DataFrame:
    """单独拟合危险性曲线，并写出危险性结果。"""

    root = project_root()
    periods_path = root / "results" / "model_periods.csv"
    if not _period_results_are_current(config, periods_path):
        _stage("危险性分析前周期结果缺失或材料配置已变化，先运行模型校核")
        check_models(config)
    _stage(
        "危险性分析：按中国规范谱计算各体系自周期 Sa 锚点，"
        f"设防烈度 {config.hazard_code.seismic_design_level} 度，"
        f"第 {config.hazard_code.eq_group} 组，"
        f"{config.hazard_code.site_class} 类场地"
    )
    hazard = build_hazard_curve(config)
    write_hazard_outputs(hazard, root / "results")
    _stage("危险性分析：完成")
    return hazard.curve


def run_ida_and_hazard(config: StudyConfig, force_recompute_ida: bool = False) -> pd.DataFrame:
    """兼容旧调用：依次运行 IDA 与 Hazard 两个独立阶段。"""

    ida = run_ida_stage(config, force_recompute=force_recompute_ida)
    run_hazard_stage(config)
    return ida


def run_loss_stage(config: StudyConfig, force_recompute: bool = False) -> pd.DataFrame:
    """运行或复用构件级损失评估结果。

    默认情况下，如果 ``results/loss_results.csv`` 已完整覆盖当前 IDA 强度点、结构体系
    和角钢费用/工期情景，则直接读取已有结果；如果只缺少新增 Sa 点，则只补算缺失的
    ``system-IM-angle_cost_factor-angle_time_factor`` 工况。
    """

    root = project_root()
    loss_path = root / "results" / "loss_results.csv"
    raw_ida = _filter_current_systems(config, _load_ida_results())
    # 防止在断裂模型的 IDA 尚未更新时，将旧响应标记为新模型的损失结果。
    if "model_SC_angle_mrf" in config.systems and set(raw_ida.loc[raw_ida["system"] == "model_SC_angle_mrf", "ida_edp_schema"]) != {sc_angle_ida_schema(config)}:
        raise ValueError("SC-HSF 的 IDA 与当前角钢断裂模型不符，请先更新 IDA。")
    targets = build_loss_intensity_targets(config, raw_ida)
    ida = interpolate_ida_to_loss_targets(config, raw_ida, targets)
    if ida.empty:
        raise ValueError("损失评估没有可用的共同 lambda 目标点；请检查 hazard 曲线和 IDA 强度范围。")
    if not force_recompute and loss_results_are_complete(config, ida, loss_path):
        _stage("损失评估：已有结果完整，迁移恢复时间后复用")
        loss = reusable_loss_results(config, ida, loss_path)
        loss.to_csv(loss_path, index=False)
        return loss
    if force_recompute and loss_path.exists():
        _stage("损失评估：强制重算，删除旧结果")
        loss_path.unlink()

    if force_recompute:
        reusable_loss = pd.DataFrame()
        ida_to_run = ida
        _stage("损失评估：全量计算")
    else:
        reusable_loss = reusable_loss_results(config, ida, loss_path)
        missing_cases = missing_loss_case_index(config, ida, loss_path)
        ida_to_run = filter_ida_for_loss_cases(ida, missing_cases)
        _stage(f"损失评估：复用 {len(reusable_loss)} 行，补算 {len(missing_cases)} 个工况")

    if ida_to_run.empty:
        loss = reusable_loss
        _stage("损失评估：没有缺失工况，跳过计算")
    else:
        # 只把缺失 IM 子集送入 pelicun；倒塌易损性拟合仍使用完整 IDA 表。
        new_loss = run_loss_assessment(config, ida_to_run, collapse_edp=raw_ida)
        loss = merge_incremental_loss_results(reusable_loss, new_loss)
    loss = synchronize_recovery_time_with_parallel_repair(loss)
    loss.to_csv(loss_path, index=False)
    _stage(f"损失评估：完成并写出 {len(loss)} 行结果")
    return loss


def run_resilience_stage(config: StudyConfig) -> pd.DataFrame:
    """基于已有损失样本运行独立的韧性评估，并写出恢复指标。"""

    root = project_root()
    loss_path = root / "results" / "loss_results.csv"
    if not loss_path.exists():
        raise FileNotFoundError("请先完成损失评估，再进行韧性评估。")
    _stage("韧性评估：开始")
    loss = synchronize_recovery_time_with_parallel_repair(
        _filter_current_systems(config, pd.read_csv(loss_path))
    )
    loss.to_csv(loss_path, index=False)
    resilience = run_resilience_assessment(config, loss)
    resilience.to_csv(root / "results" / "resilience_results.csv", index=False)
    _stage("韧性评估：完成")
    return resilience


def run_risk_stage(config: StudyConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """基于损失结果和危险性曲线生成年化风险结果。"""

    root = project_root()
    loss_path = root / "results" / "loss_results.csv"
    hazard_path = root / "results" / "hazard_curve.csv"
    if not loss_path.exists():
        raise FileNotFoundError("请先完成损失评估，再进行年化风险计算。")
    if not hazard_path.exists():
        _stage("年化风险：未找到危险性曲线，跳过")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    _stage("年化风险：开始")
    loss = synchronize_recovery_time_with_parallel_repair(
        _filter_current_systems(config, pd.read_csv(loss_path))
    )
    loss.to_csv(loss_path, index=False)
    result = build_risk_outputs(loss, pd.read_csv(hazard_path), root / "results")
    _stage("年化风险：完成")
    return result


def run_loss_resilience_and_risk(
    config: StudyConfig,
    force_recompute_loss: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """兼容旧调用：依次运行损失、韧性和年化风险三个独立阶段。"""

    loss = run_loss_stage(config, force_recompute=force_recompute_loss)
    resilience = run_resilience_stage(config)
    run_risk_stage(config)
    return loss, resilience


def make_figures(config: StudyConfig) -> None:
    """根据已有结果生成英文标注的论文图件。"""

    _stage("图件生成：开始")
    create_all_figures(config)
    _stage("图件生成：完成")


def make_design_level_figures(config: StudyConfig) -> None:
    """根据可选三水准时程结果生成响应包络图。"""

    _stage("可选三水准图件：开始")
    create_design_level_figures(config)
    _stage("可选三水准图件：完成")


def run_smoke_check(config: StudyConfig) -> pd.DataFrame:
    """运行快速验证流程。

    该函数只取每个结构体系一条 SLE 记录，适合修改模型或环境后确认 OpenSeesPy、
    recorder 和 EDP 汇总仍然可用。
    """

    root = project_root()
    _stage("快速 smoke check：开始")
    check_models(config)
    rows = []
    for system in config.systems:
        records = select_seed_records(config, system, level="SLE", max_records=1)
        rows.extend(
            run_time_history_set(
                config=config,
                system=system,
                records=records,
                output_root=root / "tmp" / "smoke" / system,
                level="SLE",
                scale=0.15,
            )
        )
    smoke = pd.DataFrame(rows)
    smoke.to_csv(root / "results" / "smoke_edp.csv", index=False)
    _stage("快速 smoke check：完成")
    return smoke


def run_complete_study(force_recompute_ida: bool = False, force_recompute_loss: bool = False) -> None:
    """按论文研究顺序运行完整分析流程。"""

    _stage("完整研究流程开始")
    config = load_default_config()
    check_models(config)
    plot_model_stage(config)
    run_pushover_stage(config)
    run_ida_stage(config, force_recompute=force_recompute_ida)
    run_hazard_stage(config)
    run_loss_stage(config, force_recompute=force_recompute_loss)
    run_resilience_stage(config)
    run_risk_stage(config)
    make_figures(config)
    _stage("完整研究流程完成")
