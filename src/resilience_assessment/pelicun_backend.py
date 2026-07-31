"""pelicun 损失计算后端。

该模块负责把 IDA 得到的 EDP 表转换为 pelicun 可读取的需求样本和
构件数量文件。标准 FEMA P-58 构件由 pelicun 默认数据库提供易损性
和修复后果；项目只为可更换角钢构件写入自定义模型文件。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pelicun.assessment import DLCalculationAssessment

from .components import (
    CustomAngleModel,
    component_assignment_frame,
    custom_angle_model,
    validate_standard_component_ids,
)
from .config import StudyConfig
from .hazus import hazus_replacement_parameters
from .utils import project_root

IRREPARABLE_RATIO_COLUMN = "irreparable_residual_drift_ratio"


def _clean_float(value: object, default: float = 0.0) -> float:
    """把结果表中的数值安全转换为非负浮点数。"""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(number):
        return default
    return max(default, number)


def _is_replacement_case(
    config: StudyConfig,
    row: pd.Series,
    irreparable_residual_drift_ratio: float | None = None,
) -> tuple[bool, bool]:
    """判断单条 IDA 结果是否进入倒塌或不可修复替换状态。"""

    irreparable_limit = (
        config.loss.irreparable_residual_drift_ratio
        if irreparable_residual_drift_ratio is None
        else float(irreparable_residual_drift_ratio)
    )
    analysis_failed = not bool(row.get("success", True))
    collapse = analysis_failed or bool(row.get("collapse", False)) or _clean_float(row.get("max_pid")) >= config.loss.collapse_drift_ratio
    irreparable = _clean_float(row.get("max_ridr")) >= irreparable_limit
    return collapse, irreparable


def _flatten_columns(frame: pd.DataFrame) -> list[str]:
    """把 pelicun 默认数据库的 MultiIndex 列名还原为 CSV 扁平列名。"""

    columns = ["ID"]
    for first, second in frame.columns:
        columns.append(str(first) if second == "" else f"{first}-{second}")
    return columns


def _write_custom_fragility(path: Path, model: CustomAngleModel) -> None:
    """写入自定义角钢构件的 fragility CSV。"""

    assessment = DLCalculationAssessment({"PrintLog": False})
    columns = _flatten_columns(assessment.get_default_data("FEMA P-58", "fragility"))
    row: dict[str, object] = {column: "" for column in columns}
    row.update(
        {
            "ID": model.component_id,
            "Incomplete": 0,
            "Demand-Type": model.demand_type,
            "Demand-Unit": model.demand_unit,
            "Demand-Offset": 0,
            "Demand-Directional": 1,
        }
    )
    for index, theta in enumerate(model.limit_states, start=1):
        row[f"LS{index}-Family"] = "lognormal"
        row[f"LS{index}-Theta_0"] = theta
        row[f"LS{index}-Theta_1"] = model.beta
    pd.DataFrame([row], columns=columns).to_csv(path, index=False)


def _write_custom_consequence(path: Path, model: CustomAngleModel) -> None:
    """写入自定义角钢构件的 repair consequence CSV。"""

    assessment = DLCalculationAssessment({"PrintLog": False})
    columns = _flatten_columns(assessment.get_default_data("FEMA P-58", "consequence_repair"))
    rows = []
    for decision_variable, unit, values, beta in (
        ("Cost", "USD_2011", model.base_cost_usd, model.cost_beta),
        ("Time", "worker_day", model.base_time_days, model.time_beta),
    ):
        row: dict[str, object] = {column: "" for column in columns}
        row.update(
            {
                "ID": f"{model.component_id}-{decision_variable}",
                "Incomplete": 0,
                "Quantity-Unit": "1 EA",
                "DV-Unit": unit,
            }
        )
        for index, value in enumerate(values, start=1):
            row[f"DS{index}-Family"] = "lognormal"
            row[f"DS{index}-Theta_0"] = value
            row[f"DS{index}-Theta_1"] = beta
        rows.append(row)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def _write_component_assignment(config: StudyConfig, system: str, path: Path) -> None:
    """写入 pelicun 构件数量文件。"""

    component_assignment_frame(config, system).to_csv(path)


def _demand_sample(config: StudyConfig, rows: pd.DataFrame) -> pd.DataFrame:
    """把 IDA EDP 行转换为 pelicun demand sample。"""

    demand_rows = []
    for _, row in rows.iterrows():
        demand: dict[str, object] = {}
        hinge = _clean_float(row.get("max_hinge_rotation"))
        pga = _clean_float(row.get("pga_g"), _clean_float(row.get("max_pfa_g")))
        demand["PFA-0-1"] = pga
        for story in range(1, config.num_stories + 1):
            demand[f"PID-{story}-1"] = _clean_float(row.get(f"pid_story_{story}"), _clean_float(row.get("max_pid")))
            demand[f"RID-{story}-1"] = _clean_float(row.get(f"ridr_story_{story}"), _clean_float(row.get("max_ridr")))
            demand[f"PFA-{story}-1"] = _clean_float(row.get(f"pfa_story_{story}_g"), _clean_float(row.get("max_pfa_g")))
            demand[f"LR-{story}-1"] = hinge
        demand[f"PFA-{config.num_stories + 1}-1"] = _clean_float(
            row.get(f"pfa_story_{config.num_stories}_g"),
            _clean_float(row.get("max_pfa_g")),
        )
        demand_rows.append(demand)

    demand_sample = pd.DataFrame(demand_rows)
    unit_row = {}
    for column in demand_sample.columns:
        if column.startswith("PFA"):
            unit_row[column] = "g"
        elif column.startswith("LR"):
            unit_row[column] = "rad"
        else:
            unit_row[column] = "unitless"
    demand_sample.loc["Units"] = unit_row
    return demand_sample


def _write_demand_sample(config: StudyConfig, rows: pd.DataFrame, path: Path) -> None:
    """写入 pelicun demand sample CSV。"""

    _demand_sample(config, rows).to_csv(path)


def _series_from_aggregate(aggregate: pd.DataFrame, first: str, second: str = "") -> pd.Series:
    """从 pelicun 聚合结果中提取指定决策变量。"""

    key = (first, second)
    if isinstance(aggregate.columns, pd.MultiIndex) and key in aggregate.columns:
        return aggregate[key].astype(float)
    if first in aggregate.columns:
        return aggregate[first].astype(float)
    return pd.Series(np.zeros(len(aggregate)), index=aggregate.index, dtype=float)


def _run_pelicun_group(
    config: StudyConfig,
    group: pd.DataFrame,
    system: str,
    im_value: float,
    angle_cost_factor: float,
    angle_time_factor: float,
    irreparable_residual_drift_ratio: float,
    sample_size: int,
    output_dir: Path,
) -> pd.DataFrame:
    """运行一个 system-IM-factor 分组的 pelicun 损失计算。"""

    replacement = hazus_replacement_parameters(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    demand_path = output_dir / "demands.csv"
    component_path = output_dir / "CMP_QNT.csv"
    _write_demand_sample(config, group, demand_path)
    _write_component_assignment(config, system, component_path)

    custom_fragility_path = None
    custom_consequence_path = None
    if system == "angle_mrf":
        model = custom_angle_model(config, angle_cost_factor, angle_time_factor)
        custom_fragility_path = output_dir / "fragility_replaceable_angle.csv"
        custom_consequence_path = output_dir / "consequence_replaceable_angle.csv"
        _write_custom_fragility(custom_fragility_path, model)
        _write_custom_consequence(custom_consequence_path, model)

    assessment = DLCalculationAssessment(
        {
            "PrintLog": False,
            "Seed": config.loss.rng_seed,
            "LogFile": str(output_dir / "pelicun.log"),
        }
    )
    assessment.calculate_demand(
        demand_path,
        collapse_limits=None,
        length_unit="m",
        demand_calibration=None,
        sample_size=sample_size,
        demand_cloning=None,
        residual_drift_inference=None,
        coupled_demands=True,
    )
    assessment.calculate_asset(
        config.num_stories,
        str(component_path),
        collapse_fragility_demand_type=None,
        component_sample_file=None,
        add_irreparable_damage_columns=False,
    )
    assessment.calculate_damage(
        length_unit="m",
        component_database="FEMA P-58",
        component_database_path=str(custom_fragility_path) if custom_fragility_path else None,
        damage_process_approach="FEMA P-58",
    )
    aggregate, _ = assessment.calculate_loss(
        loss_map_approach="Automatic",
        occupancy_type=config.building.occupancy,
        consequence_database="FEMA P-58",
        consequence_database_path=str(custom_consequence_path) if custom_consequence_path else None,
        custom_model_dir=str(output_dir),
        damage_process_approach="FEMA P-58",
        replacement_cost_parameters={
            "Unit": "USD_2011",
            "Median": replacement.replacement_cost_usd,
            "Distribution": "normal",
            "Theta_1": 0.30,
        },
        replacement_time_parameters={
            "Unit": "worker_day",
            "Median": replacement.replacement_time_days,
            "Distribution": "lognormal",
            "Theta_1": 0.40,
        },
        decision_variables=("Cost", "Time"),
    )

    repair_cost = _series_from_aggregate(aggregate, "repair_cost")
    repair_time = _series_from_aggregate(aggregate, "repair_time", "parallel")
    repair_time_sequential = _series_from_aggregate(aggregate, "repair_time", "sequential")
    rows = []
    for sample_index in range(len(aggregate)):
        cost = float(repair_cost.iloc[sample_index])
        time_parallel = float(repair_time.iloc[sample_index])
        time_sequential = float(repair_time_sequential.iloc[sample_index])
        # 恢复与韧性分析采用 pelicun 输出的并行维修时间。
        recovery_time = time_parallel
        rows.append(
            {
                "system": system,
                "record": f"pelicun_sample_{sample_index:04d}",
                "IM_g": im_value,
                "angle_cost_factor": angle_cost_factor,
                "angle_time_factor": angle_time_factor,
                IRREPARABLE_RATIO_COLUMN: irreparable_residual_drift_ratio,
                "collapse": False,
                "irreparable": False,
                "repair_cost_total_usd": cost,
                "repair_time_days": time_parallel,
                "repair_time_sequential_days": time_sequential,
                "recovery_time_days": recovery_time,
                "loss_ratio": min(1.0, cost / replacement.replacement_cost_usd),
                "source_record_count": len(group),
                "loss_backend": "pelicun",
            }
        )
    return pd.DataFrame(rows)


def _replacement_samples(
    config: StudyConfig,
    replacement_rows: pd.DataFrame,
    system: str,
    im_value: float,
    angle_cost_factor: float,
    angle_time_factor: float,
    irreparable_residual_drift_ratio: float,
    sample_size: int,
) -> pd.DataFrame:
    """按倒塌或不可修复比例生成替换损失样本。"""

    if sample_size <= 0 or replacement_rows.empty:
        return pd.DataFrame()

    replacement = hazus_replacement_parameters(config)
    rows = []
    for sample_index in range(sample_size):
        source = replacement_rows.iloc[sample_index % len(replacement_rows)]
        collapse, irreparable = _is_replacement_case(config, source, irreparable_residual_drift_ratio)
        rows.append(
            {
                "system": system,
                "record": f"replacement_sample_{sample_index:04d}",
                "IM_g": im_value,
                "angle_cost_factor": angle_cost_factor,
                "angle_time_factor": angle_time_factor,
                IRREPARABLE_RATIO_COLUMN: irreparable_residual_drift_ratio,
                "collapse": collapse,
                "irreparable": irreparable,
                "repair_cost_total_usd": replacement.replacement_cost_usd,
                "repair_time_days": replacement.replacement_time_days,
                "repair_time_sequential_days": replacement.replacement_time_days,
                "recovery_time_days": replacement.replacement_time_days,
                "loss_ratio": 1.0,
                "source_record_count": len(replacement_rows),
                "loss_backend": "replacement",
            }
        )
    return pd.DataFrame(rows)


def run_pelicun_loss(config: StudyConfig, ida_results: pd.DataFrame) -> pd.DataFrame:
    """基于 IDA 结果运行 pelicun 构件级损失分析。"""

    validate_standard_component_ids(config)
    output_root = project_root() / "tmp" / "pelicun"
    sample_size = max(1, int(config.loss.samples_per_case))
    loss_frames = []

    group_columns = ["system", "IM_g"]
    for (system, im_value), group in ida_results.groupby(group_columns, dropna=False):
        cost_factors = config.loss.angle_cost_factor_scenarios if system == "angle_mrf" else [1.0]
        time_factors = config.loss.angle_time_factor_scenarios if system == "angle_mrf" else [1.0]
        for irreparable_ratio in config.loss.irreparable_residual_drift_ratios:
            replacement_mask = group.apply(lambda row: any(_is_replacement_case(config, row, irreparable_ratio)), axis=1)
            replacement_rows = group.loc[replacement_mask].reset_index(drop=True)
            pelicun_rows = group.loc[~replacement_mask].reset_index(drop=True)
            replacement_count = int(round(sample_size * len(replacement_rows) / max(1, len(group))))
            if len(replacement_rows) > 0:
                replacement_count = max(1, replacement_count)
            pelicun_count = max(0, sample_size - replacement_count)

            for cost_factor in cost_factors:
                for time_factor in time_factors:
                    frames = []
                    if pelicun_count > 0 and not pelicun_rows.empty:
                        safe_im = f"{float(im_value):.3f}".replace(".", "p")
                        safe_cost_factor = f"{float(cost_factor):.2f}".replace(".", "p")
                        safe_time_factor = f"{float(time_factor):.2f}".replace(".", "p")
                        safe_irreparable = f"{float(irreparable_ratio):.3f}".replace(".", "p")
                        frames.append(
                            _run_pelicun_group(
                                config,
                                pelicun_rows,
                                str(system),
                                float(im_value),
                                float(cost_factor),
                                float(time_factor),
                                float(irreparable_ratio),
                                pelicun_count,
                                output_root
                                / str(system)
                                / f"irreparable_{safe_irreparable}"
                                / f"IM_{safe_im}g"
                                / f"cost_{safe_cost_factor}_time_{safe_time_factor}",
                            )
                        )
                    if replacement_count > 0:
                        frames.append(
                            _replacement_samples(
                                config,
                                replacement_rows,
                                str(system),
                                float(im_value),
                                float(cost_factor),
                                float(time_factor),
                                float(irreparable_ratio),
                                replacement_count,
                            )
                        )
                    if frames:
                        loss_frames.append(pd.concat(frames, ignore_index=True))

    if not loss_frames:
        return pd.DataFrame()
    return pd.concat(loss_frames, ignore_index=True)
