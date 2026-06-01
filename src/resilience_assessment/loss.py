"""基于 MDOFModel + pelicun 的构件级损失评估模块。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from MDOFModel.analysis import Collapse
from MDOFModel.loss.PelicunLossAssessment import PelicunLossAssessment
from tqdm.auto import tqdm

from .components import (
    angle_rotation_edp_types,
    component_inventory,
    custom_angle_component_id,
    custom_angle_component_ids,
    custom_angle_components_for_mdof,
    sc_angle_component_ids,
    sc_angle_components_for_mdof,
    sc_angle_rotation_edp_types,
    validate_standard_component_ids,
)
from .config import StudyConfig
from .utils import installed_package_version, project_root

M2_TO_FT2 = 10.7639104167
LOSS_BREAKDOWN_COLUMNS = (
    "repair_cost_structural_usd",
    "repair_cost_nonstructural_usd",
    "replacement_cost_collapse_usd",
    "replacement_cost_irreparable_usd",
)
TIME_BREAKDOWN_COLUMNS = (
    "repair_time_structural_days",
    "repair_time_nonstructural_days",
    "replacement_time_collapse_days",
    "replacement_time_irreparable_days",
)
IRREPARABLE_RATIO_COLUMN = "irreparable_residual_drift_ratio"


OCCUPANCY_TO_MDOF = {
    "RES1": "APARTMENT",
    "RES2": "APARTMENT",
    "RES3": "APARTMENT",
    "OFFICE": "OFFICE",
    "COMMERCIAL": "OFFICE",
    "HOTEL": "HOTEL",
}


def loss_result_schema_version(config: StudyConfig) -> str:
    """返回当前模型版本对应的损失结果 schema。"""

    return f"custom_angle_sc_outer_ida2d_bidir_{config.model_variant}_cost_time_irrep_v3"


def _custom_angle_edp_types_for_system(config: StudyConfig, system: str) -> tuple[str, ...]:
    """返回指定体系在损失评估中需要的自定义角钢 EDP 子集。"""

    if system == "angle_mrf":
        return angle_rotation_edp_types(config)
    if system == "model_SC_angle_mrf":
        return sc_angle_rotation_edp_types(config)
    return tuple()


def _custom_components_for_system(
    config: StudyConfig,
    system: str,
    angle_cost_factor: float,
    angle_time_factor: float,
) -> pd.DataFrame | None:
    """返回指定体系需要送入 pelicun 的自定义角钢构件表。"""

    if system == "angle_mrf":
        return custom_angle_components_for_mdof(config, angle_cost_factor, angle_time_factor)
    if system == "model_SC_angle_mrf":
        return sc_angle_components_for_mdof(config, angle_cost_factor, angle_time_factor)
    return None


def _loss_config_signature(config: StudyConfig) -> str:
    """生成损失评估输入配置签名，避免复用旧构件数量对应的缓存结果。"""

    payload = {
        "model_variant": config.model_variant,
        "mdofmodel_version": installed_package_version("MDOFModel"),
        "ida_analysis_delta_t": config.ida_analysis_delta_t,
        "building": {
            "occupancy": config.building.occupancy,
            "story_area_m2": config.building.story_area_m2,
            "replacement_cost_usd": config.building.replacement_cost_usd,
            "replacement_time_days": config.building.replacement_time_days,
        },
        "loss": {
            "result_schema_version": loss_result_schema_version(config),
            "collapse_drift_ratio": config.loss.collapse_drift_ratio,
            "irreparable_residual_drift_ratios": config.loss.irreparable_residual_drift_ratios,
            "angle_cost_factor_scenarios": config.loss.angle_cost_factor_scenarios,
            "angle_time_factor_scenarios": config.loss.angle_time_factor_scenarios,
            "samples_per_case": config.loss.samples_per_case,
        },
        "components": {
            system: [
                {
                    "id": component.component_id,
                    "location": component.location,
                    "direction": component.direction,
                    "quantity": component.quantity,
                    "units": component.units,
                }
                for component in component_inventory(config, system)
            ]
            for system in config.systems
        },
        "custom_angle": {
            "component_id": config.custom_angle.component_id,
            "hinge_positions_per_frame": config.custom_angle.hinge_positions_per_frame,
            "edp_types": config.custom_angle.edp_types,
            "demand_type": config.custom_angle.demand_type,
            "demand_unit": config.custom_angle.demand_unit,
            "limit_states": config.custom_angle.limit_states,
            "beta": config.custom_angle.beta,
            "base_cost_usd": config.custom_angle.base_cost_usd,
            "base_time_days": config.custom_angle.base_time_days,
            "cost_beta": config.custom_angle.cost_beta,
            "time_beta": config.custom_angle.time_beta,
        },
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _mdof_occupancy(config: StudyConfig) -> str:
    """把项目用途代码映射到 NormQtyPact / MDOFModel 可识别的用途名称。"""

    key = config.building.occupancy.upper()
    return OCCUPANCY_TO_MDOF.get(key, key)


def _expand_component_locations(location: str, config: StudyConfig) -> list[str]:
    """展开 pelicun 构件位置字符串，保证传入 MDOFModel 的结构构件逐层列出。"""

    text = str(location)
    if "--" not in text:
        return [text]
    start, end = [int(value) for value in text.split("--", maxsplit=1)]
    end = min(end, config.num_stories)
    return [str(story) for story in range(start, end + 1)]


def _structural_cmp_for_mdof(config: StudyConfig, system: str) -> pd.DataFrame:
    """生成 MDOFModel ``PelicunLossAssessment`` 需要的结构构件表。

    非结构构件由 MDOFModel 内部调用 NormQtyPact 自动生成；这里仅传入
    FEMA P-58 数据库已有的结构构件，不包含易损性、费用或工期参数。
    """

    cmp_ids: list[str] = []
    locs: list[str] = []
    dirs: list[str] = []
    qtys: list[float] = []
    units: list[str] = []
    for component in component_inventory(config, system):
        if component.category != "structural":
            continue
        for loc in _expand_component_locations(component.location, config):
            cmp_ids.append(component.component_id)
            locs.append(loc)
            dirs.append(component.direction)
            qtys.append(float(component.quantity))
            units.append(component.units)
    return PelicunLossAssessment.make_struct_cmp(cmp_ids, locs, dirs, qtys, units)


def _system_ida_csv(config: StudyConfig, ida: pd.DataFrame, system: str, output_dir: Path) -> Path:
    """把单个结构体系的 IDA 结果写成 MDOFModel 损失模块可直接读取的 CSV。

    参数:
        config: 研究配置对象，用于确定角钢框架自定义转角 EDP 名称。
        ida: 当前可用于损失评估的 IDA 结果表。
        system: 结构体系名称。
        output_dir: 写出 MDOFModel IDA CSV 的目录。
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "IDA_results.csv"
    if {"MaxDrift_X", "MaxDrift_Y", "EQRecord_X", "EQRecord_Y"}.issubset(ida.columns):
        mdof_columns = [
            "IM",
            "EQRecord_X",
            "EQRecord_Y",
            "MaxDrift_X",
            "MaxDrift_Y",
            "MaxAbsAccel_X",
            "MaxAbsAccel_Y",
            "MaxAbsVel_X",
            "MaxAbsVel_Y",
            "PGV_X",
            "PGV_Y",
            "ResDrift_X",
            "ResDrift_Y",
            "Iffinish",
            "Iffinish_X",
            "Iffinish_Y",
            "tCurrent_X",
            "tCurrent_Y",
            "TotalTime",
        ]
        for edp_type in angle_rotation_edp_types(config):
            for suffix in ("_X", "_Y"):
                column = f"{edp_type}{suffix}"
                if column in ida.columns:
                    mdof_columns.append(column)
    else:
        mdof_columns = [
            "IM",
            "EQRecord",
            "MaxDrift",
            "MaxAbsAccel",
            "MaxRelativeAccel",
            "MaxAbsVel",
            "PGV",
            "ResDrift",
            "Iffinish",
            "tCurrent",
            "TotalTime",
        ]
        for edp_type in angle_rotation_edp_types(config):
            if edp_type in ida.columns:
                mdof_columns.append(edp_type)
    available_columns = [column for column in mdof_columns if column in ida.columns]
    ida.loc[ida["system"] == system, available_columns].to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _collapse_info(config: StudyConfig, ida_csv: Path, output_dir: Path) -> tuple[Path, float | None, float]:
    """基于 MDOFModel CollapseAnalysis 拟合倒塌易损性并筛除倒塌记录。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    collapse = Collapse.CollapseAnalysis(
        ida_csv,
        collapse_drift_limit=config.loss.collapse_drift_ratio,
    )
    try:
        fit = collapse.fit_collapse_fragility(fig_path=str(output_dir / "collapse_fragility.jpg"))
        collapse_median = float(fit["median"])
        collapse_logstd = float(fit["logstd"])
    except Exception:
        # 若快速测试数据中没有足够倒塌点，pelicun 仍可先不启用倒塌易损性继续计算。
        collapse_median = None
        collapse_logstd = 0.4

    filtered = collapse.filter_collapse()
    if filtered.empty:
        original = pd.read_csv(ida_csv)
        filtered = original.loc[original["Iffinish"].astype(bool)].reset_index(drop=True)
    filtered_csv = output_dir / "IDA_results_filtered.csv"
    filtered.to_csv(filtered_csv, index=False, encoding="utf-8-sig")
    return filtered_csv, collapse_median, collapse_logstd


def _find_loss_column(aggregate: pd.DataFrame, key: str):
    """调用 MDOFModel 提供的聚合损失列名查找逻辑。"""

    return PelicunLossAssessment._find_col(aggregate, key)


def _fit_sample_array(values: pd.Series | np.ndarray, sample_count: int) -> np.ndarray:
    """把 pelicun 输出样本列整理为指定长度的浮点数组。"""

    array = np.asarray(values, dtype=float)
    if len(array) >= sample_count:
        return array[:sample_count]
    fitted = np.zeros(sample_count, dtype=float)
    fitted[: len(array)] = array
    return fitted


def _read_numeric_pelicun_frame(path: Path, compression: str | None = None) -> pd.DataFrame:
    """读取 pelicun 样本文件，并去掉单位行后转为数值。"""

    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, index_col=0, compression=compression)
    frame = frame.loc[frame.index.astype(str) != "Units"].copy()
    return frame.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def _repair_dv_column_component_id(column: str, prefix: str) -> str:
    """从 pelicun 分组损失列名中提取构件 ID。"""

    marker = f"{prefix}-"
    if not column.startswith(marker):
        return ""
    return column.removeprefix(marker).split("-", maxsplit=1)[0]


def _safe_case_value(value: float, digits: int) -> str:
    """把浮点工况参数转换为目录名中使用的安全字符串。"""

    return f"{float(value):.{digits}f}".replace(".", "p")


def pelicun_case_output_dir(
    system: str,
    im_value: float,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
    irreparable_residual_drift_ratio: float | None = None,
) -> Path:
    """返回当前命名规则下的 pelicun 单个损失工况输出目录。"""

    output_root = project_root() / "tmp" / "mdof_pelicun" / system
    if irreparable_residual_drift_ratio is not None:
        safe_irreparable = _safe_case_value(irreparable_residual_drift_ratio, 3)
        output_root = output_root / f"irreparable_{safe_irreparable}"
    safe_im = _safe_case_value(im_value, 3)
    if system == "angle_mrf":
        safe_cost_factor = _safe_case_value(angle_cost_factor, 2)
        safe_time_factor = _safe_case_value(angle_time_factor, 2)
        return output_root / f"IM_{safe_im}g_cost_{safe_cost_factor}_time_{safe_time_factor}"
    return output_root / f"IM_{safe_im}g"


def _pelicun_case_output_candidates(
    system: str,
    im_value: float,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
    irreparable_residual_drift_ratio: float | None = None,
) -> list[Path]:
    """返回当前和旧版命名规则下可能存在的 pelicun 输出目录。"""

    preferred = pelicun_case_output_dir(
        system,
        im_value,
        angle_cost_factor,
        angle_time_factor,
        irreparable_residual_drift_ratio,
    )
    if system != "angle_mrf":
        legacy = pelicun_case_output_dir(system, im_value, angle_cost_factor, angle_time_factor, None)
        return [preferred, legacy] if legacy != preferred else [preferred]

    output_root = project_root() / "tmp" / "mdof_pelicun" / system
    safe_im = _safe_case_value(im_value, 3)
    safe_cost_factor = _safe_case_value(angle_cost_factor, 2)
    return [
        preferred,
        pelicun_case_output_dir(system, im_value, angle_cost_factor, angle_time_factor, None),
        output_root / f"IM_{safe_im}g_factor_{safe_cost_factor}",
        output_root / f"IM_{safe_im}g",
    ]


def _existing_pelicun_case_output_dir(
    system: str,
    im_value: float,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
    irreparable_residual_drift_ratio: float | None = None,
) -> Path:
    """优先返回已有分组损失文件的 pelicun 输出目录。"""

    candidates = _pelicun_case_output_candidates(
        system,
        im_value,
        angle_cost_factor,
        angle_time_factor,
        irreparable_residual_drift_ratio,
    )
    for candidate in candidates:
        if (candidate / "output" / "DV_repair_grp.zip").exists():
            return candidate
    return candidates[0]


def _grouped_repair_columns(group: pd.DataFrame, prefix: str, structural_ids: set[str]) -> dict[str, list]:
    """按结构、非结构和替换状态划分 pelicun 分组 DV 列。"""

    dv_columns = [column for column in group.columns if str(column).startswith(f"{prefix}-")]
    collapse_columns = [column for column in dv_columns if str(column).startswith(f"{prefix}-replacement-collapse")]
    irreparable_columns = [column for column in dv_columns if str(column).startswith(f"{prefix}-replacement-irreparable")]
    replacement_columns = set(collapse_columns + irreparable_columns)
    structural_columns = [
        column
        for column in dv_columns
        if column not in replacement_columns and _repair_dv_column_component_id(str(column), prefix) in structural_ids
    ]
    nonstructural_columns = [
        column
        for column in dv_columns
        if column not in replacement_columns and _repair_dv_column_component_id(str(column), prefix) not in structural_ids
    ]
    return {
        "structural": structural_columns,
        "nonstructural": nonstructural_columns,
        "replacement_collapse": collapse_columns,
        "replacement_irreparable": irreparable_columns,
    }


def _explicit_structural_component_ids(config: StudyConfig, system: str) -> set[str]:
    """返回项目显式输入的 FEMA 结构构件 ID 集合。"""

    structural_ids = {
        component.component_id
        for component in component_inventory(config, system)
        if component.category in {"structural", "replaceable_angle"}
    }
    if system == "angle_mrf":
        structural_ids.add(custom_angle_component_id(config))
        structural_ids.update(custom_angle_component_ids(config))
    elif system == "model_SC_angle_mrf":
        structural_ids.add(custom_angle_component_id(config))
        structural_ids.update(sc_angle_component_ids(config))
    return structural_ids


def _pelicun_repair_breakdown(config: StudyConfig, system: str, output_dir: Path, sample_count: int) -> dict[str, np.ndarray]:
    """从 MDOFModel/pelicun 分组输出中提取费用和顺序时间拆分样本。"""

    zeros = np.zeros(sample_count, dtype=float)
    result = {
        "structural": zeros.copy(),
        "nonstructural": zeros.copy(),
        "replacement_collapse": zeros.copy(),
        "replacement_irreparable": zeros.copy(),
        "time_structural": zeros.copy(),
        "time_nonstructural": zeros.copy(),
        "time_replacement_collapse": zeros.copy(),
        "time_replacement_irreparable": zeros.copy(),
        "collapse": zeros.astype(bool),
        "irreparable": zeros.astype(bool),
    }
    group = _read_numeric_pelicun_frame(output_dir / "output" / "DV_repair_grp.zip", compression="zip")
    if not group.empty:
        structural_ids = _explicit_structural_component_ids(config, system)
        cost_groups = _grouped_repair_columns(group, "Cost", structural_ids)
        time_groups = _grouped_repair_columns(group, "Time", structural_ids)
        for key, columns in cost_groups.items():
            if columns:
                result[key] = _fit_sample_array(group[columns].sum(axis=1), sample_count)
        for key, columns in time_groups.items():
            if columns:
                result[f"time_{key}"] = _fit_sample_array(group[columns].sum(axis=1), sample_count)

    summary = _read_numeric_pelicun_frame(output_dir / "output" / "DL_summary.csv")
    if not summary.empty:
        if "collapse" in summary.columns:
            result["collapse"] = _fit_sample_array(summary["collapse"], sample_count) > 0.5
        if "irreparable" in summary.columns:
            result["irreparable"] = _fit_sample_array(summary["irreparable"], sample_count) > 0.5
    return result


def component_repair_cost_contributions(
    config: StudyConfig,
    system: str,
    im_value: float,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
    irreparable_residual_drift_ratio: float | None = None,
) -> pd.DataFrame:
    """读取 pelicun 分组输出，按构件 ID 汇总平均维修费用贡献。

    参数:
        config: 研究配置对象。
        system: 结构体系名称。
        im_value: 目标 IDA 强度点，单位为 g。
        angle_cost_factor: 角钢构件费用敏感性系数。
        angle_time_factor: 角钢构件工期敏感性系数。
        irreparable_residual_drift_ratio: 不可修复残余位移角阈值，用于定位对应损失情景输出。

    返回:
        包含 ``component_id``、``category``、``mean_repair_cost_usd`` 等列的表格。
        这里只统计构件维修费用，不把倒塌重建和不可修复重建列计入构件贡献。
    """

    output_dir = _existing_pelicun_case_output_dir(
        system,
        im_value,
        angle_cost_factor,
        angle_time_factor,
        irreparable_residual_drift_ratio,
    )
    group = _read_numeric_pelicun_frame(output_dir / "output" / "DV_repair_grp.zip", compression="zip")
    columns = [
        "system",
        "IM_g",
        "angle_cost_factor",
        "angle_time_factor",
        "component_id",
        "category",
        "mean_repair_cost_usd",
        "output_dir",
    ]
    if group.empty:
        return pd.DataFrame(columns=columns)

    structural_ids = _explicit_structural_component_ids(config, system)
    rows = []
    for column in group.columns:
        column_text = str(column)
        if not column_text.startswith("Cost-") or column_text.startswith("Cost-replacement-"):
            continue
        component_id = _repair_dv_column_component_id(column_text, "Cost")
        if not component_id:
            continue
        mean_cost = float(group[column].mean())
        if not np.isfinite(mean_cost):
            mean_cost = 0.0
        category = "structural" if component_id in structural_ids else "nonstructural"
        rows.append(
            {
                "system": system,
                "IM_g": float(im_value),
                "angle_cost_factor": float(angle_cost_factor),
                "angle_time_factor": float(angle_time_factor),
                "component_id": component_id,
                "category": category,
                "mean_repair_cost_usd": mean_cost,
                "output_dir": str(output_dir),
            }
        )

    if not rows:
        return pd.DataFrame(columns=columns)
    contribution = pd.DataFrame(rows)
    return (
        contribution.groupby(
            ["system", "IM_g", "angle_cost_factor", "angle_time_factor", "component_id", "category", "output_dir"],
            as_index=False,
        )["mean_repair_cost_usd"]
        .sum()
        .loc[:, columns]
    )


def _aggregate_to_loss_rows(
    config: StudyConfig,
    aggregate: pd.DataFrame,
    system: str,
    im_value: float,
    cost_factor: float,
    time_factor: float,
    irreparable_residual_drift_ratio: float,
    source_record_count: int,
    output_dir: Path,
) -> pd.DataFrame:
    """把 MDOFModel 的 pelicun 聚合损失样本转换为项目统一损失表。"""

    cost_col = _find_loss_column(aggregate, "Cost")
    time_col = _find_loss_column(aggregate, "Time")
    time_parallel_col = next(
        (column for column in aggregate.columns if "time" in str(column).lower() and "parallel" in str(column).lower()),
        None,
    )
    time_sequential_col = next(
        (column for column in aggregate.columns if "time" in str(column).lower() and "sequential" in str(column).lower()),
        None,
    )
    base_cost = aggregate[cost_col].to_numpy(dtype=float) if cost_col is not None else np.zeros(len(aggregate))
    base_parallel_time = (
        aggregate[time_parallel_col].to_numpy(dtype=float)
        if time_parallel_col is not None
        else aggregate[time_col].to_numpy(dtype=float)
        if time_col is not None
        else np.zeros(len(aggregate))
    )
    base_sequential_time = (
        aggregate[time_sequential_col].to_numpy(dtype=float)
        if time_sequential_col is not None
        else aggregate[time_col].to_numpy(dtype=float)
        if time_col is not None
        else np.zeros(len(aggregate))
    )

    breakdown = _pelicun_repair_breakdown(config, system, output_dir, len(aggregate))
    replacement_collapse_cost = breakdown["replacement_collapse"].copy()
    replacement_irreparable_cost = breakdown["replacement_irreparable"].copy()
    replacement_collapse_time = breakdown["time_replacement_collapse"].copy()
    replacement_irreparable_time = breakdown["time_replacement_irreparable"].copy()
    collapse_flag = breakdown["collapse"].astype(bool)
    irreparable_flag = breakdown["irreparable"].astype(bool)
    replacement_mask = (
        collapse_flag
        | irreparable_flag
        | (replacement_collapse_cost > 0.0)
        | (replacement_irreparable_cost > 0.0)
    )

    structural_cost = breakdown["structural"].copy()
    nonstructural_cost = breakdown["nonstructural"].copy()
    structural_time = breakdown["time_structural"].copy()
    nonstructural_time = breakdown["time_nonstructural"].copy()
    total_cost = base_cost
    total_parallel_time = base_parallel_time
    total_sequential_time = base_sequential_time

    # pelicun 在重建样本中以 replacement DV 代表总损失；此时结构和非结构维修分项不应再参与堆叠。
    structural_cost[replacement_mask] = 0.0
    nonstructural_cost[replacement_mask] = 0.0
    structural_time[replacement_mask] = 0.0
    nonstructural_time[replacement_mask] = 0.0

    replacement_total = replacement_collapse_cost + replacement_irreparable_cost
    replacement_residual = total_cost - replacement_total
    collapse_like = replacement_mask & (collapse_flag | (replacement_collapse_cost > 0.0))
    irreparable_like = replacement_mask & ~collapse_like
    replacement_collapse_cost[collapse_like] += replacement_residual[collapse_like]
    replacement_irreparable_cost[irreparable_like] += replacement_residual[irreparable_like]
    replacement_time_total = replacement_collapse_time + replacement_irreparable_time
    replacement_time_residual = total_sequential_time - replacement_time_total
    replacement_collapse_time[collapse_like] += replacement_time_residual[collapse_like]
    replacement_irreparable_time[irreparable_like] += replacement_time_residual[irreparable_like]

    repair_mask = ~replacement_mask
    repair_residual = total_cost - (
        structural_cost + nonstructural_cost + replacement_collapse_cost + replacement_irreparable_cost
    )
    nonstructural_cost[repair_mask] = nonstructural_cost[repair_mask] + repair_residual[repair_mask]
    nonstructural_cost[np.abs(nonstructural_cost) < 1.0e-6] = 0.0
    repair_time_residual = total_sequential_time - (
        structural_time + nonstructural_time + replacement_collapse_time + replacement_irreparable_time
    )
    nonstructural_time[repair_mask] = nonstructural_time[repair_mask] + repair_time_residual[repair_mask]
    nonstructural_time[np.abs(nonstructural_time) < 1.0e-6] = 0.0
    rows = []
    for sample_index, (cost, parallel_time, sequential_time) in enumerate(
        zip(total_cost, total_parallel_time, total_sequential_time)
    ):
        recovery_time = min(config.building.replacement_time_days, float(parallel_time) * 1.35)
        rows.append(
            {
                "system": system,
                "record": f"pelicun_sample_{sample_index:04d}",
                "IM_g": float(im_value),
                "angle_cost_factor": float(cost_factor),
                "angle_time_factor": float(time_factor),
                IRREPARABLE_RATIO_COLUMN: float(irreparable_residual_drift_ratio),
                "collapse": bool(breakdown["collapse"][sample_index]),
                "irreparable": bool(breakdown["irreparable"][sample_index]),
                "repair_cost_total_usd": float(cost),
                "repair_cost_structural_usd": float(structural_cost[sample_index]),
                "repair_cost_nonstructural_usd": float(nonstructural_cost[sample_index]),
                "replacement_cost_collapse_usd": float(replacement_collapse_cost[sample_index]),
                "replacement_cost_irreparable_usd": float(replacement_irreparable_cost[sample_index]),
                "repair_time_days": float(parallel_time),
                "repair_time_sequential_days": float(sequential_time),
                "repair_time_structural_days": float(structural_time[sample_index]),
                "repair_time_nonstructural_days": float(nonstructural_time[sample_index]),
                "replacement_time_collapse_days": float(replacement_collapse_time[sample_index]),
                "replacement_time_irreparable_days": float(replacement_irreparable_time[sample_index]),
                "recovery_time_days": recovery_time,
                "loss_ratio": min(1.0, float(cost) / config.building.replacement_cost_usd),
                "source_record_count": int(source_record_count),
                "loss_backend": "MDOFModel.PelicunLossAssessment",
            }
        )
    return pd.DataFrame(rows)


def _replacement_loss_rows(
    config: StudyConfig,
    system: str,
    im_value: float,
    cost_factor: float,
    time_factor: float,
    irreparable_residual_drift_ratio: float,
    sample_count: int,
    source_record_count: int,
) -> pd.DataFrame:
    """当某一强度层全部倒塌或无可用 EDP 时，生成替换状态损失样本。"""

    rows = []
    for sample_index in range(sample_count):
        rows.append(
            {
                "system": system,
                "record": f"replacement_sample_{sample_index:04d}",
                "IM_g": float(im_value),
                "angle_cost_factor": float(cost_factor),
                "angle_time_factor": float(time_factor),
                IRREPARABLE_RATIO_COLUMN: float(irreparable_residual_drift_ratio),
                "collapse": True,
                "irreparable": True,
                "repair_cost_total_usd": config.building.replacement_cost_usd,
                "repair_cost_structural_usd": 0.0,
                "repair_cost_nonstructural_usd": 0.0,
                "replacement_cost_collapse_usd": config.building.replacement_cost_usd,
                "replacement_cost_irreparable_usd": 0.0,
                "repair_time_days": config.building.replacement_time_days,
                "repair_time_sequential_days": config.building.replacement_time_days,
                "repair_time_structural_days": 0.0,
                "repair_time_nonstructural_days": 0.0,
                "replacement_time_collapse_days": config.building.replacement_time_days,
                "replacement_time_irreparable_days": 0.0,
                "recovery_time_days": config.building.replacement_time_days,
                "loss_ratio": 1.0,
                "source_record_count": int(source_record_count),
                "loss_backend": "replacement",
            }
        )
    return pd.DataFrame(rows)


def _run_system_loss(
    config: StudyConfig,
    ida: pd.DataFrame,
    system: str,
    collapse_ida: pd.DataFrame | None = None,
) -> list[pd.DataFrame]:
    """对单个结构体系逐 IM 调用 MDOFModel 的 pelicun 损失评估。

    ``ida`` 可以只包含需要补算的 IM 子集；``collapse_ida`` 保留完整 IDA 表用于
    倒塌易损性拟合，避免增量损失计算时只用新增小震点导致倒塌参数失真。
    """

    output_root = project_root() / "tmp" / "mdof_pelicun" / system
    collapse_source = collapse_ida if collapse_ida is not None else ida
    ida_csv = _system_ida_csv(config, collapse_source, system, output_root)
    filtered_csv, collapse_median, collapse_logstd = _collapse_info(config, ida_csv, output_root)
    filtered = pd.read_csv(filtered_csv)
    if filtered.empty:
        return []
    edp_types = _custom_angle_edp_types_for_system(config, system)
    if edp_types:
        has_3d_angle_edp = all(f"{edp}{suffix}" in filtered.columns for edp in edp_types for suffix in ("_X", "_Y"))
        has_2d_angle_edp = set(edp_types).issubset(filtered.columns)
        if not (has_3d_angle_edp or has_2d_angle_edp):
            required = "/".join(edp_types)
            raise ValueError(f"{system} 损失评估需要 IDA 结果中的 {required} 双向转角 EDP；请先重新运行 IDA 阶段。")

    struct_cmp = _structural_cmp_for_mdof(config, system)
    frames: list[pd.DataFrame] = []

    assessments: dict[float, PelicunLossAssessment] = {}
    case_rows: list[tuple[float, float, float, float]] = []
    for im_value in sorted(ida.loc[ida["system"] == system, "IM_g"].astype(float).unique()):
        ida_group = ida[(ida["system"] == system) & np.isclose(ida["IM_g"].astype(float), im_value)]
        if ida_group.empty:
            continue
        cost_factors = config.loss.angle_cost_factor_scenarios if system == "angle_mrf" else [1.0]
        time_factors = config.loss.angle_time_factor_scenarios if system == "angle_mrf" else [1.0]
        for irreparable_ratio in config.loss.irreparable_residual_drift_ratios:
            for cost_factor in cost_factors:
                for time_factor in time_factors:
                    case_rows.append((float(im_value), float(cost_factor), float(time_factor), float(irreparable_ratio)))

    for im_value, cost_factor, time_factor, irreparable_ratio in tqdm(
        case_rows,
        desc=f"Loss {system}",
        unit="case",
        dynamic_ncols=True,
    ):
        ida_group = ida[(ida["system"] == system) & np.isclose(ida["IM_g"].astype(float), im_value)]
        if irreparable_ratio not in assessments:
            assessments[irreparable_ratio] = PelicunLossAssessment(
                NumOfStories=config.num_stories,
                FloorArea_sqft=config.building.story_area_m2 * M2_TO_FT2,
                OccupancyType=_mdof_occupancy(config),
                SampleSize=config.loss.samples_per_case,
                Seed=config.loss.rng_seed,
                IrreparableMedian=irreparable_ratio,
            )
        assessment = assessments[irreparable_ratio]
        output_dir = pelicun_case_output_dir(system, im_value, cost_factor, time_factor, irreparable_ratio)
        custom_components = _custom_components_for_system(
            config,
            system,
            float(cost_factor),
            float(time_factor),
        )

        try:
            results = assessment.LossAssessment(
                IdaCsv=filtered_csv,
                ImLevel=float(im_value),
                StructuralCmp=struct_cmp,
                CustomComponents=custom_components,
                ReplacementCost=config.building.replacement_cost_usd,
                ReplacementTime=config.building.replacement_time_days,
                CollapseMedian=collapse_median,
                CollapseLogStd=collapse_logstd,
                OutputDir=str(output_dir),
            )
            aggregate = results["AggLoss"]
        except Exception:
            aggregate = pd.DataFrame()

        if aggregate.empty:
            frames.append(
                _replacement_loss_rows(
                    config,
                    system,
                    float(im_value),
                    float(cost_factor),
                    float(time_factor),
                    float(irreparable_ratio),
                    config.loss.samples_per_case,
                    len(ida_group),
                )
            )
        else:
            frames.append(
                _aggregate_to_loss_rows(
                    config,
                    aggregate,
                    system,
                    float(im_value),
                    float(cost_factor),
                    float(time_factor),
                    float(irreparable_ratio),
                    len(ida_group),
                    output_dir,
                )
            )
    return frames


def _expected_loss_case_index(config: StudyConfig, ida: pd.DataFrame) -> pd.MultiIndex:
    """根据当前 IDA 结果生成损失评估应覆盖的工况索引。"""

    index_names = ["system", "angle_cost_factor", "angle_time_factor", IRREPARABLE_RATIO_COLUMN, "IM_g"]
    rows: list[tuple[str, float, float, float, float]] = []
    if ida.empty or "system" not in ida.columns or "IM_g" not in ida.columns:
        return pd.MultiIndex.from_tuples([], names=index_names)
    for system in config.systems:
        system_ida = ida.loc[ida["system"] == system]
        if system_ida.empty:
            continue
        cost_factors = config.loss.angle_cost_factor_scenarios if system == "angle_mrf" else [1.0]
        time_factors = config.loss.angle_time_factor_scenarios if system == "angle_mrf" else [1.0]
        im_values = sorted(system_ida["IM_g"].astype(float).round(8).unique())
        for irreparable_ratio in config.loss.irreparable_residual_drift_ratios:
            for cost_factor in cost_factors:
                for time_factor in time_factors:
                    for im_value in im_values:
                        rows.append(
                            (
                                system,
                                round(float(cost_factor), 8),
                                round(float(time_factor), 8),
                                round(float(irreparable_ratio), 8),
                                round(float(im_value), 8),
                            )
                        )
    return pd.MultiIndex.from_tuples(rows, names=index_names)


def _required_loss_columns() -> set[str]:
    """返回可复用损失结果必须包含的列名。"""

    return {
        "system",
        "IM_g",
        "angle_cost_factor",
        "angle_time_factor",
        IRREPARABLE_RATIO_COLUMN,
        "repair_cost_total_usd",
        "repair_time_days",
        "repair_time_sequential_days",
        "recovery_time_days",
        "loss_ratio",
        "loss_config_signature",
        *LOSS_BREAKDOWN_COLUMNS,
        *TIME_BREAKDOWN_COLUMNS,
    }


def _loss_case_index_from_frame(loss: pd.DataFrame) -> pd.MultiIndex:
    """从损失结果表中提取标准化的 ``system-factor-IM`` 工况索引。"""

    index_columns = ["system", "angle_cost_factor", "angle_time_factor", IRREPARABLE_RATIO_COLUMN, "IM_g"]
    required_columns = set(index_columns)
    if loss.empty or not required_columns.issubset(loss.columns):
        return pd.MultiIndex.from_tuples([], names=index_columns)
    normalized = loss.loc[:, index_columns].copy()
    normalized["system"] = normalized["system"].astype(str)
    normalized["angle_cost_factor"] = normalized["angle_cost_factor"].astype(float).round(8)
    normalized["angle_time_factor"] = normalized["angle_time_factor"].astype(float).round(8)
    normalized[IRREPARABLE_RATIO_COLUMN] = normalized[IRREPARABLE_RATIO_COLUMN].astype(float).round(8)
    normalized["IM_g"] = normalized["IM_g"].astype(float).round(8)
    return pd.MultiIndex.from_frame(normalized.drop_duplicates())


def reusable_loss_results(config: StudyConfig, ida: pd.DataFrame, loss_path: Path) -> pd.DataFrame:
    """读取可直接复用的损失结果行。

    只有列结构、配置签名和每个工况样本数都满足当前配置的分组会被保留；不完整分组会被
    丢弃，随后由增量损失流程补算。
    """

    if not loss_path.exists():
        return pd.DataFrame()
    try:
        loss = pd.read_csv(loss_path)
    except Exception:
        return pd.DataFrame()
    if loss.empty or not _required_loss_columns().issubset(loss.columns):
        return pd.DataFrame()
    if set(loss["loss_config_signature"].astype(str)) != {_loss_config_signature(config)}:
        return pd.DataFrame()

    expected = _expected_loss_case_index(config, ida)
    if len(expected) == 0:
        return pd.DataFrame()
    observed = loss.copy()
    observed["system"] = observed["system"].astype(str)
    observed["IM_g"] = observed["IM_g"].astype(float).round(8)
    observed["angle_cost_factor"] = observed["angle_cost_factor"].astype(float).round(8)
    observed["angle_time_factor"] = observed["angle_time_factor"].astype(float).round(8)
    observed[IRREPARABLE_RATIO_COLUMN] = observed[IRREPARABLE_RATIO_COLUMN].astype(float).round(8)
    counts = observed.groupby(["system", "angle_cost_factor", "angle_time_factor", IRREPARABLE_RATIO_COLUMN, "IM_g"]).size()
    complete = expected.intersection(counts[counts >= config.loss.samples_per_case].index)
    if len(complete) == 0:
        return pd.DataFrame()

    complete_keys = set(complete.to_list())
    keep = [
        (
            str(row.system),
            round(float(row.angle_cost_factor), 8),
            round(float(row.angle_time_factor), 8),
            round(float(getattr(row, IRREPARABLE_RATIO_COLUMN)), 8),
            round(float(row.IM_g), 8),
        )
        in complete_keys
        for row in observed.itertuples(index=False)
    ]
    return loss.loc[keep].copy().reset_index(drop=True)


def missing_loss_case_index(config: StudyConfig, ida: pd.DataFrame, loss_path: Path) -> pd.MultiIndex:
    """返回损失评估中仍缺失的 ``system-angle_cost_factor-angle_time_factor-IM`` 工况。"""

    expected = _expected_loss_case_index(config, ida)
    reusable = reusable_loss_results(config, ida, loss_path)
    return expected.difference(_loss_case_index_from_frame(reusable))


def filter_ida_for_loss_cases(ida: pd.DataFrame, cases: pd.MultiIndex) -> pd.DataFrame:
    """按缺失损失工况筛选需要重新进入 pelicun 的 IDA 行。"""

    if ida.empty or len(cases) == 0:
        return ida.iloc[0:0].copy()
    needed = {(str(system), round(float(im_value), 8)) for system, _, _, _, im_value in cases.to_list()}
    mask = [
        (str(row.system), round(float(row.IM_g), 8)) in needed
        for row in ida.itertuples(index=False)
    ]
    return ida.loc[mask].copy().reset_index(drop=True)


def merge_incremental_loss_results(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """合并既有可复用损失结果和本次新增结果。

    新结果所在的 ``system-factor-IM`` 分组会替换旧分组，避免保留半截旧样本。
    """

    if existing.empty:
        return new.copy().reset_index(drop=True)
    if new.empty:
        return existing.copy().reset_index(drop=True)
    new_keys = {
        (
            str(row.system),
            round(float(row.angle_cost_factor), 8),
            round(float(row.angle_time_factor), 8),
            round(float(getattr(row, IRREPARABLE_RATIO_COLUMN)), 8),
            round(float(row.IM_g), 8),
        )
        for row in new.itertuples(index=False)
    }
    keep = [
        (
            str(row.system),
            round(float(row.angle_cost_factor), 8),
            round(float(row.angle_time_factor), 8),
            round(float(getattr(row, IRREPARABLE_RATIO_COLUMN)), 8),
            round(float(row.IM_g), 8),
        )
        not in new_keys
        for row in existing.itertuples(index=False)
    ]
    merged = pd.concat([existing.loc[keep], new], ignore_index=True)
    sort_columns = [
        column
        for column in ["system", IRREPARABLE_RATIO_COLUMN, "IM_g", "angle_cost_factor", "angle_time_factor", "record"]
        if column in merged.columns
    ]
    return merged.sort_values(sort_columns).reset_index(drop=True)


def loss_results_are_complete(config: StudyConfig, ida: pd.DataFrame, loss_path: Path) -> bool:
    """检查已有损失结果是否完整覆盖当前 IDA、体系和费用情景。

    只有当文件存在、列完整、覆盖所有预期 ``system-IM-angle_cost_factor-angle_time_factor`` 组合，且每个组合
    的样本数不小于当前配置值时，才认为损失结果可以直接复用。
    """

    expected = _expected_loss_case_index(config, ida)
    if len(expected) == 0:
        return False
    reusable = reusable_loss_results(config, ida, loss_path)
    return len(expected.difference(_loss_case_index_from_frame(reusable))) == 0


def run_loss_assessment(
    config: StudyConfig,
    edp: pd.DataFrame,
    collapse_edp: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """对 IDA EDP 结果执行 FEMA P-58 构件级损失评估。

    本函数参考 MDOFModel 的 ``Example6_GeneralModel_PelicunLoss_AutoCmp``：
    先用 ``CollapseAnalysis`` 处理 IDA 结果，再把过滤后的 IDA CSV 交给
    ``PelicunLossAssessment.LossAssessment``。标准构件参数由 pelicun 数据库提供；
    自定义可更换角钢构件通过 MDOFModel 的 ``CustomComponents`` 接口直接进入
    pelicun，需求类型为角钢梁端转角 EDP ``PRA1`` 至 ``PRA8``。

    参数
    ----
    config:
        研究配置对象。
    edp:
        需要计算损失的 IDA EDP 子集；增量运行时可以只包含新增 IM 点。
    collapse_edp:
        用于倒塌易损性拟合的完整 IDA EDP 表；为空时使用 ``edp``。
    """

    validate_standard_component_ids(config)
    frames: list[pd.DataFrame] = []
    for system in config.systems:
        frames.extend(_run_system_loss(config, edp, system, collapse_ida=collapse_edp))
    loss = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not loss.empty:
        loss["loss_config_signature"] = _loss_config_signature(config)
    return loss
