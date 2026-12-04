"""基于 MDOFModel + pelicun 的构件级损失评估模块。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import MDOFModel.loss.PelicunLossAssessment as mdof_pelicun_module
from MDOFModel.analysis import Collapse
from MDOFModel.loss.PelicunLossAssessment import PelicunLossAssessment
from pelicun.assessment import DLCalculationAssessment
from tqdm.auto import tqdm

from .components import (
    MRF_IMK_NODE_COMPONENT_ID,
    angle_rotation_edp_types,
    component_inventory,
    custom_angle_component_id,
    custom_angle_component_ids,
    custom_angle_limit_states,
    custom_angle_components_for_mdof,
    mrf_imk_node_component_ids,
    mrf_imk_node_components_for_mdof,
    mrf_imk_node_edp_groups,
    mrf_imk_node_edp_types,
    mrf_imk_direct_rotation_limit_states_by_edp,
    sc_angle_component_ids,
    sc_angle_components_for_mdof,
    sc_angle_rotation_edp_types,
    uses_mrf_imk_rotation_components,
    validate_standard_component_ids,
)
from .config import StudyConfig
from .hazus import hazus_replacement_parameters
from .utils import installed_package_version, project_root

M2_TO_FT2 = 10.7639104167
# 损失计算网格、建筑用途、替换时间来源及蒙特卡洛抽样设置。
LOSS_INTENSITY_GRID_SOURCE = "hazard_curve"
LOSS_INTENSITY_GRID_NUM_POINTS = 20
LOSS_INTENSITY_GRID_SCALE = "log"
LOSS_INTENSITY_GRID_MAX_SA_G = 1.5
OCCUPANCY = "RES3"
STORY_AREA_M2 = 432.0
HAZUS_STRUCTURAL_TYPE = "S1"
HAZUS_DESIGN_LEVEL = "high-code"
HAZUS_REPLACEMENT_TIME_SOURCE = "recovery_complete"
COLLAPSE_DRIFT_RATIO = 0.1
IRREPARABLE_RESIDUAL_DRIFT_RATIOS = [0.01, 0.005]
ANGLE_COST_FACTOR_SCENARIOS = [0.5, 1.0, 2.0]
ANGLE_TIME_FACTOR_SCENARIOS = [1.0]
RNG_SEED = 20260512
SAMPLES_PER_CASE = 500
USE_MRF_IMK_ROTATION_COMPONENTS = True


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
LOSS_TARGET_SOURCE = "hazard_curve_common_lambda_interpolated_edp"


OCCUPANCY_TO_MDOF = {
    "RES1": "APARTMENT",
    "RES2": "APARTMENT",
    "RES3": "APARTMENT",
    "OFFICE": "OFFICE",
    "COMMERCIAL": "OFFICE",
    "HOTEL": "HOTEL",
}

RAW_FEMA_REPAIR_COLUMN = "raw_fema_repair_consequence"
FEMA_SOURCE_COMPONENT_COLUMN = "fema_source_component_id"
REPAIR_CONSEQUENCE_SCALE_COLUMN = "repair_consequence_scale"


def _truthy(value: object) -> bool:
    """把自定义构件表中的布尔标记稳健转换为 bool。"""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or pd.isna(value):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _scale_repair_consequence_theta_0(value: object, scale: float) -> object:
    """按比例缩放 FEMA P-58 repair consequence 的 Theta_0 后果值。"""

    if abs(float(scale) - 1.0) < 1.0e-12 or _is_missing(value):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) * float(scale)
    text = str(value)
    value_part, separator, quantity_part = text.partition("|")
    try:
        scaled_values = [f"{float(item) * float(scale):.12g}" for item in value_part.split(",")]
    except ValueError:
        return value
    scaled_text = ",".join(scaled_values)
    return f"{scaled_text}{separator}{quantity_part}" if separator else scaled_text


def _is_missing(value: object) -> bool:
    """判断 pelicun 数据库单元格是否为空值。"""

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


class ProjectPelicunLossAssessment(PelicunLossAssessment):
    """项目专用 pelicun 适配器，用于保真写出 IMK 节点自定义后果函数。"""

    def _build_custom_cmp_db(self, work_dir: Path, custom_cmp_df: pd.DataFrame) -> tuple[str, str]:
        """写出自定义构件 fragility 和 consequence CSV。"""

        if RAW_FEMA_REPAIR_COLUMN not in custom_cmp_df.columns or not custom_cmp_df[RAW_FEMA_REPAIR_COLUMN].map(_truthy).any():
            return super()._build_custom_cmp_db(work_dir, custom_cmp_df)

        seen_ids: dict[str, pd.Series] = {}
        for _, row in custom_cmp_df.iterrows():
            cid = str(row["cmp"])
            if cid not in seen_ids:
                seen_ids[cid] = row

        assessment = DLCalculationAssessment({"PrintLog": False})
        fema_fragility = assessment.get_default_data("FEMA P-58", "fragility")
        fema_repair = assessment.get_default_data("FEMA P-58", "consequence_repair")

        custom_frag = self._custom_fragility_frame(seen_ids, fema_fragility)
        custom_repair = self._custom_repair_frame(seen_ids, fema_repair)

        custom_frag_path = str(work_dir / "custom_fragility.csv")
        custom_repair_path = str(work_dir / "custom_consequence_repair.csv")
        custom_frag.to_csv(custom_frag_path)
        custom_repair.to_csv(custom_repair_path)
        return custom_frag_path, custom_repair_path

    def _custom_fragility_frame(self, seen_ids: dict[str, pd.Series], fema_fragility: pd.DataFrame) -> pd.DataFrame:
        """根据自定义构件表和 FEMA 源构件生成 fragility CSV。"""

        max_ds = max(len(row["frag_theta_0"]) for row in seen_ids.values())
        frag_cols = ["Incomplete", "Demand-Type", "Demand-Unit", "Demand-Offset", "Demand-Directional"]
        for ds_i in range(1, max_ds + 1):
            frag_cols += [f"LS{ds_i}-Family", f"LS{ds_i}-Theta_0", f"LS{ds_i}-Theta_1", f"LS{ds_i}-DamageStateWeights"]

        frag_rows: dict[str, dict[str, object]] = {}
        for cid, row in seen_ids.items():
            edp = str(row["edp_type"]).upper()
            if _truthy(row.get(RAW_FEMA_REPAIR_COLUMN, False)):
                source = fema_fragility.loc[str(row[FEMA_SOURCE_COMPONENT_COLUMN])]
                frag_row: dict[str, object] = {
                    "Incomplete": source.get(("Incomplete", ""), 0),
                    "Demand-Type": edp,
                    "Demand-Unit": "unitless",
                    "Demand-Offset": source.get(("Demand", "Offset"), int(row["demand_offset"])),
                    "Demand-Directional": source.get(("Demand", "Directional"), int(row["demand_directional"])),
                }
                for ds_i in range(1, max_ds + 1):
                    family = source.get((f"LS{ds_i}", "Family"), "lognormal")
                    theta_0_values = row["frag_theta_0"]
                    theta_1_values = row["frag_theta_1"]
                    frag_row[f"LS{ds_i}-Family"] = family
                    if ds_i <= len(theta_0_values):
                        frag_row[f"LS{ds_i}-Theta_0"] = float(theta_0_values[ds_i - 1])
                    if ds_i <= len(theta_1_values):
                        frag_row[f"LS{ds_i}-Theta_1"] = float(theta_1_values[ds_i - 1])
                    damage_state_weights = source.get((f"LS{ds_i}", "DamageStateWeights"), np.nan)
                    if not _is_missing(damage_state_weights):
                        frag_row[f"LS{ds_i}-DamageStateWeights"] = damage_state_weights
            else:
                demand_type = mdof_pelicun_module._EDP_DEMAND_TYPE.get(edp, edp)
                demand_unit = mdof_pelicun_module._EDP_DEMAND_UNIT.get(edp, "unitless")
                frag_row = {
                    "Incomplete": 0,
                    "Demand-Type": demand_type,
                    "Demand-Unit": demand_unit,
                    "Demand-Offset": int(row["demand_offset"]),
                    "Demand-Directional": int(row["demand_directional"]),
                }
                for ds_i, (theta_0, theta_1) in enumerate(zip(row["frag_theta_0"], row["frag_theta_1"]), start=1):
                    frag_row[f"LS{ds_i}-Family"] = "lognormal"
                    frag_row[f"LS{ds_i}-Theta_0"] = float(theta_0)
                    frag_row[f"LS{ds_i}-Theta_1"] = float(theta_1)
            frag_rows[cid] = frag_row

        custom_frag = pd.DataFrame(frag_rows).T
        custom_frag.index.name = "ID"
        for column in frag_cols:
            if column not in custom_frag.columns:
                custom_frag[column] = np.nan
        return custom_frag[frag_cols]

    def _custom_repair_frame(self, seen_ids: dict[str, pd.Series], fema_repair: pd.DataFrame) -> pd.DataFrame:
        """根据自定义构件表和 FEMA 源构件生成 repair consequence CSV。"""

        max_ds = max(len(row["cost_theta_0"]) for row in seen_ids.values())
        repair_cols = ["Incomplete", "Quantity-Unit", "DV-Unit"]
        for ds_i in range(1, max_ds + 1):
            repair_cols += [f"DS{ds_i}-Family", f"DS{ds_i}-Theta_0", f"DS{ds_i}-Theta_1", f"DS{ds_i}-LongLeadTime"]

        repair_rows: dict[str, dict[str, object]] = {}
        for cid, row in seen_ids.items():
            if _truthy(row.get(RAW_FEMA_REPAIR_COLUMN, False)):
                self._add_raw_fema_repair_rows(
                    repair_rows,
                    cid,
                    row,
                    str(row[FEMA_SOURCE_COMPONENT_COLUMN]),
                    fema_repair,
                    max_ds,
                )
            else:
                self._add_numeric_custom_repair_rows(repair_rows, cid, row)

        custom_repair = pd.DataFrame(repair_rows).T
        custom_repair.index.name = "ID"
        for column in repair_cols:
            if column not in custom_repair.columns:
                custom_repair[column] = np.nan
        return custom_repair[repair_cols]

    def _add_raw_fema_repair_rows(
        self,
        repair_rows: dict[str, dict[str, object]],
        cid: str,
        component_row: pd.Series,
        source_id: str,
        fema_repair: pd.DataFrame,
        max_ds: int,
    ) -> None:
        """把 FEMA P-58 源构件的 Cost/Time 后果函数复制到自定义构件 ID。"""

        consequence_scale = float(component_row.get(REPAIR_CONSEQUENCE_SCALE_COLUMN, 1.0))
        for dv in ("Cost", "Time"):
            source = fema_repair.loc[(source_id, dv)]
            row: dict[str, object] = {
                "Incomplete": source.get(("Incomplete", ""), 0),
                "Quantity-Unit": source.get(("Quantity", "Unit"), "1 EA"),
                "DV-Unit": source.get(("DV", "Unit"), "USD_2011" if dv == "Cost" else "worker_day"),
            }
            for ds_i in range(1, max_ds + 1):
                for field in ("Family", "Theta_0", "Theta_1", "LongLeadTime"):
                    value = source.get((f"DS{ds_i}", field), np.nan)
                    if not _is_missing(value):
                        if field == "Theta_0":
                            value = _scale_repair_consequence_theta_0(value, consequence_scale)
                        row[f"DS{ds_i}-{field}"] = value
            repair_rows[f"{cid}-{dv}"] = row

    def _add_numeric_custom_repair_rows(self, repair_rows: dict[str, dict[str, object]], cid: str, row: pd.Series) -> None:
        """按 MDOFModel 原有数值格式写出普通自定义构件后果函数。"""

        qty_unit = str(row.get("Units", "ea")).upper()
        for dv, theta_0_values, theta_1_values, dv_unit in [
            ("Cost", row["cost_theta_0"], row["cost_theta_1"], "USD_2011"),
            ("Time", row["time_theta_0"], row["time_theta_1"], "worker_day"),
        ]:
            repair_row: dict[str, object] = {
                "Incomplete": 0,
                "Quantity-Unit": f"1 {qty_unit}",
                "DV-Unit": dv_unit,
            }
            for ds_i, (theta_0, theta_1) in enumerate(zip(theta_0_values, theta_1_values), start=1):
                theta_1 = float(theta_1)
                repair_row[f"DS{ds_i}-Family"] = "lognormal" if theta_1 > 0.0 else "deterministic"
                repair_row[f"DS{ds_i}-Theta_0"] = float(theta_0)
                if theta_1 > 0.0:
                    repair_row[f"DS{ds_i}-Theta_1"] = theta_1
                if dv == "Time":
                    repair_row[f"DS{ds_i}-LongLeadTime"] = 0
            repair_rows[f"{cid}-{dv}"] = repair_row


def loss_result_schema_version(config: StudyConfig) -> str:
    """返回当前模型版本对应的损失结果 schema。"""

    return f"custom_angle_sc_outer_mrf_imk_rotation_ida2d_bidir_auto_t1_common_lambda_interp_{config.model_variant}_material_config_cost_time_irrep_imk_direct_ds_8_end_nodes_half_consequence_hazus_repl_v14"


def _custom_angle_edp_types_for_system(config: StudyConfig, system: str) -> tuple[str, ...]:
    """返回指定体系在损失评估中需要的自定义角钢 EDP 子集。"""

    if uses_mrf_imk_rotation_components(config, system):
        return mrf_imk_node_edp_types(config)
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

    if uses_mrf_imk_rotation_components(config, system):
        return mrf_imk_node_components_for_mdof(config)
    if system == "angle_mrf":
        return custom_angle_components_for_mdof(config, angle_cost_factor, angle_time_factor)
    if system == "model_SC_angle_mrf":
        return sc_angle_components_for_mdof(config, angle_cost_factor, angle_time_factor)
    return None


def _loss_config_signature(config: StudyConfig) -> str:
    """生成损失评估输入配置签名，避免复用旧构件数量对应的缓存结果。"""

    payload = {
        "model_variant": config.model_variant,
        "materials": config.materials.as_dict(),
        "material_config_signature": config.materials.signature,
        "sc_angle_fracture_rotation_rad": config.materials.sc_angle_fracture_rotation_rad,
        "mdofmodel_version": installed_package_version("MDOFModel"),
        "ida_period_policy": "MDOFModelAutoT1",
        "ida_analysis_delta_t": config.ida_analysis_delta_t,
        "loss_intensity_grid": {
            "source": config.loss_intensity_grid.source,
            "num_points": config.loss_intensity_grid.num_points,
            "scale": config.loss_intensity_grid.scale,
            "max_sa_g": config.loss_intensity_grid.max_sa_g,
            "target_source": LOSS_TARGET_SOURCE,
        },
        "building": {
            "occupancy": config.building.occupancy,
            "story_area_m2": config.building.story_area_m2,
            "hazus_structural_type": config.building.hazus_structural_type,
            "hazus_design_level": config.building.hazus_design_level,
            "hazus_replacement_time_source": config.building.hazus_replacement_time_source,
            "hazus_replacement": hazus_replacement_parameters(config).__dict__,
        },
        "loss": {
            "result_schema_version": loss_result_schema_version(config),
            "collapse_drift_ratio": config.loss.collapse_drift_ratio,
            "irreparable_residual_drift_ratios": config.loss.irreparable_residual_drift_ratios,
            "angle_cost_factor_scenarios": config.loss.angle_cost_factor_scenarios,
            "angle_time_factor_scenarios": config.loss.angle_time_factor_scenarios,
            "samples_per_case": config.loss.samples_per_case,
            "use_mrf_imk_rotation_components": config.loss.use_mrf_imk_rotation_components,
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
            "limit_states": custom_angle_limit_states(config),
            "limit_states_explicit": config.custom_angle.limit_states,
            "limit_state_strain_multipliers": config.custom_angle.limit_state_strain_multipliers,
            "beta": config.custom_angle.beta,
            "base_cost_usd": config.custom_angle.base_cost_usd,
            "base_time_days": config.custom_angle.base_time_days,
            "cost_beta": config.custom_angle.cost_beta,
            "time_beta": config.custom_angle.time_beta,
        },
        "mrf_imk_rotation_nodes": {
            "component_id": MRF_IMK_NODE_COMPONENT_ID,
            "limit_states_by_edp": mrf_imk_direct_rotation_limit_states_by_edp(config),
            "limit_state_definition": "DS1=theta_y; DS2=theta_y+0.5theta_p; DS3=theta_y+theta_p",
            "internal_node_combination": "eight_independent_beam_end_nodes_with_half_consequence_for_interior_ends",
            "node_groups": [
                {
                    "edp_type": edp_type,
                    "base_edp_types": list(base_edp_types),
                    "fema_source_component_id": source_id,
                }
                for edp_type, base_edp_types, source_id, _ in mrf_imk_node_edp_groups(config)
            ],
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


def _parse_mdof_array(value: object) -> np.ndarray:
    """把 MDOFModel CSV 中的数组字段还原为浮点数组。"""

    if isinstance(value, str):
        text = value.strip().strip("[]").replace(",", " ")
        return np.fromstring(text, sep=" ")
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=float)
    if pd.isna(value):
        return np.array([], dtype=float)
    return np.asarray([float(value)], dtype=float)


def _array_to_mdof_text(values: np.ndarray) -> str:
    """把数组写成 MDOFModel 可解析的 CSV 文本格式。"""

    array = np.asarray(values, dtype=float)
    return "[" + " ".join(f"{value:.10g}" for value in array) + "]"


def _combine_rotation_arrays(values: list[object], expected_size: int) -> np.ndarray:
    """对同一物理节点相邻梁端的转角数组逐层取最大绝对值。"""

    # 当前口径：内部物理节点由相邻两个梁端共同代表，EDP 逐层取峰值绝对转角的平均值。
    combined = np.zeros(expected_size, dtype=float)
    counts = np.zeros(expected_size, dtype=float)
    for value in values:
        array = np.abs(_parse_mdof_array(value))
        if array.size == 0:
            continue
        size = min(expected_size, array.size)
        combined[:size] += array[:size]
        counts[:size] += 1.0
    valid = counts > 0.0
    combined[valid] = combined[valid] / counts[valid]
    return combined


def _add_mrf_imk_node_demand_columns(config: StudyConfig, system: str, frame: pd.DataFrame) -> pd.DataFrame:
    """为普通 MRF 损失分析派生 IMK 节点转角需求列。

    当前 8 个梁端构件直接使用基础 ``PRA1`` 至 ``PRA8``；该函数保留派生列能力，
    仅用于兼容旧的组合 EDP 配置。
    """

    if not uses_mrf_imk_rotation_components(config, system) or frame.empty:
        return frame
    derived = frame.copy()
    for edp_type, base_edp_types, _, _ in mrf_imk_node_edp_groups(config):
        if len(base_edp_types) == 1:
            continue
        for suffix in ("_X", "_Y"):
            output_column = f"{edp_type}{suffix}"
            input_columns = [f"{base_edp}{suffix}" for base_edp in base_edp_types]
            if output_column in derived.columns or not all(column in derived.columns for column in input_columns):
                continue
            derived[output_column] = [
                _array_to_mdof_text(_combine_rotation_arrays([row[column] for column in input_columns], config.num_stories))
                for _, row in derived.iterrows()
            ]
    return derived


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
    system_ida = ida.loc[ida["system"] == system].copy()
    system_ida = _add_mrf_imk_node_demand_columns(config, system, system_ida)
    custom_edp_types = _custom_angle_edp_types_for_system(config, system)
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
        for edp_type in custom_edp_types:
            for suffix in ("_X", "_Y"):
                column = f"{edp_type}{suffix}"
                if column in system_ida.columns:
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
        for edp_type in custom_edp_types:
            if edp_type in system_ida.columns:
                mdof_columns.append(edp_type)
    available_columns = [column for column in mdof_columns if column in system_ida.columns]
    system_ida.loc[:, available_columns].to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _load_hazard_curve_for_loss(config: StudyConfig) -> pd.DataFrame:
    """读取共同 λ 网格危险性曲线，作为损失目标强度来源。"""

    hazard_path = project_root() / "results" / "hazard_curve.csv"
    if not hazard_path.exists():
        raise FileNotFoundError("缺少 results/hazard_curve.csv，请先运行危险性分析。")
    hazard = pd.read_csv(hazard_path)
    required = {"system", "sa_g", "annual_frequency"}
    if hazard.empty or not required.issubset(hazard.columns):
        raise ValueError("hazard_curve.csv 必须包含 system、sa_g 和 annual_frequency 列。")
    return hazard[hazard["system"].astype(str).isin(config.systems)].copy()


def _load_hazard_fit_params(config: StudyConfig) -> pd.DataFrame:
    """读取 hazard 曲线拟合参数（intercept, slope），用于 Sa↔λ 转换。

    拟合参数文件由 hazard.py 的 write_hazard_outputs 写入，
    包含各体系在 log-log 空间线性拟合的截距和斜率。

    返回
    ----
    pd.DataFrame
        包含 system、intercept、slope 列的子集（仅当前配置的体系）。
    """
    fit_path = project_root() / "results" / "hazard_fit_params.csv"
    if not fit_path.exists():
        raise FileNotFoundError(
            "缺少 results/hazard_fit_params.csv，请先运行 hazard 阶段。"
        )
    fit = pd.read_csv(fit_path)
    required = {"system", "intercept", "slope"}
    if fit.empty or not required.issubset(fit.columns):
        raise ValueError("hazard_fit_params.csv 必须包含 system、intercept 和 slope 列。")
    return fit[fit["system"].astype(str).isin(config.systems)].copy()


def _collapse_median_sa_by_system(config: StudyConfig, ida: pd.DataFrame) -> dict[str, float]:
    """从 IDA 结果拟合各结构体系的倒塌易损性中值 Sa。

    使用 MLE 拟合对数正态分布 CDF：
        P(collapse | IM) = Phi( ln(IM / theta) / beta )

    其中 theta 为中值倒塌 Sa，beta 为对数标准差。
    采用按 IM_g 分组的 MLE，与 MDOFModel 的 CollapseAnalysis 一致。

    参数
    ----
    config:
        当前研究配置。
    ida:
        IDA 结果 DataFrame，需包含 system、IM_g、collapse 列。

    返回
    ----
    dict[str, float]
        {体系名: 倒塌中值 Sa (g), ...}；若某体系无倒塌数据则跳过。
    """
    from scipy.optimize import minimize
    from scipy.stats import norm

    results: dict[str, float] = {}
    for system in config.systems:
        sys_ida = ida[ida["system"].astype(str) == system]
        if sys_ida.empty or "collapse" not in sys_ida.columns:
            continue

        # 按 IM_g 分组，统计每级总记录数和倒塌记录数
        groups = sys_ida.groupby("IM_g")
        im_levels = np.array(sorted(groups.groups.keys()), dtype=float)
        if len(im_levels) < 2:
            continue
        n_total = np.array([len(groups.get_group(im)) for im in im_levels], dtype=float)
        n_collapse = np.array(
            [groups.get_group(im)["collapse"].astype(bool).sum() for im in im_levels],
            dtype=float,
        )

        # 若没有任何倒塌记录，跳过
        if n_collapse.sum() == 0:
            continue

        def neg_log_likelihood(params):
            ln_theta, beta = params
            if beta <= 0:
                return np.inf
            p = norm.cdf((np.log(im_levels) - ln_theta) / beta)
            p = np.clip(p, 1e-10, 1 - 1e-10)
            ll = n_collapse * np.log(p) + (n_total - n_collapse) * np.log(1 - p)
            return -float(np.sum(ll))

        # 初始猜测：取对数 IM 均值和对数标准差 0.4
        x0 = [float(np.mean(np.log(im_levels))), 0.4]
        result = minimize(
            neg_log_likelihood, x0, method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000},
        )
        if not result.success:
            pass
        median = float(np.exp(result.x[0]))
        results[system] = median
        print(f"  [collapse] {system}: median Sa = {median:.4f} g (beta = {float(result.x[1]):.4f})")
    return results
def _array_from_cell(value: object) -> np.ndarray:
    """把 IDA CSV 中的数组型单元格解析成浮点数组。"""

    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=float)
    if value is None or pd.isna(value):
        return np.asarray([], dtype=float)
    text = str(value).strip()
    if not text:
        return np.asarray([], dtype=float)
    # 只有显式数组格式才按数组 EDP 解析；普通字符串列如 schema、版本号等不能进入数值插值。
    if "[" not in text and "]" not in text and "," not in text:
        return np.asarray([], dtype=float)
    cleaned = text.replace("[", " ").replace("]", " ").replace(",", " ")
    try:
        return np.fromstring(cleaned, sep=" ")
    except ValueError:
        return np.asarray([], dtype=float)


def _format_array_cell(values: np.ndarray) -> str:
    """把插值后的数组 EDP 写回 MDOFModel 可读取的字符串格式。"""

    array = np.asarray(values, dtype=float)
    return "[" + " ".join(f"{value:.10g}" for value in array) + "]"


def _interpolate_cell(lower: object, upper: object, ratio: float) -> object:
    """对单个 EDP 单元格执行线性插值，兼容标量和数组字符串。"""

    lower_array = _array_from_cell(lower)
    upper_array = _array_from_cell(upper)
    if lower_array.size and upper_array.size and lower_array.size == upper_array.size:
        return _format_array_cell(lower_array + ratio * (upper_array - lower_array))
    try:
        lower_value = float(lower)
        upper_value = float(upper)
    except (TypeError, ValueError):
        return lower if ratio <= 0.5 else upper
    return float(lower_value + ratio * (upper_value - lower_value))


def _interpolate_record_group(record_group: pd.DataFrame, target_im: float) -> pd.Series | None:
    """对单条地震记录在目标 Sa 处插值一行 EDP。"""

    group = record_group.sort_values("IM_g").copy()
    if "success" in group.columns:
        group = group[group["success"].astype(bool)]
    if group.empty:
        return None
    im = group["IM_g"].astype(float).to_numpy()
    if target_im < im.min() - 1.0e-10 or target_im > im.max() + 1.0e-10:
        return None
    if np.any(np.isclose(im, target_im, rtol=0.0, atol=1.0e-10)):
        row = group.iloc[int(np.argmin(np.abs(im - target_im)))].copy()
    else:
        upper_index = int(np.searchsorted(im, target_im, side="right"))
        lower_index = max(0, upper_index - 1)
        upper_index = min(upper_index, len(group) - 1)
        lower = group.iloc[lower_index]
        upper = group.iloc[upper_index]
        denom = float(upper["IM_g"]) - float(lower["IM_g"])
        ratio = 0.0 if abs(denom) < 1.0e-12 else (float(target_im) - float(lower["IM_g"])) / denom
        row = lower.copy()
        for column in group.columns:
            if column in {"system", "record", "record_x", "record_y", "EQRecord_X", "EQRecord_Y", "EQRecord"}:
                continue
            row[column] = _interpolate_cell(lower[column], upper[column], ratio)
    row["IM_g"] = float(target_im)
    row["IM"] = float(target_im)
    row["success"] = True
    row["Iffinish"] = True
    if "Iffinish_X" in row.index:
        row["Iffinish_X"] = True
    if "Iffinish_Y" in row.index:
        row["Iffinish_Y"] = True
    return row


def build_loss_intensity_targets(config: StudyConfig, ida: pd.DataFrame) -> pd.DataFrame:
    """生成共同 λ 网格下每个体系对应的目标 Sa 表。

    流程:
    1. 读取 hazard 拟合参数。
    2. 计算各体系在配置上限 ``max_sa_g`` 处对应的 λ。
    3. 取其中较大的 λ 作为共同 λ 下限，保证所有体系目标 Sa 不超过上限。
    4. 从小震年超越频率到该 λ 下限生成指定数量的离散 λ 点。
    5. 对每个 λ 按各体系自己的危险性曲线反算目标 Sa。
    6. 只保留位于已有 IDA 强度范围内的目标点，避免外推。
    """
    # 读取危险性曲线和拟合参数，拟合参数用于 Sa 与 λ 的双向转换。
    hazard = _load_hazard_curve_for_loss(config)
    fit_params = _load_hazard_fit_params(config)

    # λ 上限取三水准锚点中的最大年超越频率，即默认小震 1/50。
    lam_max = max(1.0 / float(value) for value in config.hazard_return_periods_year.values())
    max_sa_g = float(config.loss_intensity_grid.max_sa_g)
    lambda_at_max_sa: list[float] = []
    for system in config.systems:
        fit_row = fit_params[fit_params["system"].astype(str) == system]
        if fit_row.empty:
            continue
        intercept = float(fit_row["intercept"].iloc[0])
        slope = float(fit_row["slope"].iloc[0])
        lambda_at_max_sa.append(float(np.exp(intercept + slope * np.log(max_sa_g))))
    if not lambda_at_max_sa:
        raise ValueError("无法根据 hazard_fit_params.csv 计算损失 λ 网格。")
    # 共同 λ 下限取较大值，避免某个体系在同一 λ 下被推到超过 max_sa_g。
    lam_min = max(lambda_at_max_sa)
    if lam_min >= lam_max:
        raise ValueError(
            f"损失 λ 网格范围无效：Sa={max_sa_g:.3g}g 对应 λ={lam_min:.4g}，"
            f"不小于 λ 上限 {lam_max:.4g}。"
        )

    # 按配置生成离散 λ 网格；当前默认取 20 个对数等距点。
    num_points = max(2, int(config.loss_intensity_grid.num_points))
    if str(config.loss_intensity_grid.scale).lower() == "linear":
        lambda_values = np.linspace(lam_max, lam_min, num_points)
    else:
        lambda_values = np.geomspace(lam_max, lam_min, num_points)

    # 对每个 λ 和结构体系生成目标 Sa。
    rows: list[dict[str, float | str]] = []
    for lam in lambda_values:
        candidate_rows: list[dict[str, float | str]] = []
        keep_lambda = True
        for system in config.systems:
            sys_ida = ida[ida["system"].astype(str) == system]
            if sys_ida.empty:
                keep_lambda = False
                break

            fit_row = fit_params[fit_params["system"].astype(str) == system]
            if fit_row.empty:
                keep_lambda = False
                break
            intercept = float(fit_row["intercept"].iloc[0])
            slope = float(fit_row["slope"].iloc[0])
            target_sa = float(np.exp((np.log(lam) - intercept) / slope))

            im_min = float(sys_ida["IM_g"].astype(float).min())
            im_max = float(sys_ida["IM_g"].astype(float).max())
            if target_sa < im_min - 1.0e-10 or target_sa > im_max + 1.0e-10 or target_sa > max_sa_g + 1.0e-10:
                keep_lambda = False
                break

            candidate_rows.append({
                "system": system,
                "annual_frequency": float(lam),
                "return_period_year": float(1.0 / lam),
                "IM_g": target_sa,
                "target_sa_g": target_sa,
                "target_source": LOSS_TARGET_SOURCE,
            })
        if keep_lambda:
            rows.extend(candidate_rows)

    targets = pd.DataFrame(rows)
    output_path = project_root() / "results" / "loss_intensity_targets.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(output_path, index=False)
    return targets
def interpolate_ida_to_loss_targets(config: StudyConfig, ida: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """把原始 IDA EDP 逐记录插值到共同 λ 对应的目标 Sa。"""

    if ida.empty or targets.empty:
        return ida.iloc[0:0].copy()
    frames: list[pd.Series] = []
    for target in targets.itertuples(index=False):
        system = str(target.system)
        system_ida = ida[ida["system"].astype(str) == system]
        target_im = float(target.IM_g)
        for _, record_group in system_ida.groupby("record", sort=False):
            row = _interpolate_record_group(record_group, target_im)
            if row is None:
                continue
            row["annual_frequency"] = float(target.annual_frequency)
            row["return_period_year"] = float(target.return_period_year)
            row["target_sa_g"] = float(target.target_sa_g)
            row["loss_target_source"] = LOSS_TARGET_SOURCE
            frames.append(row)
    return pd.DataFrame(frames).reset_index(drop=True) if frames else ida.iloc[0:0].copy()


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
    annual_frequency: float | None = None,
) -> Path:
    """返回当前命名规则下的 pelicun 单个损失工况输出目录。"""

    output_root = project_root() / "tmp" / "mdof_pelicun" / system
    if irreparable_residual_drift_ratio is not None:
        safe_irreparable = _safe_case_value(irreparable_residual_drift_ratio, 3)
        output_root = output_root / f"irreparable_{safe_irreparable}"
    if annual_frequency is not None:
        safe_lambda = _safe_case_value(annual_frequency, 8)
        output_root = output_root / f"lambda_{safe_lambda}"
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
    annual_frequency: float | None = None,
) -> list[Path]:
    """返回当前和旧版命名规则下可能存在的 pelicun 输出目录。"""

    preferred = pelicun_case_output_dir(
        system,
        im_value,
        angle_cost_factor,
        angle_time_factor,
        irreparable_residual_drift_ratio,
        annual_frequency,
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
    annual_frequency: float | None = None,
) -> Path:
    """优先返回已有分组损失文件的 pelicun 输出目录。"""

    candidates = _pelicun_case_output_candidates(
        system,
        im_value,
        angle_cost_factor,
        angle_time_factor,
        irreparable_residual_drift_ratio,
        annual_frequency,
    )
    for candidate in candidates:
        if (candidate / "output" / "DV_repair_grp.zip").exists():
            return candidate
    if annual_frequency is not None:
        # 共同 λ 网格下，后续若重新拟合 hazard，当前目标 Sa 可能与既有 pelicun 输出目录中的
        # IM 名称略有差异。构件贡献图真正需要的是同一 λ 工况的分组损失文件，因此在精确目录
        # 未命中时，退回到该 λ 目录下搜索已有 DV_repair_grp.zip，避免静默画出空白图。
        lambda_root = pelicun_case_output_dir(
            system,
            im_value,
            angle_cost_factor,
            angle_time_factor,
            irreparable_residual_drift_ratio,
            annual_frequency,
        ).parent
        if lambda_root.exists():
            matches = sorted(lambda_root.glob("IM_*g/output/DV_repair_grp.zip"))
            if matches:
                return matches[0].parents[1]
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
        if component.category in {"structural", "replaceable_angle", "mrf_imk_rotation_node"}
    }
    if system == "angle_mrf":
        structural_ids.add(custom_angle_component_id(config))
        structural_ids.update(custom_angle_component_ids(config))
    elif system == "model_SC_angle_mrf":
        structural_ids.add(custom_angle_component_id(config))
        structural_ids.update(sc_angle_component_ids(config))
    elif uses_mrf_imk_rotation_components(config, system):
        structural_ids.add(MRF_IMK_NODE_COMPONENT_ID)
        structural_ids.update(mrf_imk_node_component_ids(config))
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
    annual_frequency: float | None = None,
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
        annual_frequency,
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
    annual_frequency: float,
    return_period_year: float,
    target_sa_g: float,
) -> pd.DataFrame:
    """把 MDOFModel 的 pelicun 聚合损失样本转换为项目统一损失表。"""

    replacement = hazus_replacement_parameters(config)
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
        # 恢复与韧性分析直接采用 pelicun 的并行维修时间，不再引入经验放大系数。
        recovery_time = float(parallel_time)
        rows.append(
            {
                "system": system,
                "record": f"pelicun_sample_{sample_index:04d}",
                "IM_g": float(im_value),
                "annual_frequency": float(annual_frequency),
                "return_period_year": float(return_period_year),
                "target_sa_g": float(target_sa_g),
                "loss_target_source": LOSS_TARGET_SOURCE,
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
                "loss_ratio": min(1.0, float(cost) / replacement.replacement_cost_usd),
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
    annual_frequency: float,
    return_period_year: float,
    target_sa_g: float,
) -> pd.DataFrame:
    """当某一强度层全部倒塌或无可用 EDP 时，生成替换状态损失样本。"""

    replacement = hazus_replacement_parameters(config)
    rows = []
    for sample_index in range(sample_count):
        rows.append(
            {
                "system": system,
                "record": f"replacement_sample_{sample_index:04d}",
                "IM_g": float(im_value),
                "annual_frequency": float(annual_frequency),
                "return_period_year": float(return_period_year),
                "target_sa_g": float(target_sa_g),
                "loss_target_source": LOSS_TARGET_SOURCE,
                "angle_cost_factor": float(cost_factor),
                "angle_time_factor": float(time_factor),
                IRREPARABLE_RATIO_COLUMN: float(irreparable_residual_drift_ratio),
                "collapse": True,
                "irreparable": True,
                "repair_cost_total_usd": replacement.replacement_cost_usd,
                "repair_cost_structural_usd": 0.0,
                "repair_cost_nonstructural_usd": 0.0,
                "replacement_cost_collapse_usd": replacement.replacement_cost_usd,
                "replacement_cost_irreparable_usd": 0.0,
                "repair_time_days": replacement.replacement_time_days,
                "repair_time_sequential_days": replacement.replacement_time_days,
                "repair_time_structural_days": 0.0,
                "repair_time_nonstructural_days": 0.0,
                "replacement_time_collapse_days": replacement.replacement_time_days,
                "replacement_time_irreparable_days": 0.0,
                "recovery_time_days": replacement.replacement_time_days,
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

    if uses_mrf_imk_rotation_components(config, system) and config.model_variant != "imk":
        raise ValueError("loss.use_mrf_imk_rotation_components 只能在 model_variant='imk' 的普通 MRF 中使用。")

    output_root = project_root() / "tmp" / "mdof_pelicun" / system
    collapse_source = collapse_ida if collapse_ida is not None else ida
    collapse_csv = _system_ida_csv(config, collapse_source, system, output_root)
    _, collapse_median, collapse_logstd = _collapse_info(config, collapse_csv, output_root)
    loss_ida_csv = _system_ida_csv(config, ida, system, output_root / "loss_targets")
    filtered = pd.read_csv(loss_ida_csv)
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
    replacement = hazus_replacement_parameters(config)
    frames: list[pd.DataFrame] = []

    assessments: dict[float, ProjectPelicunLossAssessment] = {}
    case_rows: list[tuple[float, float, float, float, float, float, float]] = []
    target_column = "annual_frequency" if "annual_frequency" in ida.columns else "IM_g"
    for target_value in sorted(ida.loc[ida["system"] == system, target_column].astype(float).unique(), reverse=target_column == "annual_frequency"):
        ida_group = ida[(ida["system"] == system) & np.isclose(ida[target_column].astype(float), target_value)]
        if ida_group.empty:
            continue
        im_value = float(ida_group["IM_g"].astype(float).iloc[0])
        annual_frequency = float(ida_group["annual_frequency"].astype(float).iloc[0]) if "annual_frequency" in ida_group.columns else float("nan")
        return_period_year = float(ida_group["return_period_year"].astype(float).iloc[0]) if "return_period_year" in ida_group.columns else float("nan")
        target_sa_g = float(ida_group["target_sa_g"].astype(float).iloc[0]) if "target_sa_g" in ida_group.columns else im_value
        cost_factors = config.loss.angle_cost_factor_scenarios if system == "angle_mrf" else [1.0]
        time_factors = config.loss.angle_time_factor_scenarios if system == "angle_mrf" else [1.0]
        for irreparable_ratio in config.loss.irreparable_residual_drift_ratios:
            for cost_factor in cost_factors:
                for time_factor in time_factors:
                    case_rows.append((
                        float(im_value),
                        float(cost_factor),
                        float(time_factor),
                        float(irreparable_ratio),
                        float(annual_frequency),
                        float(return_period_year),
                        float(target_sa_g),
                    ))

    for im_value, cost_factor, time_factor, irreparable_ratio, annual_frequency, return_period_year, target_sa_g in tqdm(
        case_rows,
        desc=f"Loss {system}",
        unit="case",
        dynamic_ncols=True,
    ):
        if "annual_frequency" in ida.columns and np.isfinite(annual_frequency):
            ida_group = ida[(ida["system"] == system) & np.isclose(ida["annual_frequency"].astype(float), annual_frequency)]
        else:
            ida_group = ida[(ida["system"] == system) & np.isclose(ida["IM_g"].astype(float), im_value)]
        if irreparable_ratio not in assessments:
            assessments[irreparable_ratio] = ProjectPelicunLossAssessment(
                NumOfStories=config.num_stories,
                FloorArea_sqft=config.building.story_area_m2 * M2_TO_FT2,
                OccupancyType=_mdof_occupancy(config),
                SampleSize=config.loss.samples_per_case,
                Seed=config.loss.rng_seed,
                IrreparableMedian=irreparable_ratio,
            )
        assessment = assessments[irreparable_ratio]
        output_dir = pelicun_case_output_dir(system, im_value, cost_factor, time_factor, irreparable_ratio, annual_frequency)
        custom_components = _custom_components_for_system(
            config,
            system,
            float(cost_factor),
            float(time_factor),
        )

        try:
            results = assessment.LossAssessment(
                IdaCsv=loss_ida_csv,
                ImLevel=float(im_value),
                StructuralCmp=struct_cmp,
                CustomComponents=custom_components,
                ReplacementCost=replacement.replacement_cost_usd,
                ReplacementTime=replacement.replacement_time_days,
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
                    float(annual_frequency),
                    float(return_period_year),
                    float(target_sa_g),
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
                    float(annual_frequency),
                    float(return_period_year),
                    float(target_sa_g),
                )
            )
    return frames


def _expected_loss_case_index(config: StudyConfig, ida: pd.DataFrame) -> pd.MultiIndex:
    """根据当前 IDA 结果生成损失评估应覆盖的工况索引。"""

    index_names = ["system", "angle_cost_factor", "angle_time_factor", IRREPARABLE_RATIO_COLUMN, "annual_frequency"]
    rows: list[tuple[str, float, float, float, float]] = []
    if ida.empty or "system" not in ida.columns:
        return pd.MultiIndex.from_tuples([], names=index_names)
    for system in config.systems:
        system_ida = ida.loc[ida["system"] == system]
        if system_ida.empty:
            continue
        cost_factors = config.loss.angle_cost_factor_scenarios if system == "angle_mrf" else [1.0]
        time_factors = config.loss.angle_time_factor_scenarios if system == "angle_mrf" else [1.0]
        target_column = "annual_frequency" if "annual_frequency" in system_ida.columns else "IM_g"
        target_values = sorted(system_ida[target_column].astype(float).round(12).unique(), reverse=target_column == "annual_frequency")
        for irreparable_ratio in config.loss.irreparable_residual_drift_ratios:
            for cost_factor in cost_factors:
                for time_factor in time_factors:
                    for target_value in target_values:
                        rows.append(
                            (
                                system,
                                round(float(cost_factor), 8),
                                round(float(time_factor), 8),
                                round(float(irreparable_ratio), 8),
                                round(float(target_value), 12),
                            )
                        )
    return pd.MultiIndex.from_tuples(rows, names=index_names)


def _required_loss_columns() -> set[str]:
    """返回可复用损失结果必须包含的列名。"""

    return {
        "system",
        "IM_g",
        "annual_frequency",
        "return_period_year",
        "target_sa_g",
        "loss_target_source",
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

    index_columns = ["system", "angle_cost_factor", "angle_time_factor", IRREPARABLE_RATIO_COLUMN, "annual_frequency"]
    required_columns = set(index_columns)
    if loss.empty or not required_columns.issubset(loss.columns):
        return pd.MultiIndex.from_tuples([], names=index_columns)
    normalized = loss.loc[:, index_columns].copy()
    normalized["system"] = normalized["system"].astype(str)
    normalized["angle_cost_factor"] = normalized["angle_cost_factor"].astype(float).round(8)
    normalized["angle_time_factor"] = normalized["angle_time_factor"].astype(float).round(8)
    normalized[IRREPARABLE_RATIO_COLUMN] = normalized[IRREPARABLE_RATIO_COLUMN].astype(float).round(8)
    normalized["annual_frequency"] = normalized["annual_frequency"].astype(float).round(12)
    return pd.MultiIndex.from_frame(normalized.drop_duplicates())


def synchronize_recovery_time_with_parallel_repair(loss: pd.DataFrame) -> pd.DataFrame:
    """将恢复时间统一迁移为 pelicun 的并行维修时间。

    输入为保留既有列结构的损失样本表，输出为副本；费用、损伤状态、概率样本以及并行和
    顺序维修时间均不改变，仅更新 ``recovery_time_days`` 的语义。
    """

    migrated = loss.copy()
    if migrated.empty or "repair_time_days" not in migrated.columns:
        return migrated
    migrated["recovery_time_days"] = pd.to_numeric(
        migrated["repair_time_days"],
        errors="coerce",
    )
    return migrated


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
    observed["annual_frequency"] = observed["annual_frequency"].astype(float).round(12)
    observed["angle_cost_factor"] = observed["angle_cost_factor"].astype(float).round(8)
    observed["angle_time_factor"] = observed["angle_time_factor"].astype(float).round(8)
    observed[IRREPARABLE_RATIO_COLUMN] = observed[IRREPARABLE_RATIO_COLUMN].astype(float).round(8)
    counts = observed.groupby(["system", "angle_cost_factor", "angle_time_factor", IRREPARABLE_RATIO_COLUMN, "annual_frequency"]).size()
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
            round(float(row.annual_frequency), 12),
        )
        in complete_keys
        for row in observed.itertuples(index=False)
    ]
    reusable = loss.loc[keep].copy().reset_index(drop=True)
    return synchronize_recovery_time_with_parallel_repair(reusable)


def missing_loss_case_index(config: StudyConfig, ida: pd.DataFrame, loss_path: Path) -> pd.MultiIndex:
    """返回损失评估中仍缺失的 ``system-factor-lambda`` 工况。"""

    expected = _expected_loss_case_index(config, ida)
    reusable = reusable_loss_results(config, ida, loss_path)
    return expected.difference(_loss_case_index_from_frame(reusable))


def filter_ida_for_loss_cases(ida: pd.DataFrame, cases: pd.MultiIndex) -> pd.DataFrame:
    """按缺失损失工况筛选需要重新进入 pelicun 的 IDA 行。"""

    if ida.empty or len(cases) == 0:
        return ida.iloc[0:0].copy()
    needed = {(str(system), round(float(annual_frequency), 12)) for system, _, _, _, annual_frequency in cases.to_list()}
    target_column = "annual_frequency" if "annual_frequency" in ida.columns else "IM_g"
    mask = [
        (str(row.system), round(float(getattr(row, target_column)), 12)) in needed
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
            round(float(row.annual_frequency), 12),
        )
        for row in new.itertuples(index=False)
    }
    keep = [
        (
            str(row.system),
            round(float(row.angle_cost_factor), 8),
            round(float(row.angle_time_factor), 8),
            round(float(getattr(row, IRREPARABLE_RATIO_COLUMN)), 8),
            round(float(row.annual_frequency), 12),
        )
        not in new_keys
        for row in existing.itertuples(index=False)
    ]
    merged = pd.concat([existing.loc[keep], new], ignore_index=True)
    sort_columns = [
        column
        for column in ["system", IRREPARABLE_RATIO_COLUMN, "annual_frequency", "IM_g", "angle_cost_factor", "angle_time_factor", "record"]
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
