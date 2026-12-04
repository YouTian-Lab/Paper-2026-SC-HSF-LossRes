"""结构构件清单与自定义角钢构件参数。

标准 FEMA P-58 结构构件在这里按配置转换为构件 ID、数量和布置位置；它们的
易损性、修复费用和修复工期全部由 pelicun 自带数据库提供。非结构构件由
MDOFModel 的 ``PelicunLossAssessment.LossAssessment`` 通过 NormQtyPact 自动生成，
不在本模块中重复定义。只有 ``CUSTOM.REPLACEABLE_ANGLE`` 这类数据库中不存在的新构件，
才由 `components.py` 提供易损性和后果参数。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from MDOFModel.loss.PelicunLossAssessment import PelicunLossAssessment
from pelicun.assessment import DLCalculationAssessment

from .config import StudyConfig
from .models.opensees_imk_common import beam_imk_damage_rotation_limit_states
from .utils import project_root


# 整栋建筑的构件清单和可更换角钢的易损性、维修费用及工时。
DIRECTIONS = ["1", "2"]
FRAME_COUNT_PER_DIRECTION = 5.0
BAY_COUNT_PER_FRAME = 4.0
COLUMN_COUNT_PER_DIRECTION = 5.0
MRF_ONE_SIDE_CONNECTIONS_PER_FRAME = 2.0
MRF_TWO_SIDE_CONNECTIONS_PER_FRAME = 3.0
CUSTOM_ANGLE_COMPONENT_ID = "CUSTOM.REPLACEABLE_ANGLE"
CUSTOM_ANGLE_HINGE_POSITIONS_PER_FRAME = 8.0
CUSTOM_ANGLE_EDP_TYPES = ["PRA1", "PRA2", "PRA3", "PRA4", "PRA5", "PRA6", "PRA7", "PRA8"]
CUSTOM_ANGLE_DEMAND_TYPE = "Peak Link Rotation Angle"
CUSTOM_ANGLE_DEMAND_UNIT = "rad"
CUSTOM_ANGLE_LIMIT_STATES = None
CUSTOM_ANGLE_LIMIT_STATE_STRAIN_MULTIPLIERS = [3.0, 6.5, 15.0]
CUSTOM_ANGLE_BETA = 0.4
CUSTOM_ANGLE_BASE_COST_USD = [250.0, 1000.0, 1800.0]
CUSTOM_ANGLE_BASE_TIME_DAYS = [0.15, 0.5, 1.0]
CUSTOM_ANGLE_COST_BETA = 0.3
CUSTOM_ANGLE_TIME_BETA = 0.4


SC_ANGLE_OUTER_EDP_TYPES = ("PRA1", "PRA2", "PRA7", "PRA8")
MRF_IMK_NODE_COMPONENT_ID = "CUSTOM.MRF_IMK_NODE"
MRF_IMK_SOURCE_PID_LIMIT_STATES = (0.03, 0.04, 0.05)
MRF_IMK_ROTATION_LIMIT_STATES = MRF_IMK_SOURCE_PID_LIMIT_STATES
MRF_IMK_ROTATION_BETA = 0.30
MRF_IMK_ROTATION_CALIBRATION_SCHEMA = "mrf_imk_pushover_rotation_thresholds_v1"
MRF_IMK_ONE_SIDE_SOURCE_ID = "B.10.35.021"
MRF_IMK_TWO_SIDE_SOURCE_ID = "B.10.35.031"
MRF_IMK_NODE_DEMAND_GROUPS = (
    ("PRA1", ("PRA1",), MRF_IMK_ONE_SIDE_SOURCE_ID, "Exterior one-sided IMK connection at left frame edge"),
    ("PRA2", ("PRA2",), MRF_IMK_TWO_SIDE_SOURCE_ID, "Interior IMK connection half at bay 1 right end"),
    ("PRA3", ("PRA3",), MRF_IMK_TWO_SIDE_SOURCE_ID, "Interior IMK connection half at bay 2 left end"),
    ("PRA4", ("PRA4",), MRF_IMK_TWO_SIDE_SOURCE_ID, "Interior IMK connection half at bay 2 right end"),
    ("PRA5", ("PRA5",), MRF_IMK_TWO_SIDE_SOURCE_ID, "Interior IMK connection half at bay 3 left end"),
    ("PRA6", ("PRA6",), MRF_IMK_TWO_SIDE_SOURCE_ID, "Interior IMK connection half at bay 3 right end"),
    ("PRA7", ("PRA7",), MRF_IMK_TWO_SIDE_SOURCE_ID, "Interior IMK connection half at bay 4 left end"),
    ("PRA8", ("PRA8",), MRF_IMK_ONE_SIDE_SOURCE_ID, "Exterior one-sided IMK connection at right frame edge"),
)
MRF_IMK_HALF_CONSEQUENCE_EDP_TYPES = ("PRA2", "PRA3", "PRA4", "PRA5", "PRA6", "PRA7")


def component_directions(config: StudyConfig) -> tuple[str, ...]:
    """返回构件数量清单中使用的需求方向编号。"""

    return tuple(str(direction) for direction in config.components.directions)


def custom_angle_component_id(config: StudyConfig) -> str:
    """返回自定义角钢节点铰构件的基础 ID。"""

    return config.custom_angle.component_id


def angle_rotation_edp_types(config: StudyConfig) -> tuple[str, ...]:
    """返回角钢节点铰对应的自定义转角 EDP 名称。"""

    return tuple(str(edp_type) for edp_type in config.custom_angle.edp_types)


def custom_angle_component_ids(config: StudyConfig) -> tuple[str, ...]:
    """返回 pelicun 内部使用的位置化角钢节点铰构件 ID。"""

    component_id = custom_angle_component_id(config)
    return tuple(f"{component_id}.{edp_type}" for edp_type in angle_rotation_edp_types(config))


def custom_angle_limit_states(config: StudyConfig) -> tuple[float, ...]:
    """返回自定义角钢节点铰的 DS1--DS3 转角阈值。

    若配置显式给出 ``custom_angle.limit_states``，则优先使用该组试验或研究值；
    否则按角钢屈服应变和配置中的应变倍数自动计算。
    """

    explicit = config.custom_angle.limit_states
    if explicit is not None:
        values = tuple(float(value) for value in explicit)
    else:
        yield_strain = (
            config.materials.replaceable_angle_yield_strength_mpa
            / config.materials.elastic_modulus_mpa
        )
        values = tuple(
            float(multiplier) * yield_strain
            for multiplier in config.custom_angle.limit_state_strain_multipliers
        )
    if len(values) != 3 or any(value <= 0.0 for value in values):
        raise ValueError("自定义角钢节点必须定义三个正数损伤状态转角阈值。")
    if not values[0] < values[1] < values[2]:
        raise ValueError("自定义角钢节点损伤状态转角阈值必须满足 DS1 < DS2 < DS3。")
    return values


def _component_id_for_edp_type(config: StudyConfig, edp_type: str) -> str:
    """返回指定角钢 EDP 对应的位置化构件 ID。"""

    return f"{custom_angle_component_id(config)}.{str(edp_type)}"


def component_ids_for_edp_types(config: StudyConfig, edp_types: tuple[str, ...]) -> tuple[str, ...]:
    """返回指定角钢 EDP 子集对应的位置化构件 ID。"""

    return tuple(_component_id_for_edp_type(config, edp_type) for edp_type in edp_types)


def sc_angle_rotation_edp_types(config: StudyConfig) -> tuple[str, ...]:
    """返回 SC 体系中需要计入损失的外侧角钢节点 EDP。"""

    allowed = set(angle_rotation_edp_types(config))
    missing = [edp_type for edp_type in SC_ANGLE_OUTER_EDP_TYPES if edp_type not in allowed]
    if missing:
        raise ValueError(f"SC 角钢节点缺少外侧 EDP 定义: {missing!r}")
    return SC_ANGLE_OUTER_EDP_TYPES


def sc_angle_component_ids(config: StudyConfig) -> tuple[str, ...]:
    """返回 SC 体系外侧角钢节点的位置化构件 ID。"""

    return component_ids_for_edp_types(config, sc_angle_rotation_edp_types(config))


def mrf_imk_rotation_edp_types(config: StudyConfig) -> tuple[str, ...]:
    """返回普通 MRF 中 IMK 梁端铰需要记录的 8 个基础转角 EDP。"""

    edp_types = angle_rotation_edp_types(config)
    expected_count = int(config.components.bay_count_per_frame) * 2
    if len(edp_types) != expected_count:
        raise ValueError("普通 MRF IMK 梁端转角 EDP 数量必须等于 components.bay_count_per_frame * 2。")
    return edp_types


def mrf_imk_node_edp_groups(config: StudyConfig) -> tuple[tuple[str, tuple[str, ...], str, str], ...]:
    """返回普通 MRF 8 个梁端 IMK 节点构件与基础转角 EDP 的映射关系。"""

    available = set(mrf_imk_rotation_edp_types(config))
    missing = sorted({edp for _, edps, _, _ in MRF_IMK_NODE_DEMAND_GROUPS for edp in edps} - available)
    if missing:
        raise ValueError(f"普通 MRF IMK 节点损失缺少基础转角 EDP: {missing!r}")
    return MRF_IMK_NODE_DEMAND_GROUPS


def mrf_imk_node_edp_types(config: StudyConfig) -> tuple[str, ...]:
    """返回普通 MRF 损失分析中使用的 8 个梁端节点转角 EDP。"""

    return tuple(edp_type for edp_type, _, _, _ in mrf_imk_node_edp_groups(config))


def mrf_imk_node_component_id(edp_type: str) -> str:
    """返回普通 MRF IMK 转角节点在 pelicun 中使用的位置化构件 ID。"""

    return f"{MRF_IMK_NODE_COMPONENT_ID}.{str(edp_type)}"


def mrf_imk_node_component_ids(config: StudyConfig) -> tuple[str, ...]:
    """返回普通 MRF IMK 转角节点的全部位置化构件 ID。"""

    return tuple(mrf_imk_node_component_id(edp_type) for edp_type in mrf_imk_node_edp_types(config))


def uses_mrf_imk_rotation_components(config: StudyConfig, system: str) -> bool:
    """判断指定体系是否在损失分析中使用 IMK 转角节点替代 FEMA 内置钢节点。"""

    return system == "mrf" and bool(config.loss.use_mrf_imk_rotation_components)


def mrf_imk_rotation_calibration_path() -> Path:
    """返回普通 MRF IMK 节点转角阈值标定结果文件路径。"""

    return project_root() / "results" / "mrf_imk_rotation_loss_thresholds.csv"


def mrf_imk_rotation_limit_states_by_edp(config: StudyConfig, *, require_calibrated: bool = False) -> dict[str, tuple[float, ...]]:
    """返回普通 MRF 每个物理 IMK 节点的转角损伤阈值。

    标定文件由静力推覆阶段生成。若只是模型展示或配置预览，可允许回退到 FEMA
    PID 源阈值；真正进入损失分析时应要求标定文件存在，避免把 PID 误作转角。
    """

    default = {
        edp_type: tuple(float(value) for value in MRF_IMK_ROTATION_LIMIT_STATES)
        for edp_type in mrf_imk_node_edp_types(config)
    }
    path = mrf_imk_rotation_calibration_path()
    if not path.exists():
        if require_calibrated:
            raise FileNotFoundError(
                f"缺少普通 MRF IMK 节点转角阈值标定文件：{path}。请先运行 workflow.run_pushover_stage(cfg)。"
            )
        return default

    frame = pd.read_csv(path)
    if "calibration_schema" not in frame.columns or not frame["calibration_schema"].eq(MRF_IMK_ROTATION_CALIBRATION_SCHEMA).all():
        if require_calibrated:
            raise ValueError(f"普通 MRF IMK 节点转角阈值标定文件 schema 不是当前版本：{path}")
        return default

    thresholds: dict[str, tuple[float, ...]] = {}
    for edp_type in mrf_imk_node_edp_types(config):
        group = frame.loc[frame["edp_type"].astype(str) == edp_type].sort_values("ds_index")
        values = pd.to_numeric(group["rotation_threshold_rad"], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size != len(MRF_IMK_SOURCE_PID_LIMIT_STATES):
            if require_calibrated:
                raise ValueError(f"普通 MRF IMK 节点 {edp_type} 的标定阈值数量不完整：{path}")
            return default
        thresholds[edp_type] = tuple(float(value) for value in values)
    return thresholds


def mrf_imk_rotation_limit_state_summary(config: StudyConfig, *, require_calibrated: bool = False) -> tuple[float, ...]:
    """返回用于汇总绘图的普通 MRF IMK 节点转角阈值中位数。"""

    by_edp = mrf_imk_rotation_limit_states_by_edp(config, require_calibrated=require_calibrated)
    matrix = pd.DataFrame(by_edp).T.to_numpy(dtype=float)
    return tuple(float(pd.Series(matrix[:, index]).median()) for index in range(matrix.shape[1]))


def mrf_imk_direct_rotation_limit_states_by_edp(config: StudyConfig) -> dict[str, tuple[float, ...]]:
    """按 IMK 骨架参数直接返回普通 MRF 物理节点转角损伤阈值。

    DS1--DS3 分别取 ``theta_y``、``theta_y + 0.5 theta_p`` 和
    ``theta_y + theta_p``。这里的 ``theta_y`` 由 ``|My| / Ke`` 得到，
    ``theta_p`` 取 IMK 参数中的预峰值塑性转角；正负向分别计算后取较小值。
    每个梁端构件直接采用自身梁端阈值，再对 1--6 层取中位数作为该梁端位置的
    pelicun fragility 中值。
    """

    base_edp_limit_states: dict[str, list[tuple[float, float, float]]] = {
        edp_type: [] for edp_type in mrf_imk_rotation_edp_types(config)
    }
    for story in range(1, config.num_stories + 1):
        for bay in range(1, int(config.components.bay_count_per_frame) + 1):
            thresholds = beam_imk_damage_rotation_limit_states(story, bay, config.materials)
            base_edp_limit_states[f"PRA{2 * bay - 1}"].append(thresholds)
            base_edp_limit_states[f"PRA{2 * bay}"].append(thresholds)

    grouped: dict[str, tuple[float, ...]] = {}
    for edp_type, base_edp_types, _, _ in mrf_imk_node_edp_groups(config):
        story_values: list[tuple[float, float, float]] = []
        for story_index in range(config.num_stories):
            candidates = [base_edp_limit_states[base_edp][story_index] for base_edp in base_edp_types]
            story_values.append(
                tuple(float(pd.Series([values[ds_index] for values in candidates]).mean()) for ds_index in range(3))
            )
        matrix = pd.DataFrame(story_values).to_numpy(dtype=float)
        grouped[edp_type] = tuple(float(pd.Series(matrix[:, index]).median()) for index in range(3))
    return grouped


def mrf_imk_direct_rotation_limit_state_summary(config: StudyConfig) -> tuple[float, ...]:
    """返回普通 MRF IMK 直接转角阈值的全节点中位数，用于绘图参考线。"""

    by_edp = mrf_imk_direct_rotation_limit_states_by_edp(config)
    matrix = pd.DataFrame(by_edp).T.to_numpy(dtype=float)
    return tuple(float(pd.Series(matrix[:, index]).median()) for index in range(matrix.shape[1]))


def mrf_imk_rotation_limit_states_by_edp(config: StudyConfig, *, require_calibrated: bool = False) -> dict[str, tuple[float, ...]]:
    """兼容旧接口，返回由 IMK 骨架曲线直接计算的普通 MRF 节点阈值。

    旧版本曾在这里读取静力推覆标定文件；当前参数 ``require_calibrated`` 仅为兼容
    历史调用保留，不再触发文件读取。
    """

    del require_calibrated
    return mrf_imk_direct_rotation_limit_states_by_edp(config)


def mrf_imk_rotation_limit_state_summary(config: StudyConfig, *, require_calibrated: bool = False) -> tuple[float, ...]:
    """兼容旧接口，返回 IMK 直接阈值的全节点中位数。"""

    del require_calibrated
    return mrf_imk_direct_rotation_limit_state_summary(config)


@dataclass(frozen=True)
class PelicunComponent:
    """pelicun 构件数量模型中的一行构件布置。"""

    component_id: str
    name: str
    category: str
    units: str
    location: str
    direction: str
    quantity: float
    comment: str = ""
    edp_type: str = ""
    repair_consequence_scale: float = 1.0


@dataclass(frozen=True)
class CustomAngleModel:
    """自定义梁端角钢节点铰构件的易损性和修复后果参数。"""

    component_id: str
    edp_type: str
    demand_type: str
    demand_unit: str
    limit_states: tuple[float, ...]
    beta: float
    base_cost_usd: tuple[float, ...]
    base_time_days: tuple[float, ...]
    cost_beta: float
    time_beta: float


def _story_range(config: StudyConfig) -> str:
    """返回 pelicun 数量文件中使用的楼层范围字符串。"""

    return f"1--{config.num_stories}"


def _expand_story_locations(location: str, config: StudyConfig) -> list[str]:
    """把 ``1--6`` 这样的楼层范围展开为逐层位置。"""

    text = str(location)
    if "--" not in text:
        return [text]
    start, end = [int(value) for value in text.split("--", maxsplit=1)]
    return [str(story) for story in range(start, min(end, config.num_stories) + 1)]


def standard_components(config: StudyConfig) -> list[PelicunComponent]:
    """生成已有 FEMA P-58 结构构件的数量清单。

    这里不包含任何易损性或后果函数参数；这些数据在 pelicun 的
    FEMA P-58 数据库中通过完整构件 ID 自动查找。隔墙、吊顶、管线、电梯等
    非结构构件由 MDOFModel 损失评估函数自动生成，不在这里手工列出。
    """

    stories = _story_range(config)
    directions = component_directions(config)
    frame_count = config.components.frame_count_per_direction
    one_side_connections = config.components.mrf_one_side_connections_per_frame * frame_count
    two_side_connections = config.components.mrf_two_side_connections_per_frame * frame_count
    column_bases_per_direction = (
        frame_count * config.components.column_count_per_direction
    ) / len(directions)

    components: list[PelicunComponent] = []
    for direction in directions:
        components.extend(
            [
                PelicunComponent(
                    "B.10.35.021",
                    "Post-Northridge welded steel moment connection, beam one side",
                    "structural",
                    "ea",
                    stories,
                    direction,
                    one_side_connections,
                ),
                PelicunComponent(
                    "B.10.35.031",
                    "Post-Northridge welded steel moment connection, beams both sides",
                    "structural",
                    "ea",
                    stories,
                    direction,
                    two_side_connections,
                ),
                PelicunComponent(
                    "B.10.31.011b",
                    "Steel column base plates",
                    "structural",
                    "ea",
                    "1",
                    direction,
                    column_bases_per_direction,
                    "Physical column bases are split equally across two directional demand entries.",
                ),
            ]
        )
    return components


def column_base_components(config: StudyConfig) -> list[PelicunComponent]:
    """返回按配置双向分摊后的整栋柱脚构件数量。"""

    directions = component_directions(config)
    column_bases_per_direction = (
        config.components.frame_count_per_direction * config.components.column_count_per_direction
    ) / len(directions)
    return [
        PelicunComponent(
            "B.10.31.011b",
            "Steel column base plates",
            "structural",
            "ea",
            "1",
            direction,
            column_bases_per_direction,
            "Physical column bases are split equally across two directional demand entries.",
        )
        for direction in directions
    ]


def angle_components(config: StudyConfig) -> list[PelicunComponent]:
    """返回两个方向的自定义可更换角钢节点铰构件数量清单行。

    ``CUSTOM.REPLACEABLE_ANGLE.PRA1`` 至 ``PRA8`` 是 pelicun 内部使用的
    8 个位置化构件 ID；它们共同代表 ``CUSTOM.REPLACEABLE_ANGLE`` 这一类
    梁端可更换角钢节点铰构件。
    """

    edp_types = angle_rotation_edp_types(config)
    if len(edp_types) != int(config.custom_angle.hinge_positions_per_frame):
        raise ValueError("custom_angle.edp_types 数量必须等于 custom_angle.hinge_positions_per_frame。")
    return angle_components_for_edp_types(config, edp_types)


def angle_components_for_edp_types(config: StudyConfig, edp_types: tuple[str, ...]) -> list[PelicunComponent]:
    """按指定角钢 EDP 子集生成位置化角钢构件。"""

    components: list[PelicunComponent] = []
    allowed = set(angle_rotation_edp_types(config))
    invalid = [edp_type for edp_type in edp_types if edp_type not in allowed]
    if invalid:
        raise ValueError(f"未识别的角钢 EDP 类型: {invalid!r}")
    for direction in component_directions(config):
        for edp_type in edp_types:
            components.append(
                PelicunComponent(
                    _component_id_for_edp_type(config, edp_type),
                    f"Replaceable angle beam-end hinge {edp_type}",
                    "replaceable_angle",
                    "ea",
                    _story_range(config),
                    direction,
                    config.components.frame_count_per_direction,
                    "One beam-end replaceable angle hinge position across configured frames.",
                    edp_type,
                )
            )
    return components


def sc_angle_components(config: StudyConfig) -> list[PelicunComponent]:
    """返回 SC 体系中仅外侧两跨角钢节点的构件清单。"""

    return angle_components_for_edp_types(config, sc_angle_rotation_edp_types(config))


def mrf_imk_node_components(config: StudyConfig) -> list[PelicunComponent]:
    """返回普通 MRF 基于 IMK 转角需求的 8 个梁端钢梁柱节点构件清单。"""

    components: list[PelicunComponent] = []
    for direction in component_directions(config):
        for edp_type, _, source_id, comment in mrf_imk_node_edp_groups(config):
            repair_scale = 0.5 if edp_type in MRF_IMK_HALF_CONSEQUENCE_EDP_TYPES else 1.0
            components.append(
                PelicunComponent(
                    mrf_imk_node_component_id(edp_type),
                    f"IMK rotation-based steel moment connection {edp_type}",
                    "mrf_imk_rotation_node",
                    "ea",
                    _story_range(config),
                    direction,
                    config.components.frame_count_per_direction,
                    f"{comment}; cloned from FEMA P-58 {source_id}.",
                    edp_type,
                    repair_scale,
                )
            )
    return components


def custom_angle_total_quantity(config: StudyConfig) -> float:
    """返回整栋建筑中自定义可更换角钢构件的总数量。"""

    return (
        config.components.frame_count_per_direction
        * config.custom_angle.hinge_positions_per_frame
        * len(component_directions(config))
        * config.num_stories
    )


def component_inventory(config: StudyConfig, system: str) -> list[PelicunComponent]:
    """生成指定结构体系的 pelicun 构件数量清单。"""

    if system == "angle_mrf":
        return [
            *column_base_components(config),
            *angle_components(config),
        ]
    if system == "model_SC_angle_mrf":
        return [
            *column_base_components(config),
            *sc_angle_components(config),
        ]
    if uses_mrf_imk_rotation_components(config, system):
        return [
            *column_base_components(config),
            *mrf_imk_node_components(config),
        ]
    return standard_components(config)


def component_assignment_frame(config: StudyConfig, system: str) -> pd.DataFrame:
    """将构件清单转换为 pelicun 的 component assignment 表。"""

    rows = []
    for component in component_inventory(config, system):
        rows.append(
            {
                "ID": component.component_id,
                "Units": component.units,
                "Location": component.location,
                "Direction": component.direction,
                "Theta_0": component.quantity,
                "Family": "",
                "Theta_1": "",
                "Comment": component.comment or component.name,
            }
        )
    return pd.DataFrame(rows).set_index("ID")


def custom_angle_model(
    config: StudyConfig,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
    component_id: str | None = None,
    edp_type: str | None = None,
) -> CustomAngleModel:
    """返回按独立费用系数和工期系数缩放后的自定义角钢参数。"""

    angle = config.custom_angle
    return CustomAngleModel(
        component_id=component_id or angle.component_id,
        edp_type=edp_type or angle.edp_types[0],
        demand_type=angle.demand_type,
        demand_unit=angle.demand_unit,
        limit_states=custom_angle_limit_states(config),
        beta=float(angle.beta),
        base_cost_usd=tuple(angle_cost_factor * float(value) for value in angle.base_cost_usd),
        base_time_days=tuple(angle_time_factor * float(value) for value in angle.base_time_days),
        cost_beta=float(angle.cost_beta),
        time_beta=float(angle.time_beta),
    )


def custom_angle_components_for_mdof(
    config: StudyConfig,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
) -> pd.DataFrame:
    """生成 MDOFModel ``LossAssessment(CustomComponents=...)`` 需要的角钢构件表。

    每层、每方向、每个梁端位置输入一行位置化自定义构件，需求类型为 IDA 中的
    ``PRA1`` 至 ``PRA8``。每行数量来自 ``components.frame_count_per_direction``，
    表示同一方向各榀框架中相同梁端位置的角钢节点铰构件数量。
    """

    return custom_angle_components_for_mdof_edp_types(
        config,
        angle_rotation_edp_types(config),
        angle_cost_factor=angle_cost_factor,
        angle_time_factor=angle_time_factor,
    )


def custom_angle_components_for_mdof_edp_types(
    config: StudyConfig,
    edp_types_subset: tuple[str, ...],
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
) -> pd.DataFrame:
    """按指定角钢 EDP 子集生成 MDOFModel 需要的自定义构件表。"""

    cmp_ids: list[str] = []
    edp_types: list[str] = []
    locs: list[str] = []
    dirs: list[str] = []
    qtys: list[float] = []
    units: list[str] = []
    frag_theta_0: list[tuple[float, ...]] = []
    frag_theta_1: list[tuple[float, ...]] = []
    cost_theta_0: list[tuple[float, ...]] = []
    cost_theta_1: list[tuple[float, ...]] = []
    time_theta_0: list[tuple[float, ...]] = []
    time_theta_1: list[tuple[float, ...]] = []
    demand_offset: list[int] = []
    demand_directional: list[int] = []

    for component in angle_components_for_edp_types(config, edp_types_subset):
        model = custom_angle_model(
            config,
            angle_cost_factor=angle_cost_factor,
            angle_time_factor=angle_time_factor,
            component_id=component.component_id,
            edp_type=component.edp_type,
        )
        for loc in _expand_story_locations(component.location, config):
            cmp_ids.append(component.component_id)
            edp_types.append(model.edp_type)
            locs.append(loc)
            dirs.append(component.direction)
            qtys.append(float(component.quantity))
            units.append(component.units)
            frag_theta_0.append(model.limit_states)
            frag_theta_1.append(tuple(model.beta for _ in model.limit_states))
            cost_theta_0.append(model.base_cost_usd)
            cost_theta_1.append(tuple(model.cost_beta for _ in model.base_cost_usd))
            time_theta_0.append(model.base_time_days)
            time_theta_1.append(tuple(model.time_beta for _ in model.base_time_days))
            demand_offset.append(0)
            demand_directional.append(1)

    return PelicunLossAssessment.make_custom_cmp(
        cmp_id_list=cmp_ids,
        edp_type_list=edp_types,
        loc_list=locs,
        dir_list=dirs,
        qty_list=qtys,
        frag_theta_0=frag_theta_0,
        frag_theta_1=frag_theta_1,
        cost_theta_0=cost_theta_0,
        cost_theta_1=cost_theta_1,
        time_theta_0=time_theta_0,
        time_theta_1=time_theta_1,
        unit_list=units,
        demand_offset=demand_offset,
        demand_directional=demand_directional,
    )


def sc_angle_components_for_mdof(
    config: StudyConfig,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
) -> pd.DataFrame:
    """生成 SC 体系外侧角钢节点的自定义构件表。"""

    return custom_angle_components_for_mdof_edp_types(
        config,
        sc_angle_rotation_edp_types(config),
        angle_cost_factor=angle_cost_factor,
        angle_time_factor=angle_time_factor,
    )


def mrf_imk_node_components_for_mdof(config: StudyConfig) -> pd.DataFrame:
    """生成普通 MRF IMK 转角节点传给 MDOFModel 的自定义构件表。

    该表只负责数量、需求类型和基础 fragility 占位；损失模块会根据
    ``fema_source_component_id`` 克隆 FEMA P-58 原始后果函数，避免把带数量区间的
    Cost/Time 数据简化为单一数值。
    """

    cmp_ids: list[str] = []
    edp_types: list[str] = []
    locs: list[str] = []
    dirs: list[str] = []
    qtys: list[float] = []
    units: list[str] = []
    source_ids: list[str] = []
    comments: list[str] = []
    repair_scales: list[float] = []
    frag_theta_0: list[tuple[float, ...]] = []
    frag_theta_1: list[tuple[float, ...]] = []
    direct_limit_states = mrf_imk_direct_rotation_limit_states_by_edp(config)
    zero_consequence = tuple(0.0 for _ in MRF_IMK_SOURCE_PID_LIMIT_STATES)
    source_by_edp = {
        edp_type: source_id
        for edp_type, _, source_id, _ in mrf_imk_node_edp_groups(config)
    }

    for component in mrf_imk_node_components(config):
        source_id = source_by_edp[component.edp_type]
        for loc in _expand_story_locations(component.location, config):
            cmp_ids.append(component.component_id)
            edp_types.append(component.edp_type)
            locs.append(loc)
            dirs.append(component.direction)
            qtys.append(float(component.quantity))
            units.append(component.units)
            source_ids.append(source_id)
            comments.append(component.comment)
            repair_scales.append(float(component.repair_consequence_scale))
            frag_theta_0.append(direct_limit_states[component.edp_type])
            frag_theta_1.append(tuple(MRF_IMK_ROTATION_BETA for _ in direct_limit_states[component.edp_type]))

    frame = PelicunLossAssessment.make_custom_cmp(
        cmp_id_list=cmp_ids,
        edp_type_list=edp_types,
        loc_list=locs,
        dir_list=dirs,
        qty_list=qtys,
        frag_theta_0=frag_theta_0,
        frag_theta_1=frag_theta_1,
        cost_theta_0=[zero_consequence for _ in cmp_ids],
        cost_theta_1=[zero_consequence for _ in cmp_ids],
        time_theta_0=[zero_consequence for _ in cmp_ids],
        time_theta_1=[zero_consequence for _ in cmp_ids],
        unit_list=units,
        demand_offset=[0 for _ in cmp_ids],
        demand_directional=[1 for _ in cmp_ids],
    )
    frame["fema_source_component_id"] = source_ids
    frame["raw_fema_repair_consequence"] = True
    frame["repair_consequence_scale"] = repair_scales
    frame["Comment"] = comments
    return frame


def validate_standard_component_ids(config: StudyConfig) -> None:
    """确认标准构件 ID 均存在于 pelicun FEMA P-58 数据库。"""

    assessment = DLCalculationAssessment({"PrintLog": False})
    fragility_db = assessment.get_default_data("FEMA P-58", "fragility")
    available_ids = set(str(value) for value in fragility_db.index)
    standard_ids = {component.component_id for component in standard_components(config)}
    missing = sorted(standard_ids - available_ids)
    if missing:
        raise ValueError(f"pelicun FEMA P-58 数据库中找不到构件 ID: {missing}")
