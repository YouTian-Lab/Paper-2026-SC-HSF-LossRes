"""结构构件清单与自定义角钢构件参数。

标准 FEMA P-58 结构构件只在这里定义构件 ID、数量和布置位置；它们的
易损性、修复费用和修复工期全部由 pelicun 自带数据库提供。非结构构件由
MDOFModel 的 ``PelicunLossAssessment.LossAssessment`` 通过 NormQtyPact 自动生成，
不在本模块中重复定义。只有 ``CUSTOM.REPLACEABLE_ANGLE`` 这类数据库中不存在的新构件，
才在本项目中提供易损性和后果参数。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from MDOFModel.loss.PelicunLossAssessment import PelicunLossAssessment
from pelicun.assessment import DLCalculationAssessment

from .config import StudyConfig

FRAME_COUNT_PER_DIRECTION = 5.0
BAY_COUNT_PER_FRAME = 4.0
COLUMN_COUNT_PER_DIRECTION = 5.0
DIRECTIONS = ("1", "2")
CUSTOM_ANGLE_COMPONENT_ID = "CUSTOM.REPLACEABLE_ANGLE"
ANGLE_ROTATION_EDP_TYPES = tuple(f"PRA{index}" for index in range(1, 9))
CUSTOM_ANGLE_COMPONENT_IDS = tuple(f"{CUSTOM_ANGLE_COMPONENT_ID}.{edp}" for edp in ANGLE_ROTATION_EDP_TYPES)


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


@dataclass(frozen=True)
class CustomAngleModel:
    """自定义梁端角钢节点铰构件的易损性和修复后果参数。"""

    component_id: str = CUSTOM_ANGLE_COMPONENT_ID
    edp_type: str = ANGLE_ROTATION_EDP_TYPES[0]
    demand_type: str = "Peak Link Rotation Angle"
    demand_unit: str = "rad"
    limit_states: tuple[float, ...] = (0.006, 0.015, 0.035)
    beta: float = 0.40
    base_cost_usd: tuple[float, ...] = (250.0, 1000.0, 1800.0)
    base_time_days: tuple[float, ...] = (0.15, 0.50, 1.00)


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
    one_side_connections = 2.0 * FRAME_COUNT_PER_DIRECTION
    two_side_connections = 3.0 * FRAME_COUNT_PER_DIRECTION
    column_bases_per_direction = (FRAME_COUNT_PER_DIRECTION * COLUMN_COUNT_PER_DIRECTION) / len(DIRECTIONS)

    components: list[PelicunComponent] = []
    for direction in DIRECTIONS:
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


def column_base_components() -> list[PelicunComponent]:
    """返回双向分摊后的整栋柱脚构件数量。"""

    column_bases_per_direction = (FRAME_COUNT_PER_DIRECTION * COLUMN_COUNT_PER_DIRECTION) / len(DIRECTIONS)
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
        for direction in DIRECTIONS
    ]


def angle_mrf_conventional_connection_components(config: StudyConfig) -> list[PelicunComponent]:
    """返回二跨角钢方案中仍保留的常规梁柱节点数量。

    当前主流程按原始 ``Model_AngleMRF.tcl`` 采用 4 跨全角钢梁端布置，因此
    ``component_inventory`` 不再调用本函数，避免角钢节点铰和普通刚接节点重复计损失。
    """

    stories = _story_range(config)
    one_side_connections = 2.0 * FRAME_COUNT_PER_DIRECTION
    two_side_connections = 1.0 * FRAME_COUNT_PER_DIRECTION
    components: list[PelicunComponent] = []
    for direction in DIRECTIONS:
        components.extend(
            [
                PelicunComponent(
                    "B.10.35.021",
                    "Retained post-Northridge welded steel moment connection, beam one side",
                    "structural",
                    "ea",
                    stories,
                    direction,
                    one_side_connections,
                    "Angle-MRF retains two one-sided conventional beam-column joints per frame and floor.",
                ),
                PelicunComponent(
                    "B.10.35.031",
                    "Retained post-Northridge welded steel moment connection, beams both sides",
                    "structural",
                    "ea",
                    stories,
                    direction,
                    two_side_connections,
                    "Angle-MRF retains one two-sided conventional beam-column joint per frame and floor.",
                ),
            ]
        )
    return components


def angle_components(config: StudyConfig) -> list[PelicunComponent]:
    """返回两个方向的自定义可更换角钢节点铰构件数量清单行。

    ``CUSTOM.REPLACEABLE_ANGLE.PRA1`` 至 ``PRA8`` 是 pelicun 内部使用的
    8 个位置化构件 ID；它们共同代表 ``CUSTOM.REPLACEABLE_ANGLE`` 这一类
    梁端可更换角钢节点铰构件。
    """

    components: list[PelicunComponent] = []
    for direction in DIRECTIONS:
        for component_id, edp_type in zip(CUSTOM_ANGLE_COMPONENT_IDS, ANGLE_ROTATION_EDP_TYPES):
            components.append(
                PelicunComponent(
                    component_id,
                    f"Replaceable angle beam-end hinge {edp_type}",
                    "replaceable_angle",
                    "ea",
                    _story_range(config),
                    direction,
                    FRAME_COUNT_PER_DIRECTION,
                    "One beam-end replaceable angle hinge position across five frames.",
                    edp_type,
                )
            )
    return components


def custom_angle_total_quantity(config: StudyConfig) -> float:
    """返回整栋建筑中自定义可更换角钢构件的总数量。"""

    return FRAME_COUNT_PER_DIRECTION * BAY_COUNT_PER_FRAME * 2.0 * len(DIRECTIONS) * config.num_stories


def component_inventory(config: StudyConfig, system: str) -> list[PelicunComponent]:
    """生成指定结构体系的 pelicun 构件数量清单。"""

    if system == "angle_mrf":
        return [
            *column_base_components(),
            *angle_components(config),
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
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
    component_id: str = CUSTOM_ANGLE_COMPONENT_ID,
    edp_type: str = ANGLE_ROTATION_EDP_TYPES[0],
) -> CustomAngleModel:
    """返回按独立费用系数和工期系数缩放后的自定义角钢参数。"""

    base = CustomAngleModel()
    return CustomAngleModel(
        component_id=component_id,
        edp_type=edp_type,
        demand_type=base.demand_type,
        demand_unit=base.demand_unit,
        limit_states=base.limit_states,
        beta=base.beta,
        base_cost_usd=tuple(angle_cost_factor * value for value in base.base_cost_usd),
        base_time_days=tuple(angle_time_factor * value for value in base.base_time_days),
    )


def custom_angle_components_for_mdof(
    config: StudyConfig,
    angle_cost_factor: float = 1.0,
    angle_time_factor: float = 1.0,
) -> pd.DataFrame:
    """生成 MDOFModel ``LossAssessment(CustomComponents=...)`` 需要的角钢构件表。

    每层、每方向、每个梁端位置输入一行位置化自定义构件，需求类型为 IDA 中的
    ``PRA1`` 至 ``PRA8``。每行数量为 5，表示同一方向 5 榀框架中相同梁端位置
    的 5 个角钢节点铰构件。
    """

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

    for component in angle_components(config):
        model = custom_angle_model(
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
            cost_theta_1.append(tuple(0.30 for _ in model.base_cost_usd))
            time_theta_0.append(model.base_time_days)
            time_theta_1.append(tuple(0.40 for _ in model.base_time_days))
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


def validate_standard_component_ids(config: StudyConfig) -> None:
    """确认标准构件 ID 均存在于 pelicun FEMA P-58 数据库。"""

    assessment = DLCalculationAssessment({"PrintLog": False})
    fragility_db = assessment.get_default_data("FEMA P-58", "fragility")
    available_ids = set(str(value) for value in fragility_db.index)
    standard_ids = {component.component_id for component in standard_components(config)}
    missing = sorted(standard_ids - available_ids)
    if missing:
        raise ValueError(f"pelicun FEMA P-58 数据库中找不到构件 ID: {missing}")
