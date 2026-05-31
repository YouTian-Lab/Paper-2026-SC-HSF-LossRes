"""结构构件清单与自定义角钢构件参数。

标准 FEMA P-58 结构构件在这里按配置转换为构件 ID、数量和布置位置；它们的
易损性、修复费用和修复工期全部由 pelicun 自带数据库提供。非结构构件由
MDOFModel 的 ``PelicunLossAssessment.LossAssessment`` 通过 NormQtyPact 自动生成，
不在本模块中重复定义。只有 ``CUSTOM.REPLACEABLE_ANGLE`` 这类数据库中不存在的新构件，
才由 ``data/default_config.json`` 提供易损性和后果参数。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from MDOFModel.loss.PelicunLossAssessment import PelicunLossAssessment
from pelicun.assessment import DLCalculationAssessment

from .config import StudyConfig


SC_ANGLE_OUTER_EDP_TYPES = ("PRA1", "PRA2", "PRA7", "PRA8")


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
        limit_states=tuple(float(value) for value in angle.limit_states),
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


def validate_standard_component_ids(config: StudyConfig) -> None:
    """确认标准构件 ID 均存在于 pelicun FEMA P-58 数据库。"""

    assessment = DLCalculationAssessment({"PrintLog": False})
    fragility_db = assessment.get_default_data("FEMA P-58", "fragility")
    available_ids = set(str(value) for value in fragility_db.index)
    standard_ids = {component.component_id for component in standard_components(config)}
    missing = sorted(standard_ids - available_ids)
    if missing:
        raise ValueError(f"pelicun FEMA P-58 数据库中找不到构件 ID: {missing}")
