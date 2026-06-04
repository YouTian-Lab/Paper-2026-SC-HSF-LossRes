"""基于 MDOFModel Hazus 数据推导整栋建筑重建参数。

使用流程:
1. 从 ``StudyConfig.building`` 读取建筑用途、楼层面积、Hazus 结构类型和设防等级。
2. 调用 ``MDOFModel.loss.BldLossAssessment.BldLossAssessment`` 读取 Hazus 数据表。
3. 返回倒塌或不可修复状态下使用的重建费用、重建时间和诊断信息。

输入:
    StudyConfig 研究配置对象。

输出:
    HazusReplacementParameters，包含总重建费用、重建时间、Hazus 自动匹配后的用途子类等。
"""

from __future__ import annotations

from dataclasses import dataclass

from MDOFModel.loss.BldLossAssessment import BldLossAssessment

from .config import StudyConfig


@dataclass(frozen=True)
class HazusReplacementParameters:
    """Hazus 推导得到的整栋建筑重建费用和时间参数。"""

    replacement_cost_usd: float
    replacement_time_days: float
    structure_replacement_cost_usd: float
    contents_value_factor: float
    repair_time_complete_days: float
    recovery_time_complete_days: float
    structural_type: str
    occupancy_class: str
    design_level: str
    floor_area_m2: float
    time_source: str


def hazus_building_assessment(config: StudyConfig) -> BldLossAssessment:
    """根据项目配置创建 MDOFModel 的 Hazus 建筑损失评估对象。

    参数:
        config: 项目研究配置。

    返回:
        已读取 Hazus 数据并完成建筑类型匹配的 ``BldLossAssessment`` 对象。
    """

    return BldLossAssessment(
        NumOfStories=config.num_stories,
        FloorArea=config.building.floor_area_m2,
        StructuralType=config.building.hazus_structural_type,
        DesignLevel=config.building.hazus_design_level,
        OccupancyClass=config.building.occupancy,
    )


def hazus_replacement_parameters(config: StudyConfig) -> HazusReplacementParameters:
    """从 Hazus 数据中推导倒塌/不可修复状态的重建费用和时间。

    参数:
        config: 项目研究配置。

    返回:
        HazusReplacementParameters，供 pelicun 重建损失、损失率和恢复时间上限使用。
    """

    assessment = hazus_building_assessment(config)
    time_source = config.building.hazus_replacement_time_source
    if time_source == "repair_complete":
        replacement_time_days = float(assessment.RepairTime_DS[-1])
    elif time_source == "recovery_complete":
        replacement_time_days = float(assessment.RecoveryTime_DS[-1])
    else:
        raise ValueError(
            "building.hazus_replacement_time_source 必须为 "
            "'recovery_complete' 或 'repair_complete'。"
        )

    return HazusReplacementParameters(
        replacement_cost_usd=float(assessment.ReplacementCost_Total),
        replacement_time_days=replacement_time_days,
        structure_replacement_cost_usd=float(assessment.StructureReplacementCost),
        contents_value_factor=float(assessment.ContentsValueFactorOfStructureValue),
        repair_time_complete_days=float(assessment.RepairTime_DS[-1]),
        recovery_time_complete_days=float(assessment.RecoveryTime_DS[-1]),
        structural_type=str(assessment.StructuralType),
        occupancy_class=str(assessment.OccupancyClass),
        design_level=str(assessment.SeismicDesignLevel),
        floor_area_m2=float(config.building.floor_area_m2),
        time_source=time_source,
    )
