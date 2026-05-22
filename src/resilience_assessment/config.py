"""读取并组织韧性评估所需的研究配置。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class BuildingConfig:
    """建筑基本信息，用于构件数量、替换费用和替换工期估计。"""

    occupancy: str
    story_area_m2: float
    replacement_cost_usd: float
    replacement_time_days: float

    @property
    def floor_area_m2(self) -> float:
        """返回建筑总楼面面积。"""

        return self.story_area_m2 * 6


@dataclass(frozen=True)
class LossConfig:
    """损失分析控制参数和角钢敏感性参数。"""

    collapse_drift_ratio: float
    irreparable_residual_drift_ratio: float
    angle_cost_factor_scenarios: list[float]
    angle_time_factor_scenarios: list[float]
    rng_seed: int
    samples_per_case: int


@dataclass(frozen=True)
class PushoverConfig:
    """静力推覆滞回分析控制参数。"""

    target_roof_drift_ratio: float
    step_roof_drift_ratio: float
    control_floor: str
    mode_shape_number: int


@dataclass(frozen=True)
class StudyConfig:
    """完整研究配置。

    参数
    ----
    num_stories:
        结构层数。
    story_heights_mm:
        各层层高，单位为 mm。
    systems:
        需要对比的结构体系名称。
    levels:
        设计地震水准名称，用于危险性锚点或可选三水准分析。
    ground_motion_dir:
        项目内地震动数据目录；当 IDA 使用 MDOFModel 默认记录时，该目录仍用于
        Hazard 锚点和可选三水准分析。
    ida_ground_motion_source:
        IDA 地震动来源。``fema_p695_default`` 表示使用 MDOFModel 内置的
        FEMA P-695 默认远场记录；``project_sle`` 表示使用项目内 SLE 记录。
    ida_max_records:
        IDA 记录数上限。为 ``None`` 时不限制记录数。
    ida_num_pool:
        MDOFModel IDA 并行进程数。
    ida_im_values_g:
        IDA 分析采用的谱加速度强度点，单位为 g。
    hazard_return_periods_year:
        危险性拟合使用的重现期锚点。
    building:
        建筑基本信息。
    loss:
        损失与恢复分析参数。
    """

    num_stories: int
    story_heights_mm: list[float]
    systems: list[str]
    levels: list[str]
    ground_motion_dir: str
    ida_ground_motion_source: str
    ida_max_records: int | None
    ida_num_pool: int
    ida_im_values_g: list[float]
    hazard_return_periods_year: dict[str, float]
    building: BuildingConfig
    loss: LossConfig
    pushover: PushoverConfig

    @property
    def total_height_mm(self) -> float:
        """返回结构总高度，单位为 mm。"""

        return sum(self.story_heights_mm)


def load_config(path: Path) -> StudyConfig:
    """从 JSON 文件读取研究配置。

    参数
    ----
    path:
        配置文件路径。

    返回
    ----
    StudyConfig
        经过类型转换后的配置对象。
    """

    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    loss_raw = raw["loss"]
    loss_config = LossConfig(
        collapse_drift_ratio=float(loss_raw["collapse_drift_ratio"]),
        irreparable_residual_drift_ratio=float(loss_raw["irreparable_residual_drift_ratio"]),
        angle_cost_factor_scenarios=[float(v) for v in loss_raw.get("angle_cost_factor_scenarios", [1.0])],
        angle_time_factor_scenarios=[float(v) for v in loss_raw.get("angle_time_factor_scenarios", [1.0])],
        rng_seed=int(loss_raw.get("rng_seed", 20260512)),
        samples_per_case=int(loss_raw.get("samples_per_case", 500)),
    )
    return StudyConfig(
        num_stories=int(raw["num_stories"]),
        story_heights_mm=[float(v) for v in raw["story_heights_mm"]],
        systems=list(raw["systems"]),
        levels=list(raw["levels"]),
        ground_motion_dir=str(raw["ground_motion_dir"]),
        ida_ground_motion_source=str(raw.get("ida_ground_motion_source", "project_sle")),
        ida_max_records=None if raw.get("ida_max_records") is None else int(raw.get("ida_max_records", 5)),
        ida_num_pool=int(raw.get("ida_num_pool", 8)),
        ida_im_values_g=[float(v) for v in raw["ida_im_values_g"]],
        hazard_return_periods_year={k: float(v) for k, v in raw["hazard_return_periods_year"].items()},
        building=BuildingConfig(**raw["building"]),
        loss=loss_config,
        pushover=PushoverConfig(
            target_roof_drift_ratio=float(raw.get("pushover", {}).get("target_roof_drift_ratio", 0.02)),
            step_roof_drift_ratio=float(raw.get("pushover", {}).get("step_roof_drift_ratio", 0.0002)),
            control_floor=str(raw.get("pushover", {}).get("control_floor", "roof")),
            mode_shape_number=int(raw.get("pushover", {}).get("mode_shape_number", 1)),
        ),
    )
