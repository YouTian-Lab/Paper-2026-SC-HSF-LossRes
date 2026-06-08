"""读取并组织韧性评估所需的研究配置。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

MODEL_VARIANTS = {"imk", "original"}
STEEL_GRADE_YIELD_STRENGTH_MPA = {
    "Q235": 235.0,
    "Q355": 355.0,
    "Q460": 460.0,
}


@dataclass(frozen=True)
class MaterialConfig:
    """结构模型使用的钢材牌号与弹性模量配置。

    主框架、可更换角钢和 FC-RSA 弹性梁段分别保留独立牌号，避免主框架材料
    变化时错误缩放自复位连接或耗能角钢参数。
    """

    main_frame_steel_grade: str
    replaceable_angle_steel_grade: str
    edb_beam_segment_steel_grade: str
    elastic_modulus_mpa: float
    mrf_imk_beam_steel_grades_by_bay: dict[int, str]

    @property
    def main_frame_yield_strength_mpa(self) -> float:
        """返回主框架梁柱钢材的名义屈服强度。"""

        return STEEL_GRADE_YIELD_STRENGTH_MPA[self.main_frame_steel_grade]

    @property
    def replaceable_angle_yield_strength_mpa(self) -> float:
        """返回可更换角钢节点钢材的名义屈服强度。"""

        return STEEL_GRADE_YIELD_STRENGTH_MPA[self.replaceable_angle_steel_grade]

    @property
    def edb_beam_segment_yield_strength_mpa(self) -> float:
        """返回 FC-RSA 弹性梁段钢材的名义屈服强度。"""

        return STEEL_GRADE_YIELD_STRENGTH_MPA[self.edb_beam_segment_steel_grade]

    def mrf_imk_beam_steel_grade(self, bay: int) -> str:
        """返回普通 MRF 的 IMK 梁端在指定跨使用的钢材牌号。"""

        return self.mrf_imk_beam_steel_grades_by_bay.get(int(bay), self.main_frame_steel_grade)

    def mrf_imk_beam_yield_strength_mpa(self, bay: int) -> float:
        """返回普通 MRF 的 IMK 梁端在指定跨使用的名义屈服强度。"""

        return STEEL_GRADE_YIELD_STRENGTH_MPA[self.mrf_imk_beam_steel_grade(bay)]

    def as_dict(self) -> dict[str, str | float]:
        """返回用于结果追踪和缓存签名的稳定材料参数字典。"""

        return {
            "main_frame_steel_grade": self.main_frame_steel_grade,
            "main_frame_yield_strength_mpa": self.main_frame_yield_strength_mpa,
            "replaceable_angle_steel_grade": self.replaceable_angle_steel_grade,
            "replaceable_angle_yield_strength_mpa": self.replaceable_angle_yield_strength_mpa,
            "edb_beam_segment_steel_grade": self.edb_beam_segment_steel_grade,
            "edb_beam_segment_yield_strength_mpa": self.edb_beam_segment_yield_strength_mpa,
            "elastic_modulus_mpa": self.elastic_modulus_mpa,
            "mrf_imk_beam_steel_grades_by_bay": json.dumps(
                {str(bay): grade for bay, grade in sorted(self.mrf_imk_beam_steel_grades_by_bay.items())},
                sort_keys=True,
            ),
        }

    @property
    def signature(self) -> str:
        """返回适合写入 IDA 和损失结果的简洁材料签名。"""

        bay_grade_signature = "-".join(
            f"B{bay}{grade}" for bay, grade in sorted(self.mrf_imk_beam_steel_grades_by_bay.items())
        )
        return (
            f"main-{self.main_frame_steel_grade}_"
            f"angle-{self.replaceable_angle_steel_grade}_"
            f"edb-{self.edb_beam_segment_steel_grade}_"
            f"mrfimk-{bay_grade_signature or 'main'}_"
            f"E-{self.elastic_modulus_mpa:g}"
        )


def default_material_config() -> MaterialConfig:
    """返回项目默认的 Q235 主框架材料配置。"""

    return MaterialConfig(
        main_frame_steel_grade="Q235",
        replaceable_angle_steel_grade="Q235",
        edb_beam_segment_steel_grade="Q355",
        elastic_modulus_mpa=200000.0,
        mrf_imk_beam_steel_grades_by_bay={1: "Q355", 4: "Q355"},
    )


@dataclass(frozen=True)
class HazardCodeConfig:
    """中国规范谱危险性分析参数。

    这些参数用于按同一场地条件生成各结构自周期下的三水准 Sa 锚点。
    """

    seismic_design_level: str
    eq_group: str
    site_class: str
    damping_ratio: float
    level_map: dict[str, str]


@dataclass(frozen=True)
class LossIntensityGridConfig:
    """损失评估使用的共同年均超越频率网格参数。"""

    source: str
    num_points: int
    scale: str
    max_sa_g: float


@dataclass(frozen=True)
class BuildingConfig:
    """建筑基本信息，用于构件数量、替换费用和替换工期估计。"""

    occupancy: str
    story_area_m2: float
    hazus_structural_type: str
    hazus_design_level: str
    hazus_replacement_time_source: str

    @property
    def floor_area_m2(self) -> float:
        """返回建筑总楼面面积。"""

        return self.story_area_m2 * 6


@dataclass(frozen=True)
class ComponentConfig:
    """结构构件数量统计所需的整栋建筑布置参数。"""

    directions: list[str]
    frame_count_per_direction: float
    bay_count_per_frame: float
    column_count_per_direction: float
    mrf_one_side_connections_per_frame: float
    mrf_two_side_connections_per_frame: float


@dataclass(frozen=True)
class CustomAngleConfig:
    """自定义角钢节点铰构件的易损性、费用和工期参数。"""

    component_id: str
    hinge_positions_per_frame: float
    edp_types: list[str]
    demand_type: str
    demand_unit: str
    limit_states: list[float] | None
    limit_state_strain_multipliers: list[float]
    beta: float
    base_cost_usd: list[float]
    base_time_days: list[float]
    cost_beta: float
    time_beta: float


@dataclass(frozen=True)
class LossConfig:
    """损失分析控制参数和角钢敏感性参数。"""

    collapse_drift_ratio: float
    irreparable_residual_drift_ratios: list[float]
    angle_cost_factor_scenarios: list[float]
    angle_time_factor_scenarios: list[float]
    rng_seed: int
    samples_per_case: int
    use_mrf_imk_rotation_components: bool

    @property
    def irreparable_residual_drift_ratio(self) -> float:
        """返回默认不可修复残余位移角阈值，兼容旧调用。"""

        return self.irreparable_residual_drift_ratios[0]


@dataclass(frozen=True)
class PushoverConfig:
    """静力推覆滞回分析控制参数。"""

    target_roof_drift_ratio: float
    loading_roof_drift_ratios: list[float]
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
    model_variant:
        OpenSeesPy 模型版本。``imk`` 仅将普通 MRF 梁端替换为 IMK 节点，
        Angle-MRF 仍保留原始角钢节点铰；``original`` 使用两个体系的原始模型。
    materials:
        主框架、可更换角钢和 FC-RSA 弹性梁段的钢材牌号与弹性模量。
    levels:
        设计地震水准名称，用于危险性锚点或可选三水准分析。
    ground_motion_dir:
        项目内地震动数据目录；当 IDA 使用 MDOFModel 默认记录时，该目录仍用于
        Hazard 锚点和可选三水准分析。
    ida_ground_motion_source:
        IDA 地震动来源。``fema_p695_default`` 表示使用 MDOFModel 内置的
        FEMA P-695 默认远场 X/Y 记录对；由 MDOFModel ``IDA_2D`` 双向模式读取。
        ``project_sle`` 表示使用项目内 SLE 记录。
    ida_max_records:
        IDA 记录数上限。为 ``None`` 时不限制记录数。
    ida_num_pool:
        MDOFModel IDA 并行进程数。
    ida_analysis_delta_t:
        IDA 有限元动力分析步长，单位为 s；也可设为 ``AsInRecord`` 使用地震波原始步长。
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
    model_variant: str
    materials: MaterialConfig
    levels: list[str]
    ground_motion_dir: str
    ida_ground_motion_source: str
    ida_max_records: int | None
    ida_num_pool: int
    ida_analysis_delta_t: float | str
    ida_im_values_g: list[float]
    hazard_return_periods_year: dict[str, float]
    hazard_code: HazardCodeConfig
    loss_intensity_grid: LossIntensityGridConfig
    building: BuildingConfig
    components: ComponentConfig
    custom_angle: CustomAngleConfig
    loss: LossConfig
    pushover: PushoverConfig

    @property
    def total_height_mm(self) -> float:
        """返回结构总高度，单位为 mm。"""

        return sum(self.story_heights_mm)


def _parse_ida_analysis_delta_t(value: object) -> float | str:
    """解析 IDA 动力分析步长配置。

    配置值为数字时表示固定有限元分析步长；配置为 ``AsInRecord`` 时表示沿用地震动
    文件的原始时间步长。默认采用 0.2 s，用于节省批量 IDA 的计算时间。
    """

    if value is None:
        return "AsInRecord"
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == "asinrecord":
            return "AsInRecord"
        parsed = float(text)
    else:
        parsed = float(value)
    if parsed <= 0.0:
        raise ValueError("ida_analysis_delta_t 必须为正数，或设为 AsInRecord。")
    return parsed


def _parse_positive_float_list(value: object, field_name: str) -> list[float]:
    """把标量或数组配置解析为正浮点数列表。"""

    values = value if isinstance(value, list) else [value]
    parsed = [float(item) for item in values]
    if not parsed or any(item <= 0.0 for item in parsed):
        raise ValueError(f"{field_name} 必须为正数或正数数组。")
    return parsed


def _parse_steel_grade(value: object, field_name: str) -> str:
    """解析并校验配置中的钢材牌号。"""

    grade = str(value).strip().upper()
    if grade not in STEEL_GRADE_YIELD_STRENGTH_MPA:
        allowed = ", ".join(STEEL_GRADE_YIELD_STRENGTH_MPA)
        raise ValueError(f"{field_name} 必须为以下牌号之一：{allowed}。")
    return grade


def _parse_bay_steel_grade_overrides(value: object) -> dict[int, str]:
    """解析普通 MRF 的 IMK 梁端分跨钢材覆盖配置。"""

    if value is None:
        return {1: "Q355", 4: "Q355"}
    if not isinstance(value, dict):
        raise ValueError("materials.mrf_imk_beam_steel_grades_by_bay 必须是跨号到钢材牌号的字典。")
    parsed: dict[int, str] = {}
    for bay, grade in value.items():
        bay_index = int(bay)
        if bay_index < 1:
            raise ValueError("materials.mrf_imk_beam_steel_grades_by_bay 的跨号必须为正整数。")
        parsed[bay_index] = _parse_steel_grade(grade, f"materials.mrf_imk_beam_steel_grades_by_bay.{bay}")
    return parsed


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
    model_variant = str(raw.get("model_variant", "imk")).strip().lower()
    if model_variant not in MODEL_VARIANTS:
        allowed = ", ".join(sorted(MODEL_VARIANTS))
        raise ValueError(f"model_variant 必须为以下之一：{allowed}。")
    component_raw = raw.get("components", {})
    components = ComponentConfig(
        directions=[str(v) for v in component_raw.get("directions", ["1", "2"])],
        frame_count_per_direction=float(component_raw.get("frame_count_per_direction", 5.0)),
        bay_count_per_frame=float(component_raw.get("bay_count_per_frame", 4.0)),
        column_count_per_direction=float(component_raw.get("column_count_per_direction", 5.0)),
        mrf_one_side_connections_per_frame=float(component_raw.get("mrf_one_side_connections_per_frame", 2.0)),
        mrf_two_side_connections_per_frame=float(component_raw.get("mrf_two_side_connections_per_frame", 3.0)),
    )
    angle_raw = raw.get("custom_angle", {})
    angle_limit_states_raw = angle_raw.get("limit_states")
    custom_angle = CustomAngleConfig(
        component_id=str(angle_raw.get("component_id", "CUSTOM.REPLACEABLE_ANGLE")),
        hinge_positions_per_frame=float(angle_raw.get("hinge_positions_per_frame", 8.0)),
        edp_types=[str(v) for v in angle_raw.get("edp_types", [f"PRA{i}" for i in range(1, 9)])],
        demand_type=str(angle_raw.get("demand_type", "Peak Link Rotation Angle")),
        demand_unit=str(angle_raw.get("demand_unit", "rad")),
        limit_states=(
            None
            if angle_limit_states_raw is None
            else [float(v) for v in angle_limit_states_raw]
        ),
        limit_state_strain_multipliers=[
            float(v)
            for v in angle_raw.get("limit_state_strain_multipliers", [3.0, 6.5, 15.0])
        ],
        beta=float(angle_raw.get("beta", 0.40)),
        base_cost_usd=[float(v) for v in angle_raw.get("base_cost_usd", [250.0, 1000.0, 1800.0])],
        base_time_days=[float(v) for v in angle_raw.get("base_time_days", [0.15, 0.50, 1.00])],
        cost_beta=float(angle_raw.get("cost_beta", 0.30)),
        time_beta=float(angle_raw.get("time_beta", 0.40)),
    )
    angle_threshold_source = (
        custom_angle.limit_states
        if custom_angle.limit_states is not None
        else custom_angle.limit_state_strain_multipliers
    )
    if len(angle_threshold_source) != 3 or any(value <= 0.0 for value in angle_threshold_source):
        raise ValueError("custom_angle 必须定义三个正数损伤状态阈值或应变倍数。")
    if not angle_threshold_source[0] < angle_threshold_source[1] < angle_threshold_source[2]:
        raise ValueError("custom_angle 的损伤状态阈值或应变倍数必须严格递增。")
    loss_raw = raw["loss"]
    loss_config = LossConfig(
        collapse_drift_ratio=float(loss_raw["collapse_drift_ratio"]),
        irreparable_residual_drift_ratios=_parse_positive_float_list(
            loss_raw["irreparable_residual_drift_ratio"],
            "irreparable_residual_drift_ratio",
        ),
        angle_cost_factor_scenarios=[float(v) for v in loss_raw.get("angle_cost_factor_scenarios", [1.0])],
        angle_time_factor_scenarios=[float(v) for v in loss_raw.get("angle_time_factor_scenarios", [1.0])],
        rng_seed=int(loss_raw.get("rng_seed", 20260512)),
        samples_per_case=int(loss_raw.get("samples_per_case", 500)),
        use_mrf_imk_rotation_components=bool(loss_raw.get("use_mrf_imk_rotation_components", True)),
    )
    hazard_code_raw = raw.get("hazard_code", {})
    hazard_code = HazardCodeConfig(
        seismic_design_level=str(hazard_code_raw.get("seismic_design_level", "8")),
        eq_group=str(hazard_code_raw.get("eq_group", "2")),
        site_class=str(hazard_code_raw.get("site_class", "2")),
        damping_ratio=float(hazard_code_raw.get("damping_ratio", 0.05)),
        level_map={
            str(key): str(value)
            for key, value in hazard_code_raw.get(
                "level_map",
                {"SLE": "minor", "DBE": "medium", "MCE": "major"},
            ).items()
        },
    )
    loss_grid_raw = raw.get("loss_intensity_grid", {})
    loss_intensity_grid = LossIntensityGridConfig(
        source=str(loss_grid_raw.get("source", "hazard_curve")),
        num_points=int(loss_grid_raw.get("num_points", 20)),
        scale=str(loss_grid_raw.get("scale", "log")),
        max_sa_g=float(loss_grid_raw.get("max_sa_g", 1.5)),
    )
    materials_raw = raw.get("materials", {})
    materials = MaterialConfig(
        main_frame_steel_grade=_parse_steel_grade(
            materials_raw.get("main_frame_steel_grade", "Q235"),
            "materials.main_frame_steel_grade",
        ),
        replaceable_angle_steel_grade=_parse_steel_grade(
            materials_raw.get("replaceable_angle_steel_grade", "Q235"),
            "materials.replaceable_angle_steel_grade",
        ),
        edb_beam_segment_steel_grade=_parse_steel_grade(
            materials_raw.get("edb_beam_segment_steel_grade", "Q355"),
            "materials.edb_beam_segment_steel_grade",
        ),
        elastic_modulus_mpa=float(materials_raw.get("elastic_modulus_mpa", 200000.0)),
        mrf_imk_beam_steel_grades_by_bay=_parse_bay_steel_grade_overrides(
            materials_raw.get("mrf_imk_beam_steel_grades_by_bay")
        ),
    )
    if materials.elastic_modulus_mpa <= 0.0:
        raise ValueError("materials.elastic_modulus_mpa 必须为正数。")
    return StudyConfig(
        num_stories=int(raw["num_stories"]),
        story_heights_mm=[float(v) for v in raw["story_heights_mm"]],
        systems=list(raw["systems"]),
        model_variant=model_variant,
        materials=materials,
        levels=list(raw["levels"]),
        ground_motion_dir=str(raw["ground_motion_dir"]),
        ida_ground_motion_source=str(raw.get("ida_ground_motion_source", "project_sle")),
        ida_max_records=None if raw.get("ida_max_records") is None else int(raw.get("ida_max_records", 5)),
        ida_num_pool=int(raw.get("ida_num_pool", 8)),
        ida_analysis_delta_t=_parse_ida_analysis_delta_t(raw.get("ida_analysis_delta_t", "AsInRecord")),
        ida_im_values_g=[float(v) for v in raw["ida_im_values_g"]],
        hazard_return_periods_year={k: float(v) for k, v in raw["hazard_return_periods_year"].items()},
        hazard_code=hazard_code,
        loss_intensity_grid=loss_intensity_grid,
        building=BuildingConfig(
            occupancy=str(raw["building"].get("occupancy", "RES3")),
            story_area_m2=float(raw["building"].get("story_area_m2", 432.0)),
            hazus_structural_type=str(raw["building"].get("hazus_structural_type", "S1")),
            hazus_design_level=str(raw["building"].get("hazus_design_level", "high-code")),
            hazus_replacement_time_source=str(
                raw["building"].get("hazus_replacement_time_source", "recovery_complete")
            ),
        ),
        components=components,
        custom_angle=custom_angle,
        loss=loss_config,
        pushover=PushoverConfig(
            target_roof_drift_ratio=float(raw.get("pushover", {}).get("target_roof_drift_ratio", 0.03)),
            loading_roof_drift_ratios=(
                _parse_positive_float_list(
                    raw.get("pushover", {})["loading_roof_drift_ratios"],
                    "pushover.loading_roof_drift_ratios",
                )
                if "loading_roof_drift_ratios" in raw.get("pushover", {})
                else []
            ),
            step_roof_drift_ratio=float(raw.get("pushover", {}).get("step_roof_drift_ratio", 0.00005)),
            control_floor=str(raw.get("pushover", {}).get("control_floor", "roof")),
            mode_shape_number=int(raw.get("pushover", {}).get("mode_shape_number", 1)),
        ),
    )
