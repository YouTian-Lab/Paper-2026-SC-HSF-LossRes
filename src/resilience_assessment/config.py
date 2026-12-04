"""读取并组织韧性评估所需的研究配置。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math

# 结构布置与材料参数；角钢断裂限值为局部相对转角（rad）。
NUM_STORIES = 6
STORY_HEIGHTS_MM = [5000, 4000, 4000, 4000, 4000, 4000]
SYSTEMS = ["mrf", "model_SC_angle_mrf"]
MODEL_VARIANT = "imk"
MAIN_FRAME_STEEL_GRADE = "Q460"
REPLACEABLE_ANGLE_STEEL_GRADE = "Q235"
SC_ANGLE_FRACTURE_ROTATION_RAD = 0.030
EDB_BEAM_SEGMENT_STEEL_GRADE = "Q355"
MRF_IMK_BEAM_STEEL_GRADES_BY_BAY = {1: "Q355", 4: "Q355"}
ELASTIC_MODULUS_MPA = 200000.0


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
    # 仅控制 SC-HSF 外侧角钢的局部相对转角断裂限值（rad）。
    sc_angle_fracture_rotation_rad: float = SC_ANGLE_FRACTURE_ROTATION_RAD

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


def load_config() -> StudyConfig:
    """汇总各分析模块顶部的参数并校验，返回本次运行独立使用的配置对象。"""
    # 延迟导入避免分析模块导入配置类型时形成循环依赖。
    from . import components, hazard, ida, loss, pushover, records

    config = StudyConfig(
        num_stories=NUM_STORIES,
        story_heights_mm=[float(h) for h in STORY_HEIGHTS_MM],
        systems=list(SYSTEMS),
        model_variant=MODEL_VARIANT,
        materials=MaterialConfig(
            main_frame_steel_grade=_parse_steel_grade(MAIN_FRAME_STEEL_GRADE, "main_frame_steel_grade"),
            replaceable_angle_steel_grade=_parse_steel_grade(REPLACEABLE_ANGLE_STEEL_GRADE, "replaceable_angle_steel_grade"),
            sc_angle_fracture_rotation_rad=SC_ANGLE_FRACTURE_ROTATION_RAD,
            edb_beam_segment_steel_grade=_parse_steel_grade(EDB_BEAM_SEGMENT_STEEL_GRADE, "edb_beam_segment_steel_grade"),
            mrf_imk_beam_steel_grades_by_bay=_parse_bay_steel_grade_overrides(dict(MRF_IMK_BEAM_STEEL_GRADES_BY_BAY)),
            elastic_modulus_mpa=ELASTIC_MODULUS_MPA,
        ),
        levels=list(hazard.LEVELS),
        ground_motion_dir=records.GROUND_MOTION_DIR,
        ida_ground_motion_source=ida.IDA_GROUND_MOTION_SOURCE,
        ida_max_records=ida.IDA_MAX_RECORDS,
        ida_num_pool=ida.IDA_NUM_POOL,
        ida_analysis_delta_t=_parse_ida_analysis_delta_t(ida.IDA_ANALYSIS_DELTA_T),
        ida_im_values_g=list(ida.IDA_IM_VALUES_G),
        hazard_return_periods_year={level: float(years) for level, years in hazard.HAZARD_RETURN_PERIODS_YEAR.items()},
        hazard_code=HazardCodeConfig(
            seismic_design_level=hazard.SEISMIC_DESIGN_LEVEL,
            eq_group=hazard.EQ_GROUP,
            site_class=hazard.SITE_CLASS,
            damping_ratio=hazard.DAMPING_RATIO,
            level_map=dict(hazard.LEVEL_MAP),
        ),
        loss_intensity_grid=LossIntensityGridConfig(
            source=loss.LOSS_INTENSITY_GRID_SOURCE,
            num_points=loss.LOSS_INTENSITY_GRID_NUM_POINTS,
            scale=loss.LOSS_INTENSITY_GRID_SCALE,
            max_sa_g=loss.LOSS_INTENSITY_GRID_MAX_SA_G,
        ),
        building=BuildingConfig(
            occupancy=loss.OCCUPANCY,
            story_area_m2=loss.STORY_AREA_M2,
            hazus_structural_type=loss.HAZUS_STRUCTURAL_TYPE,
            hazus_design_level=loss.HAZUS_DESIGN_LEVEL,
            hazus_replacement_time_source=loss.HAZUS_REPLACEMENT_TIME_SOURCE,
        ),
        components=ComponentConfig(
            directions=list(components.DIRECTIONS),
            frame_count_per_direction=components.FRAME_COUNT_PER_DIRECTION,
            bay_count_per_frame=components.BAY_COUNT_PER_FRAME,
            column_count_per_direction=components.COLUMN_COUNT_PER_DIRECTION,
            mrf_one_side_connections_per_frame=components.MRF_ONE_SIDE_CONNECTIONS_PER_FRAME,
            mrf_two_side_connections_per_frame=components.MRF_TWO_SIDE_CONNECTIONS_PER_FRAME,
        ),
        custom_angle=CustomAngleConfig(
            component_id=components.CUSTOM_ANGLE_COMPONENT_ID,
            hinge_positions_per_frame=components.CUSTOM_ANGLE_HINGE_POSITIONS_PER_FRAME,
            edp_types=list(components.CUSTOM_ANGLE_EDP_TYPES),
            demand_type=components.CUSTOM_ANGLE_DEMAND_TYPE,
            demand_unit=components.CUSTOM_ANGLE_DEMAND_UNIT,
            limit_states=None if components.CUSTOM_ANGLE_LIMIT_STATES is None else list(components.CUSTOM_ANGLE_LIMIT_STATES),
            limit_state_strain_multipliers=list(components.CUSTOM_ANGLE_LIMIT_STATE_STRAIN_MULTIPLIERS),
            beta=components.CUSTOM_ANGLE_BETA,
            base_cost_usd=list(components.CUSTOM_ANGLE_BASE_COST_USD),
            base_time_days=list(components.CUSTOM_ANGLE_BASE_TIME_DAYS),
            cost_beta=components.CUSTOM_ANGLE_COST_BETA,
            time_beta=components.CUSTOM_ANGLE_TIME_BETA,
        ),
        loss=LossConfig(
            collapse_drift_ratio=loss.COLLAPSE_DRIFT_RATIO,
            irreparable_residual_drift_ratios=_parse_positive_float_list(list(loss.IRREPARABLE_RESIDUAL_DRIFT_RATIOS), "irreparable_residual_drift_ratio"),
            angle_cost_factor_scenarios=list(loss.ANGLE_COST_FACTOR_SCENARIOS),
            angle_time_factor_scenarios=list(loss.ANGLE_TIME_FACTOR_SCENARIOS),
            rng_seed=loss.RNG_SEED,
            samples_per_case=loss.SAMPLES_PER_CASE,
            use_mrf_imk_rotation_components=loss.USE_MRF_IMK_ROTATION_COMPONENTS,
        ),
        pushover=PushoverConfig(
            target_roof_drift_ratio=pushover.TARGET_ROOF_DRIFT_RATIO,
            loading_roof_drift_ratios=_parse_positive_float_list(list(pushover.LOADING_ROOF_DRIFT_RATIOS), "loading_roof_drift_ratios"),
            step_roof_drift_ratio=pushover.STEP_ROOF_DRIFT_RATIO,
            control_floor=pushover.CONTROL_FLOOR,
            mode_shape_number=pushover.MODE_SHAPE_NUMBER,
        ),
    )
    if config.model_variant not in MODEL_VARIANTS:
        raise ValueError(f"未知模型版本：{config.model_variant}")
    limits = config.custom_angle.limit_states if config.custom_angle.limit_states is not None else config.custom_angle.limit_state_strain_multipliers
    if len(limits) != 3 or not 0 < limits[0] < limits[1] < limits[2]:
        raise ValueError("角钢的三个损伤阈值或应变倍数必须为正且严格递增。")
    if not math.isfinite(config.materials.sc_angle_fracture_rotation_rad) or config.materials.sc_angle_fracture_rotation_rad <= 0:
        raise ValueError("角钢断裂转角必须为有限正数。")
    if config.materials.elastic_modulus_mpa <= 0:
        raise ValueError("钢材弹性模量必须为正数。")
    return config
