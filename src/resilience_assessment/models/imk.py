"""钢构件 IMK 参数与 OpenSeesPy 建模辅助函数。"""

from __future__ import annotations

import contextlib
import io
from math import sqrt
import inspect
from types import SimpleNamespace
from typing import Literal

import openseespy.opensees as ops

INCH_TO_MM = 25.4
MM_TO_INCH = 1.0 / INCH_TO_MM
KIP_TO_N = 4448.2216152605
KIP_IN_TO_N_MM = KIP_TO_N * INCH_TO_MM
MPA_TO_KSI = 1.0 / 6.894757293168361

Direction = Literal["strong", "weak"]

try:
    from osmg.core.model import Model2D
    from osmg.creators.material import SteelWIMKMaterialCreator
    from osmg.model_objects.section import ElasticSection
except ModuleNotFoundError:  # pragma: no cover
    Model2D = None
    SteelWIMKMaterialCreator = None
    ElasticSection = None


def _require_osmg() -> None:
    if Model2D is None or SteelWIMKMaterialCreator is None or ElasticSection is None:
        raise ModuleNotFoundError(
            "本模块依赖可选包 osmg。请在 Python 3.11+ 环境中安装：pip install osmg"
        )


def _compute_w_section_properties(
    d: float,
    bf: float,
    tf: float,
    tw: float,
) -> dict[str, float]:
    if min(d, bf, tf, tw) <= 0.0:
        raise ValueError("截面尺寸必须为正值。")
    if d <= 2.0 * tf:
        raise ValueError("截面深度 d 必须大于 2tf。")

    h_web = d - 2.0 * tf
    area = 2.0 * bf * tf + tw * h_web
    ix = tw * h_web**3 / 12.0 + 2.0 * (
        bf * tf**3 / 12.0 + bf * tf * ((d - tf) / 2.0) ** 2
    )
    iy = 2.0 * tf * bf**3 / 12.0 + h_web * tw**3 / 12.0
    zx = bf * tf * (d - tf) + 0.25 * tw * h_web**2
    zy = 0.5 * tf * bf**2 + 0.25 * h_web * tw**2
    ry = sqrt(iy / area)
    return {
        "A": area,
        "Ix": ix,
        "Iy": iy,
        "Zx": zx,
        "Zy": zy,
        "ry": ry,
    }


def generate_steel_w_imk_parameters(
    *,
    d: float,
    bf: float,
    tf: float,
    tw: float,
    yield_stress_mpa: float,
    element_length_mm: float,
    section_name: str = "WCustom",
    unbraced_length_mm: float | None = None,
    shear_span_mm: float | None = None,
    elastic_modulus_mpa: float = 200000.0,
    poisson_ratio: float = 0.30,
    rbs_factor: float = 0.0,
    consider_composite: bool = False,
    axial_load_ratio: float = 0.0,
    direction: Direction = "strong",
    moment_modifier: float = 1.0,
    n_parameter: float = 0.0,
    weight_per_length: float = 0.0,
    torsional_constant_mm4: float = 1.0,
    warn: bool = False,
) -> dict[str, float]:
    """根据 W 形钢截面参数自动生成 OpenSees IMKBilin 参数。

    截面属性（面积、惯性矩、截面模量等）由给定尺寸自动近似计算，
    随后调用 ``osmg.SteelWIMKMaterialCreator`` 完成参数回归。
    回归公式依据 Lignos & Krawinkler (2011) 及 Elkady & Lignos (2014)。

    所有输入均为 mm 或 MPa；返回字典单位已换算为当前项目的
    N-mm-s 制（弯矩单位 N·mm，刚度单位 N·mm/rad，角度量纲一）。

    Parameters
    ----------
    d : float
        截面深度 [mm]。
    bf : float
        翼缘宽度 [mm]。
    tf : float
        翼缘厚度 [mm]。
    tw : float
        腹板厚度 [mm]。
    yield_stress_mpa : float
        钢材名义屈服强度 [MPa]。
    element_length_mm : float
        构件清长（节点中心距或净跨）[mm]。
    section_name : str, optional
        截面名称，必须以 ``'W'`` 开头，默认 ``'WCustom'``。
    unbraced_length_mm : float | None, optional
        未侧向约束长度 Lb [mm]。
        默认取 ``element_length_mm``（保守估计）。
    shear_span_mm : float | None, optional
        剪跨长度 L [mm]。
        梁默认取 ``element_length_mm / 2``；
        柱（``axial_load_ratio > 0``）默认取 ``element_length_mm``。
    elastic_modulus_mpa : float, optional
        弹性模量 [MPa]，默认 200 000 MPa。
    poisson_ratio : float, optional
        泊松比，默认 0.30。剪切模量由此推算。
    rbs_factor : float, optional
        RBS（Reduced Beam Section）折减系数，0 表示无 RBS，
        取值范围 ``[0, 1]``，默认 0。
    consider_composite : bool, optional
        是否考虑组合楼板对正弯矩承载力的增强，默认 ``False``。
    axial_load_ratio : float, optional
        轴压比（P/Py），取值范围 ``[0, 1)``，默认 0（纯弯，适用于梁）。
        对柱应传入实际轴压比。
    direction : {'strong', 'weak'}, optional
        弯曲方向，默认 ``'strong'``（强轴弯曲）。
    moment_modifier : float, optional
        弯矩放大系数，默认 1.0。
    n_parameter : float, optional
        刚度修正系数 n（仅用于模型精度修正），默认 0.0。
    weight_per_length : float, optional
        单位长度自重，仅传入 osmg 内部，不影响 IMK 参数，默认 0.0。
    torsional_constant_mm4 : float, optional
        扭转常数 J [mm^4]，默认 1.0（IMK 参数回归不依赖此值）。
    warn : bool, optional
        超出 osmg 内部插值范围时是否打印警告，默认 ``False``。

    Returns
    -------
    dict[str, float]
        含以下键的 IMKBilin 参数字典（单位 N-mm-s 制）：

        ``Ke``
            初始转动刚度 [N·mm/rad]。
        ``dp_pos`` / ``dp_neg``
            正/负向塑性转角 θ_p [rad]。
        ``dpc_pos`` / ``dpc_neg``
            正/负向后屈曲转角 θ_pc [rad]。
        ``du_pos`` / ``du_neg``
            正/负向极限转角 θ_u [rad]。
        ``Fy_pos`` / ``Fy_neg``
            正/负向屈服弯矩 My [N·mm]。
        ``FmaxFy_pos`` / ``FmaxFy_neg``
            正/负向峰值强度比 Mc/My（无量纲）。
        ``FresFy_pos`` / ``FresFy_neg``
            正/负向残余强度比 Mr/My（无量纲）。
        ``Lamda_S`` / ``Lamda_C`` / ``Lamda_K``
            强度、截面、刚度退化参考能量系数（无量纲）。
        ``c_S`` / ``c_C`` / ``c_K``
            强度、截面、刚度退化速率指数（无量纲）。
        ``D_pos`` / ``D_neg``
            正/负向峰值承载力折减系数（无量纲）。
    """

    _require_osmg()

    if not section_name.upper().startswith("W"):
        raise ValueError("section_name 必须以 'W' 开头。")
    if yield_stress_mpa <= 0.0:
        raise ValueError("yield_stress_mpa 必须为正值。")
    if element_length_mm <= 0.0:
        raise ValueError("element_length_mm 必须为正值。")
    if not 0.0 <= axial_load_ratio < 1.0:
        raise ValueError("axial_load_ratio 必须满足 0 <= axial_load_ratio < 1。")
    if not 0.0 <= rbs_factor <= 1.0:
        raise ValueError("rbs_factor 必须满足 0 <= rbs_factor <= 1。")

    if shear_span_mm is None:
        shear_span_mm = element_length_mm if axial_load_ratio > 0.0 else 0.5 * element_length_mm
    if unbraced_length_mm is None:
        unbraced_length_mm = element_length_mm
    if shear_span_mm <= 0.0 or unbraced_length_mm <= 0.0:
        raise ValueError("shear_span_mm 和 unbraced_length_mm 必须为正值。")

    section = _compute_w_section_properties(d, bf, tf, tw)
    shear_modulus_mpa = elastic_modulus_mpa / (2.0 * (1.0 + poisson_ratio))
    model = Model2D("imk_helper", "2D Frame")
    properties = SimpleNamespace(
        d=d * MM_TO_INCH,
        bf=bf * MM_TO_INCH,
        tf=tf * MM_TO_INCH,
        tw=tw * MM_TO_INCH,
        A=section["A"] * MM_TO_INCH**2,
        Ix=section["Ix"] * MM_TO_INCH**4,
        Iy=section["Iy"] * MM_TO_INCH**4,
        Zx=section["Zx"] * MM_TO_INCH**3,
        Zy=section["Zy"] * MM_TO_INCH**3,
        ry=section["ry"] * MM_TO_INCH,
    )
    elastic_section = ElasticSection(
        model.uid_generator,
        section_name,
        elastic_modulus_mpa * MPA_TO_KSI,
        section["A"] * MM_TO_INCH**2,
        section["Ix"] * MM_TO_INCH**4,
        section["Iy"] * MM_TO_INCH**4,
        shear_modulus_mpa * MPA_TO_KSI,
        torsional_constant_mm4 * MM_TO_INCH**4,
        weight_per_length,
        properties=properties,
    )
    creator_kwargs = {
        "direction": direction,
        "moment_modifier": moment_modifier,
        "n_parameter": n_parameter,
    }
    # 不同 osmg 版本对 warn 参数的支持不一致；这里保留本函数接口，同时兼容旧版构造器。
    if "warn" in inspect.signature(SteelWIMKMaterialCreator).parameters:
        creator_kwargs["warn"] = warn
    def _create_material():
        """调用 osmg 生成 IMK 材料对象，并把版本差异限制在本函数内部。"""

        return SteelWIMKMaterialCreator(
            model,
            elastic_section,
            yield_stress_mpa * MPA_TO_KSI,
            element_length_mm * MM_TO_INCH,
            unbraced_length_mm / shear_span_mm,
            shear_span_mm / element_length_mm,
            rbs_factor,
            consider_composite,
            axial_load_ratio,
            **creator_kwargs,
        ).generate()

    if warn:
        material = _create_material()
    else:
        # osmg 的部分版本即便没有 warn 参数也会直接打印回归范围警告；批量建模时默认静默。
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            material = _create_material()

    return {
        "Ke": material.K0 * KIP_IN_TO_N_MM,
        "dp_pos": material.theta_p_Plus,
        "dpc_pos": material.theta_pc_Plus,
        "du_pos": material.theta_u_Plus,
        "Fy_pos": material.My_Plus * KIP_IN_TO_N_MM,
        "FmaxFy_pos": material.as_Plus,
        "FresFy_pos": material.Res_Pos,
        "dp_neg": material.theta_p_Neg,
        "dpc_neg": material.theta_pc_Neg,
        "du_neg": material.theta_u_Neg,
        "Fy_neg": material.My_Neg * KIP_IN_TO_N_MM,
        "FmaxFy_neg": material.as_Neg,
        "FresFy_neg": material.Res_Neg,
        "Lamda_S": material.Lamda_S,
        "Lamda_C": material.Lamda_C,
        "Lamda_K": material.Lamda_K,
        "c_S": material.c_S,
        "c_C": material.c_C,
        "c_K": material.c_K,
        "D_pos": material.D_Plus,
        "D_neg": material.D_Neg,
    }


def imk_damage_rotation_limit_states(imk_params: dict[str, float]) -> tuple[float, float, float]:
    """根据 IMK 骨架曲线参数计算梁端节点的三个转角损伤阈值。

    本函数用于普通 MRF 的 IMK 梁端节点损失构件。阈值不再由静力推覆把
    FEMA 层间位移角阈值映射得到，而是直接基于 IMK 铰的屈服和预峰值塑性
    转角定义：

    - DS1：首次屈服，等于 ``theta_y = |My| / Ke``；
    - DS2：明显塑性发展，等于 ``theta_y + 0.5 theta_p``；
    - DS3：接近峰值/帽盖点，等于 ``theta_y + theta_p``。

    正负向参数可能略有差异，因此这里分别计算正负向阈值后取较小绝对值，
    作为保守的无方向峰值转角阈值。
    """

    stiffness = abs(float(imk_params["Ke"]))
    if stiffness <= 0.0:
        raise ValueError("IMK 初始转动刚度 Ke 必须为正值。")

    def _one_direction(yield_key: str, plastic_key: str) -> tuple[float, float, float]:
        """返回单一加载方向下的 DS1--DS3 转角阈值。"""

        theta_y = abs(float(imk_params[yield_key])) / stiffness
        theta_p = abs(float(imk_params[plastic_key]))
        return theta_y, theta_y + 0.5 * theta_p, theta_y + theta_p

    positive = _one_direction("Fy_pos", "dp_pos")
    negative = _one_direction("Fy_neg", "dp_neg")
    return tuple(min(positive[index], negative[index]) for index in range(3))


def build_imk_zero_length_hinge(
    *,
    mat_tag: int,
    element_tag: int,
    node_i: int,
    node_j: int,
    imk_params: dict[str, float],
    rotational_dof: int = 3,
    translational_stiffness: float | None = None,
) -> None:
    """根据 IMK 参数在当前 OpenSeesPy 模型中定义材料并创建零长度转动铰。

    等价于依次调用：

    .. code-block:: python

        ops.uniaxialMaterial("IMKBilin", mat_tag, ...)
        ops.element("zeroLength", element_tag, node_i, node_j,
                    "-mat", mat_tag, "-dir", rotational_dof)

    调用前须确保 ``node_i`` 和 ``node_j`` 已在模型中定义且坐标重合。默认只在
    转动自由度上放置 IMK 材料；若传入 ``translational_stiffness``，则同时在
    1、2 平动自由度上放置高刚度弹性材料，用于避免额外 ``equalDOF`` 约束链。

    Parameters
    ----------
    mat_tag : int
        分配给 ``IMKBilin`` 材料的 OpenSees 标签，须在当前模型中唯一。
    element_tag : int
        分配给 ``zeroLength`` 单元的 OpenSees 标签，须在当前模型中唯一。
    node_i : int
        外侧节点标签（连接柱/刚臂一侧）。
    node_j : int
        内侧节点标签（连接梁弹性段一侧）。
    imk_params : dict[str, float]
        IMKBilin 参数字典，通常由 :func:`generate_steel_w_imk_parameters`
        返回。必须包含所有 21 个标准键（``Ke``、``dp_pos`` 等）。
    rotational_dof : int, optional
        零长度单元约束的自由度编号，2D 模型中转动自由度为 3，
        默认 ``3``。
    translational_stiffness : float | None, optional
        平动自由度弹性刚度 [N/mm]。默认 ``None``，表示平移自由度由调用方
        通过 ``equalDOF`` 等方式自行约束。

    Raises
    ------
    KeyError
        若 ``imk_params`` 缺少任何必要键。
    """

    required_keys = (
        "Ke",
        "dp_pos",
        "dpc_pos",
        "du_pos",
        "Fy_pos",
        "FmaxFy_pos",
        "FresFy_pos",
        "dp_neg",
        "dpc_neg",
        "du_neg",
        "Fy_neg",
        "FmaxFy_neg",
        "FresFy_neg",
        "Lamda_S",
        "Lamda_C",
        "Lamda_K",
        "c_S",
        "c_C",
        "c_K",
        "D_pos",
        "D_neg",
    )
    missing = [key for key in required_keys if key not in imk_params]
    if missing:
        raise KeyError(f"imk_params 缺少必要键：{', '.join(missing)}")

    ops.uniaxialMaterial(
        "IMKBilin",
        mat_tag,
        imk_params["Ke"],
        imk_params["dp_pos"],
        imk_params["dpc_pos"],
        imk_params["du_pos"],
        imk_params["Fy_pos"],
        imk_params["FmaxFy_pos"],
        imk_params["FresFy_pos"],
        imk_params["dp_neg"],
        imk_params["dpc_neg"],
        imk_params["du_neg"],
        imk_params["Fy_neg"],
        imk_params["FmaxFy_neg"],
        imk_params["FresFy_neg"],
        imk_params["Lamda_S"],
        imk_params["Lamda_C"],
        imk_params["Lamda_K"],
        imk_params["c_S"],
        imk_params["c_C"],
        imk_params["c_K"],
        imk_params["D_pos"],
        imk_params["D_neg"],
    )
    if translational_stiffness is None:
        ops.element(
            "zeroLength",
            element_tag,
            node_i,
            node_j,
            "-mat",
            mat_tag,
            "-dir",
            rotational_dof,
        )
        return

    if translational_stiffness <= 0.0:
        raise ValueError("translational_stiffness 必须为正值。")
    mat_tag_x = mat_tag * 10 + 1
    mat_tag_y = mat_tag * 10 + 2
    ops.uniaxialMaterial("Elastic", mat_tag_x, translational_stiffness)
    ops.uniaxialMaterial("Elastic", mat_tag_y, translational_stiffness)
    ops.element(
        "zeroLength",
        element_tag,
        node_i,
        node_j,
        "-mat",
        mat_tag_x,
        mat_tag_y,
        mat_tag,
        "-dir",
        1,
        2,
        rotational_dof,
    )


__all__ = ["generate_steel_w_imk_parameters", "build_imk_zero_length_hinge"]
