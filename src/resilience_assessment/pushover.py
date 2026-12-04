"""基于 MDOFModel GeneralModelWrapper 的模型绘图和静力推覆滞回分析模块。

本模块把模型/模态图绘制和一圈屋顶位移控制滞回推覆分析拆成两个对外入口，便于
``main.py`` 将它们作为两个清晰的研究步骤调用。最终图件仍按项目论文图格式保存为 PDF。
"""

from __future__ import annotations

from pathlib import Path
from functools import partial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openseespy.opensees as ops
import opsvis as opsv
import pandas as pd

from .components import (
    MRF_IMK_ROTATION_CALIBRATION_SCHEMA,
    MRF_IMK_SOURCE_PID_LIMIT_STATES,
    mrf_imk_node_edp_groups,
    mrf_imk_rotation_calibration_path,
)
from .config import StudyConfig
from .ida import create_general_model_wrapper, effective_model_variant, _mrf_imk_hinge_tags_by_edp
from .models.imk import build_imk_zero_length_hinge, generate_steel_w_imk_parameters
from .models import model_SC_angle_mrf as sc_angle_model
from .models.opensees_common import (
    X_COORDS,
    beam_dimensions_for_story,
)
from .plots import (
    BASE_COLORS,
    DEFAULT_FIGURE_SIZE_IN,
    _chinese_svg_path,
    _lighten,
    _save,
    _style,
    _system_color,
    _system_line_style,
    _system_label,
)
from .utils import project_root


# 循环推覆的屋顶漂移幅值、步长和控制方式。
TARGET_ROOF_DRIFT_RATIO = 0.03
LOADING_ROOF_DRIFT_RATIOS = [0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03]
STEP_ROOF_DRIFT_RATIO = 0.00005
CONTROL_FLOOR = "roof"
MODE_SHAPE_NUMBER = 1


HINGE_HYSTERESIS_STORY = 1
FUSE_HYSTERESIS_MAX_ROTATION_RAD = 0.04  # 图 4(b) 的局部转角幅值；不改变断裂阈值。
FUSE_HYSTERESIS_FRACTURE_STEP_RAD = 0.00001  # 断裂点附近的局部转角步长。
HINGE_HYSTERESIS_BAY = 1
SC_NODE_PT_AREA_MM2 = 3129.0
SC_NODE_PT_MODULUS_MPA = 198000.0
SC_NODE_PT_INITIAL_STRESS_MPA = {
    1: 550.0,
    2: 550.0,
    3: 500.0,
    4: 500.0,
    5: 450.0,
    6: 450.0,
}
SC_NODE_PT_EFFECTIVE_LENGTH_MM = 7500.0
SC_NODE_PT_LEVER_ARM_MM = 450.0
SC_NODE_GAP_OPENING_FACTOR = 0.25
SC_NODE_POST_CENTERING_STIFFNESS_RATIO = 0.08


def _figure_from_general_model_wrapper(path: Path) -> None:
    """保存 GeneralModelWrapper 绘图函数创建的当前 Matplotlib 图件。"""

    fig = plt.gcf()
    fig.set_size_inches(*DEFAULT_FIGURE_SIZE_IN, forward=True)
    _save(fig, path)


def _shrink_mode_shape_connection_markers() -> None:
    """将模态图中的节点标记缩至接近不可见，同时保留支座符号。"""

    for axis in plt.gcf().axes:
        for line in axis.lines:
            marker = line.get_marker()
            # opsvis 用星形 marker 标识 zeroLength/twoNodeLink；同时缩小标记和短线。
            if marker == "*":
                line.set_markersize(0.125)
                line.set_markeredgewidth(0.075)
                line.set_linewidth(0.075)
            # 其余字符串 marker 为普通节点；Path 对象形式的支座保持原尺寸。
            elif isinstance(marker, str):
                line.set_markersize(0.125)
                line.set_markeredgewidth(0.075)


def _save_default_model(wrapper, path: Path) -> None:
    """调用 GeneralModelWrapper 默认模型绘图函数并保存当前图件。"""

    _style()
    wrapper.PlotModel(node_labels=0, element_labels=0)
    _figure_from_general_model_wrapper(path)
    ops.wipe()


def _plot_model_and_mode(config: StudyConfig, system: str, out: Path) -> None:
    """调用 GeneralModelWrapper 绘制模型图和指定阶振型图。"""

    color = _system_color(system)
    wrapper = create_general_model_wrapper(config, system)
    model_order = {"mrf": 1, "angle_mrf": 2, "model_SC_angle_mrf": 3}.get(system, 3)
    _save_default_model(wrapper, out / f"{model_order}_model_{system}.pdf")

    # GeneralModelWrapper.Plot_Mode_Shape 内部使用动画函数 anim_mode，在非交互后端保存 PDF 时
    # 可能只得到空画布；这里保留 wrapper 建模和模态分析步骤，静态图改用 opsvis.plot_mode_shape。
    ops.wipe()
    wrapper.build_model_func()
    wrapper.ModalAnalysis(num_modes=max(config.pushover.mode_shape_number, 2), ifprint=True)
    _style()
    opsv.plot_mode_shape(
        config.pushover.mode_shape_number,
        sfac=False,
        endDispFlag=0,
        fig_wi_he=DEFAULT_FIGURE_SIZE_IN,
        fmt_nodes={
            "color": "black",
            "linestyle": "None",
            "linewidth": 0.075,
            "marker": "s",
            "markersize": 0.125,
        },
        fmt_defo={"color": color, "linestyle": "solid", "linewidth": 1.2, "marker": "", "markersize": 1},
        fmt_undefo={
            "color": _lighten(BASE_COLORS["green"], 0.60),
            "linestyle": (0, (1, 5)),
            "linewidth": 0.8,
            "marker": "",
            "markersize": 1,
        },
    )
    _shrink_mode_shape_connection_markers()
    mode_order = {"mrf": 4, "angle_mrf": 5, "model_SC_angle_mrf": 6}.get(system, 6)
    _figure_from_general_model_wrapper(out / f"{mode_order}_mode_shape_{system}.pdf")
    ops.wipe()


def run_model_plot_stage(config: StudyConfig) -> None:
    """绘制两个结构体系的模型图和模态振型图。

    该函数是模型绘图步骤的对外入口，内部使用 ``GeneralModelWrapper`` 建立模型，
    并调用其默认模型绘图函数；模态图仍通过 OpenSees/opsvis 静态绘制。
    """

    out = project_root() / "figures"
    out.mkdir(parents=True, exist_ok=True)
    _remove_old_model_stage_figures(out)
    for system in config.systems:
        _plot_model_and_mode(config, system, out)
    plot_hinge_hysteresis_curve(config, out)


def _remove_old_model_stage_figures(out: Path) -> None:
    """清理旧编号的模型展示图，避免 figures 中保留过期 PDF。"""

    # 只清理模型展示阶段自己的图，避免误删名称中包含 ``model_SC`` 的损失结果图。
    for system in ("mrf", "angle_mrf", "model_SC_angle_mrf"):
        for order, kind in ((1, "model"), (2, "model"), (3, "model"), (4, "mode_shape"), (5, "mode_shape"), (6, "mode_shape")):
            path = out / f"{order}_{kind}_{system}.pdf"
            if path.exists():
                path.unlink()
            zh_path = _chinese_svg_path(path)
            if zh_path.exists():
                zh_path.unlink()
    for name in (
        "5_hinge_hysteresis_moment_rotation.pdf",
        "7_hinge_hysteresis_moment_rotation.pdf",
    ):
        path = out / name
        if path.exists():
            path.unlink()
        zh_path = _chinese_svg_path(path)
        if zh_path.exists():
            zh_path.unlink()


def _hinge_rotation_protocol(max_rotation: float = 0.06, extra_rotations: tuple[float, ...] = ()) -> np.ndarray:
    """生成用于节点本构展示的多圈转角加载协议。

    max_rotation 为最大局部转角幅值（rad），extra_rotations 为需要插入的转角（rad）。
    每一级幅值重复两圈，
    以便展示节点模型在反复加载下的滞回耗能特征。
    """

    peak_rotations = [value for value in (0.003, 0.006, 0.009, 0.015, 0.025, 0.035, 0.045) if value < max_rotation]
    peak_rotations.append(max_rotation)
    cycles_per_peak = 2
    points_per_branch = 12
    targets = [0.0]
    for amplitude in peak_rotations:
        for _ in range(cycles_per_peak):
            targets.extend([amplitude, -amplitude, amplitude, 0.0])

    rotations: list[float] = [0.0]
    for start, end in zip(targets[:-1], targets[1:]):
        branch = np.linspace(start, end, points_per_branch + 1, endpoint=True)[1:]
        if extra_rotations:
            # 只在经过加密点的加载段增加求解步，并保持原加载方向。
            points = set(branch) | {value for value in extra_rotations if min(start, end) < value < max(start, end)}
            branch = sorted(points, reverse=end < start)
        rotations.extend(float(value) for value in branch)
    return np.asarray(rotations, dtype=float)


def _setup_single_rotational_spring() -> None:
    """建立单自由度零长度转动弹簧试件。"""

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, 0.0)
    ops.fix(1, 1, 1, 1)
    ops.fix(2, 1, 1, 0)


def _configure_single_spring_analysis() -> None:
    """配置零长度转动弹簧的位移控制静力分析。"""

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 0.0, 0.0, 1.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-8, 100)
    ops.algorithm("Newton")


def _analyze_rotation_step(delta_rotation: float) -> int:
    """执行一个转角增量步，并在普通 Newton 失败时切换线搜索算法。"""

    ops.integrator("DisplacementControl", 2, 3, float(delta_rotation))
    ok = ops.analyze(1)
    if ok == 0:
        return 0
    ops.algorithm("NewtonLineSearch")
    ok = ops.analyze(1)
    ops.algorithm("Newton")
    return int(ok)


def _run_single_spring_protocol(define_spring, max_rotation: float = 0.06, extra_rotations: tuple[float, ...] = ()) -> pd.DataFrame:
    """用 define_spring 创建弹簧，加载至 max_rotation（rad），并在 extra_rotations（rad）处补算。"""

    _setup_single_rotational_spring()
    define_spring(mat_tag=1, element_tag=1, node_i=1, node_j=2)
    _configure_single_spring_analysis()
    rotations = _hinge_rotation_protocol(max_rotation, extra_rotations)
    response = [{"rotation_rad": 0.0, "moment_kn_m": 0.0}]
    current_rotation = 0.0
    try:
        first_analysis_step = True
        for target_rotation in rotations[1:]:
            delta_rotation = float(target_rotation - current_rotation)
            if first_analysis_step:
                ops.integrator("DisplacementControl", 2, 3, delta_rotation)
                ops.analysis("Static")
                first_analysis_step = False
            ok = _analyze_rotation_step(delta_rotation)
            if ok != 0:
                raise RuntimeError(f"零长度转动弹簧循环加载不收敛，目标转角 {target_rotation:.5f} rad。")

            current_rotation = float(ops.nodeDisp(2, 3))
            # zeroLength 单元自由端第 3 自由度力即为弹簧弯矩；N-mm 换算为 kN-m。
            moment_kn_m = float(ops.eleForce(1)[5]) / 1.0e6
            response.append({"rotation_rad": current_rotation, "moment_kn_m": moment_kn_m})
    finally:
        ops.wipe()
    return pd.DataFrame(response)


def _representative_imk_hysteresis(config: StudyConfig) -> pd.DataFrame:
    """计算普通 MRF 代表性梁端 IMK 节点的多圈滞回响应。"""

    story = HINGE_HYSTERESIS_STORY
    bay = HINGE_HYSTERESIS_BAY
    d, bf, tf, tw = beam_dimensions_for_story(story)
    imk_params = generate_steel_w_imk_parameters(
        d=d,
        bf=bf,
        tf=tf,
        tw=tw,
        yield_stress_mpa=config.materials.mrf_imk_beam_yield_strength_mpa(bay),
        element_length_mm=X_COORDS[bay] - X_COORDS[bay - 1],
        section_name=f"WBeamS{story}B{bay}",
        elastic_modulus_mpa=config.materials.elastic_modulus_mpa,
        warn=False,
    )

    def define_spring(mat_tag: int, element_tag: int, node_i: int, node_j: int) -> None:
        """在单自由度试件中定义 IMKBilin 零长度转动弹簧。"""

        build_imk_zero_length_hinge(
            mat_tag=mat_tag,
            element_tag=element_tag,
            node_i=node_i,
            node_j=node_j,
            imk_params=imk_params,
        )

    response = _run_single_spring_protocol(define_spring)
    response["model"] = "IMK connections for MRF"
    return response


def _representative_angle_hysteresis(config: StudyConfig) -> pd.DataFrame:
    """按 config 指定的钢材，计算 SC-HSF 代表楼层外侧角钢弹簧的弯矩–转角响应。"""

    # 使用与整体 IDA 相同的含断裂角钢本构，在阈值前、阈值处和紧邻阈值后补算。
    define_spring = partial(sc_angle_model.build_sc_zero_length_rotational_hinge, story=HINGE_HYSTERESIS_STORY, materials=config.materials)

    fracture = config.materials.sc_angle_fracture_rotation_rad
    offsets = (-FUSE_HYSTERESIS_FRACTURE_STEP_RAD, 0.0, FUSE_HYSTERESIS_FRACTURE_STEP_RAD)
    extra_rotations = tuple(sign * (fracture + offset) for sign in (1, -1) for offset in offsets)
    response = _run_single_spring_protocol(define_spring, max_rotation=FUSE_HYSTERESIS_MAX_ROTATION_RAD, extra_rotations=extra_rotations)
    response["model"] = "Replaceable energy dissipation connections"
    return response


def _representative_sc_angle_hysteresis(config: StudyConfig) -> pd.DataFrame:
    """计算 SC-HSF 自复位节点的多圈弯矩-转角滞回响应。"""

    story = HINGE_HYSTERESIS_STORY

    def define_spring(mat_tag: int, element_tag: int, node_i: int, node_j: int) -> None:
        """在单自由度试件中定义 SC 完整节点等效转动材料。

        完整节点由预应力筋提供的回中分支和角钢/摩擦耗能分支共同组成。这里保留
        `model_SC_angle_mrf` 中代表性转动耗能弹簧的参数，并用同一模型中的 PT
        筋参数等效为 SelfCentering 转动分支，从而让图件展示完整节点总响应。
        """

        dissipative_mat_tag = mat_tag + 100
        centering_mat_tag = mat_tag + 200
        hinge_yield_moment, hinge_stiffness = sc_angle_model.sc_rotational_materials(config.materials)[int(story)]
        pt_axial_stiffness = SC_NODE_PT_MODULUS_MPA * SC_NODE_PT_AREA_MM2 / SC_NODE_PT_EFFECTIVE_LENGTH_MM
        pt_rotational_stiffness = pt_axial_stiffness * SC_NODE_PT_LEVER_ARM_MM**2
        pt_initial_force = SC_NODE_PT_INITIAL_STRESS_MPA[int(story)] * SC_NODE_PT_AREA_MM2
        activation_moment = SC_NODE_GAP_OPENING_FACTOR * pt_initial_force * SC_NODE_PT_LEVER_ARM_MM

        # 耗能分支沿用 SC 模型中的角钢/摩擦代表性转动弹簧，提供旗帜型曲线的耗能宽度。
        ops.uniaxialMaterial(
            "Steel02",
            dissipative_mat_tag,
            hinge_yield_moment,
            hinge_stiffness,
            0.01,
            38.0,
            0.965,
            0.15,
        )
        # 回中分支按 PT 筋等效转动刚度和开缝激活弯矩定义，用来代表完整节点的自复位能力。
        ops.uniaxialMaterial(
            "SelfCentering",
            centering_mat_tag,
            pt_rotational_stiffness,
            SC_NODE_POST_CENTERING_STIFFNESS_RATIO * pt_rotational_stiffness,
            activation_moment,
            1.0,
        )
        ops.uniaxialMaterial("Parallel", mat_tag, dissipative_mat_tag, centering_mat_tag)
        ops.element("zeroLength", element_tag, node_i, node_j, "-mat", mat_tag, "-dir", 3)

    response = _run_single_spring_protocol(define_spring)
    response["model"] = "Self-centering connections"
    return response


def plot_hinge_hysteresis_curve(config: StudyConfig, out: Path) -> pd.DataFrame:
    """绘制 IMK、可更换角钢节点和 SC 节点的多圈弯矩-转角滞回曲线。

    可更换角钢曲线取自 SC-HSF 外侧角钢节点，不采用独立 Angle-MRF 的混合铰。
    """

    frames: list[pd.DataFrame] = []
    if "mrf" in config.systems:
        frames.append(_representative_imk_hysteresis(config))
    frames.append(_representative_angle_hysteresis(config))
    if "model_SC_angle_mrf" in config.systems:
        frames.append(_representative_sc_angle_hysteresis(config))
    hysteresis = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if hysteresis.empty:
        return hysteresis

    result_path = project_root() / "results" / "hinge_hysteresis_results.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    hysteresis.to_csv(result_path, index=False)

    # 旧版把多个节点本构放在一张组合图中；这里删除旧图并改为每个节点单独出图。
    for name in ("hinge_hysteresis_moment_rotation.pdf", "7_hinge_hysteresis_moment_rotation.pdf"):
        old_path = out / name
        if old_path.exists():
            old_path.unlink()
        old_zh_path = out / f"{old_path.stem}_zh.svg"
        if old_zh_path.exists():
            old_zh_path.unlink()
    _plot_hinge_panels(hysteresis, out)
    return hysteresis


def _plot_hinge_panels(hysteresis: pd.DataFrame, out: Path) -> None:
    """从 hysteresis 中的节点弯矩–转角记录绘图，并将各子图保存到 out 目录。"""
    model_colors = {
        "IMK connections for MRF": _system_color("mrf"),
        "Replaceable energy dissipation connections": _system_color("angle_mrf"),
        "Self-centering connections": _system_color("model_SC_angle_mrf"),
    }
    output_names = {
        "IMK connections for MRF": "hinge_hysteresis_imk_beam_hinge.pdf",
        "Replaceable energy dissipation connections": "hinge_hysteresis_replaceable_angle_hinge.pdf",
        "Self-centering connections": "hinge_hysteresis_sc_complete_node.pdf",
    }
    # MRF 子图保留原有量程，两个 SC-HSF 连接子图统一使用 ±400 kN·m。
    moment_abs_max = float(np.nanmax(np.abs(hysteresis["moment_kn_m"].to_numpy(dtype=float)))) if not hysteresis.empty else 0.0
    moment_limit = moment_abs_max * 1.08 if moment_abs_max > 0.0 else 1.0
    for _, group in hysteresis.groupby("model", sort=False):
        _style()
        fig, ax = plt.subplots(figsize=DEFAULT_FIGURE_SIZE_IN)
        model = str(group["model"].iloc[0])
        color = model_colors.get(model, BASE_COLORS["green"])
        ax.plot(group["rotation_rad"], group["moment_kn_m"], color=color, linewidth=1.05)
        ax.axhline(0.0, color=_lighten(BASE_COLORS["green"], 0.80), linewidth=0.6)
        ax.axvline(0.0, color=_lighten(BASE_COLORS["green"], 0.80), linewidth=0.6)
        # 图题使用论文术语，保留结果表中原有的模型标识。
        ax.set_title("Replaceable fuse angle connections" if model == "Replaceable energy dissipation connections" else model)
        ax.set_xlabel("Rotation (rad)")
        ax.set_ylabel("Moment (kN-m)")
        limit = moment_limit if model == "IMK connections for MRF" else 400.0
        ax.set_ylim(-limit, limit)
        if model == "Replaceable energy dissipation connections":
            ax.set_xlim(-FUSE_HYSTERESIS_MAX_ROTATION_RAD, FUSE_HYSTERESIS_MAX_ROTATION_RAD)
        _save(fig, out / output_names.get(model, f"hinge_hysteresis_{model.lower().replace(' ', '_')}.pdf"))


def _fallback_base_shear(wrapper, roof_disp: np.ndarray, config: StudyConfig) -> np.ndarray:
    """当 OpenSees 反力记录为空时，用推覆荷载系数近似恢复基底剪力。"""

    load_factor = np.asarray(wrapper.NodeDispHistory.get("time", np.zeros(len(roof_disp))), dtype=float)
    total_height = float(sum(config.story_heights_mm))
    cumulative_height = np.cumsum(np.asarray(config.story_heights_mm, dtype=float))
    pattern_sum = float(np.sum(cumulative_height / total_height)) if total_height > 0.0 else 1.0
    return load_factor * pattern_sum


def _first_story_pushover_response(wrapper, config: StudyConfig, n_step: int) -> tuple[np.ndarray, np.ndarray]:
    """提取首层位移和首层层间位移角，供底层力-变形曲线使用。"""

    story_height = float(config.story_heights_mm[0]) if config.story_heights_mm else 0.0
    displacement = np.asarray(wrapper.NodeDispHistory.get(1, []), dtype=float)
    drift = np.asarray(wrapper.DriftHistory.get(1, []), dtype=float)

    # 不同 MDOFModel 版本可能只保存其中一个历史量，这里按首层层高互相补齐。
    if drift.size == 0 and displacement.size and story_height > 0.0:
        drift = displacement / story_height
    if displacement.size == 0 and drift.size and story_height > 0.0:
        displacement = drift * story_height

    if displacement.size == 0:
        displacement = np.zeros(n_step)
    if drift.size == 0:
        drift = np.zeros(n_step)
    return displacement[:n_step], drift[:n_step]


def _pushover_control_node(wrapper, config: StudyConfig) -> int:
    """返回静力推覆控制节点标签。"""

    control_floor = config.pushover.control_floor
    if isinstance(control_floor, str) and control_floor == "roof":
        return wrapper._floor_nodes[-1]
    if isinstance(control_floor, int):
        return wrapper._floor_nodes[int(control_floor) - 1]
    return wrapper._floor_nodes[-1]


def _cyclic_pushover_targets(config: StudyConfig, total_height: float) -> list[float]:
    """生成逐级循环推覆的控制位移目标序列。

    若配置给出 ``loading_roof_drift_ratios``，程序按每一级幅值执行
    ``+amplitude`` 与 ``-amplitude`` 两个半循环，最后回到 0。若未配置逐级
    幅值，则退回到旧版单圈 ``+target``、``-target``、``0`` 协议。
    """

    amplitudes = [float(value) for value in config.pushover.loading_roof_drift_ratios]
    if not amplitudes:
        amplitudes = [float(config.pushover.target_roof_drift_ratio)]
    amplitudes = sorted({abs(value) for value in amplitudes if abs(value) > 0.0})
    if not amplitudes:
        raise ValueError("静力推覆加载幅值必须至少包含一个正数。")

    targets: list[float] = []
    for amplitude in amplitudes:
        target_disp = float(total_height) * amplitude
        targets.extend([target_disp, -target_disp])
    targets.append(0.0)
    return targets


def _current_story_drifts(wrapper, config: StudyConfig) -> list[float]:
    """读取当前 OpenSees 状态下各层层间位移角。"""

    floor_displacements = [
        float(ops.nodeDisp(node_tag, wrapper._dof))
        for node_tag in wrapper._floor_nodes[: config.num_stories]
    ]
    drifts: list[float] = []
    previous_disp = 0.0
    for story, floor_disp in enumerate(floor_displacements, start=1):
        story_height = float(config.story_heights_mm[story - 1])
        drift = (floor_disp - previous_disp) / story_height if story_height > 0.0 else 0.0
        drifts.append(float(drift))
        previous_disp = floor_disp
    return drifts


def _mrf_imk_base_hinge_rotations(config: StudyConfig) -> dict[str, list[float]]:
    """读取当前 OpenSees 状态下 8 个 IMK 梁端铰逐层转角。"""

    rotations: dict[str, list[float]] = {}
    for edp_type, tags in _mrf_imk_hinge_tags_by_edp(config):
        values: list[float] = []
        for tag in tags:
            response = ops.eleResponse(tag, "deformation")
            if not response:
                values.append(0.0)
                continue
            # IMK 零长度铰输出 [ux, uy, rotation]，角钢单自由度铰则只有一个值；取最后一项最稳。
            values.append(abs(float(response[-1])))
        rotations[edp_type] = values
    return rotations


def _mrf_imk_physical_node_rotations(config: StudyConfig) -> dict[str, list[float]]:
    """把 8 个梁端铰转角合并为 5 个物理节点位置的逐层转角。"""

    base_rotations = _mrf_imk_base_hinge_rotations(config)
    node_rotations: dict[str, list[float]] = {}
    for edp_type, base_edp_types, _, _ in mrf_imk_node_edp_groups(config):
        story_values: list[float] = []
        for story_index in range(config.num_stories):
            candidates = [
                float(base_rotations.get(base_edp, [0.0] * config.num_stories)[story_index])
                for base_edp in base_edp_types
            ]
            story_values.append(max(candidates) if candidates else 0.0)
        node_rotations[edp_type] = story_values
    return node_rotations


def _configure_monotonic_pushover_analysis() -> None:
    """配置用于 IMK 转角阈值标定的单调静力推覆分析。"""

    ops.system("BandGeneral")
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.test("NormDispIncr", 1.0e-6, 100)
    ops.algorithm("NewtonLineSearch")


def _analyze_pushover_step(ctrl_node: int, dof: int, delta_disp: float) -> int:
    """执行一个推覆位移步，并在不收敛时尝试备用算法。"""

    ops.integrator("DisplacementControl", ctrl_node, dof, float(delta_disp), 100)
    ops.analysis("Static")
    ok = ops.analyze(1)
    if ok == 0:
        return 0
    for algorithm in ("ModifiedNewton", "KrylovNewton"):
        ops.algorithm(algorithm)
        ok = ops.analyze(1)
        if ok == 0:
            ops.algorithm("NewtonLineSearch")
            return 0
    ops.algorithm("NewtonLineSearch")
    return int(ok)


def _record_mrf_imk_calibration_step(config: StudyConfig, wrapper, step: int, ctrl_disp: float) -> list[dict[str, float | int | str]]:
    """把当前推覆步的各层 PID 与 5 个 IMK 物理节点转角整理为长表。"""

    total_height = float(sum(config.story_heights_mm))
    story_drifts = _current_story_drifts(wrapper, config)
    node_rotations = _mrf_imk_physical_node_rotations(config)
    max_story_drift = max((abs(value) for value in story_drifts), default=0.0)
    rows: list[dict[str, float | int | str]] = []
    for story, story_drift in enumerate(story_drifts, start=1):
        row: dict[str, float | int | str] = {
            "calibration_schema": MRF_IMK_ROTATION_CALIBRATION_SCHEMA,
            "step": int(step),
            "story": int(story),
            "control_displacement_mm": float(ctrl_disp),
            "roof_drift_ratio": float(ctrl_disp / total_height) if total_height > 0.0 else 0.0,
            "story_drift_ratio": float(story_drift),
            "abs_story_drift_ratio": float(abs(story_drift)),
            "max_abs_story_drift_ratio": float(max_story_drift),
        }
        for edp_type, values in node_rotations.items():
            row[edp_type] = float(values[story - 1])
        rows.append(row)
    return rows


def _run_mrf_imk_monotonic_pushover_calibration(config: StudyConfig) -> pd.DataFrame:
    """运行正向单调静力推覆，记录 PID 与 IMK 节点转角对应关系。"""

    wrapper = create_general_model_wrapper(config, "mrf")
    wrapper.UniqueRecorderPrefix = "mrf_imk_calibration_"
    ops.wipe()
    wrapper.build_model_func()
    wrapper._auto_apply_gravity()

    ctrl_node = _pushover_control_node(wrapper, config)
    total_height = float(sum(config.story_heights_mm))
    target_pid = max(MRF_IMK_SOURCE_PID_LIMIT_STATES) * 1.05
    target_roof_drift = max(float(config.pushover.target_roof_drift_ratio), target_pid * 2.0)
    target_disp = total_height * target_roof_drift
    step_disp = max(total_height * float(config.pushover.step_roof_drift_ratio), 1.0e-6)

    ts_tag = 1301
    pattern_tag = 1201
    ops.timeSeries("Linear", ts_tag)
    ops.pattern("Plain", pattern_tag, ts_tag)
    cumulative_height = 0.0
    for index, node_tag in enumerate(wrapper._floor_nodes[: config.num_stories]):
        cumulative_height += float(config.story_heights_mm[index])
        load = [0.0] * len(ops.nodeDisp(node_tag))
        load[wrapper._dof - 1] = cumulative_height / total_height if total_height > 0.0 else 0.0
        ops.load(node_tag, *load)

    _configure_monotonic_pushover_analysis()
    rows: list[dict[str, float | int | str]] = []
    current_disp = 0.0
    rows.extend(_record_mrf_imk_calibration_step(config, wrapper, 0, current_disp))
    ok = 0
    step = 0
    while ok == 0 and abs(current_disp) < abs(target_disp):
        step += 1
        ok = _analyze_pushover_step(ctrl_node, wrapper._dof, step_disp)
        current_disp = float(ops.nodeDisp(ctrl_node, wrapper._dof))
        rows.extend(_record_mrf_imk_calibration_step(config, wrapper, step, current_disp))
        frame = pd.DataFrame(rows)
        if not frame.empty and float(frame["max_abs_story_drift_ratio"].max()) >= target_pid:
            break

    ops.remove("recorders")
    ops.wipe()
    result = pd.DataFrame(rows)
    if result.empty or float(result["max_abs_story_drift_ratio"].max()) < max(MRF_IMK_SOURCE_PID_LIMIT_STATES):
        achieved = float(result["max_abs_story_drift_ratio"].max()) if not result.empty else 0.0
        raise RuntimeError(
            f"普通 MRF IMK 静力推覆标定未达到 FEMA 最大 PID 阈值 {max(MRF_IMK_SOURCE_PID_LIMIT_STATES):.3f}，"
            f"当前最大值为 {achieved:.4f}。请增大 pushover.target_roof_drift_ratio 或减小步长后重试。"
        )
    return result


def _interpolate_rotation_at_pid(story_frame: pd.DataFrame, edp_type: str, pid_threshold: float) -> float | None:
    """在单层推覆曲线上插值得到达到指定 PID 时的节点转角。"""

    group = story_frame.sort_values("step")
    drift = pd.to_numeric(group["abs_story_drift_ratio"], errors="coerce").to_numpy(dtype=float)
    rotation = pd.to_numeric(group[edp_type], errors="coerce").abs().to_numpy(dtype=float)
    finite = np.isfinite(drift) & np.isfinite(rotation)
    drift = drift[finite]
    rotation = rotation[finite]
    if drift.size == 0:
        return None
    crossing = np.flatnonzero(drift >= pid_threshold)
    if crossing.size == 0:
        return None
    index = int(crossing[0])
    if index == 0:
        return float(rotation[0])
    x0, x1 = float(drift[index - 1]), float(drift[index])
    y0, y1 = float(rotation[index - 1]), float(rotation[index])
    if abs(x1 - x0) < 1.0e-12:
        return y1
    ratio = (pid_threshold - x0) / (x1 - x0)
    return float(y0 + ratio * (y1 - y0))


def _calibrate_mrf_imk_rotation_thresholds(config: StudyConfig, history: pd.DataFrame) -> pd.DataFrame:
    """根据推覆历史把 FEMA PID 阈值转换为 IMK 节点转角阈值。"""

    rows: list[dict[str, float | int | str]] = []
    for edp_type, _, source_id, _ in mrf_imk_node_edp_groups(config):
        raw_thresholds: list[float] = []
        sample_counts: list[int] = []
        for pid_threshold in MRF_IMK_SOURCE_PID_LIMIT_STATES:
            samples: list[float] = []
            for _, story_frame in history.groupby("story"):
                value = _interpolate_rotation_at_pid(story_frame, edp_type, float(pid_threshold))
                if value is not None and np.isfinite(value):
                    samples.append(float(value))
            if not samples:
                raise RuntimeError(f"普通 MRF IMK 节点 {edp_type} 无法在 PID={pid_threshold:.3f} 处完成推覆标定。")
            raw_thresholds.append(float(np.median(samples)))
            sample_counts.append(len(samples))

        calibrated = np.maximum.accumulate(np.asarray(raw_thresholds, dtype=float))
        for ds_index, (pid_threshold, rotation_threshold, sample_count) in enumerate(
            zip(MRF_IMK_SOURCE_PID_LIMIT_STATES, calibrated, sample_counts),
            start=1,
        ):
            rows.append(
                {
                    "calibration_schema": MRF_IMK_ROTATION_CALIBRATION_SCHEMA,
                    "edp_type": edp_type,
                    "component_id": f"CUSTOM.MRF_IMK_NODE.{edp_type}",
                    "fema_source_component_id": source_id,
                    "ds_index": int(ds_index),
                    "ds_label": f"DS{ds_index}",
                    "source_pid_threshold": float(pid_threshold),
                    "rotation_threshold_rad": float(rotation_threshold),
                    "story_sample_count": int(sample_count),
                    "aggregation": "median_across_stories_at_story_pid_crossing",
                }
            )
    return pd.DataFrame(rows)


def run_mrf_imk_rotation_threshold_calibration(config: StudyConfig) -> pd.DataFrame:
    """运行普通 MRF IMK 节点转角阈值静力推覆标定并写出结果文件。"""

    if "mrf" not in set(config.systems) or effective_model_variant(config, "mrf") != "imk":
        return pd.DataFrame()
    if not bool(config.loss.use_mrf_imk_rotation_components):
        return pd.DataFrame()

    history = _run_mrf_imk_monotonic_pushover_calibration(config)
    root = project_root()
    history_path = root / "results" / "mrf_imk_rotation_pushover_calibration.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(history_path, index=False)

    thresholds = _calibrate_mrf_imk_rotation_thresholds(config, history)
    threshold_path = mrf_imk_rotation_calibration_path()
    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds.to_csv(threshold_path, index=False)
    return thresholds


def _run_system_cyclic_pushover(config: StudyConfig, system: str) -> pd.DataFrame:
    """对单个结构体系运行逐级循环静力推覆并返回力-位移时程。"""

    wrapper = create_general_model_wrapper(config, system)
    wrapper.UniqueRecorderPrefix = f"{system}_cyclic_"
    total_height = float(sum(config.story_heights_mm))
    target_displacements = _cyclic_pushover_targets(config, total_height)
    step_disp = max(total_height * float(config.pushover.step_roof_drift_ratio), 1.0e-6)
    failed, final_disp = wrapper.StaticPushover(
        maxU=target_displacements,
        dU=step_disp,
        CFloor=config.pushover.control_floor,
        ifprint=False,
        animate=False,
    )

    roof_disp = np.asarray(wrapper.NodeDispHistory.get(config.num_stories, []), dtype=float)
    base_shear = np.asarray(getattr(wrapper, "BaseShearHistory", np.zeros(len(roof_disp))), dtype=float)
    if roof_disp.size and (base_shear.size == 0 or np.allclose(base_shear, 0.0)):
        base_shear = _fallback_base_shear(wrapper, roof_disp, config)
    n_step = int(min(len(roof_disp), len(base_shear)))
    roof_disp = roof_disp[:n_step]
    base_shear = base_shear[:n_step]
    first_story_disp, first_story_drift = _first_story_pushover_response(wrapper, config, n_step)
    n_step = int(min(n_step, len(first_story_disp), len(first_story_drift)))
    roof_disp = roof_disp[:n_step]
    base_shear = base_shear[:n_step]
    first_story_disp = first_story_disp[:n_step]
    first_story_drift = first_story_drift[:n_step]

    rows = []
    for step, (disp, shear, first_disp, first_drift) in enumerate(
        zip(roof_disp, base_shear, first_story_disp, first_story_drift)
    ):
        rows.append(
            {
                "system": system,
                "step": step,
                "roof_displacement_mm": float(disp),
                "roof_drift_ratio": float(disp / total_height) if total_height > 0.0 else 0.0,
                "base_shear_kN": float(shear / 1000.0),
                "first_story_displacement_mm": float(first_disp),
                "first_story_drift_ratio": float(first_drift),
                "first_story_shear_kN": float(shear / 1000.0),
                "base_shear_coefficient": float(shear / wrapper.TotalWeight) if wrapper.TotalWeight > 0.0 else 0.0,
                "success": not bool(failed),
                "final_displacement_mm": float(final_disp),
                "target_roof_drift_ratio": float(config.pushover.target_roof_drift_ratio),
                "loading_protocol": "stepped_cyclic",
                "step_roof_drift_ratio": float(config.pushover.step_roof_drift_ratio),
            }
        )
    return pd.DataFrame(rows)


def plot_cyclic_pushover_curve(pushover: pd.DataFrame, out: Path) -> None:
    """绘制屋顶位移和首层层间位移角对应的推覆滞回曲线。"""

    if pushover.empty:
        return
    for name in (
        "cyclic_pushover_curve.pdf",
        "cyclic_pushover_curve_zh.svg",
        "5_cyclic_pushover_curve.pdf",
        "6_cyclic_pushover_curve.pdf",
        "8_cyclic_pushover_curve.pdf",
    ):
        old_path = out / name
        if old_path.exists():
            old_path.unlink()

    def _draw_pushover_axis(ax: plt.Axes, data: pd.DataFrame, x_column: str, y_column: str, xlabel: str, ylabel: str) -> None:
        """在单张图中绘制指定响应量的循环推覆曲线。"""

        for system, group in data.groupby("system"):
            group = group.sort_values("step")
            color = _system_color(system)
            line_style = _system_line_style(system)
            ax.plot(
                group[x_column],
                group[y_column],
                color=color,
                linewidth=1.25,
                linestyle=line_style,
                marker="None",
                label=_system_label(system),
            )
        ax.axhline(0.0, color=_lighten(BASE_COLORS["green"], 0.80), linewidth=0.6)
        ax.axvline(0.0, color=_lighten(BASE_COLORS["green"], 0.80), linewidth=0.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc="best")

    _style()
    fig, ax = plt.subplots(figsize=DEFAULT_FIGURE_SIZE_IN)
    # 使用分析时按各框架总重归一化的有符号剪力；首层剪力与基底剪力取自同一反力。
    shear_label = r"Base shear ratio, $V_b/W$"
    _draw_pushover_axis(ax, pushover, "roof_displacement_mm", "base_shear_coefficient", "Roof displacement (mm)", shear_label)
    # 推覆图由工作流在确认整组结果和两张 PDF 都已生成后统一同步。
    _save(fig, out / "cyclic_pushover_roof_response.pdf", sync_manuscript=False)

    pushover = pushover.copy()
    pushover["first_story_drift_percent"] = pushover["first_story_drift_ratio"] * 100.0
    _style()
    fig, ax = plt.subplots(figsize=DEFAULT_FIGURE_SIZE_IN)
    _draw_pushover_axis(ax, pushover, "first_story_drift_percent", "base_shear_coefficient", "First-story drift ratio (%)", shear_label)
    _save(fig, out / "cyclic_pushover_first_story_response.pdf", sync_manuscript=False)


def run_cyclic_pushover_stage(config: StudyConfig) -> pd.DataFrame:
    """运行逐级循环静力推覆滞回分析，并输出力-位移曲线。"""

    root = project_root()
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for system in config.systems:
        frames.append(_run_system_cyclic_pushover(config, system))
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    result_path = root / "results" / "cyclic_pushover_results.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(result_path, index=False)
    plot_cyclic_pushover_curve(result, out)
    return result
