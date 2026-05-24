"""基于 MDOFModel GeneralModelWrapper 的模型绘图和静力推覆滞回分析模块。

本模块把模型/模态图绘制和一圈屋顶位移控制滞回推覆分析拆成两个对外入口，便于
``main.py`` 将它们作为两个清晰的研究步骤调用。最终图件仍按项目论文图格式保存为 PDF。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import openseespy.opensees as ops
import opsvis as opsv
import pandas as pd

from .config import StudyConfig
from .ida import create_general_model_wrapper
from .plots import (
    BASE_COLORS,
    DEFAULT_FIGURE_SIZE_IN,
    _darken,
    _lighten,
    _save,
    _style,
    _subplots,
    _system_color,
    _system_label,
)
from .utils import project_root


REPRESENTATIVE_SECTIONS = [
    ("Column S1", 650.0, 550.0, 24.0, 14.0),
    ("Column S3", 550.0, 350.0, 24.0, 14.0),
    ("Beam S1", 450.0, 200.0, 24.0, 16.0),
    ("Beam S5", 400.0, 200.0, 20.0, 16.0),
]

MODEL_LABEL_FONT_SIZE = 3.0
SECTION_TITLE_FONT_SIZE = 6.0
SECTION_LABEL_FONT_SIZE = 5.0
SECTION_DIMENSION_FONT_SIZE = 4.5
SECTION_NOTE_FONT_SIZE = 4.5

ELEMENT_STYLES = {
    "column": ("Columns", BASE_COLORS["gold"], 1.0, "solid"),
    "elastic_beam": ("Elastic beams", BASE_COLORS["blue"], 0.9, "solid"),
    "imk_hinge": ("IMK hinges", BASE_COLORS["purple"], 0.0, "solid"),
    "rigid_arm": ("Rigid arms", BASE_COLORS["green"], 0.8, (0, (3, 2))),
    "other": ("Other elements", _lighten(BASE_COLORS["green"], 0.60), 0.5, "solid"),
}


def _figure_from_general_model_wrapper(path: Path) -> None:
    """保存 GeneralModelWrapper 绘图函数创建的当前 Matplotlib 图件。"""

    fig = plt.gcf()
    fig.set_size_inches(*DEFAULT_FIGURE_SIZE_IN, forward=True)
    _save(fig, path)


def _draw_w_section(ax: plt.Axes, center_x: float, center_y: float, scale: float, section: tuple[str, float, float, float, float]) -> None:
    """在给定坐标轴中绘制一个 H/W 型钢截面示意。"""

    label, depth, flange_width, flange_thickness, web_thickness = section
    color = _lighten(BASE_COLORS["blue"], 0.40)
    edge = _darken(BASE_COLORS["blue"], 0.25)
    width = flange_width * scale
    height = depth * scale
    web_width = web_thickness * scale
    flange_height = flange_thickness * scale
    ax.add_patch(
        Rectangle(
            (center_x - width / 2.0, center_y + height / 2.0 - flange_height),
            width,
            flange_height,
            facecolor=color,
            edgecolor=edge,
            linewidth=0.6,
        )
    )
    ax.add_patch(
        Rectangle(
            (center_x - web_width / 2.0, center_y - height / 2.0),
            web_width,
            height,
            facecolor=color,
            edgecolor=edge,
            linewidth=0.6,
        )
    )
    ax.add_patch(
        Rectangle(
            (center_x - width / 2.0, center_y - height / 2.0),
            width,
            flange_height,
            facecolor=color,
            edgecolor=edge,
            linewidth=0.6,
        )
    )
    ax.text(center_x, center_y - height / 2.0 - 0.045, label, ha="center", va="top", fontsize=SECTION_LABEL_FONT_SIZE)
    ax.text(
        center_x,
        center_y - height / 2.0 - 0.095,
        f"{depth:.0f}x{flange_width:.0f}x{flange_thickness:.0f}x{web_thickness:.0f} mm",
        ha="center",
        va="top",
        fontsize=SECTION_DIMENSION_FONT_SIZE,
    )


def _draw_section_panel(ax: plt.Axes, system: str) -> None:
    """在模型图右侧绘制代表性梁柱截面示意。"""

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.5, 0.97, "Typical Sections", ha="center", va="top", fontsize=SECTION_TITLE_FONT_SIZE)
    positions = [(0.32, 0.74), (0.72, 0.74), (0.32, 0.34), (0.72, 0.34)]
    scale = 0.00052
    for position, section in zip(positions, REPRESENTATIVE_SECTIONS):
        _draw_w_section(ax, position[0], position[1], scale, section)
    if system == "angle_mrf":
        ax.text(0.5, 0.08, "Beam-end replaceable angle hinges", ha="center", va="center", fontsize=SECTION_NOTE_FONT_SIZE)


def _shrink_model_labels(ax: plt.Axes) -> None:
    """缩小模型中的节点号和单元号，避免编号遮挡构件线条。"""

    for text in ax.texts:
        text.set_fontsize(MODEL_LABEL_FONT_SIZE)
        text.set_alpha(0.90)
        text.set_clip_on(True)
        if text.get_color() == "blue":
            text.set_color(_darken(BASE_COLORS["blue"], 0.50))
        elif text.get_color() == "red":
            text.set_color(_darken(BASE_COLORS["purple"], 0.25))


def _element_type(ele_tag: int) -> str:
    """按单元标签规则识别构件类型，用于模型图配色。"""

    if 10000 <= ele_tag < 20000:
        return "column"
    if 20000 <= ele_tag < 30000:
        return "elastic_beam"
    if 40000 <= ele_tag < 50000:
        return "imk_hinge"
    if 50000 <= ele_tag < 60000:
        return "rigid_arm"
    return "other"


def _node_xy(node_tag: int) -> tuple[float, float]:
    """返回 OpenSees 节点的二维坐标。"""

    coord = ops.nodeCoord(node_tag)
    return float(coord[0]), float(coord[1])


def _draw_colored_model(ax: plt.Axes) -> None:
    """按构件类型绘制彩色模型图，不显示节点编号。"""

    used_types: set[str] = set()
    for ele_tag in sorted(ops.getEleTags()):
        nodes = ops.eleNodes(ele_tag)
        if len(nodes) < 2:
            continue
        x_i, y_i = _node_xy(nodes[0])
        x_j, y_j = _node_xy(nodes[1])
        ele_type = _element_type(int(ele_tag))
        label, color, linewidth, linestyle = ELEMENT_STYLES[ele_type]
        used_types.add(ele_type)
        if abs(x_i - x_j) < 1.0e-9 and abs(y_i - y_j) < 1.0e-9:
            ax.plot(
                x_i,
                y_i,
                marker="o",
                markersize=2.8,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=0.8,
                linestyle="None",
                zorder=4,
            )
        else:
            ax.plot(
                [x_i, x_j],
                [y_i, y_j],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                solid_capstyle="round",
                zorder=2 if ele_type != "rigid_arm" else 1,
            )

    handles = []
    for ele_type, (label, color, linewidth, linestyle) in ELEMENT_STYLES.items():
        if ele_type not in used_types:
            continue
        if ele_type == "imk_hinge":
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=0.8,
                    markersize=3.6,
                    label=label,
                )
            )
        else:
            handles.append(Line2D([0], [0], color=color, linewidth=max(linewidth, 0.8), linestyle=linestyle, label=label))
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=6.0, handlelength=1.8)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(x=0.06, y=0.04)
    ax.axis("off")


def _save_model_with_sections(wrapper, system: str, color: str, path: Path) -> None:
    """绘制左侧模型和右侧截面示意的组合图。"""

    _style()
    fig = plt.figure(figsize=DEFAULT_FIGURE_SIZE_IN)
    grid = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.0], wspace=0.06)
    ax_model = fig.add_subplot(grid[0, 0])
    ax_sections = fig.add_subplot(grid[0, 1])
    ops.wipe()
    wrapper.build_model_func()
    _draw_colored_model(ax_model)
    _draw_section_panel(ax_sections, system)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.96, wspace=0.05)
    fig.savefig(path)
    plt.close(fig)
    ops.wipe()


def _plot_model_and_mode(config: StudyConfig, system: str, out: Path) -> None:
    """调用 GeneralModelWrapper 绘制模型图和指定阶振型图。"""

    color = _system_color(system)
    wrapper = create_general_model_wrapper(config, system)
    model_order = {"mrf": 1, "angle_mrf": 2}.get(system, 2)
    _save_model_with_sections(wrapper, system, color, out / f"{model_order}_model_{system}.pdf")

    # GeneralModelWrapper.Plot_Mode_Shape 内部使用动画函数 anim_mode，在非交互后端保存 PDF 时
    # 可能只得到空画布；这里保留 wrapper 建模和模态分析步骤，静态图改用 opsvis.plot_mode_shape。
    ops.wipe()
    wrapper.build_model_func()
    wrapper.ModalAnalysis(num_modes=max(config.pushover.mode_shape_number, 2), ifprint=True)
    _style()
    opsv.plot_mode_shape(
        config.pushover.mode_shape_number,
        sfac=False,
        fig_wi_he=DEFAULT_FIGURE_SIZE_IN,
        fmt_defo={"color": color, "linestyle": "solid", "linewidth": 1.2, "marker": "", "markersize": 1},
        fmt_undefo={
            "color": _lighten(BASE_COLORS["green"], 0.60),
            "linestyle": (0, (1, 5)),
            "linewidth": 0.8,
            "marker": "",
            "markersize": 1,
        },
        fmt_nodes={
            "color": _darken(color, 0.25),
            "linestyle": "None",
            "linewidth": 0.4,
            "marker": ".",
            "markersize": 1.2,
        },
    )
    mode_order = {"mrf": 3, "angle_mrf": 4}.get(system, 4)
    _figure_from_general_model_wrapper(out / f"{mode_order}_mode_shape_{system}.pdf")
    ops.wipe()


def run_model_plot_stage(config: StudyConfig) -> None:
    """绘制两个结构体系的模型图和模态振型图。

    该函数是模型绘图步骤的对外入口，内部使用 ``GeneralModelWrapper`` 建立模型，
    并按构件类型绘制彩色模型图；模态图仍通过 OpenSees/opsvis 静态绘制。
    """

    out = project_root() / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for system in config.systems:
        _plot_model_and_mode(config, system, out)


def _fallback_base_shear(wrapper, roof_disp: np.ndarray, config: StudyConfig) -> np.ndarray:
    """当 OpenSees 反力记录为空时，用推覆荷载系数近似恢复基底剪力。"""

    load_factor = np.asarray(wrapper.NodeDispHistory.get("time", np.zeros(len(roof_disp))), dtype=float)
    total_height = float(sum(config.story_heights_mm))
    cumulative_height = np.cumsum(np.asarray(config.story_heights_mm, dtype=float))
    pattern_sum = float(np.sum(cumulative_height / total_height)) if total_height > 0.0 else 1.0
    return load_factor * pattern_sum


def _run_system_cyclic_pushover(config: StudyConfig, system: str) -> pd.DataFrame:
    """对单个结构体系运行一圈静力推覆滞回分析并返回力-位移时程。"""

    wrapper = create_general_model_wrapper(config, system)
    wrapper.UniqueRecorderPrefix = f"{system}_cyclic_"
    total_height = float(sum(config.story_heights_mm))
    target_disp = total_height * float(config.pushover.target_roof_drift_ratio)
    step_disp = max(total_height * float(config.pushover.step_roof_drift_ratio), 1.0e-6)
    failed, final_disp = wrapper.StaticPushover(
        maxU=[target_disp, -target_disp, 0.0],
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

    rows = []
    for step, (disp, shear) in enumerate(zip(roof_disp, base_shear)):
        rows.append(
            {
                "system": system,
                "step": step,
                "roof_displacement_mm": float(disp),
                "roof_drift_ratio": float(disp / total_height) if total_height > 0.0 else 0.0,
                "base_shear_kN": float(shear / 1000.0),
                "base_shear_coefficient": float(shear / wrapper.TotalWeight) if wrapper.TotalWeight > 0.0 else 0.0,
                "success": not bool(failed),
                "final_displacement_mm": float(final_disp),
                "target_roof_drift_ratio": float(config.pushover.target_roof_drift_ratio),
            }
        )
    return pd.DataFrame(rows)


def plot_cyclic_pushover_curve(pushover: pd.DataFrame, out: Path) -> None:
    """绘制两个结构体系的基底剪力-屋顶位移滞回曲线。"""

    if pushover.empty:
        return
    _style()
    fig, ax = _subplots()
    for system, group in pushover.groupby("system"):
        group = group.sort_values("step")
        color = _system_color(system)
        ax.plot(
            group["roof_displacement_mm"],
            group["base_shear_kN"],
            color=color,
            linewidth=1.1,
            label=_system_label(system),
        )
    ax.axhline(0.0, color=_lighten(BASE_COLORS["green"], 0.80), linewidth=0.6)
    ax.axvline(0.0, color=_lighten(BASE_COLORS["green"], 0.80), linewidth=0.6)
    ax.set_xlabel("Roof displacement (mm)")
    ax.set_ylabel("Base shear (kN)")
    ax.legend(frameon=False)
    _save(fig, out / "5_cyclic_pushover_curve.pdf")


def run_cyclic_pushover_stage(config: StudyConfig) -> pd.DataFrame:
    """运行一圈静力推覆滞回分析，并输出力-位移曲线。"""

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
