"""基于 MDOFModel GeneralModelWrapper 的模型绘图和静力推覆滞回分析模块。

本模块把模型/模态图绘制和一圈屋顶位移控制滞回推覆分析拆成两个对外入口，便于
``main.py`` 将它们作为两个清晰的研究步骤调用。最终图件仍按项目论文图格式保存为 PDF。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def _figure_from_general_model_wrapper(path: Path) -> None:
    """保存 GeneralModelWrapper 绘图函数创建的当前 Matplotlib 图件。"""

    fig = plt.gcf()
    fig.set_size_inches(*DEFAULT_FIGURE_SIZE_IN, forward=True)
    _save(fig, path)


def _save_default_model(wrapper, path: Path) -> None:
    """调用 GeneralModelWrapper 默认模型绘图函数并保存当前图件。"""

    _style()
    wrapper.PlotModel()
    _figure_from_general_model_wrapper(path)
    ops.wipe()


def _plot_model_and_mode(config: StudyConfig, system: str, out: Path) -> None:
    """调用 GeneralModelWrapper 绘制模型图和指定阶振型图。"""

    color = _system_color(system)
    wrapper = create_general_model_wrapper(config, system)
    model_order = {"mrf": 1, "angle_mrf": 2}.get(system, 2)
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
    并调用其默认模型绘图函数；模态图仍通过 OpenSees/opsvis 静态绘制。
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
