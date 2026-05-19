"""生成论文图件的绘图模块。

代码注释和接口说明使用中文，最终图件中的坐标轴、图例和标题保持英文。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .config import StudyConfig
from .utils import project_root


CM_TO_INCH = 1.0 / 2.54
DEFAULT_FIGURE_SIZE_CM = (10.0, 8.0)
DEFAULT_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in DEFAULT_FIGURE_SIZE_CM)
WIDE_FIGURE_SIZE_CM = (12.0, 8.0)
WIDE_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in WIDE_FIGURE_SIZE_CM)
DEFAULT_FONT_SIZE_PT = 10

BASE_COLORS = {
    "gold": "#fcbb44",
    "rose": "#7a70b5",
    "purple": "#7a70b5",
    "blue": "#839dd1",
    "green": "#81b3a9",
}
SYSTEM_COLORS = {
    "mrf": BASE_COLORS["blue"],
    "angle_mrf": BASE_COLORS["gold"],
}
SYSTEM_LABELS = {
    "mrf": "Conventional MRF",
    "angle_mrf": "Replaceable-angle MRF",
}
LOSS_STACK_COLUMNS = [
    ("repair_cost_structural_usd", "Structural repair", BASE_COLORS["gold"]),
    ("repair_cost_nonstructural_usd", "Nonstructural repair", BASE_COLORS["blue"]),
    ("replacement_cost_collapse_usd", "Collapse replacement", BASE_COLORS["purple"]),
    ("replacement_cost_irreparable_usd", "Irreparable replacement", BASE_COLORS["green"]),
]
LEGACY_FIGURE_NAMES = {
    "ida_curves.pdf",
    "ida_curves_mrf.pdf",
    "ida_curves_angle_mrf.pdf",
    "hazard_curve.pdf",
    "mean_repair_cost.pdf",
    "resilience_index.pdf",
    "mean_annual_loss.pdf",
    "repair_cost_exceedance.pdf",
    "1_ida_curves.pdf",
    "2_ida_curves_mrf.pdf",
    "3_ida_curves_angle_mrf.pdf",
    "4_hazard_curve.pdf",
    "5_mean_repair_cost.pdf",
    "6_repair_cost_exceedance.pdf",
    "7_mean_annual_loss.pdf",
    "8_resilience_index.pdf",
}


def _mix_color(hex_color: str, target: str, fraction: float) -> str:
    """把基础颜色按指定比例混合到目标颜色，生成允许的浅色或深色变体。"""

    fraction = min(max(float(fraction), 0.0), 1.0)
    color_rgb = np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    target_rgb = np.array([int(target[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    mixed = np.round((1.0 - fraction) * color_rgb + fraction * target_rgb).astype(int)
    return "#" + "".join(f"{value:02x}" for value in mixed)


def _lighten(hex_color: str, fraction: float) -> str:
    """生成向白色混合的浅色变体。"""

    return _mix_color(hex_color, "#ffffff", fraction)


def _darken(hex_color: str, fraction: float) -> str:
    """生成向黑色混合的深色变体。"""

    return _mix_color(hex_color, "#000000", fraction)


def _system_color(system: str) -> str:
    """返回结构体系对应的主色。"""

    return SYSTEM_COLORS.get(system, BASE_COLORS["green"])


def _system_label(system: str) -> str:
    """返回图例中使用的结构体系英文名称。"""

    return SYSTEM_LABELS.get(system, system)


def _style() -> None:
    """设置统一的论文绘图风格。"""

    plt.rcParams.update(
        {
            "font.family": "Calibri",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.figsize": DEFAULT_FIGURE_SIZE_IN,
            "font.size": DEFAULT_FONT_SIZE_PT,
            "axes.labelsize": DEFAULT_FONT_SIZE_PT,
            "xtick.labelsize": DEFAULT_FONT_SIZE_PT,
            "ytick.labelsize": DEFAULT_FONT_SIZE_PT,
            "legend.fontsize": DEFAULT_FONT_SIZE_PT,
            "axes.titlesize": DEFAULT_FONT_SIZE_PT,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.prop_cycle": plt.cycler(
                color=[
                    BASE_COLORS["gold"],
                    BASE_COLORS["rose"],
                    BASE_COLORS["blue"],
                    BASE_COLORS["green"],
                ]
            ),
        }
    )


def _subplots() -> tuple[plt.Figure, plt.Axes]:
    """按默认论文图尺寸创建单坐标轴图件。"""

    return plt.subplots(figsize=DEFAULT_FIGURE_SIZE_IN)


def _save(fig: plt.Figure, path: Path) -> None:
    """保存 PDF 图件并关闭 Matplotlib figure。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _remove_legacy_generated_figures(out: Path) -> None:
    """清理旧版未编号图名，避免 figures 目录中混入过期正式图件。"""

    for name in LEGACY_FIGURE_NAMES:
        path = out / name
        if path.exists():
            path.unlink()
    for path in out.glob("drift_profile_*.pdf"):
        path.unlink()


def _prepare_ida_data(ida: pd.DataFrame) -> pd.DataFrame:
    """清理 IDA 绘图所需列，避免空值影响曲线绘制。"""

    required = {"system", "record", "IM_g", "max_pid"}
    if ida.empty or not required.issubset(ida.columns):
        return pd.DataFrame(columns=list(required))
    return ida.dropna(subset=["system", "record", "IM_g", "max_pid"]).copy()


def _draw_ida_system(ax: plt.Axes, group: pd.DataFrame, system: str, show_label: bool = True) -> None:
    """在给定坐标轴上绘制单个结构体系的 IDA 记录曲线和均值曲线。"""

    color = _system_color(system)
    record_color = _lighten(color, 0.60)
    for _, record_group in group.groupby("record"):
        record_group = record_group.sort_values("IM_g")
        ax.plot(record_group["max_pid"] * 100.0, record_group["IM_g"], color=record_color, linewidth=0.5)
    mean = group.groupby("IM_g", as_index=False)["max_pid"].mean()
    label = _system_label(system) if show_label else None
    ax.plot(mean["max_pid"] * 100.0, mean["IM_g"], marker="o", linewidth=1.2, color=color, label=label)


def _format_ida_axes(ax: plt.Axes, ida: pd.DataFrame) -> None:
    """统一设置 IDA 图坐标轴和数据不足提示。"""

    if ida["IM_g"].nunique() < 3:
        ax.text(
            0.03,
            0.97,
            "Limited IDA input",
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=DEFAULT_FONT_SIZE_PT,
            color=_darken(BASE_COLORS["rose"], 0.25),
        )
    ax.set_xlabel("Peak interstory drift ratio (%)")
    ax.set_ylabel(r"$S_a(T_1)$ (g)")


def plot_ida(ida: pd.DataFrame, out: Path) -> None:
    """绘制 IDA 总对比曲线，并为两个结构体系分别输出单独图件。"""

    _style()
    ida = _prepare_ida_data(ida)
    if ida.empty:
        fig, ax = _subplots()
        ax.text(0.5, 0.5, "No IDA data", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        _save(fig, out / "6_ida_curves.pdf")
        return

    fig, ax = _subplots()
    for system, group in ida.groupby("system"):
        _draw_ida_system(ax, group, system)
    _format_ida_axes(ax, ida)
    ax.legend(frameon=False)
    _save(fig, out / "6_ida_curves.pdf")

    for system, group in ida.groupby("system"):
        fig, ax = _subplots()
        _draw_ida_system(ax, group, system, show_label=False)
        _format_ida_axes(ax, group)
        ax.set_title(_system_label(system))
        order = {"mrf": 7, "angle_mrf": 8}.get(system, 8)
        _save(fig, out / f"{order}_ida_curves_{system}.pdf")


def plot_hazard(out: Path) -> None:
    """绘制地震危险性曲线。"""

    curve_path = project_root() / "results" / "hazard_curve.csv"
    anchors_path = project_root() / "results" / "hazard_anchors.csv"
    if not curve_path.exists():
        return
    curve = pd.read_csv(curve_path)
    anchors = pd.read_csv(anchors_path)
    _style()
    fig, ax = _subplots()
    ax.loglog(curve["sa_g"], curve["annual_frequency"], color=_darken(BASE_COLORS["green"], 0.50), linewidth=1.2)
    ax.scatter(anchors["sa_g"], anchors["annual_frequency"], color=BASE_COLORS["gold"], s=18, zorder=3)
    ax.set_xlabel(r"$S_a(T_1)$ (g)")
    ax.set_ylabel("Annual frequency of exceedance")
    _save(fig, out / "9_hazard_curve.pdf")


def _bar_axis_position(sa: float, im_values: list[float]) -> float:
    """把连续 Sa 值映射到离散柱状图的横坐标位置。"""

    values = np.asarray(im_values, dtype=float)
    positions = np.arange(len(values), dtype=float)
    if len(values) < 2:
        return float(positions[0]) if len(values) else 0.0
    if sa <= values[0]:
        slope = (positions[1] - positions[0]) / (values[1] - values[0])
        return float(positions[0] + (sa - values[0]) * slope)
    if sa >= values[-1]:
        slope = (positions[-1] - positions[-2]) / (values[-1] - values[-2])
        return float(positions[-1] + (sa - values[-1]) * slope)
    return float(np.interp(sa, values, positions))


def _add_return_period_lines(ax: plt.Axes, im_values: list[float]) -> None:
    """在维修损失柱状图中标出小震、中震和大震对应的 Sa 位置。"""

    anchors_path = project_root() / "results" / "hazard_anchors.csv"
    if not anchors_path.exists() or not im_values:
        return
    anchors = pd.read_csv(anchors_path)
    if not {"sa_g", "annual_frequency"}.issubset(anchors.columns):
        return
    y_top = ax.get_ylim()[1]
    for _, row in anchors.sort_values("sa_g").iterrows():
        annual_frequency = float(row["annual_frequency"])
        if annual_frequency <= 0.0:
            continue
        x_pos = _bar_axis_position(float(row["sa_g"]), im_values)
        label = f"{int(round(1.0 / annual_frequency))}-year"
        ax.axvline(x_pos, color="#777777", linestyle=(0, (3, 3)), linewidth=0.8, zorder=0)
        ax.text(
            x_pos,
            -0.08,
            label,
            rotation=90,
            ha="center",
            va="top",
            fontsize=7,
            color="#666666",
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
    ax.set_ylim(0.0, y_top)


def plot_loss(loss: pd.DataFrame, resilience: pd.DataFrame, out: Path) -> None:
    """绘制平均修复费用和韧性指标图。"""

    _style()
    if not loss.empty:
        fig, ax = plt.subplots(figsize=WIDE_FIGURE_SIZE_IN)
        base = loss[loss["angle_cost_factor"] == 1.0]
        im_values = sorted(base["IM_g"].astype(float).unique())
        systems = [system for system in ("mrf", "angle_mrf") if system in set(base["system"])]
        x = np.arange(len(im_values), dtype=float)
        width = 0.34 if len(systems) > 1 else 0.48
        offsets = np.linspace(-width / 2.0, width / 2.0, len(systems)) if len(systems) > 1 else np.array([0.0])
        summary = base.groupby(["system", "IM_g"], as_index=False)[[column for column, _, _ in LOSS_STACK_COLUMNS]].mean()
        for offset, system in zip(offsets, systems):
            system_summary = summary[summary["system"] == system].set_index("IM_g")
            positions = x + offset
            bottom = np.zeros(len(im_values), dtype=float)
            hatch = "///" if system == "angle_mrf" else ""
            for column, _, color in LOSS_STACK_COLUMNS:
                values = np.array([float(system_summary.loc[im, column]) if im in system_summary.index else 0.0 for im in im_values]) / 1000.0
                ax.bar(
                    positions,
                    values,
                    width=width,
                    bottom=bottom,
                    color=color,
                    edgecolor=_darken(color, 0.50),
                    linewidth=0.25,
                    hatch=hatch,
                )
                bottom = bottom + values
        component_handles = [
            Patch(facecolor=color, edgecolor=_darken(color, 0.50), label=label)
            for _, label, color in LOSS_STACK_COLUMNS
        ]
        system_handles = [
            Patch(facecolor="white", edgecolor="#555555", label=_system_label("mrf")),
            Patch(facecolor="white", edgecolor="#555555", hatch="///", label=_system_label("angle_mrf")),
        ]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{im:.2f}".rstrip("0").rstrip(".") for im in im_values])
        ax.set_xlabel(r"$S_a(T_1)$ (g)")
        ax.set_ylabel("Mean repair cost (kUSD)")
        _add_return_period_lines(ax, im_values)
        fig.subplots_adjust(bottom=0.22)
        ax.legend(
            handles=component_handles + system_handles,
            frameon=False,
            ncol=1,
            loc="upper left",
            fontsize=7,
            handlelength=1.2,
            labelspacing=0.25,
            borderaxespad=0.25,
        )
        _save(fig, out / "10_mean_repair_cost.pdf")

    if not resilience.empty:
        fig, ax = _subplots()
        base = resilience[resilience["angle_cost_factor"] == 1.0]
        for system, group in base.groupby("system"):
            ax.plot(
                group["IM_g"],
                group["resilience_index_365d"],
                marker="o",
                color=_system_color(system),
                label=_system_label(system),
            )
        ax.set_xlabel(r"$S_a(T_1)$ (g)")
        ax.set_ylabel("Resilience index")
        ax.set_ylim(0.0, 1.02)
        ax.legend(frameon=False)
        _save(fig, out / "13_resilience_index.pdf")


def plot_risk(out: Path) -> None:
    """绘制年均损失和修复费用年超越频率图。"""

    risk_path = project_root() / "results" / "risk_summary.csv"
    exc_path = project_root() / "results" / "risk_repair_cost_exceedance.csv"
    if risk_path.exists():
        risk = pd.read_csv(risk_path)
        base = risk[risk["angle_cost_factor"] == 1.0]
        if not base.empty:
            _style()
            fig, ax = _subplots()
            colors = [_system_color(system) for system in base["system"]]
            ax.bar([_system_label(system) for system in base["system"]], base["mean_annual_loss_usd"] / 1000.0, color=colors)
            ax.set_ylabel("Mean annual loss (kUSD)")
            _save(fig, out / "12_mean_annual_loss.pdf")
    if exc_path.exists():
        exc = pd.read_csv(exc_path)
        base = exc[exc["angle_cost_factor"] == 1.0]
        if not base.empty:
            _style()
            fig, ax = _subplots()
            for system, group in base.groupby("system"):
                ax.semilogy(
                    group["repair_cost_threshold_usd"] / 1000.0,
                    group["annual_frequency"],
                    color=_system_color(system),
                    label=_system_label(system),
                )
            ax.set_xlabel("Repair cost threshold (kUSD)")
            ax.set_ylabel("Annual frequency of exceedance")
            ax.legend(frameon=False)
            _save(fig, out / "11_repair_cost_exceedance.pdf")


def plot_drift_profiles(response: pd.DataFrame, config: StudyConfig, out: Path) -> None:
    """绘制不同水准下的层间位移角包络。"""

    story_cols = [f"pid_story_{i}" for i in range(1, config.num_stories + 1)]
    if response.empty or not set(story_cols).issubset(response.columns):
        return
    _style()
    for level, level_data in response.groupby("level"):
        fig, ax = _subplots()
        for system, group in level_data.groupby("system"):
            mean = group[story_cols].mean().to_numpy() * 100.0
            y = np.arange(1, config.num_stories + 1)
            ax.plot(mean, y, marker="o", linewidth=1.1, color=_system_color(system), label=_system_label(system))
        ax.set_xlabel("Peak interstory drift ratio (%)")
        ax.set_ylabel("Story")
        ax.set_yticks(range(1, config.num_stories + 1))
        ax.legend(frameon=False)
        _save(fig, out / f"14_drift_profile_{level}.pdf")


def create_design_level_figures(config: StudyConfig) -> None:
    """根据可选三水准时程结果生成响应包络图。"""

    root = project_root()
    out = root / "figures"
    _remove_legacy_generated_figures(out)
    response_path = root / "results" / "response_edp.csv"
    if response_path.exists():
        plot_drift_profiles(pd.read_csv(response_path), config, out)


def create_all_figures(config: StudyConfig) -> None:
    """根据主流程结果生成论文图件。"""

    root = project_root()
    out = root / "figures"
    _remove_legacy_generated_figures(out)
    ida_path = root / "results" / "ida_results.csv"
    loss_path = root / "results" / "loss_results.csv"
    resilience_path = root / "results" / "resilience_results.csv"
    if ida_path.exists():
        plot_ida(pd.read_csv(ida_path), out)
    plot_hazard(out)
    if loss_path.exists() and resilience_path.exists():
        plot_loss(pd.read_csv(loss_path), pd.read_csv(resilience_path), out)
    plot_risk(out)
