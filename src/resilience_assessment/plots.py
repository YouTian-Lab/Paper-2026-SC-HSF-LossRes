"""生成论文图件的绘图模块。

代码注释和接口说明使用中文，最终图件中的坐标轴、图例和标题保持英文。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .config import StudyConfig
from .ida import _ida_analysis_delta_t_signature, angle_ida_schema, base_ida_schema, compatible_ida_schemas
from .loss import (
    _existing_pelicun_case_output_dir,
    _explicit_structural_component_ids,
    _read_numeric_pelicun_frame,
    _repair_dv_column_component_id,
    component_repair_cost_contributions,
)
from .utils import installed_package_version, project_root


CM_TO_INCH = 1.0 / 2.54
DEFAULT_FIGURE_SIZE_CM = (10.0, 8.0)
DEFAULT_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in DEFAULT_FIGURE_SIZE_CM)
WIDE_FIGURE_SIZE_CM = (16.0, 8.0)
WIDE_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in WIDE_FIGURE_SIZE_CM)
COMPONENT_FIGURE_SIZE_CM = (18.0, 8.0)
COMPONENT_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in COMPONENT_FIGURE_SIZE_CM)
DEFAULT_FONT_SIZE_PT = 10
JOURNAL_DPI = 600

BASE_COLORS = {
    "gold": "#fcbb44",
    "rose": "#b55f78",
    "purple": "#7a70b5",
    "blue": "#839dd1",
    "green": "#81b3a9",
}
SYSTEM_COLORS = {
    "mrf": BASE_COLORS["blue"],
    "angle_mrf": BASE_COLORS["gold"],
    "model_SC_angle_mrf": BASE_COLORS["green"],
}
SYSTEM_LABELS = {
    "mrf": "Conventional MRF",
    "angle_mrf": "Replaceable-angle MRF",
    "model_SC_angle_mrf": "SC angle",
}
LOSS_STACK_COLUMNS = [
    ("repair_cost_structural_usd", "Structural repair", BASE_COLORS["blue"], ""),
    ("repair_cost_nonstructural_usd", "Nonstructural repair", BASE_COLORS["gold"], ""),
    ("replacement_cost_collapse_usd", "Collapse replacement", BASE_COLORS["purple"], "///"),
    ("replacement_cost_irreparable_usd", "Irreparable replacement", BASE_COLORS["rose"], ""),
]
TIME_STACK_COLUMNS = [
    ("repair_time_structural_days", "Structural repair", BASE_COLORS["blue"], ""),
    ("repair_time_nonstructural_days", "Nonstructural repair", BASE_COLORS["gold"], ""),
    ("replacement_time_collapse_days", "Collapse replacement", BASE_COLORS["purple"], "///"),
    ("replacement_time_irreparable_days", "Irreparable replacement", BASE_COLORS["rose"], ""),
]
COMPONENT_CATEGORY_COLORS = {
    "structural": BASE_COLORS["blue"],
    "nonstructural": BASE_COLORS["gold"],
}
COMPONENT_CATEGORY_LABELS = {
    "structural": "Structural components",
    "nonstructural": "Nonstructural components",
}
SYSTEM_LINE_STYLES = {
    "mrf": "-",
    "angle_mrf": "--",
    "model_SC_angle_mrf": "-.",
}
SYSTEM_MARKERS = {
    "mrf": "o",
    "angle_mrf": "s",
    "model_SC_angle_mrf": "^",
}
GRID_COLOR = "#d7d7d7"
AXIS_COLOR = "#3f3f3f"
LEGACY_FIGURE_NAMES = {
    "ida_curves.pdf",
    "ida_curves_mrf.pdf",
    "ida_curves_angle_mrf.pdf",
    "hazard_curve.pdf",
    "mean_repair_cost.pdf",
    "resilience_index.pdf",
    "mean_annual_loss.pdf",
    "repair_cost_exceedance.pdf",
    "5_hinge_hysteresis_moment_rotation.pdf",
    "5_cyclic_pushover_curve.pdf",
    "6_cyclic_pushover_curve.pdf",
    "1_ida_curves.pdf",
    "2_ida_curves_mrf.pdf",
    "3_ida_curves_angle_mrf.pdf",
    "4_hazard_curve.pdf",
    "5_mean_repair_cost.pdf",
    "6_repair_cost_exceedance.pdf",
    "7_mean_annual_loss.pdf",
    "8_resilience_index.pdf",
    "11_repair_cost_exceedance.pdf",
    "12_mean_annual_loss.pdf",
    "13_resilience_index.pdf",
    "6_ida_curves.pdf",
    "7_ida_curves_mrf.pdf",
    "8_ida_curves_angle_mrf.pdf",
    "11_ida_curves_angle_mrf.pdf",
    "2_model_angle_mrf.pdf",
    "5_mode_shape_angle_mrf.pdf",
    "9_hazard_curve.pdf",
    "10_mean_repair_cost.pdf",
    "11_mean_repair_time.pdf",
    "12_repair_cost_exceedance.pdf",
    "13_mean_annual_loss.pdf",
    "14_resilience_index.pdf",
    "15_component_loss_contribution_SLE.pdf",
    "16_component_loss_contribution_DBE.pdf",
    "17_component_loss_contribution_MCE.pdf",
    "14_mean_annual_loss.pdf",
    "15_resilience_index.pdf",
    "16_component_loss_contribution_SLE.pdf",
    "17_component_loss_contribution_DBE.pdf",
    "18_component_loss_contribution_MCE.pdf",
    "15_drift_profile_SLE.pdf",
    "15_drift_profile_DBE.pdf",
    "15_drift_profile_MCE.pdf",
    "18_drift_profile_SLE.pdf",
    "18_drift_profile_DBE.pdf",
    "18_drift_profile_MCE.pdf",
    "19_drift_profile_SLE.pdf",
    "19_drift_profile_DBE.pdf",
    "19_drift_profile_MCE.pdf",
    "20_drift_profile_SLE.pdf",
    "20_drift_profile_DBE.pdf",
    "20_drift_profile_MCE.pdf",
    "22_drift_profile_SLE.pdf",
    "22_drift_profile_DBE.pdf",
    "22_drift_profile_MCE.pdf",
    "24_drift_profile_SLE.pdf",
    "24_drift_profile_DBE.pdf",
    "24_drift_profile_MCE.pdf",
    "24_repair_cost_time_cdf_angle_mrf.pdf",
    "27_recovery_fraction_angle_mrf.pdf",
    "30_story_repair_cost_breakdown_angle_mrf.pdf",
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


def _short_system_label(system: str) -> str:
    """返回紧凑图例中使用的结构体系英文简称。"""

    return {
        "mrf": "MRF",
        "angle_mrf": "Angle MRF",
        "model_SC_angle_mrf": "SC angle",
    }.get(system, system)


def _system_line_style(system: str) -> str:
    """返回结构体系曲线的线型，便于黑白打印时仍能区分。"""

    return SYSTEM_LINE_STYLES.get(system, "-")


def _system_marker(system: str) -> str:
    """返回结构体系曲线的标记符号。"""

    return SYSTEM_MARKERS.get(system, "o")


def _style() -> None:
    """设置统一的论文绘图风格。"""

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Calibri", "Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.figsize": DEFAULT_FIGURE_SIZE_IN,
            "figure.dpi": JOURNAL_DPI,
            "savefig.dpi": JOURNAL_DPI,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "font.size": DEFAULT_FONT_SIZE_PT,
            "axes.labelsize": DEFAULT_FONT_SIZE_PT,
            "xtick.labelsize": DEFAULT_FONT_SIZE_PT,
            "ytick.labelsize": DEFAULT_FONT_SIZE_PT,
            "legend.fontsize": DEFAULT_FONT_SIZE_PT,
            "axes.titlesize": DEFAULT_FONT_SIZE_PT,
            "axes.linewidth": 0.6,
            "axes.edgecolor": AXIS_COLOR,
            "axes.labelcolor": AXIS_COLOR,
            "axes.axisbelow": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.color": AXIS_COLOR,
            "ytick.color": AXIS_COLOR,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.35,
            "legend.labelspacing": 0.25,
            "lines.linewidth": 1.1,
            "lines.markersize": 3.0,
            "hatch.linewidth": 0.35,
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


def _polish_axes(ax: plt.Axes) -> None:
    """统一坐标轴线宽、刻度和轻量网格，使图件适合期刊排版。"""

    if not ax.get_visible():
        return
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(AXIS_COLOR)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    if ax.get_xscale() == "log" or ax.get_yscale() == "log":
        ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.35, alpha=0.72)
        ax.grid(True, which="minor", color=GRID_COLOR, linewidth=0.25, alpha=0.35)
    else:
        ax.grid(True, axis="y", which="major", color=GRID_COLOR, linewidth=0.35, alpha=0.72)


def _polish_figure(fig: plt.Figure) -> None:
    """保存前统一润色整张图的所有坐标轴。"""

    for ax in fig.axes:
        _polish_axes(ax)
    try:
        fig.align_xlabels()
        fig.align_ylabels()
    except ValueError:
        pass


def _save(fig: plt.Figure, path: Path, *, tight_layout: bool = True, bbox_inches: str | None = None) -> None:
    """保存 PDF 图件并关闭 Matplotlib figure。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    _polish_figure(fig)
    if tight_layout:
        fig.tight_layout(pad=0.45)
    fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches=bbox_inches or "tight", pad_inches=0.025)
    plt.close(fig)


def _remove_legacy_generated_figures(out: Path) -> None:
    """清理旧版未编号图名，避免 figures 目录中混入过期正式图件。"""

    for name in LEGACY_FIGURE_NAMES:
        path = out / name
        if path.exists():
            path.unlink()
    for pattern in (
        "drift_profile_*.pdf",
        "14_drift_profile_*.pdf",
        "15_drift_profile_*.pdf",
        "18_drift_profile_*.pdf",
        "19_drift_profile_*.pdf",
        "20_drift_profile_*.pdf",
        "22_drift_profile_*.pdf",
        "24_drift_profile_*.pdf",
    ):
        for path in out.glob(pattern):
            path.unlink()


def _configured_systems(config: StudyConfig, values: pd.Series | list[str] | set[str]) -> list[str]:
    """按当前配置顺序返回参与分析和绘图的结构体系，避免旧结果重新混入图件。"""

    available = {str(value) for value in values}
    return [system for system in config.systems if system in available]


def _filter_configured_systems(frame: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """按当前配置过滤结果表中的结构体系；没有 system 列时原样返回。"""

    if frame.empty or "system" not in frame.columns:
        return frame
    return frame[frame["system"].astype(str).isin(config.systems)].copy()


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
        ax.plot(record_group["max_pid"] * 100.0, record_group["IM_g"], color=record_color, linewidth=0.45, alpha=0.58)
    mean = group.groupby("IM_g", as_index=False)["max_pid"].mean()
    label = _system_label(system) if show_label else None
    ax.plot(
        mean["max_pid"] * 100.0,
        mean["IM_g"],
        marker=_system_marker(system),
        markersize=3.2,
        markeredgecolor=_darken(color, 0.45),
        markeredgewidth=0.35,
        linewidth=1.25,
        linestyle=_system_line_style(system),
        color=color,
        label=label,
    )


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
    ax.set_xlim(0.0, 20)


def plot_ida(config: StudyConfig, ida: pd.DataFrame, out: Path) -> None:
    """绘制 IDA 总对比曲线，并为各结构体系分别输出单独图件。"""

    _style()
    ida = _prepare_ida_data(ida)
    ida = _filter_configured_systems(ida, config)
    if ida.empty:
        fig, ax = _subplots()
        ax.text(0.5, 0.5, "No IDA data", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        _save(fig, out / "9_ida_curves.pdf")
        return

    fig, ax = _subplots()
    systems = _configured_systems(config, ida["system"])
    for system in systems:
        group = ida[ida["system"].astype(str) == system]
        _draw_ida_system(ax, group, system)
    _format_ida_axes(ax, ida)
    ax.legend(loc="best")
    _save(fig, out / "9_ida_curves.pdf")

    for system in systems:
        group = ida[ida["system"].astype(str) == system]
        fig, ax = _subplots()
        _draw_ida_system(ax, group, system, show_label=False)
        _format_ida_axes(ax, group)
        ax.set_title(_system_label(system))
        order = {"mrf": 10, "angle_mrf": 11, "model_SC_angle_mrf": 12}.get(system, 12)
        _save(fig, out / f"{order}_ida_curves_{system}.pdf")


def _positive_annual_frequencies(frame: pd.DataFrame, config: StudyConfig | None = None) -> np.ndarray:
    """提取结果表中的正年超越频率，用于统一纵轴范围。"""

    if frame.empty or "annual_frequency" not in frame.columns:
        return np.array([], dtype=float)
    if config is not None:
        frame = _filter_configured_systems(frame, config)
    values = frame["annual_frequency"].astype(float).to_numpy()
    return values[np.isfinite(values) & (values > 0.0)]


def _shared_annual_frequency_limits(config: StudyConfig | None = None) -> tuple[float, float]:
    """返回危险性曲线和风险超越曲线共用的年超越频率纵轴范围。"""

    root = project_root()
    values: list[np.ndarray] = []
    for name in (
        "hazard_curve.csv",
        "risk_repair_cost_exceedance.csv",
        "risk_repair_time_exceedance.csv",
    ):
        path = root / "results" / name
        if not path.exists():
            continue
        try:
            values.append(_positive_annual_frequencies(pd.read_csv(path), config))
        except Exception:
            continue
    positive = np.concatenate(values) if values else np.array([], dtype=float)
    if positive.size == 0:
        return 1.0e-5, 1.0e-1
    lower = 10.0 ** np.floor(np.log10(float(np.min(positive))))
    upper = 10.0 ** np.ceil(np.log10(float(np.max(positive))))
    if lower >= upper:
        lower /= 10.0
        upper *= 10.0
    return float(lower), float(upper)


def _format_annual_frequency_axis(ax: plt.Axes, config: StudyConfig | None = None) -> None:
    """把年超越频率纵轴设为统一的对数范围。"""

    ax.set_yscale("log")
    ax.set_ylim(*_shared_annual_frequency_limits(config))
    ax.set_ylabel("Annual frequency of exceedance")


def plot_hazard(config: StudyConfig, out: Path) -> None:
    """绘制地震危险性曲线。"""

    curve_path = project_root() / "results" / "hazard_curve.csv"
    anchors_path = project_root() / "results" / "hazard_anchors.csv"
    if not curve_path.exists():
        return
    curve = pd.read_csv(curve_path)
    anchors = pd.read_csv(anchors_path)
    _style()
    fig, ax = _subplots()
    ax.loglog(curve["sa_g"], curve["annual_frequency"], color=_darken(BASE_COLORS["green"], 0.50), linewidth=1.35)
    ax.scatter(
        anchors["sa_g"],
        anchors["annual_frequency"],
        color=BASE_COLORS["gold"],
        edgecolor=_darken(BASE_COLORS["gold"], 0.45),
        linewidth=0.35,
        s=20,
        zorder=3,
    )
    ax.set_xlabel(r"$S_a(T_1)$ (g)")
    _format_annual_frequency_axis(ax, config)
    _save(fig, out / "13_hazard_curve.pdf")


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


def _grouped_bar_layout(system_count: int) -> tuple[float, np.ndarray]:
    """返回并列柱图的柱宽和偏移，避免多体系柱子重叠。"""

    if system_count <= 1:
        return 0.48, np.array([0.0])
    width = 0.30 if system_count == 2 else 0.24
    spacing = width * 1.12
    offsets = (np.arange(system_count, dtype=float) - (system_count - 1) / 2.0) * spacing
    return width, offsets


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
            0.97,
            label,
            rotation=90,
            ha="center",
            va="top",
            fontsize=7,
            color="#666666",
            transform=ax.get_xaxis_transform(),
            clip_on=True,
        )
    ax.set_ylim(0.0, y_top)


def _lognormal_probability(sa_values: np.ndarray, median: float, logstd: float) -> np.ndarray:
    """按对数正态分布参数计算给定 Sa 下的超越概率。"""

    safe_sa = np.maximum(np.asarray(sa_values, dtype=float), 1.0e-12)
    if median <= 0.0 or logstd <= 0.0:
        return np.zeros_like(safe_sa)
    return norm.cdf((np.log(safe_sa) - np.log(float(median))) / float(logstd))


def _fit_lognormal_probability(im_values: np.ndarray, event_counts: np.ndarray, sample_counts: np.ndarray) -> tuple[float, float] | None:
    """用二项似然拟合事件概率的对数正态 CDF 参数。"""

    im = np.asarray(im_values, dtype=float)
    events = np.asarray(event_counts, dtype=float)
    totals = np.asarray(sample_counts, dtype=float)
    mask = (im > 0.0) & (totals > 0.0)
    im = im[mask]
    events = events[mask]
    totals = totals[mask]
    if len(im) < 3 or events.sum() <= 0.0:
        return None

    empirical = events / totals
    clipped = np.clip(empirical, 0.02, 0.98)
    median_guess = float(im[np.argmin(np.abs(clipped - 0.50))])

    def negative_log_likelihood(params: np.ndarray) -> float:
        ln_median, logstd = params
        if logstd <= 0.02:
            return np.inf
        probability = norm.cdf((np.log(im) - ln_median) / logstd)
        probability = np.clip(probability, 1.0e-10, 1.0 - 1.0e-10)
        likelihood = events * np.log(probability) + (totals - events) * np.log(1.0 - probability)
        return float(-np.sum(likelihood))

    result = minimize(
        negative_log_likelihood,
        x0=np.array([np.log(median_guess), 0.45]),
        method="Nelder-Mead",
        options={"xatol": 1.0e-7, "fatol": 1.0e-7, "maxiter": 10000},
    )
    if not result.success and not np.isfinite(result.fun):
        return None
    median = float(np.exp(result.x[0]))
    logstd = float(abs(result.x[1]))
    if not np.isfinite(median) or not np.isfinite(logstd):
        return None
    return median, max(logstd, 0.02)


def _bool_series(values: pd.Series) -> pd.Series:
    """把 CSV 中可能出现的布尔字符串统一转换为布尔序列。"""

    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _current_ida_rows_for_fragility(config: StudyConfig, ida: pd.DataFrame, system: str) -> pd.DataFrame:
    """筛选当前配置对应的 IDA 行，避免用旧模型或旧分析步长拟合倒塌概率。"""

    system_ida = ida[ida["system"].astype(str) == system].copy()
    if system_ida.empty:
        return system_ida
    if "ida_edp_schema" in system_ida.columns:
        system_ida = system_ida[
            system_ida["ida_edp_schema"].astype(str).isin(compatible_ida_schemas(config, system))
        ]
    expected_delta_t = _ida_analysis_delta_t_signature(config.ida_analysis_delta_t)
    if "ida_analysis_delta_t" in system_ida.columns:
        actual_delta_t = system_ida["ida_analysis_delta_t"].map(
            lambda value: expected_delta_t
            if pd.isna(value) and expected_delta_t == "AsInRecord"
            else _ida_analysis_delta_t_signature(value)
        )
        system_ida = system_ida[actual_delta_t == expected_delta_t]
    elif expected_delta_t != "AsInRecord":
        system_ida = system_ida.iloc[0:0]
    if "mdofmodel_version" in system_ida.columns:
        system_ida = system_ida[
            system_ida["mdofmodel_version"].astype(str) == installed_package_version("MDOFModel")
        ]
    else:
        system_ida = system_ida.iloc[0:0]
    return system_ida


def _load_or_fit_collapse_fragility(config: StudyConfig, out: Path) -> pd.DataFrame:
    """始终基于当前 IDA 结果重新拟合倒塌易损性参数表。"""

    path = project_root() / "results" / "collapse_fragility_params.csv"
    columns = ["system", "median_g", "logstd", "drift_limit", "source_ida_schema", "source_ida_delta_t"]

    ida_path = project_root() / "results" / "ida_results.csv"
    if not ida_path.exists():
        return pd.DataFrame(columns=columns)

    ida = pd.read_csv(ida_path)
    rows = []
    for system in config.systems:
        system_ida = _current_ida_rows_for_fragility(config, ida, system)
        if system_ida.empty:
            continue
        if "collapse" in system_ida.columns:
            collapse_events = _bool_series(system_ida["collapse"])
        else:
            success = _bool_series(system_ida["success"]) if "success" in system_ida.columns else pd.Series(False, index=system_ida.index)
            collapse_events = (~success) | (system_ida["max_pid"].astype(float) >= config.loss.collapse_drift_ratio)
        grouped = pd.DataFrame(
            {
                "IM_g": system_ida["IM_g"].astype(float),
                "collapse": collapse_events.astype(int),
            }
        ).groupby("IM_g").agg(event_count=("collapse", "sum"), sample_count=("collapse", "size"))
        fit = _fit_lognormal_probability(
            grouped.index.to_numpy(dtype=float),
            grouped["event_count"].to_numpy(dtype=float),
            grouped["sample_count"].to_numpy(dtype=float),
        )
        if fit is None:
            continue
        source_schema = ";".join(sorted(system_ida["ida_edp_schema"].dropna().astype(str).unique()))
        rows.append(
            {
                "system": system,
                "median_g": fit[0],
                "logstd": fit[1],
                "drift_limit": config.loss.collapse_drift_ratio,
                "source_ida_schema": source_schema or (angle_ida_schema(config) if system == "angle_mrf" else base_ida_schema(config, system)),
                "source_ida_delta_t": _ida_analysis_delta_t_signature(config.ida_analysis_delta_t),
            }
        )

    params = pd.DataFrame(rows, columns=columns)
    if not params.empty:
        path.parent.mkdir(parents=True, exist_ok=True)
        params.to_csv(path, index=False, encoding="utf-8-sig")
    elif path.exists():
        path.unlink()
    return params


def _fit_irreparable_fragility(config: StudyConfig, loss: pd.DataFrame, out: Path) -> pd.DataFrame:
    """由损失样本中不可修复概率拟合对数正态 CDF 参数表。"""

    columns = ["system", "median_g", "logstd", "source"]
    base = loss[loss["angle_cost_factor"] == 1.0]
    if "angle_time_factor" in base.columns:
        base = base[base["angle_time_factor"] == 1.0]
    base = _filter_configured_systems(base, config)
    rows = []
    for system in _configured_systems(config, base["system"]):
        group = base[base["system"].astype(str) == system]
        grouped = group.groupby("IM_g").agg(
            event_count=("irreparable", "sum"),
            sample_count=("irreparable", "size"),
        )
        fit = _fit_lognormal_probability(
            grouped.index.to_numpy(dtype=float),
            grouped["event_count"].to_numpy(dtype=float),
            grouped["sample_count"].to_numpy(dtype=float),
        )
        if fit is None:
            continue
        rows.append(
            {
                "system": system,
                "median_g": fit[0],
                "logstd": fit[1],
                "source": "loss_results.irreparable",
            }
        )
    params = pd.DataFrame(rows, columns=columns)
    if not params.empty:
        path = project_root() / "results" / "irreparable_fragility_params.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        params.to_csv(path, index=False, encoding="utf-8-sig")
    return params


def _add_probability_cdf_curves(
    fig: plt.Figure,
    ax: plt.Axes,
    config: StudyConfig,
    loss: pd.DataFrame,
    systems: list[str],
    im_values: list[float],
    out: Path,
) -> tuple[plt.Axes, list[Line2D]]:
    """在损失柱状图右轴叠加倒塌和不可修复概率 CDF 曲线。"""

    probability_ax = ax.twinx()
    probability_ax.set_ylabel("Probability")
    probability_ax.set_ylim(0.0, 1.02)
    probability_ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    probability_ax.tick_params(axis="y", direction="in")

    if not im_values:
        return probability_ax, []

    min_sa = max(0.01, min(im_values) * 0.60)
    max_sa = max(im_values) * 1.08
    sa_grid = np.linspace(min_sa, max_sa, 240)
    x_grid = [_bar_axis_position(sa, im_values) for sa in sa_grid]
    collapse_params = _load_or_fit_collapse_fragility(config, out)
    irreparable_params = _fit_irreparable_fragility(config, loss, out)
    has_collapse_curve = False
    has_irreparable_curve = False

    for system in systems:
        color = _darken(_system_color(system), 0.35)
        collapse_row = collapse_params[collapse_params["system"] == system]
        if not collapse_row.empty:
            median = float(collapse_row.iloc[0]["median_g"])
            logstd = float(collapse_row.iloc[0]["logstd"])
            probability_ax.plot(
                x_grid,
                _lognormal_probability(sa_grid, median, logstd),
                color=color,
                linewidth=1.0,
                linestyle="-",
                zorder=5,
            )
            has_collapse_curve = True
        irreparable_row = irreparable_params[irreparable_params["system"] == system]
        if not irreparable_row.empty:
            median = float(irreparable_row.iloc[0]["median_g"])
            logstd = float(irreparable_row.iloc[0]["logstd"])
            probability_ax.plot(
                x_grid,
                _lognormal_probability(sa_grid, median, logstd),
                color=color,
                linewidth=1.0,
                linestyle="--",
                zorder=5,
            )
            has_irreparable_curve = True
    legend_handles: list[Line2D] = []
    if has_collapse_curve:
        legend_handles.append(Line2D([0], [0], color="#555555", linewidth=1.0, linestyle="-", label="Collapse CDF"))
    if has_irreparable_curve:
        legend_handles.append(Line2D([0], [0], color="#555555", linewidth=1.0, linestyle="--", label="Irreparable CDF"))
    fig.canvas.draw_idle()
    return probability_ax, legend_handles


def _external_legend(ax: plt.Axes, handles: list, *, anchor_x: float = 1.16) -> None:
    """在图外右侧布置统一图例。"""

    ax.legend(
        handles=handles,
        frameon=False,
        ncol=1,
        loc="upper left",
        bbox_to_anchor=(anchor_x, 1.0),
        fontsize=7.5,
        handlelength=1.2,
        handletextpad=0.35,
        labelspacing=0.22,
        borderaxespad=0.0,
    )


def _component_label(component_id: str) -> str:
    """把较长的构件 ID 压缩为适合直方图横轴的标签。"""

    text = str(component_id)
    if text.startswith("CUSTOM.REPLACEABLE_ANGLE."):
        return text.replace("CUSTOM.REPLACEABLE_ANGLE.", "Angle ")
    if text == "CUSTOM.REPLACEABLE_ANGLE":
        return "Angle hinge"
    return text


def _design_level_targets(config: StudyConfig, im_values: list[float]) -> list[dict[str, float | str]]:
    """读取危险性锚点，并匹配最接近的已有损失 IM 点。"""

    anchors_path = project_root() / "results" / "hazard_anchors.csv"
    if not anchors_path.exists() or not im_values:
        return []
    anchors = pd.read_csv(anchors_path)
    required = {"level", "sa_g", "annual_frequency"}
    if not required.issubset(anchors.columns):
        return []

    im_array = np.asarray(im_values, dtype=float)
    targets: list[dict[str, float | str]] = []
    anchors_by_level = {str(row.level): row for row in anchors.itertuples(index=False)}
    ordered_levels = [level for level in config.levels if level in anchors_by_level]
    for level in ordered_levels:
        row = anchors_by_level[level]
        target_sa = float(row.sa_g)
        selected_im = float(im_array[np.argmin(np.abs(im_array - target_sa))])
        annual_frequency = float(row.annual_frequency)
        return_period = int(round(1.0 / annual_frequency)) if annual_frequency > 0.0 else 0
        targets.append(
            {
                "level": level,
                "target_sa_g": target_sa,
                "selected_im_g": selected_im,
                "return_period_year": return_period,
            }
        )
    return targets


def _representative_design_level_targets(
    config: StudyConfig,
    im_values: list[float],
    high_level_count: int = 3,
) -> list[dict[str, float | str]]:
    """选择设计烈度和若干更高烈度，避免曲线过于拥挤。"""

    targets = _design_level_targets(config, im_values)
    im_array = np.asarray(sorted(set(float(value) for value in im_values)), dtype=float)
    if im_array.size == 0:
        return targets

    selected_ims = {round(float(target["selected_im_g"]), 8) for target in targets}
    reference_im = max(selected_ims) if selected_ims else float(im_array[min(len(im_array) // 2, len(im_array) - 1)])
    high_candidates = im_array[im_array > reference_im + 1.0e-8]
    if high_candidates.size and high_level_count > 0:
        positions = np.linspace(0, high_candidates.size - 1, high_level_count + 1)[1:].round().astype(int)
        for position in positions:
            selected_im = float(high_candidates[int(position)])
            key = round(selected_im, 8)
            if key in selected_ims:
                continue
            selected_ims.add(key)
            targets.append(
                {
                    "level": f"IM {selected_im:.2f} g",
                    "target_sa_g": selected_im,
                    "selected_im_g": selected_im,
                    "return_period_year": 0,
                }
            )
    return targets


def _target_label(target: dict[str, float | str]) -> str:
    """生成代表烈度曲线的英文图例标签。"""

    level = str(target["level"])
    selected_im = float(target["selected_im_g"])
    if level.startswith("IM "):
        return f"IM = {selected_im:.2f} g"
    return f"{level}, IM = {selected_im:.2f} g"


def _representative_target_colors(count: int) -> list[str]:
    """为代表烈度曲线生成稳定且可区分的颜色。"""

    colors = [
        BASE_COLORS["gold"],
        BASE_COLORS["blue"],
        BASE_COLORS["green"],
        BASE_COLORS["rose"],
        _darken(BASE_COLORS["gold"], 0.35),
        _darken(BASE_COLORS["blue"], 0.35),
        _darken(BASE_COLORS["green"], 0.35),
    ]
    return [colors[index % len(colors)] for index in range(count)]


def _empirical_cdf(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """把一组损失样本转换为经验 CDF 曲线坐标。"""

    clean = values.astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if clean.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    x = np.sort(clean)
    y = np.arange(1, len(x) + 1, dtype=float) / float(len(x))
    return x, y


def _plot_loss_cdf_axis(
    ax: plt.Axes,
    system_loss: pd.DataFrame,
    targets: list[dict[str, float | str]],
    value_column: str,
    value_scale: float,
    xlabel: str,
    *,
    show_legend: bool = True,
) -> None:
    """在单个坐标轴上绘制一个结构体系的费用或时间 CDF。"""

    colors = _representative_target_colors(len(targets))
    line_styles = ["-", "--", "-.", ":", (0, (5, 1.5)), (0, (3, 1, 1, 1))]
    for index, (target, color) in enumerate(zip(targets, colors)):
        selected_im = float(target["selected_im_g"])
        group = system_loss[np.isclose(system_loss["IM_g"].astype(float), selected_im)]
        x, y = _empirical_cdf(group[value_column] / value_scale)
        if x.size == 0:
            continue
        ax.plot(
            x,
            y,
            color=color,
            linewidth=1.15,
            linestyle=line_styles[index % len(line_styles)],
            label=_target_label(target),
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative probability")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(left=0.0)
    if show_legend:
        ax.legend(fontsize=6.5, handlelength=1.5, labelspacing=0.18)


def _plot_repair_cdf_by_system(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    im_values: list[float],
    out: Path,
) -> None:
    """分别为两个结构体系绘制代表性烈度下的维修费用和维修时间 CDF。"""

    required = {"system", "IM_g", "repair_cost_total_usd", "repair_time_days"}
    if base.empty or not required.issubset(base.columns):
        return
    targets = _representative_design_level_targets(config, im_values)
    if not targets:
        return

    order = {"mrf": 23, "angle_mrf": 24, "model_SC_angle_mrf": 25}
    for system in systems:
        system_loss = base[base["system"].astype(str) == system].copy()
        if system_loss.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=WIDE_FIGURE_SIZE_IN, sharey=True)
        _plot_loss_cdf_axis(
            axes[0],
            system_loss,
            targets,
            "repair_cost_total_usd",
            1000.0,
            "Repair cost (kUSD)",
            show_legend=False,
        )
        _plot_loss_cdf_axis(
            axes[1],
            system_loss,
            targets,
            "repair_time_days",
            1.0,
            "Repair time (days)",
            show_legend=False,
        )
        axes[1].set_ylabel("")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle(_system_label(system), fontsize=DEFAULT_FONT_SIZE_PT, y=0.99)
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.92),
                ncol=min(3, len(handles)),
                fontsize=6.5,
                handlelength=1.5,
                labelspacing=0.18,
                frameon=False,
            )
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.17, top=0.78, wspace=0.16)
        _save(
            fig,
            out / f"{order.get(system, 25)}_repair_cost_time_cdf_{system}.pdf",
            tight_layout=False,
        )


def _recovery_fraction_curve(recovery_time_days: pd.Series, days: np.ndarray) -> np.ndarray:
    """按样本恢复时间计算震后各时刻的完全恢复比例。"""

    recovery = recovery_time_days.astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if recovery.size == 0:
        return np.zeros_like(days, dtype=float)
    return np.asarray([(recovery <= day).mean() for day in days], dtype=float)


def _plot_recovery_fraction_by_system(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    im_values: list[float],
    out: Path,
) -> None:
    """分别为两个结构体系绘制代表性烈度下的功能完全恢复比例曲线。"""

    required = {"system", "IM_g", "recovery_time_days"}
    if base.empty or not required.issubset(base.columns):
        return
    targets = _representative_design_level_targets(config, im_values)
    if not targets:
        return

    horizon_days = int(max(365.0, float(config.building.replacement_time_days)))
    days = np.linspace(0.0, float(horizon_days), 241)
    colors = _representative_target_colors(len(targets))
    line_styles = ["-", "--", "-.", ":", (0, (5, 1.5)), (0, (3, 1, 1, 1))]
    order = {"mrf": 26, "angle_mrf": 27, "model_SC_angle_mrf": 28}
    for system in systems:
        system_loss = base[base["system"].astype(str) == system].copy()
        if system_loss.empty:
            continue
        _style()
        fig, ax = _subplots()
        for index, (target, color) in enumerate(zip(targets, colors)):
            selected_im = float(target["selected_im_g"])
            group = system_loss[np.isclose(system_loss["IM_g"].astype(float), selected_im)]
            if group.empty:
                continue
            ax.plot(
                days,
                _recovery_fraction_curve(group["recovery_time_days"], days),
                color=color,
                linewidth=1.15,
                linestyle=line_styles[index % len(line_styles)],
                label=_target_label(target),
            )
        ax.set_title(_system_label(system))
        ax.set_xlabel("Post-earthquake time (days)")
        ax.set_ylabel("Recovery fraction")
        ax.set_xlim(0.0, float(horizon_days))
        ax.set_ylim(0.0, 1.02)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            fig.subplots_adjust(right=0.68)
            _external_legend(ax, handles, anchor_x=1.04)
        _save(fig, out / f"{order.get(system, 28)}_recovery_fraction_{system}.pdf", tight_layout=False, bbox_inches="tight")


def _story_loss_targets(config: StudyConfig, im_values: list[float]) -> list[dict[str, float | str]]:
    """为层损失分解图选择 5 个代表性烈度。"""

    design_targets = _design_level_targets(config, im_values)
    im_array = np.asarray(sorted(set(float(value) for value in im_values)), dtype=float)
    selected_ims = {round(float(target["selected_im_g"]), 8) for target in design_targets}
    high_candidates = im_array[im_array > (max(selected_ims) if selected_ims else 0.0) + 1.0e-8]
    targets = list(design_targets)
    if high_candidates.size:
        for value in (high_candidates[min(len(high_candidates) - 1, int(round(0.60 * (len(high_candidates) - 1))))], high_candidates[-1]):
            selected_im = float(value)
            key = round(selected_im, 8)
            if key in selected_ims:
                continue
            selected_ims.add(key)
            targets.append(
                {
                    "level": f"IM {selected_im:.2f} g",
                    "target_sa_g": selected_im,
                    "selected_im_g": selected_im,
                    "return_period_year": 0,
                }
            )
    return targets[:5]


def _parse_repair_sample_story(column: str) -> int | None:
    """从 pelicun 维修样本列名末尾解析楼层编号。"""

    parts = str(column).rsplit("-", maxsplit=3)
    if len(parts) != 4:
        return None
    try:
        return int(parts[-2])
    except ValueError:
        return None


def _story_repair_cost_breakdown(
    config: StudyConfig,
    system: str,
    im_value: float,
) -> pd.DataFrame:
    """读取 pelicun 逐样本输出并按楼层汇总维修费用。

    这里只统计 ``Cost-*`` 构件维修费用列，显式跳过倒塌和不可修复重建列。
    """

    output_dir = _existing_pelicun_case_output_dir(system, im_value, 1.0, 1.0)
    sample = _read_numeric_pelicun_frame(output_dir / "output" / "DV_repair_sample.zip", compression="zip")
    columns = ["story", "structural_cost_usd", "nonstructural_cost_usd"]
    if sample.empty:
        return pd.DataFrame(columns=columns)

    structural_ids = _explicit_structural_component_ids(config, system)
    story_values = {
        story: {"structural_cost_usd": 0.0, "nonstructural_cost_usd": 0.0}
        for story in range(1, config.num_stories + 1)
    }
    for column in sample.columns:
        column_text = str(column)
        if not column_text.startswith("Cost-") or column_text.startswith("Cost-replacement-"):
            continue
        story = _parse_repair_sample_story(column_text)
        if story is None or story not in story_values:
            continue
        component_id = _repair_dv_column_component_id(column_text, "Cost")
        category_column = "structural_cost_usd" if component_id in structural_ids else "nonstructural_cost_usd"
        mean_cost = float(sample[column].mean())
        if np.isfinite(mean_cost):
            story_values[story][category_column] += mean_cost

    rows = [
        {
            "story": story,
            "structural_cost_usd": values["structural_cost_usd"],
            "nonstructural_cost_usd": values["nonstructural_cost_usd"],
        }
        for story, values in story_values.items()
    ]
    return pd.DataFrame(rows, columns=columns)


def _plot_story_loss_breakdown_by_system(
    config: StudyConfig,
    systems: list[str],
    im_values: list[float],
    out: Path,
) -> None:
    """分别绘制两个结构体系的逐层维修费用分解图。"""

    targets = _story_loss_targets(config, im_values)
    if not targets:
        return

    order = {"mrf": 29, "angle_mrf": 30, "model_SC_angle_mrf": 31}
    for system in systems:
        records = []
        for target_index, target in enumerate(targets):
            selected_im = float(target["selected_im_g"])
            breakdown = _story_repair_cost_breakdown(config, system, selected_im)
            if breakdown.empty:
                continue
            breakdown = breakdown.copy()
            breakdown["target_index"] = target_index
            breakdown["label"] = _target_label(target)
            breakdown["IM_g"] = selected_im
            records.append(breakdown)
        if not records:
            continue

        data = pd.concat(records, ignore_index=True)
        _style()
        fig, ax = plt.subplots(figsize=WIDE_FIGURE_SIZE_IN)
        stories = np.arange(1, config.num_stories + 1, dtype=float)
        bar_count = len(targets)
        width = min(0.15, 0.76 / max(bar_count, 1))
        offsets = (np.arange(bar_count, dtype=float) - (bar_count - 1) / 2.0) * width
        structural_color = COMPONENT_CATEGORY_COLORS["structural"]
        nonstructural_color = COMPONENT_CATEGORY_COLORS["nonstructural"]

        for target_index, offset in enumerate(offsets):
            target_data = data[data["target_index"] == target_index].set_index("story")
            structural = np.array(
                [float(target_data.loc[story, "structural_cost_usd"]) if story in target_data.index else 0.0 for story in range(1, config.num_stories + 1)]
            ) / 1000.0
            nonstructural = np.array(
                [float(target_data.loc[story, "nonstructural_cost_usd"]) if story in target_data.index else 0.0 for story in range(1, config.num_stories + 1)]
            ) / 1000.0
            x = stories + offset
            label_structural = "Structural" if target_index == 0 else None
            label_nonstructural = "Nonstructural" if target_index == 0 else None
            ax.bar(
                x,
                structural,
                width=width * 0.88,
                color=structural_color,
                edgecolor=_darken(structural_color, 0.45),
                linewidth=0.25,
                label=label_structural,
            )
            ax.bar(
                x,
                nonstructural,
                width=width * 0.88,
                bottom=structural,
                color=nonstructural_color,
                edgecolor=_darken(nonstructural_color, 0.45),
                linewidth=0.25,
                label=label_nonstructural,
            )

        ax.set_title(_system_label(system))
        ax.set_xlabel("Story")
        ax.set_ylabel("Mean component repair cost (kUSD)")
        ax.set_xticks(stories)
        ax.set_xticklabels([str(story) for story in range(1, config.num_stories + 1)])
        ax.set_xlim(0.42, config.num_stories + 0.58)
        ax.margins(y=0.12)
        im_text = ", ".join(f"{float(target['selected_im_g']):.2f}" for target in targets)
        ax.text(
            0.98,
            0.96,
            f"Bar order by IM: {im_text} g",
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=7.0,
            color="#555555",
        )
        ax.legend(loc="upper left")
        _save(fig, out / f"{order.get(system, 31)}_story_repair_cost_breakdown_{system}.pdf")


def _plot_component_contribution_axis(
    ax: plt.Axes,
    contribution: pd.DataFrame,
    system: str,
) -> None:
    """绘制单个结构体系的构件维修费用贡献直方图。

    横坐标保留 pelicun 分组输出中出现的全部构件，即使该水准下均值损失为 0。
    """

    ax.set_title(_system_label(system))
    if contribution.empty:
        ax.text(0.5, 0.5, "No component data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        return

    summary = (
        contribution.groupby("component_id", as_index=False)
        .agg(
            mean_repair_cost_usd=("mean_repair_cost_usd", "sum"),
            category=("category", lambda values: "structural" if "structural" in set(values) else "nonstructural"),
        )
    )
    # 结构构件放在横坐标最左侧；每一类内部仍按平均损失从大到小排列。
    summary["category_order"] = summary["category"].map({"structural": 0, "nonstructural": 1}).fillna(2)
    summary = summary.sort_values(
        ["category_order", "mean_repair_cost_usd", "component_id"],
        ascending=[True, False, True],
    )
    x = np.arange(len(summary), dtype=float)
    colors = [COMPONENT_CATEGORY_COLORS.get(category, BASE_COLORS["green"]) for category in summary["category"]]
    edges = [_darken(color, 0.50) for color in colors]
    ax.bar(
        x,
        summary["mean_repair_cost_usd"].to_numpy(dtype=float) / 1000.0,
        width=0.72,
        color=colors,
        edgecolor=edges,
        linewidth=0.35,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([_component_label(component_id) for component_id in summary["component_id"]], rotation=90, ha="center")
    ax.tick_params(axis="x", labelsize=6.5)
    ax.margins(x=0.01)


def _plot_component_loss_contributions(
    config: StudyConfig,
    systems: list[str],
    im_values: list[float],
    out: Path,
) -> None:
    """绘制 SLE、DBE、MCE 下的构件维修费用贡献图。"""

    targets = _design_level_targets(config, im_values)
    if not targets:
        return

    order = {"SLE": 20, "DBE": 21, "MCE": 22}
    for index, target in enumerate(targets, start=17):
        level = str(target["level"])
        selected_im = float(target["selected_im_g"])
        return_period = int(target["return_period_year"])
        fig, axes = plt.subplots(1, len(systems), figsize=COMPONENT_FIGURE_SIZE_IN, sharey=True)
        if len(systems) == 1:
            axes = np.asarray([axes])
        for ax, system in zip(axes, systems):
            contribution = component_repair_cost_contributions(
                config,
                system,
                selected_im,
                angle_cost_factor=1.0,
                angle_time_factor=1.0,
            )
            _plot_component_contribution_axis(ax, contribution, system)
            ax.set_xlabel("Component")
        axes[0].set_ylabel("Mean repair cost (kUSD)")
        title = (
            f"{level} ({return_period}-year, target "
            rf"$S_a$ = {float(target['target_sa_g']):.3f} g, analyzed IM = {selected_im:.3f} g)"
        )
        fig.suptitle(title, fontsize=DEFAULT_FONT_SIZE_PT)
        handles = [
            Patch(facecolor=color, edgecolor=_darken(color, 0.50), label=COMPONENT_CATEGORY_LABELS[category])
            for category, color in COMPONENT_CATEGORY_COLORS.items()
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=False)
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.33, top=0.78, wspace=0.18)
        figure_order = order.get(level, index)
        _save(fig, out / f"{figure_order}_component_loss_contribution_{level}.pdf", tight_layout=False)


def _plot_mean_repair_time(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    im_values: list[float],
    out: Path,
) -> None:
    """绘制平均顺序维修时间组成图，并叠加倒塌和不可修复概率 CDF。"""

    required = {"system", "IM_g", *[column for column, _, _, _ in TIME_STACK_COLUMNS]}
    if not required.issubset(base.columns) or not im_values:
        return
    fig, ax = plt.subplots(figsize=WIDE_FIGURE_SIZE_IN)
    x = np.arange(len(im_values), dtype=float)
    width, offsets = _grouped_bar_layout(len(systems))
    summary = base.groupby(["system", "IM_g"], as_index=False)[[column for column, _, _, _ in TIME_STACK_COLUMNS]].mean()
    for offset, system in zip(offsets, systems):
        system_summary = summary[summary["system"] == system].set_index("IM_g")
        positions = x + offset
        bottom = np.zeros(len(im_values), dtype=float)
        for column, _, color, hatch in TIME_STACK_COLUMNS:
            values = np.array([float(system_summary.loc[im, column]) if im in system_summary.index else 0.0 for im in im_values])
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
        Patch(facecolor=color, edgecolor=_darken(color, 0.50), hatch=hatch, label=label)
        for _, label, color, hatch in TIME_STACK_COLUMNS
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{im:.2f}".rstrip("0").rstrip(".") for im in im_values],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_xlabel(r"$S_a(T_1)$ (g)")
    ax.set_ylabel("Mean sequential repair time (days)")
    _add_return_period_lines(ax, im_values)
    fig.subplots_adjust(bottom=0.22, right=0.68, top=0.96)
    _, probability_handles = _add_probability_cdf_curves(fig, ax, config, base, systems, im_values, out)
    note_handles = []
    if systems:
        order_text = ", ".join(_short_system_label(system) for system in systems)
        note_handles.append(Line2D([], [], color="none", label=f"Bar order: {order_text}"))
    _external_legend(ax, component_handles + probability_handles + note_handles)
    _save(fig, out / "15_mean_repair_time.pdf", tight_layout=False, bbox_inches="tight")


def plot_loss(config: StudyConfig, loss: pd.DataFrame, resilience: pd.DataFrame, out: Path) -> None:
    """绘制平均修复费用和韧性指标图。"""

    _style()
    if not loss.empty:
        base = loss[loss["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
        base = _filter_configured_systems(base, config)
        if base.empty:
            return
        im_values = sorted(base["IM_g"].astype(float).unique())
        systems = _configured_systems(config, base["system"])
        if not systems:
            return
        fig, ax = plt.subplots(figsize=WIDE_FIGURE_SIZE_IN)
        x = np.arange(len(im_values), dtype=float)
        width, offsets = _grouped_bar_layout(len(systems))
        summary = base.groupby(["system", "IM_g"], as_index=False)[[column for column, _, _, _ in LOSS_STACK_COLUMNS]].mean()
        for offset, system in zip(offsets, systems):
            system_summary = summary[summary["system"] == system].set_index("IM_g")
            positions = x + offset
            bottom = np.zeros(len(im_values), dtype=float)
            for column, _, color, hatch in LOSS_STACK_COLUMNS:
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
            Patch(facecolor=color, edgecolor=_darken(color, 0.50), hatch=hatch, label=label)
            for _, label, color, hatch in LOSS_STACK_COLUMNS
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{im:.2f}".rstrip("0").rstrip(".") for im in im_values],
            rotation=45,
            ha="right",
            rotation_mode="anchor",
        )
        ax.set_xlabel(r"$S_a(T_1)$ (g)")
        ax.set_ylabel("Mean repair cost (kUSD)")
        _add_return_period_lines(ax, im_values)
        fig.subplots_adjust(bottom=0.22, right=0.68, top=0.96)
        _, probability_handles = _add_probability_cdf_curves(fig, ax, config, base, systems, im_values, out)
        note_handles = []
        if systems:
            order_text = ", ".join(_short_system_label(system) for system in systems)
            note_handles.append(Line2D([], [], color="none", label=f"Bar order: {order_text}"))
        _external_legend(ax, component_handles + probability_handles + note_handles)
        _save(fig, out / "14_mean_repair_cost.pdf", tight_layout=False, bbox_inches="tight")
        _plot_mean_repair_time(config, base, systems, im_values, out)
        _plot_repair_cdf_by_system(config, base, systems, im_values, out)
        _plot_recovery_fraction_by_system(config, base, systems, im_values, out)
        _plot_story_loss_breakdown_by_system(config, systems, im_values, out)
        _plot_component_loss_contributions(config, systems, im_values, out)

    if not resilience.empty:
        fig, ax = _subplots()
        base = resilience[resilience["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
        base = _filter_configured_systems(base, config)
        for system in _configured_systems(config, base["system"]):
            group = base[base["system"].astype(str) == system]
            group = group.sort_values("IM_g")
            ax.plot(
                group["IM_g"],
                group["resilience_index_365d"],
                marker=_system_marker(system),
                linestyle=_system_line_style(system),
                color=_system_color(system),
                label=_system_label(system),
            )
        ax.set_xlabel(r"$S_a(T_1)$ (g)")
        ax.set_ylabel("Resilience index")
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc="best")
        _save(fig, out / "19_resilience_index.pdf")


def _plot_risk_exceedance(
    config: StudyConfig,
    frame: pd.DataFrame,
    threshold_column: str,
    threshold_scale: float,
    xlabel: str,
    output_path: Path,
) -> None:
    """绘制维修费用或维修时间的年均超越次数曲线。"""

    required = {"system", threshold_column, "annual_frequency"}
    if frame.empty or not required.issubset(frame.columns):
        return
    base = frame[frame["angle_cost_factor"] == 1.0]
    if "angle_time_factor" in base.columns:
        base = base[base["angle_time_factor"] == 1.0]
    base = _filter_configured_systems(base, config)
    if base.empty:
        return

    _style()
    fig, ax = _subplots()
    for system in _configured_systems(config, base["system"]):
        group = base[base["system"].astype(str) == system]
        group = group.sort_values(threshold_column)
        positive = group[group["annual_frequency"].astype(float) > 0.0]
        if positive.empty:
            continue
        ax.plot(
            positive[threshold_column].astype(float) / threshold_scale,
            positive["annual_frequency"].astype(float),
            color=_system_color(system),
            linewidth=1.25,
            linestyle=_system_line_style(system),
            label=_system_label(system),
        )
    ax.set_xlabel(xlabel)
    ax.set_xlim(left=0.0)
    _format_annual_frequency_axis(ax, config)
    ax.legend(loc="best")
    _save(fig, output_path)


def plot_risk(config: StudyConfig, out: Path) -> None:
    """绘制年均损失、维修费用和维修时间年超越频率图。"""

    risk_path = project_root() / "results" / "risk_summary.csv"
    cost_exc_path = project_root() / "results" / "risk_repair_cost_exceedance.csv"
    time_exc_path = project_root() / "results" / "risk_repair_time_exceedance.csv"
    if risk_path.exists():
        risk = pd.read_csv(risk_path)
        base = risk[risk["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
        base = _filter_configured_systems(base, config)
        if not base.empty:
            systems = _configured_systems(config, base["system"])
            base = base.set_index("system").loc[systems].reset_index()
            _style()
            fig, ax = _subplots()
            colors = [_system_color(system) for system in base["system"]]
            edges = [_darken(color, 0.45) for color in colors]
            ax.bar(
                [_short_system_label(system) for system in base["system"]],
                base["mean_annual_loss_usd"] / 1000.0,
                color=colors,
                edgecolor=edges,
                linewidth=0.35,
            )
            ax.set_ylabel("Mean annual loss (kUSD)")
            _save(fig, out / "18_mean_annual_loss.pdf")
    if cost_exc_path.exists():
        _plot_risk_exceedance(
            config,
            pd.read_csv(cost_exc_path),
            "repair_cost_threshold_usd",
            1000.0,
            "Repair cost threshold (kUSD)",
            out / "16_repair_cost_exceedance.pdf",
        )
    if time_exc_path.exists():
        _plot_risk_exceedance(
            config,
            pd.read_csv(time_exc_path),
            "repair_time_threshold_days",
            1.0,
            "Repair time threshold (days)",
            out / "17_repair_time_exceedance.pdf",
        )


def plot_drift_profiles(response: pd.DataFrame, config: StudyConfig, out: Path) -> None:
    """绘制不同水准下的层间位移角包络。"""

    story_cols = [f"pid_story_{i}" for i in range(1, config.num_stories + 1)]
    if response.empty or not set(story_cols).issubset(response.columns):
        return
    response = _filter_configured_systems(response, config)
    if response.empty:
        return
    _style()
    for level, level_data in response.groupby("level"):
        fig, ax = _subplots()
        for system in _configured_systems(config, level_data["system"]):
            group = level_data[level_data["system"].astype(str) == system]
            mean = group[story_cols].mean().to_numpy() * 100.0
            y = np.arange(1, config.num_stories + 1)
            ax.plot(
                mean,
                y,
                marker=_system_marker(system),
                linestyle=_system_line_style(system),
                linewidth=1.15,
                color=_system_color(system),
                label=_system_label(system),
            )
        ax.set_xlabel("Peak interstory drift ratio (%)")
        ax.set_ylabel("Story")
        ax.set_yticks(range(1, config.num_stories + 1))
        ax.legend(loc="best")
        _save(fig, out / f"26_drift_profile_{level}.pdf")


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
        plot_ida(config, pd.read_csv(ida_path), out)
    plot_hazard(config, out)
    if loss_path.exists() and resilience_path.exists():
        plot_loss(config, pd.read_csv(loss_path), pd.read_csv(resilience_path), out)
    plot_risk(config, out)
