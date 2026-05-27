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
from .loss import component_repair_cost_contributions
from .utils import installed_package_version, project_root


CM_TO_INCH = 1.0 / 2.54
DEFAULT_FIGURE_SIZE_CM = (10.0, 8.0)
DEFAULT_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in DEFAULT_FIGURE_SIZE_CM)
WIDE_FIGURE_SIZE_CM = (16.0, 8.0)
WIDE_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in WIDE_FIGURE_SIZE_CM)
COMPONENT_FIGURE_SIZE_CM = (18.0, 8.0)
COMPONENT_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in COMPONENT_FIGURE_SIZE_CM)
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
TIME_STACK_COLUMNS = [
    ("repair_time_structural_days", "Structural repair", BASE_COLORS["gold"]),
    ("repair_time_nonstructural_days", "Nonstructural repair", BASE_COLORS["blue"]),
    ("replacement_time_collapse_days", "Collapse replacement", BASE_COLORS["purple"]),
    ("replacement_time_irreparable_days", "Irreparable replacement", BASE_COLORS["green"]),
]
COMPONENT_CATEGORY_COLORS = {
    "structural": BASE_COLORS["gold"],
    "nonstructural": BASE_COLORS["blue"],
}
COMPONENT_CATEGORY_LABELS = {
    "structural": "Structural components",
    "nonstructural": "Nonstructural components",
}
LEGACY_FIGURE_NAMES = {
    "ida_curves.pdf",
    "ida_curves_mrf.pdf",
    "ida_curves_angle_mrf.pdf",
    "hazard_curve.pdf",
    "mean_repair_cost.pdf",
    "resilience_index.pdf",
    "mean_annual_loss.pdf",
    "repair_cost_exceedance.pdf",
    "5_cyclic_pushover_curve.pdf",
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
    "9_hazard_curve.pdf",
    "10_mean_repair_cost.pdf",
    "11_mean_repair_time.pdf",
    "12_repair_cost_exceedance.pdf",
    "13_mean_annual_loss.pdf",
    "14_resilience_index.pdf",
    "15_component_loss_contribution_SLE.pdf",
    "16_component_loss_contribution_DBE.pdf",
    "17_component_loss_contribution_MCE.pdf",
    "15_drift_profile_SLE.pdf",
    "15_drift_profile_DBE.pdf",
    "15_drift_profile_MCE.pdf",
    "18_drift_profile_SLE.pdf",
    "18_drift_profile_DBE.pdf",
    "18_drift_profile_MCE.pdf",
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

    return {"mrf": "MRF", "angle_mrf": "Angle MRF"}.get(system, system)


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


def _save(fig: plt.Figure, path: Path, *, tight_layout: bool = True, bbox_inches: str | None = None) -> None:
    """保存 PDF 图件并关闭 Matplotlib figure。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    if tight_layout:
        fig.tight_layout()
    fig.savefig(path, bbox_inches=bbox_inches)
    plt.close(fig)


def _remove_legacy_generated_figures(out: Path) -> None:
    """清理旧版未编号图名，避免 figures 目录中混入过期正式图件。"""

    for name in LEGACY_FIGURE_NAMES:
        path = out / name
        if path.exists():
            path.unlink()
    for pattern in ("drift_profile_*.pdf", "14_drift_profile_*.pdf", "15_drift_profile_*.pdf", "18_drift_profile_*.pdf"):
        for path in out.glob(pattern):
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
    ax.set_xlim(0.0, 20)


def plot_ida(ida: pd.DataFrame, out: Path) -> None:
    """绘制 IDA 总对比曲线，并为两个结构体系分别输出单独图件。"""

    _style()
    ida = _prepare_ida_data(ida)
    if ida.empty:
        fig, ax = _subplots()
        ax.text(0.5, 0.5, "No IDA data", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        _save(fig, out / "7_ida_curves.pdf")
        return

    fig, ax = _subplots()
    for system, group in ida.groupby("system"):
        _draw_ida_system(ax, group, system)
    _format_ida_axes(ax, ida)
    ax.legend(frameon=False)
    _save(fig, out / "7_ida_curves.pdf")

    for system, group in ida.groupby("system"):
        fig, ax = _subplots()
        _draw_ida_system(ax, group, system, show_label=False)
        _format_ida_axes(ax, group)
        ax.set_title(_system_label(system))
        order = {"mrf": 8, "angle_mrf": 9}.get(system, 9)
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
    _save(fig, out / "10_hazard_curve.pdf")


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
                "source_ida_schema": source_schema or (angle_ida_schema(config) if system == "angle_mrf" else base_ida_schema(config)),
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


def _fit_irreparable_fragility(loss: pd.DataFrame, out: Path) -> pd.DataFrame:
    """由损失样本中不可修复概率拟合对数正态 CDF 参数表。"""

    columns = ["system", "median_g", "logstd", "source"]
    base = loss[loss["angle_cost_factor"] == 1.0]
    if "angle_time_factor" in base.columns:
        base = base[base["angle_time_factor"] == 1.0]
    rows = []
    for system, group in base.groupby("system"):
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
    irreparable_params = _fit_irreparable_fragility(loss, out)
    legend_handles: list[Line2D] = []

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
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=1.0, linestyle="-", label=f"{_short_system_label(system)} collapse CDF")
            )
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
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=1.0, linestyle="--", label=f"{_short_system_label(system)} irreparable CDF")
            )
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

    order = {"SLE": 16, "DBE": 17, "MCE": 18}
    for index, target in enumerate(targets, start=16):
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

    required = {"system", "IM_g", *[column for column, _, _ in TIME_STACK_COLUMNS]}
    if not required.issubset(base.columns) or not im_values:
        return
    fig, ax = plt.subplots(figsize=WIDE_FIGURE_SIZE_IN)
    x = np.arange(len(im_values), dtype=float)
    width = 0.34 if len(systems) > 1 else 0.48
    offsets = np.linspace(-width / 2.0, width / 2.0, len(systems)) if len(systems) > 1 else np.array([0.0])
    summary = base.groupby(["system", "IM_g"], as_index=False)[[column for column, _, _ in TIME_STACK_COLUMNS]].mean()
    for offset, system in zip(offsets, systems):
        system_summary = summary[summary["system"] == system].set_index("IM_g")
        positions = x + offset
        bottom = np.zeros(len(im_values), dtype=float)
        hatch = "///" if system == "angle_mrf" else ""
        for column, _, color in TIME_STACK_COLUMNS:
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
        Patch(facecolor=color, edgecolor=_darken(color, 0.50), label=label)
        for _, label, color in TIME_STACK_COLUMNS
    ]
    system_handles = [
        Patch(facecolor="white", edgecolor="#555555", label=_system_label("mrf")),
        Patch(facecolor="white", edgecolor="#555555", hatch="///", label=_system_label("angle_mrf")),
    ]

    ax.set_xticks(x)
    ax.set_xticklabels([f"{im:.2f}".rstrip("0").rstrip(".") for im in im_values])
    ax.set_xlabel(r"$S_a(T_1)$ (g)")
    ax.set_ylabel("Mean sequential repair time (days)")
    _add_return_period_lines(ax, im_values)
    fig.subplots_adjust(bottom=0.22, right=0.68)
    _, probability_handles = _add_probability_cdf_curves(fig, ax, config, base, systems, im_values, out)
    _external_legend(ax, component_handles + system_handles + probability_handles)
    _save(fig, out / "12_mean_repair_time.pdf", tight_layout=False, bbox_inches="tight")


def plot_loss(config: StudyConfig, loss: pd.DataFrame, resilience: pd.DataFrame, out: Path) -> None:
    """绘制平均修复费用和韧性指标图。"""

    _style()
    if not loss.empty:
        fig, ax = plt.subplots(figsize=WIDE_FIGURE_SIZE_IN)
        base = loss[loss["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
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
        fig.subplots_adjust(bottom=0.22, right=0.68)
        _, probability_handles = _add_probability_cdf_curves(fig, ax, config, base, systems, im_values, out)
        _external_legend(ax, component_handles + system_handles + probability_handles)
        _save(fig, out / "11_mean_repair_cost.pdf", tight_layout=False, bbox_inches="tight")
        _plot_mean_repair_time(config, base, systems, im_values, out)
        _plot_component_loss_contributions(config, systems, im_values, out)

    if not resilience.empty:
        fig, ax = _subplots()
        base = resilience[resilience["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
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
        _save(fig, out / "15_resilience_index.pdf")


def plot_risk(out: Path) -> None:
    """绘制年均损失和修复费用年超越频率图。"""

    risk_path = project_root() / "results" / "risk_summary.csv"
    exc_path = project_root() / "results" / "risk_repair_cost_exceedance.csv"
    if risk_path.exists():
        risk = pd.read_csv(risk_path)
        base = risk[risk["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
        if not base.empty:
            _style()
            fig, ax = _subplots()
            colors = [_system_color(system) for system in base["system"]]
            ax.bar([_system_label(system) for system in base["system"]], base["mean_annual_loss_usd"] / 1000.0, color=colors)
            ax.set_ylabel("Mean annual loss (kUSD)")
            _save(fig, out / "14_mean_annual_loss.pdf")
    if exc_path.exists():
        exc = pd.read_csv(exc_path)
        base = exc[exc["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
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
            _save(fig, out / "13_repair_cost_exceedance.pdf")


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
        _save(fig, out / f"19_drift_profile_{level}.pdf")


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
        plot_loss(config, pd.read_csv(loss_path), pd.read_csv(resilience_path), out)
    plot_risk(out)
