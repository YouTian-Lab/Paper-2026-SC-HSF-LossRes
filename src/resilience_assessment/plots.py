"""?
?"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import tempfile
import re
from shutil import copy2
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from eqsig import single as eqsig_single
from MDOFModel.analysis import IDA_2D as mdof_ida_2d
from MDOFModel.analysis import ReadRecord as mdof_read_record

from .Alpha_CNcode import Alpha_CNcode, Tg_CNcode, alphaMax_CNcode
from .components import (
    custom_angle_limit_states,
    mrf_imk_direct_rotation_limit_state_summary,
    mrf_imk_direct_rotation_limit_states_by_edp,
)
from .config import StudyConfig
from .hazus import hazus_replacement_parameters
from .ida import (
    _ida_analysis_delta_t_signature,
    _rotation_edp_types_for_system,
    angle_ida_schema,
    base_ida_schema,
    compatible_ida_schemas,
)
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
# 图 11 的费用和时间面板共用此画布尺寸（宽、高），不影响其他柱状图。
MEAN_REPAIR_FIGURE_SIZE_CM = (12.0, 8.0)
MEAN_REPAIR_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in MEAN_REPAIR_FIGURE_SIZE_CM)
# 图 12(a)、(b) 各自的画布尺寸（宽、高，单位 cm）；不含下方共用图例。
CDF_FIGURE_SIZE_CM = (10.0, 6.0)
CDF_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in CDF_FIGURE_SIZE_CM)
# 图 15 两个年均贡献面板各自的画布尺寸（宽、高，单位 cm），不含共用图例。
ANNUAL_CONTRIBUTION_FIGURE_SIZE_CM = (12.0, 8.0)
ANNUAL_CONTRIBUTION_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in ANNUAL_CONTRIBUTION_FIGURE_SIZE_CM)
RECOVERY_FIGURE_SIZE_CM = (10.0, 6.0)
RECOVERY_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in RECOVERY_FIGURE_SIZE_CM)
STORY_BREAKDOWN_FIGURE_SIZE_CM = (12.0, 8.0)
STORY_BREAKDOWN_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in STORY_BREAKDOWN_FIGURE_SIZE_CM)
COMPONENT_FIGURE_SIZE_CM = (18.0, 8.0)
COMPONENT_FIGURE_SIZE_IN = tuple(value * CM_TO_INCH for value in COMPONENT_FIGURE_SIZE_CM)
DEFAULT_FONT_SIZE_PT = 12
# 旋转需求箱线图使用略小字号，避免多子图标签拥挤。
ROTATION_BOXPLOT_FONT_SIZE_PT = 10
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
    "mrf": "MRF",
    "angle_mrf": "Replaceable-angle MRF",
    "model_SC_angle_mrf": "SC-HSF",
}
LOSS_STACK_COLUMNS = [
    ("repair_cost_structural_usd", "Structural repair", BASE_COLORS["gold"], ""),
    ("repair_cost_nonstructural_usd", "Nonstructural repair", BASE_COLORS["blue"], ""),
    ("replacement_cost_collapse_usd", "Collapse replacement", BASE_COLORS["purple"], "///"),
    ("replacement_cost_irreparable_usd", "Irreparable replacement", BASE_COLORS["rose"], ""),
]
TIME_STACK_COLUMNS = [
    ("repair_time_structural_days", "Structural repair", BASE_COLORS["gold"], ""),
    ("repair_time_nonstructural_days", "Nonstructural repair", BASE_COLORS["blue"], ""),
    ("replacement_time_collapse_days", "Collapse replacement", BASE_COLORS["purple"], "///"),
    ("replacement_time_irreparable_days", "Irreparable replacement", BASE_COLORS["rose"], ""),
]
COMPONENT_CATEGORY_COLORS = {
    "structural": BASE_COLORS["gold"],
    "nonstructural": BASE_COLORS["blue"],
}
COMPONENT_CATEGORY_LABELS = {
    "structural": "Structural",
    "nonstructural": "Nonstructural",
}
EXTRA_REPRESENTATIVE_RETURN_PERIODS = (5503, 11343)
IRREPARABLE_RATIO_COLUMN = "irreparable_residual_drift_ratio"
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
    "30_story_repair_cost_breakdown_angle_mrf.pdf",
    "14_mean_repair_cost.pdf",
    "15_mean_repair_time.pdf",
    "16_repair_cost_exceedance.pdf",
    "17_repair_time_exceedance.pdf",
    "18_mean_annual_loss.pdf",
    "19_resilience_index.pdf",
    "20_component_loss_contribution_SLE.pdf",
    "21_component_loss_contribution_DBE.pdf",
    "22_component_loss_contribution_MCE.pdf",
    "23_repair_cost_time_cdf_mrf.pdf",
    "25_repair_cost_time_cdf_model_SC_angle_mrf.pdf",
    "29_story_repair_cost_breakdown_mrf.pdf",
    "31_story_repair_cost_breakdown_model_SC_angle_mrf.pdf",
}
# SVG 使用 Times New Roman 显示英文、数字和公式；缺少的中文字形回退到宋体。
ZH_FONT_FAMILIES = ["Arial", "SimSun"]
ZH_REQUIRED_FONTS = ("Arial", "SimSun")
_ZH_FONT_WARNING_EMITTED = False
ZH_EXACT_TEXT = {
    "Conventional MRF": "普通钢框架",
    "MRF": "普通钢框架",
    "Replaceable-angle MRF": "可更换耗能角钢框架",
    "SC angle": "自复位角钢框架",
    "SC-HSF": "自复位混合钢框架",
    "Angle MRF": "角钢框架",
    "IMK beam hinge": "MRF 的 IMK 节点",
    "IMK connections for MRF": "MRF 的 IMK 节点",
    "Replaceable-angle hinge": "可更换耗能节点",
    "Replaceable energy dissipation connections": "可更换耗能节点",
    "Replaceable fuse angle connections": "可更换角钢耗能节点",
    "SC complete node": "自复位节点",
    "Self-centering connections": "自复位节点",
    "Probability": "概率",
    "Cumulative probability": "累积概率",
    "Annual frequency of exceedance": "年均超越频率",
    "Mean repair cost (kUSD)": "平均维修费用（千美元）",
    "Mean sequential repair time (days)": "平均顺序维修时间（天）",
    "Mean sequential repair\ntime (days)": "平均顺序维修时间\n（天）",
    "Mean annual loss (kUSD)": "平均年损失（千美元）",
    "Mean annual loss contribution (kUSD/year)": "平均年损失贡献（千美元/年）",
    "Mean annual loss\ncontribution (kUSD/year)": "平均年损失贡献\n（千美元/年）",
    "Mean annual repair time\ncontribution (days/year)": "平均年维修时间贡献\n（天/年）",
    "Mean component repair cost (kUSD)": "构件平均维修费用（千美元）",
    "Repair cost (kUSD)": "维修费用（千美元）",
    "Parallel repair time (days)": "并行维修时间（天）",
    "Repair cost threshold (kUSD)": "维修费用阈值（千美元）",
    "Repair time threshold (days)": "维修时间阈值（天）",
    "Post-earthquake time (days)": "震后时间（天）",
    "Recovery fraction": "功能恢复比例",
    "Resilience index": "韧性指数",
    "Structural repair": "结构构件维修",
    "Nonstructural repair": "非结构构件维修",
    "Collapse replacement": "倒塌重建",
    "Irreparable replacement": "不可修复重建",
    "Structural components": "结构构件",
    "Nonstructural components": "非结构构件",
    "Structural": "结构构件",
    "Nonstructural": "非结构构件",
    "Collapse probability": "倒塌概率",
    "Irreparable probability": "不可修复概率",
    "Collapse CDF": "倒塌概率曲线",
    "Irreparable CDF": "不可修复概率曲线",
    "Component": "构件",
    "Story": "楼层",
    "Rotation (rad)": "转角（rad）",
    "Period (s)": "周期（s）",
    "Spectral acceleration, Sa (g)": "谱加速度 Sa（g）",
    "Scaled record components": "调幅地震波分量",
    "Median scaled spectrum": "调幅谱中值",
    "CN code MCE spectrum": "规范 MCE 谱",
    "Fundamental period": "基本周期",
    "Peak rotation (rad)": "峰值转角（rad）",
    "Peak interstory drift ratio (%)": "峰值层间位移角（%）",
    "Return period (years)": "重现期（年）",
    "Roof displacement (mm)": "屋顶位移（mm）",
    "Base shear (kN)": "基底剪力（kN）",
    r"Base shear ratio, $V_b/W$": "基底剪重比",
    "First-story drift ratio (%)": "首层层间位移角（%）",
    "First-story shear (kN)": "首层剪力（kN）",
    "Moment (kN-m)": "弯矩（kN·m）",
    "Roof response": "屋顶响应",
    "First-story response": "首层响应",
    "Loss target Sa": "各体系强度点",
    "Individual intensity levels": "各体系强度点",
    "No IDA data": "无 IDA 数据",
    "No loss data": "无损失数据",
    "No repair cost data": "无维修费用数据",
    "No component data": "无构件数据",
    "Sa(T1) (g)": "Sa(T1) (g)",
}
ZH_REPLACEMENTS = (
    ("Replaceable-angle MRF", "可更换耗能角钢框架"),
    ("Conventional MRF", "普通钢框架"),
    ("SC angle", "自复位角钢框架"),
    ("SC-HSF", "自复位混合钢框架"),
    ("IMK connections for MRF", "MRF 的 IMK 节点"),
    ("Replaceable energy dissipation connections", "可更换耗能节点"),
    ("Self-centering connections", "自复位节点"),
    ("Individual intensity levels", "各体系强度点"),
    ("IMK connection rotation demands for MRF", "MRF 的 IMK 节点转角需求"),
    ("Replaceable fuse angle connection rotation demands", "可更换耗能节点转角需求"),
    ("Angle MRF", "角钢框架"),
    ("PRA rotation demand", "PRA 转角需求"),
    ("story rotation demand", "楼层转角需求"),
    ("Irreparable RIDR limit =", "不可修复残余层间位移角限值 ="),
    ("Irreparable replacement", "不可修复重建"),
    ("Collapse replacement", "倒塌重建"),
    ("Nonstructural components", "非结构构件"),
    ("Structural components", "结构构件"),
    ("Nonstructural repair", "非结构构件维修"),
    ("Structural repair", "结构构件维修"),
    ("irreparable", "不可修复"),
    ("collapse", "倒塌"),
    ("Bar order by IM:", "柱状图顺序（按 IM）："),
    ("Bar order:", "柱状图顺序："),
    ("Loss target Sa", "各体系强度点"),
    ("analyzed IM", "已分析 IM"),
    ("Target", "目标"),
    ("target", "目标"),
)

def _mix_color(hex_color: str, target: str, fraction: float) -> str:
    """?"""

    fraction = min(max(float(fraction), 0.0), 1.0)
    color_rgb = np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    target_rgb = np.array([int(target[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    mixed = np.round((1.0 - fraction) * color_rgb + fraction * target_rgb).astype(int)
    return "#" + "".join(f"{value:02x}" for value in mixed)


def _lighten(hex_color: str, fraction: float) -> str:
    """Doc."""

    return _mix_color(hex_color, "#ffffff", fraction)


def _darken(hex_color: str, fraction: float) -> str:
    """Doc."""

    return _mix_color(hex_color, "#000000", fraction)


def _system_color(system: str) -> str:
    """?"""

    return SYSTEM_COLORS.get(system, BASE_COLORS["green"])


def _system_label(system: str) -> str:
    """Doc."""

    return SYSTEM_LABELS.get(system, system)


def _short_system_label(system: str) -> str:
    """?"""

    return {
        "mrf": "MRF",
        "angle_mrf": "Angle MRF",
        "model_SC_angle_mrf": "SC-HSF",
    }.get(system, system)


def _system_line_style(system: str) -> str:
    """?"""

    return SYSTEM_LINE_STYLES.get(system, "-")


def _system_marker(system: str) -> str:
    """?"""

    return SYSTEM_MARKERS.get(system, "o")


def _style() -> None:
    """?"""

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Calibri", "DejaVu Sans"],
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
    """Doc."""

    return plt.subplots(figsize=DEFAULT_FIGURE_SIZE_IN)


def _polish_axes(ax: plt.Axes) -> None:
    """Doc."""

    if not ax.get_visible():
        return
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(AXIS_COLOR)
    # 有损失比副轴时，该侧只绘制百分比刻度，不再镜像主轴刻度。
    secondary_ids = {child.get_gid() for child in ax.child_axes}
    ax.tick_params(axis="both", which="both", direction="in", top="loss-ratio-top" not in secondary_ids, right="loss-ratio-right" not in secondary_ids)
    if ax.get_gid() == "pra-boxplot":
        # 图9保留顶部向内刻度，只翻转底部刻度；去掉网格以突出损伤阈值。
        ax.grid(False, which="both", axis="both")
        ax.tick_params(axis="x", pad=4)
        for tick in ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks():
            tick.tick1line.set_marker(matplotlib.markers.TICKDOWN)
    elif ax.get_xscale() == "log" or ax.get_yscale() == "log":
        ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.35, alpha=0.72)
        ax.grid(True, which="minor", color=GRID_COLOR, linewidth=0.25, alpha=0.35)
    else:
        ax.grid(True, axis="y", which="major", color=GRID_COLOR, linewidth=0.35, alpha=0.72)


def _polish_figure(fig: plt.Figure) -> None:
    """Doc."""

    for ax in fig.axes:
        _polish_axes(ax)
    try:
        fig.align_xlabels()
        fig.align_ylabels()
    except ValueError:
        pass


def _warn_missing_zh_fonts_once() -> None:
    """?SVG ?"""

    global _ZH_FONT_WARNING_EMITTED
    if _ZH_FONT_WARNING_EMITTED:
        return
    missing: list[str] = []
    for family in ZH_REQUIRED_FONTS:
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            missing.append(family)
    if missing:
        warnings.warn(
            "Missing recommended fonts for SVG export: " + ", ".join(missing),
            RuntimeWarning,
            stacklevel=2,
        )
    _ZH_FONT_WARNING_EMITTED = True


def _translate_to_zh(text: str) -> str:
    """把 SVG 中的英文图表文字翻译为中文。

    构件编号、PRA 和 DS 等专业代号保持不变；动态生成的楼层、重现期、
    地震水准和体系概率标签通过正则表达式翻译。
    """

    if not text:
        return text
    text = text.replace("\N{MINUS SIGN}", "-")
    translated = ZH_EXACT_TEXT.get(text)
    if translated is not None:
        return translated
    for source, target in ZH_REPLACEMENTS:
        text = text.replace(source, target)
    text = re.sub(r"^Story\s+(\d+)$", r"第 \1 层", text)
    text = re.sub(r"^(\d+)-year$", r"\1 年", text)
    text = re.sub(r"^Angle\s+(PRA\d+)$", r"角钢 \1", text)
    text = re.sub(r"^MRF\s+不可修复$", "普通钢框架 不可修复", text)
    text = re.sub(r"^MRF\s+倒塌$", "普通钢框架 倒塌", text)
    text = re.sub(r"(?<![A-Z0-9_.])MRF(?![A-Z0-9_.])", "普通钢框架", text)
    text = re.sub(r"^SLE,\s*IM\s*=", "小震，IM =", text)
    text = re.sub(r"^DBE,\s*IM\s*=", "中震，IM =", text)
    text = re.sub(r"^MCE,\s*IM\s*=", "大震，IM =", text)
    text = re.sub(r"SLE\s*\((\d+)-year\)", r"小震（\1 年）", text)
    text = re.sub(r"DBE\s*\((\d+)-year\)", r"中震（\1 年）", text)
    text = re.sub(r"MCE\s*\((\d+)-year\)", r"大震（\1 年）", text)
    return text


def _apply_chinese_text(fig: plt.Figure) -> None:
    """为 SVG 文本设置中英文字体回退顺序。

    Times New Roman 位于字体列表首位，用于英文与数字；中文字形由宋体回退提供。
    该函数仅在 PDF 保存完成后调用，因此不会改变 PDF 图件的字体。
    """

    for text_obj in fig.findobj(match=Text):
        text_obj.set_text(_translate_to_zh(text_obj.get_text()))
        text_obj.set_fontfamily(ZH_FONT_FAMILIES)


def _format_log_tick_plain(value: float, _position: int | None = None) -> str:
    """?SVG  mathtext ?"""

    if not np.isfinite(value) or value <= 0.0:
        return ""
    exponent = np.log10(value)
    rounded = int(round(exponent))
    if np.isclose(exponent, rounded, rtol=0.0, atol=1.0e-10):
        return f"1e{rounded}"
    return f"{value:g}"


def _apply_chinese_axis_formatters(fig: plt.Figure) -> None:
    """Doc."""

    plain_log_formatter = FuncFormatter(_format_log_tick_plain)
    for ax in fig.axes:
        if ax.get_xscale() == "log":
            ax.xaxis.set_major_formatter(plain_log_formatter)
            ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == "log":
            ax.yaxis.set_major_formatter(plain_log_formatter)
            ax.yaxis.set_minor_formatter(NullFormatter())


def _chinese_svg_path(path: Path) -> Path:
    """Doc."""

    return path.with_name(f"{path.stem}_zh.svg")


def _strip_figure_number_prefix(path: Path) -> Path:
    """去掉图件文件名前的数字编号前缀。"""

    return path.with_name(re.sub(r"^\d+_", "", path.name))


def _enforce_svg_font_families(path: Path) -> None:
    """统一 SVG 内所有文本的中英文字体回退顺序。

    PDF 会先按项目原有样式保存。随后生成 SVG 时，普通文本使用
    ``Times New Roman, SimSun`` 字体链。英文字形由 Times New Roman
    提供，中文字形自动回退到宋体；该步骤不修改 PDF。
    """

    svg = path.read_text(encoding="utf-8")
    svg = re.sub(
        r"font-family:\s*[^;\"]+",
        "font-family: 'Arial', 'SimSun'",
        svg,
    )

    # 部分分类刻度文字在 SVG 渲染阶段才生成，需要在保存后再次翻译文本节点。
    def translate_svg_node(match: re.Match[str]) -> str:
        tag, attributes, content = match.groups()
        translated = _translate_to_zh(content)
        return f"<{tag}{attributes}>{translated}</{tag}>"

    svg = re.sub(
        r"<(text|tspan)([^>]*)>([^<]*)</\1>",
        translate_svg_node,
        svg,
    )
    path.write_text(svg, encoding="utf-8")


def _save_chinese_svg(fig: plt.Figure, path: Path, *, tight_layout: bool, bbox_inches: str | None) -> None:
    """?PDF ?PowerPoint ?SVG ?"""

    _warn_missing_zh_fonts_once()
    _apply_chinese_text(fig)
    _apply_chinese_axis_formatters(fig)
    zh_path = _chinese_svg_path(path)
    zh_rc_params = {
        "font.family": ZH_FONT_FAMILIES,
        "font.serif": ZH_FONT_FAMILIES,
        "font.sans-serif": ZH_FONT_FAMILIES,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    }
    with plt.rc_context(zh_rc_params):
        if tight_layout:
            try:
                fig.tight_layout(pad=0.45)
            except ValueError:
                pass
        fig.savefig(zh_path, format="svg", bbox_inches=bbox_inches or "tight", pad_inches=0.025)
    _enforce_svg_font_families(zh_path)


def _sync_manuscript_figure(path: Path) -> None:
    """若 path 是正式输出目录中正文引用的 PDF，则同步到论文插图目录。"""
    root = project_root()
    manuscript = root / "论文" / "manuscript"
    tex = manuscript / "manuscript.tex"
    if path.resolve().parent != (root / "figures").resolve() or not tex.is_file():
        return
    # 手工绘制的图即使在项目输出目录存在，也不由 Python 覆盖。
    if path.name in {"structural configuration.pdf", "OpenseesModeling.pdf", "ResilienceIndex.pdf"}:
        return
    references = re.findall(r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{figs/([^{}]+\.pdf)\}", tex.read_text(encoding="utf-8"))
    if path.name in references:
        destination = manuscript / "figs" / path.name
        destination.parent.mkdir(exist_ok=True)
        copy2(path, destination)


def _save(fig: plt.Figure, path: Path, *, tight_layout: bool = True, bbox_inches: str | None = None, sync_manuscript: bool = True) -> None:
    """保存 fig 到 path；tight_layout 控制自动布局，bbox_inches 控制裁边，sync_manuscript 控制论文同步。"""

    path = _strip_figure_number_prefix(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _polish_figure(fig)
    if tight_layout:
        fig.tight_layout(pad=0.45)
    try:
        fig.savefig(path, dpi=JOURNAL_DPI, bbox_inches=bbox_inches or "tight", pad_inches=0.025)
        if sync_manuscript:
            _sync_manuscript_figure(path)
        _save_chinese_svg(fig, path, tight_layout=tight_layout, bbox_inches=bbox_inches)
    except PermissionError:
        warnings.warn(f"{path}", RuntimeWarning, stacklevel=2)
    finally:
        plt.close(fig)


def _remove_legacy_generated_figures(out: Path) -> None:
    """ figures ?"""

    def _unlink_if_possible(path: Path) -> None:
        """"""

        if not path.exists():
            return
        try:
            path.unlink()
        except PermissionError:
            warnings.warn(f"{path}", RuntimeWarning, stacklevel=2)

    for name in LEGACY_FIGURE_NAMES:
        path = out / name
        _unlink_if_possible(path)
        zh_path = _chinese_svg_path(path)
        _unlink_if_possible(zh_path)
    for pattern in (
        "drift_profile_*.pdf",
        "14_drift_profile_*.pdf",
        "15_drift_profile_*.pdf",
        "18_drift_profile_*.pdf",
        "19_drift_profile_*.pdf",
        "20_drift_profile_*.pdf",
        "22_drift_profile_*.pdf",
        "24_drift_profile_*.pdf",
        "32_story_rotation_boxplots_*.pdf",
        "33_pra_rotation_boxplots_*.pdf",
        "*_irrep_*.pdf",
    ):
        for path in out.glob(pattern):
            _unlink_if_possible(path)
            zh_path = _chinese_svg_path(path)
            _unlink_if_possible(zh_path)


def _configured_systems(config: StudyConfig, values: pd.Series | list[str] | set[str]) -> list[str]:
    """?"""

    available = {str(value) for value in values}
    return [system for system in config.systems if system in available]


def _filter_configured_systems(frame: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """Doc."""

    if frame.empty or "system" not in frame.columns:
        return frame
    return frame[frame["system"].astype(str).isin(config.systems)].copy()


def _ensure_irreparable_ratio_column(frame: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """Doc."""

    if frame.empty or IRREPARABLE_RATIO_COLUMN in frame.columns:
        return frame
    frame = frame.copy()
    frame[IRREPARABLE_RATIO_COLUMN] = config.loss.irreparable_residual_drift_ratio
    return frame


def _configured_irreparable_ratios(config: StudyConfig, frame: pd.DataFrame) -> list[float]:
    """?"""

    frame = _ensure_irreparable_ratio_column(frame, config)
    if frame.empty or IRREPARABLE_RATIO_COLUMN not in frame.columns:
        return []
    available = frame[IRREPARABLE_RATIO_COLUMN].astype(float).dropna().unique()
    ratios = [
        float(ratio)
        for ratio in config.loss.irreparable_residual_drift_ratios
        if np.any(np.isclose(available, float(ratio)))
    ]
    if ratios:
        return ratios
    return sorted(float(value) for value in available)


def _filter_irreparable_ratio(frame: pd.DataFrame, config: StudyConfig, ratio: float) -> pd.DataFrame:
    """?"""

    frame = _ensure_irreparable_ratio_column(frame, config)
    if frame.empty or IRREPARABLE_RATIO_COLUMN not in frame.columns:
        return frame
    return frame[np.isclose(frame[IRREPARABLE_RATIO_COLUMN].astype(float), float(ratio))].copy()


def _safe_ratio_suffix(ratio: float) -> str:
    """Doc."""

    return f"{float(ratio):.3f}".replace(".", "p")


def _scenario_suffix(ratio: float, ratio_count: int) -> str:
    """Doc."""

    return "" if ratio_count <= 1 else f"_irrep_{_safe_ratio_suffix(ratio)}"


def _scenario_count(config: StudyConfig, ratios: list[float]) -> int:
    """?"""

    return max(len(ratios), len(config.loss.irreparable_residual_drift_ratios))


def _irreparable_ratio_label(ratio: float) -> str:
    """?"""

    return f"Irreparable RIDR limit = {float(ratio) * 100.0:.1f}%"


def _prepare_ida_data(ida: pd.DataFrame) -> pd.DataFrame:
    """ IDA ?"""

    required = {"system", "record", "IM_g", "max_pid", "collapse"}
    if ida.empty or not required.issubset(ida.columns):
        return pd.DataFrame(columns=list(required))
    return ida.dropna(subset=["system", "record", "IM_g", "max_pid"]).copy()


def _draw_ida_system(ax: plt.Axes, group: pd.DataFrame, system: str, show_label: bool = True) -> None:
    """ IDA ?"""

    color = _system_color(system)
    record_color = _lighten(color, 0.60)
    for _, record_group in group.groupby("record"):
        record_group = record_group.sort_values("IM_g")
        ax.plot(record_group["max_pid"] * 100.0, record_group["IM_g"], color=record_color, linewidth=0.45, alpha=0.58)
    # 细线保留各记录对的结果；粗线只统计未倒塌工况，没有样本的强度点留空。
    noncollapse = group.loc[group["collapse"].notna() & ~_bool_series(group["collapse"])]
    median = noncollapse.groupby("IM_g")["max_pid"].median().reindex(sorted(group["IM_g"].unique()))
    label = _system_label(system) if show_label else None
    ax.plot(
        median.to_numpy() * 100.0,
        median.index,
        marker=_system_marker(system),
        markersize=3.2,
        markeredgecolor=_darken(color, 0.45),
        markeredgewidth=0.35,
        linewidth=1.25,
        linestyle=_system_line_style(system),
        color=color,
        label=label,
    )


def _ida_x_axis_right_percent(ida: pd.DataFrame) -> float:
    """根据当前 IDA 数据自动确定横坐标右边界。

    倒塌后的极大位移点常代表动力失稳后的数值发散，不适合作为图幅范围依据。
    因此优先使用未倒塌工况的最大 PID，并留 10% 余量后取整。
    """

    if ida.empty or "max_pid" not in ida.columns:
        return 1.0
    values = pd.to_numeric(ida["max_pid"], errors="coerce") * 100.0
    values = values[np.isfinite(values) & (values >= 0.0)]
    if values.empty:
        return 1.0
    candidates = values
    if "collapse" in ida.columns:
        noncollapse_mask = ~_bool_series(ida.loc[values.index, "collapse"])
        noncollapse_values = values[noncollapse_mask.to_numpy(dtype=bool)]
        if not noncollapse_values.empty:
            candidates = noncollapse_values
    raw_right = max(float(candidates.max()) * 1.10, 1.0)
    if raw_right <= 2.0:
        step = 0.25
    elif raw_right <= 5.0:
        step = 0.5
    elif raw_right <= 10.0:
        step = 1.0
    elif raw_right <= 20.0:
        step = 2.0
    else:
        step = 5.0
    return float(np.ceil(raw_right / step) * step)


def _format_ida_axes(ax: plt.Axes, ida: pd.DataFrame) -> None:
    """ IDA ?"""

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
    ax.set_ylabel("Sa(T1) (g)")
    ax.set_xlim(0.0, _ida_x_axis_right_percent(ida))


def plot_ida(config: StudyConfig, ida: pd.DataFrame, out: Path) -> None:
    """ IDA ?"""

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
    """Doc."""

    if frame.empty or "annual_frequency" not in frame.columns:
        return np.array([], dtype=float)
    if config is not None:
        frame = _filter_configured_systems(frame, config)
    values = frame["annual_frequency"].astype(float).to_numpy()
    return values[np.isfinite(values) & (values > 0.0)]


def _shared_annual_frequency_limits(config: StudyConfig | None = None) -> tuple[float, float]:
    """Doc."""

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
    """?"""

    ax.set_yscale("log")
    ax.set_ylim(*_shared_annual_frequency_limits(config))
    ax.set_ylabel("Annual frequency of exceedance")


def _read_mdof_record_acceleration(record_base_path: str) -> tuple[float, np.ndarray]:
    """读取 MDOFModel 内置 FEMA P-695 地震动并返回其原始加速度序列。

    MDOFModel 的 FEMA 记录以无扩展名的基准路径保存；本函数复用其
    ``ReadRecord`` 接口转换为临时文本文件，随后返回时间步长和 g 单位加速度。
    """

    with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        delta_t, _ = mdof_read_record.ReadRecord(record_base_path, temporary_path.as_posix())
        acceleration_g = np.atleast_1d(np.loadtxt(temporary_path, dtype=float))
        return float(delta_t), acceleration_g
    finally:
        temporary_path.unlink(missing_ok=True)


def _mce_code_spectrum(config: StudyConfig, periods_s: np.ndarray) -> tuple[np.ndarray, float]:
    """计算当前场地条件下 5% 阻尼 MCE 规范反应谱及其特征周期。"""

    code = config.hazard_code
    mce_level = code.level_map.get("MCE")
    tg_s = Tg_CNcode(code.eq_group, code.site_class)
    alpha_max = alphaMax_CNcode(mce_level, code.seismic_design_level) if mce_level else None
    if tg_s is None or alpha_max is None:
        raise ValueError("无法根据当前配置计算 MCE 规范反应谱。")
    spectrum = np.asarray(
        [Alpha_CNcode(float(period), float(tg_s), float(alpha_max), float(code.damping_ratio)) for period in periods_s],
        dtype=float,
    )
    return spectrum, float(tg_s)


def _current_system_periods(config: StudyConfig) -> pd.DataFrame:
    """读取当前材料配置下各结构体系的一阶周期，供地震动调幅与谱图使用。"""

    path = project_root() / "results" / "model_periods.csv"
    if not path.exists():
        return pd.DataFrame(columns=["system", "T1_s"])
    periods = pd.read_csv(path)
    required_columns = {"system", "T1_s", "material_config_signature"}
    if not required_columns.issubset(periods.columns):
        return pd.DataFrame(columns=["system", "T1_s"])
    current = periods[
        (periods["system"].astype(str).isin(config.systems))
        & (periods["material_config_signature"].astype(str) == config.materials.signature)
    ]
    return current.loc[:, ["system", "T1_s"]].drop_duplicates(subset="system")


MCE_SPECTRUM_CACHE_SCHEMA = "mce_scaled_spectra_eqsig_v2"
MCE_SPECTRUM_DATA_COLUMNS = {
    "system", "record_pair", "record_component", "direction", "period_s", "sa_g",
    "scale_factor", "fundamental_period_s", "target_mce_sa_g",
}


def _mce_spectrum_cache_signature(
    config: StudyConfig,
    periods: pd.DataFrame,
    record_pairs: list[tuple[str, str]],
    spectrum_periods_s: np.ndarray,
) -> str:
    """生成地震动反应谱缓存的输入签名，避免关键参数变更后误复用旧数据。"""

    payload = {
        "schema": MCE_SPECTRUM_CACHE_SCHEMA,
        "systems": list(config.systems),
        "material_signature": config.materials.signature,
        "hazard_code": {
            "seismic_design_level": config.hazard_code.seismic_design_level,
            "eq_group": config.hazard_code.eq_group,
            "site_class": config.hazard_code.site_class,
            "damping_ratio": config.hazard_code.damping_ratio,
            "mce_level": config.hazard_code.level_map.get("MCE"),
        },
        "periods_s": {
            str(row.system): float(row.T1_s)
            for row in periods.sort_values("system").itertuples(index=False)
        },
        "record_pairs": [[str(path_x), str(path_y)] for path_x, path_y in record_pairs],
        "spectrum_periods_s": [float(value) for value in spectrum_periods_s],
        "mdofmodel_version": installed_package_version("MDOFModel"),
        "eqsig_version": installed_package_version("eqsig"),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_cached_mce_spectra(cache_path: Path, metadata_path: Path, signature: str, expected_rows: int) -> pd.DataFrame | None:
    """读取校验通过的反应谱缓存；缺失、损坏或输入不一致时返回 ``None``。"""

    if not cache_path.exists() or not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("schema") != MCE_SPECTRUM_CACHE_SCHEMA or metadata.get("signature") != signature:
            return None
        cached = pd.read_csv(cache_path)
    except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError):
        return None
    if not MCE_SPECTRUM_DATA_COLUMNS.issubset(cached.columns) or len(cached) != expected_rows:
        return None
    return cached


def _eqsig_response_spectrum_g(
    acceleration_g: np.ndarray,
    delta_t: float,
    periods_s: np.ndarray,
    damping_ratio: float,
) -> np.ndarray:
    """使用 eqsig 计算指定阻尼比下的伪谱加速度，输入和输出均采用 g 单位。"""

    signal = eqsig_single.AccSignal(np.asarray(acceleration_g, dtype=float), float(delta_t))
    signal.generate_response_spectrum(
        response_times=np.asarray(periods_s, dtype=float),
        xi=float(damping_ratio),
    )
    return np.asarray(signal.s_a, dtype=float)


def _calculate_mce_scaled_spectra(
    config: StudyConfig,
    periods: pd.DataFrame,
    record_pairs: list[tuple[str, str]],
    spectrum_periods_s: np.ndarray,
) -> pd.DataFrame:
    """使用 eqsig 计算 FEMA P-695 全部双向记录的 MCE 调幅反应谱数据。"""

    # 先只读取一次原始记录，随后用于各体系不同基本周期下的整段谱计算。
    record_cache: list[tuple[str, str, float, np.ndarray, float, np.ndarray]] = []
    for record_x, record_y in record_pairs:
        dt_x, accel_x = _read_mdof_record_acceleration(record_x)
        dt_y, accel_y = _read_mdof_record_acceleration(record_y)
        record_cache.append((record_x, record_y, dt_x, accel_x, dt_y, accel_y))

    code = config.hazard_code
    tg_s = Tg_CNcode(code.eq_group, code.site_class)
    alpha_max = alphaMax_CNcode(code.level_map["MCE"], code.seismic_design_level)
    if tg_s is None or alpha_max is None:
        raise ValueError("无法根据当前配置计算 MCE 规范反应谱。")

    rows: list[dict[str, float | str]] = []
    for system in config.systems:
        period_s = float(periods.loc[periods["system"].astype(str) == system, "T1_s"].iloc[0])
        target_sa_g = float(Alpha_CNcode(period_s, float(tg_s), float(alpha_max), code.damping_ratio))
        # 在同一次 eqsig 调用中包含基本周期和绘图网格，避免重复谱计算。
        response_periods_s = np.unique(np.append(spectrum_periods_s, period_s))
        for record_x, record_y, dt_x, accel_x, dt_y, accel_y in record_cache:
            response_x = _eqsig_response_spectrum_g(accel_x, dt_x, response_periods_s, code.damping_ratio)
            response_y = _eqsig_response_spectrum_g(accel_y, dt_y, response_periods_s, code.damping_ratio)
            seed_x = float(np.interp(period_s, response_periods_s, response_x))
            seed_y = float(np.interp(period_s, response_periods_s, response_y))
            seed_gm = float(np.sqrt(seed_x * seed_y)) if seed_x > 0.0 and seed_y > 0.0 else max(seed_x, seed_y, 1.0e-12)
            scale_factor = target_sa_g / seed_gm
            pair_name = f"{Path(record_x).name}+{Path(record_y).name}"
            for direction, record_path, response in (
                ("X", record_x, response_x),
                ("Y", record_y, response_y),
            ):
                spectrum = np.interp(spectrum_periods_s, response_periods_s, response) * scale_factor
                rows.extend(
                    {
                        "system": system,
                        "record_pair": pair_name,
                        "record_component": Path(record_path).name,
                        "direction": direction,
                        "period_s": float(value),
                        "sa_g": float(sa),
                        "scale_factor": float(scale_factor),
                        "fundamental_period_s": period_s,
                        "target_mce_sa_g": target_sa_g,
                    }
                    for value, sa in zip(spectrum_periods_s, spectrum, strict=True)
                )
    return pd.DataFrame(rows)

def _plot_mce_spectrum_data(
    config: StudyConfig,
    periods: pd.DataFrame,
    spectrum_periods_s: np.ndarray,
    code_spectrum_g: np.ndarray,
    spectrum_data: pd.DataFrame,
    out: Path,
) -> None:
    """基于已计算或已缓存的谱数据绘制 MCE 调幅地震动反应谱图。"""

    _style()
    # 地震动谱图按论文排版固定为 12 cm x 10 cm。
    figure_width_cm = 12.0
    figure_height_cm = 10.0
    # 本图单独放大字体，便于在论文版面中直接阅读。
    figure_font_size = DEFAULT_FONT_SIZE_PT + 4
    fig, axes = plt.subplots(
        len(config.systems),
        1,
        figsize=(figure_width_cm * CM_TO_INCH, figure_height_cm * CM_TO_INCH),
        sharex=True,
        squeeze=False,
    )

    for axis, system in zip(axes[:, 0], config.systems, strict=True):
        period_s = float(periods.loc[periods["system"].astype(str) == system, "T1_s"].iloc[0])
        system_data = spectrum_data[spectrum_data["system"].astype(str) == system]
        target_sa_g = float(system_data["target_mce_sa_g"].iloc[0])
        record_color = _lighten(_system_color(system), 0.60)
        scaled_spectra: list[np.ndarray] = []
        component_groups = system_data.groupby(["record_pair", "record_component", "direction"], sort=False)
        for group_index, (_, component_data) in enumerate(component_groups):
            component_data = component_data.sort_values("period_s")
            spectrum = component_data["sa_g"].to_numpy(dtype=float)
            scaled_spectra.append(spectrum)
            axis.plot(
                component_data["period_s"],
                spectrum,
                color=record_color,
                linewidth=0.45,
                alpha=0.65,
                label="Scaled record components" if group_index == 0 else "_nolegend_",
                zorder=1,
            )
        median_spectrum = np.median(np.vstack(scaled_spectra), axis=0)
        axis.plot(spectrum_periods_s, median_spectrum, color=BASE_COLORS["rose"], linewidth=1.25, label="Median scaled spectrum", zorder=3)
        axis.plot(spectrum_periods_s, code_spectrum_g, color=BASE_COLORS["gold"], linewidth=1.35, label="CN code MCE spectrum", zorder=4)
        axis.axvline(period_s, color=BASE_COLORS["purple"], linestyle="--", linewidth=0.9, label="Fundamental period", zorder=2)
        axis.scatter([period_s], [target_sa_g], color=BASE_COLORS["purple"], edgecolor=AXIS_COLOR, linewidth=0.35, s=22, zorder=5)
        axis.set_xlim(float(spectrum_periods_s.min()), float(spectrum_periods_s.max()))
        axis.set_ylim(bottom=0.0)
        axis.tick_params(axis="both", labelsize=figure_font_size)
        axis.text(0.02, 0.94, _system_label(system), transform=axis.transAxes, va="top", ha="left", fontsize=figure_font_size)
        axis.legend(loc="upper right", ncol=1, fontsize=figure_font_size, handlelength=1.2, labelspacing=0.18)

    # 两个子图共用纵坐标标题，放在整幅图的垂直中部以减少重复文字。
    fig.supylabel("Spectral acceleration, Sa (g)", x=0.035, fontsize=figure_font_size)
    axes[-1, 0].set_xlabel("Period (s)", fontsize=figure_font_size)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.10, top=0.98, hspace=0.20)
    _save(fig, out / "ground_motion_spectra_mce.pdf", tight_layout=False)


def plot_mce_scaled_ground_motion_spectra(config: StudyConfig, out: Path) -> None:
    """绘制全部 IDA 地震波按各体系 MCE 基本周期谱值调幅后的反应谱。

    首先校验 ``results`` 中的反应谱缓存。缓存签名覆盖模型周期、材料、规范参数、
    FEMA P-695 记录对、MDOFModel 版本和谱网格；输入不变时直接绘图，输入变化时
    自动重算并更新缓存，从而避免每次执行主程序都重复进行反应谱积分。
    """

    source = config.ida_ground_motion_source.strip().lower()
    if source not in {"fema_p695", "fema_p695_default", "mdofmodel_default"}:
        warnings.warn("当前谱图仅支持 MDOFModel 内置 FEMA P-695 双向记录。", RuntimeWarning, stacklevel=2)
        return

    periods = _current_system_periods(config)
    if set(periods["system"].astype(str)) != set(config.systems):
        warnings.warn("缺少当前模型周期结果，跳过 MCE 调幅地震动谱图。", RuntimeWarning, stacklevel=2)
        return

    record_pairs = mdof_ida_2d.load_fema_records(bidir=True)
    if config.ida_max_records is not None:
        record_pairs = record_pairs[: config.ida_max_records]
    if not record_pairs:
        return

    spectrum_periods_s = np.geomspace(0.02, 5.0, 121)
    code_spectrum_g, _ = _mce_code_spectrum(config, spectrum_periods_s)
    cache_path = project_root() / "results" / "mce_scaled_ground_motion_spectra.csv"
    metadata_path = project_root() / "results" / "mce_scaled_ground_motion_spectra_cache.json"
    expected_rows = len(config.systems) * len(record_pairs) * 2 * len(spectrum_periods_s)
    signature = _mce_spectrum_cache_signature(config, periods, record_pairs, spectrum_periods_s)
    spectrum_data = _load_cached_mce_spectra(cache_path, metadata_path, signature, expected_rows)

    if spectrum_data is None:
        print("[plot] MCE 调幅反应谱：缓存未命中，开始计算。", flush=True)
        spectrum_data = _calculate_mce_scaled_spectra(config, periods, record_pairs, spectrum_periods_s)
        spectrum_data.to_csv(cache_path, index=False, encoding="utf-8-sig")
        metadata_path.write_text(
            json.dumps(
                {"schema": MCE_SPECTRUM_CACHE_SCHEMA, "signature": signature},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        print("[plot] MCE 调幅反应谱：复用缓存。", flush=True)

    _plot_mce_spectrum_data(config, periods, spectrum_periods_s, code_spectrum_g, spectrum_data, out)

def plot_hazard(config: StudyConfig, out: Path) -> None:
    """?"""

    curve_path = project_root() / "results" / "hazard_curve.csv"
    anchors_path = project_root() / "results" / "hazard_anchors.csv"
    targets_path = project_root() / "results" / "loss_intensity_targets.csv"
    if not curve_path.exists():
        return
    curve = pd.read_csv(curve_path)
    anchors = pd.read_csv(anchors_path)
    targets = pd.read_csv(targets_path) if targets_path.exists() else pd.DataFrame()
    curve = _filter_configured_systems(curve, config)
    anchors = _filter_configured_systems(anchors, config)
    targets = _filter_configured_systems(targets, config) if not targets.empty else targets
    _style()
    fig, ax = _subplots()
    loss_marker_used = False
    if "system" in curve.columns:
        systems = _configured_systems(config, curve["system"])
        for system in systems:
            system_curve = curve[curve["system"].astype(str) == system].sort_values("sa_g")
            system_anchors = anchors[anchors["system"].astype(str) == system] if "system" in anchors.columns else anchors
            system_targets = targets[targets["system"].astype(str) == system] if not targets.empty and "system" in targets.columns else pd.DataFrame()
            color = _system_color(system)
            ax.loglog(
                system_curve["sa_g"],
                system_curve["annual_frequency"],
                color=color,
                linestyle=_system_line_style(system),
                linewidth=1.35,
                label=_system_label(system),
            )
            ax.scatter(
                system_anchors["sa_g"],
                system_anchors["annual_frequency"],
                color=color,
                edgecolor=_darken(color, 0.45),
                linewidth=0.35,
                s=20,
                zorder=3,
            )
            if not system_targets.empty and {"target_sa_g", "annual_frequency"}.issubset(system_targets.columns):
                ax.scatter(
                    system_targets["target_sa_g"],
                    system_targets["annual_frequency"],
                    facecolors="none",
                    edgecolors=color,
                    linewidth=0.75,
                    s=18,
                    marker="o",
                    zorder=4,
                    label="Individual intensity levels" if not loss_marker_used else "_nolegend_",
                )
                loss_marker_used = True
        ax.legend(loc="best")
    else:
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
        if not targets.empty and {"target_sa_g", "annual_frequency"}.issubset(targets.columns):
            ax.scatter(
                targets["target_sa_g"],
                targets["annual_frequency"],
                facecolors="none",
                edgecolors=_darken(BASE_COLORS["green"], 0.45),
                linewidth=0.75,
                s=18,
                marker="o",
                zorder=4,
                label="Individual intensity levels",
            )
    ax.set_xlabel("Sa(T1) (g)")
    ax.set_xlim(right=float(config.loss_intensity_grid.max_sa_g))
    _format_annual_frequency_axis(ax, config)
    _save(fig, out / "13_hazard_curve.pdf")


def _bar_axis_position(sa: float, im_values: list[float]) -> float:
    """?Sa ?"""

    values = np.asarray(im_values, dtype=float)
    positions = np.arange(len(values), dtype=float)
    if len(values) < 2:
        return float(positions[0]) if len(values) else 0.0
    if values[0] > values[-1]:
        return float((len(values) - 1) - _bar_axis_position(sa, list(values[::-1])))
    if sa <= values[0]:
        slope = (positions[1] - positions[0]) / (values[1] - values[0])
        return float(positions[0] + (sa - values[0]) * slope)
    if sa >= values[-1]:
        slope = (positions[-1] - positions[-2]) / (values[-1] - values[-2])
        return float(positions[-1] + (sa - values[-1]) * slope)
    return float(np.interp(sa, values, positions))


def _loss_x_values(base: pd.DataFrame) -> tuple[str, list[float], list[str]]:
    """?
    ?    ``annual_frequency``  Sa/IM ?    """

    if "annual_frequency" in base.columns and base["annual_frequency"].notna().any():
        frequencies = sorted(base["annual_frequency"].astype(float).unique(), reverse=True)
        labels = [f"{1.0 / value:.0f}" if value > 0.0 else "" for value in frequencies]
        return "annual_frequency", frequencies, labels
    im_values = sorted(base["IM_g"].astype(float).unique())
    labels = [f"{value:.2g}" for value in im_values]
    return "IM_g", im_values, labels


def _grouped_bar_layout(system_count: int) -> tuple[float, np.ndarray]:
    """Doc."""

    if system_count <= 1:
        return 0.48, np.array([0.0])
    width = 0.30 if system_count == 2 else 0.24
    spacing = width * 1.12
    offsets = (np.arange(system_count, dtype=float) - (system_count - 1) / 2.0) * spacing
    return width, offsets


def _add_return_period_lines(
    ax: plt.Axes,
    x_values: list[float],
    config: StudyConfig | None = None,
    x_column: str = "IM_g",
) -> None:
    """Doc."""

    anchors_path = project_root() / "results" / "hazard_anchors.csv"
    if not anchors_path.exists() or not x_values:
        return
    anchors = pd.read_csv(anchors_path)
    if not {"sa_g", "annual_frequency"}.issubset(anchors.columns):
        return
    if config is not None:
        anchors = _filter_configured_systems(anchors, config)
    if x_column == "annual_frequency":
        anchors = anchors.sort_values("annual_frequency").drop_duplicates("annual_frequency")
    y_top = ax.get_ylim()[1]
    for _, row in anchors.sort_values("sa_g").iterrows():
        annual_frequency = float(row["annual_frequency"])
        if annual_frequency <= 0.0:
            continue
        target_value = float(row["annual_frequency"]) if x_column == "annual_frequency" else float(row["sa_g"])
        x_pos = _bar_axis_position(target_value, x_values)
        label = f"{int(round(1.0 / annual_frequency))}-year"
        color = "#777777"
        if x_column != "annual_frequency" and "system" in row.index:
            system = str(row["system"])
            label = f"{_short_system_label(system)} {label}"
            color = _darken(_system_color(system), 0.35)
        ax.axvline(x_pos, color=color, linestyle=(0, (3, 3)), linewidth=0.75, alpha=0.70, zorder=0)
        ax.text(
            x_pos,
            0.98,
            label,
            rotation=90,
            ha="center",
            va="top",
            fontsize=DEFAULT_FONT_SIZE_PT,
            color=color,
            transform=ax.get_xaxis_transform(),
            clip_on=True,
        )
    ax.set_ylim(0.0, y_top)


def _lognormal_probability(sa_values: np.ndarray, median: float, logstd: float) -> np.ndarray:
    """Doc."""

    safe_sa = np.maximum(np.asarray(sa_values, dtype=float), 1.0e-12)
    if median <= 0.0 or logstd <= 0.0:
        return np.zeros_like(safe_sa)
    return norm.cdf((np.log(safe_sa) - np.log(float(median))) / float(logstd))


def _fit_lognormal_probability(im_values: np.ndarray, event_counts: np.ndarray, sample_counts: np.ndarray) -> tuple[float, float] | None:
    """Doc."""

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
    """?CSV ?"""

    if values.dtype == bool:
        return values
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _current_ida_rows_for_fragility(config: StudyConfig, ida: pd.DataFrame, system: str) -> pd.DataFrame:
    """筛选与当前模型、分析步长和材料配置一致的 IDA 行。"""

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
    if "material_config_signature" in system_ida.columns:
        system_ida = system_ida[
            system_ida["material_config_signature"].astype(str) == config.materials.signature
        ]
    else:
        system_ida = system_ida.iloc[0:0]
    return system_ida


def _angle_limit_state_values(config: StudyConfig) -> list[float]:
    """Doc."""

    return [float(value) for value in custom_angle_limit_states(config) if np.isfinite(float(value))]


def _rotation_limit_state_values(config: StudyConfig, system: str) -> list[float]:
    """?"""

    if system == "mrf" and config.model_variant == "imk":
        return [float(value) for value in mrf_imk_direct_rotation_limit_state_summary(config)]
    return _angle_limit_state_values(config)


def _draw_angle_limit_state_lines(
    ax: plt.Axes,
    limit_states: list[float],
    *,
    show_values_in_legend: bool = True,
) -> list[Line2D]:
    """绘制 DS1--DS3 转角阈值线，并返回对应的图例句柄。"""

    colors = [BASE_COLORS["rose"], BASE_COLORS["purple"], BASE_COLORS["blue"]]
    linestyles = [":", "--", "-."]
    handles: list[Line2D] = []
    for index, value in enumerate(limit_states, start=1):
        color = colors[(index - 1) % len(colors)]
        linestyle = linestyles[(index - 1) % len(linestyles)]
        ax.axhline(value, color=color, linestyle=linestyle, linewidth=0.85, alpha=0.92)
        label = f"DS{index}: {value:.3f} rad" if show_values_in_legend else f"DS{index}"
        handles.append(Line2D([], [], color=color, linestyle=linestyle, linewidth=0.85, label=label))
    return handles

def _rotation_boxplot_axes(count: int) -> tuple[plt.Figure, np.ndarray]:
    """Doc."""

    if count <= 1:
        rows, cols = 1, 1
    elif count <= 4:
        rows, cols = 2, 2
    elif count <= 6:
        rows, cols = 2, 3
    else:
        rows, cols = 2, 4
    fig_size = COMPONENT_FIGURE_SIZE_IN if count > 4 else WIDE_FIGURE_SIZE_IN
    fig, axes = plt.subplots(rows, cols, figsize=fig_size, sharex=True, sharey=True)
    return fig, np.atleast_1d(axes).ravel()


def _format_rotation_boxplot_axis(
    ax: plt.Axes,
    im_values: list[float],
    title: str,
    *,
    show_xticks: bool,
    label_every_other: bool = False,
) -> None:
    """?"""

    ax.set_title(title, fontsize=ROTATION_BOXPLOT_FONT_SIZE_PT)
    ax.set_xlim(-0.6, max(len(im_values) - 0.4, 0.6))
    ax.set_xticks(np.arange(len(im_values), dtype=float))
    labels = [f"{value:.2f}".rstrip("0").rstrip(".") for value in im_values]
    if label_every_other:
        labels = [label if index % 2 == 0 else "" for index, label in enumerate(labels)]
    # Sa 离散点较多时斜排容易互相压住，统一竖排保证 SC angle PRA 图也清晰。
    ax.set_xticklabels(labels if show_xticks else [], rotation=90, ha="center", fontsize=ROTATION_BOXPLOT_FONT_SIZE_PT)
    ax.tick_params(axis="both", labelsize=ROTATION_BOXPLOT_FONT_SIZE_PT)


def _draw_rotation_boxes(ax: plt.Axes, grouped: pd.core.groupby.DataFrameGroupBy, column: str, im_values: list[float], color: str) -> float:
    """?EDP ?Sa ?"""

    data: list[np.ndarray] = []
    positions: list[int] = []
    data_max = 0.0
    for position, im_value in enumerate(im_values):
        if im_value not in grouped.groups:
            continue
        values = pd.to_numeric(grouped.get_group(im_value)[column], errors="coerce").abs().dropna().to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        data.append(values)
        positions.append(position)
        data_max = max(data_max, float(np.max(values)))
    if data:
        ax.boxplot(
            data,
            positions=positions,
            widths=0.52,
            patch_artist=True,
            boxprops={"facecolor": _lighten(color, 0.55), "edgecolor": _darken(color, 0.35), "linewidth": 0.55},
            medianprops={"color": _darken(color, 0.55), "linewidth": 0.9},
            whiskerprops={"color": _darken(color, 0.35), "linewidth": 0.55},
            capprops={"color": _darken(color, 0.35), "linewidth": 0.55},
            flierprops={
                "marker": "o",
                "markerfacecolor": _lighten(color, 0.25),
                "markeredgecolor": _darken(color, 0.30),
                "markersize": 1.6,
                "markeredgewidth": 0.25,
                "alpha": 0.55,
            },
        )
    return data_max


def _rotation_boxplot_sample_values(frame: pd.DataFrame, panels: list[tuple[str, str]]) -> np.ndarray:
    """Doc."""

    samples: list[np.ndarray] = []
    for _, column in panels:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").abs().dropna().to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            samples.append(values)
    if not samples:
        return np.asarray([], dtype=float)
    return np.concatenate(samples)


def _rotation_boxplot_y_max(frame: pd.DataFrame, panels: list[tuple[str, str]], limit_states: list[float]) -> float:
    """ 98% ?"""

    values = _rotation_boxplot_sample_values(frame, panels)
    limit_floor = max([*limit_states, 1.0e-6]) * 1.20
    if values.size == 0:
        return limit_floor

    data_max = float(np.max(values))
    quantile_value = float(np.quantile(values, 0.98))
    full_y_max = max(data_max, limit_floor) * 1.08
    compact_y_max = max(quantile_value * 1.15, limit_floor)

    if quantile_value > 0.0 and data_max > quantile_value * 1.30 and compact_y_max < full_y_max * 0.95:
        return compact_y_max
    return full_y_max


def _story_rotation_boxplot_data(config: StudyConfig, system_ida: pd.DataFrame) -> list[tuple[str, str]]:
    """Doc."""

    panels: list[tuple[str, str]] = []
    for story in range(1, config.num_stories + 1):
        column = f"angle_rotation_story_{story}"
        if column not in system_ida.columns:
            continue
        values = pd.to_numeric(system_ida[column], errors="coerce")
        if values.notna().any() and np.nanmax(np.abs(values.to_numpy(dtype=float))) > 0.0:
            panels.append((f"Story {story}", column))
    return panels


def _pra_rotation_boxplot_data(config: StudyConfig, system: str, system_ida: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Doc."""

    frame = system_ida.copy()
    panels: list[tuple[str, str]] = []
    for edp_type in _rotation_edp_types_for_system(config, system):
        story_columns = [
            f"angle_rotation_{str(edp_type).lower()}_story_{story}"
            for story in range(1, config.num_stories + 1)
            if f"angle_rotation_{str(edp_type).lower()}_story_{story}" in frame.columns
        ]
        if not story_columns:
            continue
        output_column = f"rotation_{str(edp_type).lower()}_max_story"
        values = frame[story_columns].apply(pd.to_numeric, errors="coerce").abs()
        frame[output_column] = values.max(axis=1, skipna=True)
        if frame[output_column].notna().any() and float(frame[output_column].max()) > 0.0:
            panels.append((str(edp_type), output_column))
    return frame, panels


def _plot_rotation_boxplot_panels(
    config: StudyConfig,
    system: str,
    frame: pd.DataFrame,
    panels: list[tuple[str, str]],
    out: Path,
    filename: str,
    title_suffix: str,
) -> None:
    """Doc."""

    if frame.empty or not panels:
        return
    im_values = sorted(float(value) for value in frame["IM_g"].dropna().astype(float).unique())
    if not im_values:
        return

    _style()
    color = _system_color(system)
    common_limit_states = _rotation_limit_state_values(config, system)
    # 普通 MRF 的外跨与中跨梁端采用不同钢材和 IMK 参数，必须按 PRA
    # 分别绘制阈值；其他体系仍使用统一的角钢节点损伤阈值。
    if system == "mrf" and config.model_variant == "imk":
        limit_states_by_panel = {
            edp_type: [float(value) for value in values]
            for edp_type, values in mrf_imk_direct_rotation_limit_states_by_edp(config).items()
        }
    else:
        limit_states_by_panel = {
            panel_title: common_limit_states
            for panel_title, _ in panels
        }
    all_limit_states = [
        value
        for panel_title, _ in panels
        for value in limit_states_by_panel.get(panel_title, common_limit_states)
    ]
    fig, axes = _rotation_boxplot_axes(len(panels))
    grouped = frame.groupby("IM_g")
    legend_handles: list[Line2D] = []
    cols = int(round(len(axes) / max(int(np.ceil(len(axes) / 4)), 1))) if len(axes) > 4 else min(len(axes), 2)
    for panel_index, (ax, (panel_title, column)) in enumerate(zip(axes, panels)):
        _draw_rotation_boxes(ax, grouped, column, im_values, color)
        panel_limit_states = limit_states_by_panel.get(panel_title, common_limit_states)
        legend_handles = _draw_angle_limit_state_lines(
            ax,
            panel_limit_states,
            show_values_in_legend=not (system == "mrf" and config.model_variant == "imk"),
        )
        show_xticks = len(panels) <= 4 or panel_index >= len(axes) - max(cols, 1)
        label_every_other = title_suffix == "PRA rotation demand" and system == "mrf"
        _format_rotation_boxplot_axis(
            ax,
            im_values,
            panel_title,
            show_xticks=show_xticks,
            label_every_other=label_every_other,
        )

        if title_suffix == "PRA rotation demand":
            ax.set_gid("pra-boxplot")
            # (a) 的四列和 (b) 的两列各自共用底部横坐标标题。
            if ax.get_subplotspec().is_last_row():
                ax.set_xlabel(r"$S_a(T_1)$ (g)", fontsize=ROTATION_BOXPLOT_FONT_SIZE_PT)

    for ax in axes[len(panels) :]:
        ax.set_visible(False)

    y_max = _rotation_boxplot_y_max(frame, panels, all_limit_states)
    for ax in axes[: len(panels)]:
        ax.set_ylim(0.0, y_max)

    left_margin = 0.08
    right_margin = 0.82 if legend_handles else 0.99
    plot_center_x = (left_margin + right_margin) * 0.5
    if title_suffix == "PRA rotation demand" and system == "mrf":
        title = "IMK connection rotation demands for MRF"
    elif title_suffix == "PRA rotation demand" and system == "model_SC_angle_mrf":
        title = "Replaceable fuse angle connection rotation demands"
    else:
        title = f"{_system_label(system)} {title_suffix}"
    fig.suptitle(title, fontsize=ROTATION_BOXPLOT_FONT_SIZE_PT, x=plot_center_x, y=0.98)
    bottom_margin = 0.205 if title_suffix == "PRA rotation demand" else 0.16
    xlabel_y = 0.052 if title_suffix == "PRA rotation demand" else 0.045
    if title_suffix != "PRA rotation demand":
        fig.text(plot_center_x, xlabel_y, "Sa(T1) (g)", ha="center", va="center", fontsize=ROTATION_BOXPLOT_FONT_SIZE_PT)
    fig.text(0.012, 0.52, "Peak rotation (rad)", ha="center", va="center", rotation="vertical", fontsize=ROTATION_BOXPLOT_FONT_SIZE_PT)
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper left",
            bbox_to_anchor=(0.845, 0.55),
            ncol=1,
            frameon=title_suffix == "PRA rotation demand",
            edgecolor=AXIS_COLOR,
            fancybox=False,
            fontsize=ROTATION_BOXPLOT_FONT_SIZE_PT,
            handlelength=1.25,
            handletextpad=0.35,
            labelspacing=0.20,
            borderaxespad=0.0,
        )
    fig.subplots_adjust(left=left_margin, right=right_margin, bottom=bottom_margin, top=0.86, wspace=0.16, hspace=0.34)
    _save(fig, out / filename, tight_layout=False, bbox_inches="tight")


def plot_node_rotation_boxplots(config: StudyConfig, ida: pd.DataFrame, out: Path) -> None:
    """Doc."""

    if ida.empty or "system" not in ida.columns or "IM_g" not in ida.columns:
        return
    ida = _filter_configured_systems(ida, config)
    for system in _configured_systems(config, ida["system"]):
        system_ida = _current_ida_rows_for_fragility(config, ida, system)
        if system_ida.empty:
            continue

        story_panels = _story_rotation_boxplot_data(config, system_ida)
        _plot_rotation_boxplot_panels(
            config,
            system,
            system_ida,
            story_panels,
            out,
            f"32_story_rotation_boxplots_{system}.pdf",
            "story rotation demand",
        )

        pra_frame, pra_panels = _pra_rotation_boxplot_data(config, system, system_ida)
        _plot_rotation_boxplot_panels(
            config,
            system,
            pra_frame,
            pra_panels,
            out,
            f"33_pra_rotation_boxplots_{system}.pdf",
            "PRA rotation demand",
        )


def _load_or_fit_collapse_fragility(config: StudyConfig, out: Path) -> pd.DataFrame:
    """Doc."""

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
    """?CDF ?"""

    columns = ["system", IRREPARABLE_RATIO_COLUMN, "median_g", "logstd", "source"]
    base = loss[loss["angle_cost_factor"] == 1.0]
    if "angle_time_factor" in base.columns:
        base = base[base["angle_time_factor"] == 1.0]
    base = _ensure_irreparable_ratio_column(base, config)
    base = _filter_configured_systems(base, config)
    rows = []
    for ratio in _configured_irreparable_ratios(config, base):
        ratio_base = _filter_irreparable_ratio(base, config, ratio)
        for system in _configured_systems(config, ratio_base["system"]):
            group = ratio_base[ratio_base["system"].astype(str) == system]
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
                    IRREPARABLE_RATIO_COLUMN: float(ratio),
                    "median_g": fit[0],
                    "logstd": fit[1],
                    "source": "loss_results.irreparable",
                }
            )
    params = pd.DataFrame(rows, columns=columns)
    if not params.empty:
        path = project_root() / "results" / "irreparable_fragility_params.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                existing = pd.read_csv(path)
            except Exception:
                existing = pd.DataFrame(columns=columns)
            if set(columns).issubset(existing.columns):
                valid_ratios = {round(float(ratio), 8) for ratio in config.loss.irreparable_residual_drift_ratios}
                new_keys = {
                    (str(row.system), round(float(getattr(row, IRREPARABLE_RATIO_COLUMN)), 8))
                    for row in params.itertuples(index=False)
                }
                existing = existing[
                    existing["system"].astype(str).isin(config.systems)
                    & existing[IRREPARABLE_RATIO_COLUMN].astype(float).round(8).isin(valid_ratios)
                ].copy()
                keep = [
                    (str(row.system), round(float(getattr(row, IRREPARABLE_RATIO_COLUMN)), 8)) not in new_keys
                    for row in existing.itertuples(index=False)
                ]
                params = pd.concat([existing.loc[keep, columns], params], ignore_index=True)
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
    x_column: str = "IM_g",
) -> tuple[plt.Axes, list[Line2D]]:
    """Doc."""

    probability_ax = ax.twinx()
    probability_ax.set_ylabel("Probability")
    probability_ax.set_ylim(0.0, 1.02)
    probability_ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    probability_ax.tick_params(axis="y", direction="in")

    if not im_values:
        return probability_ax, []

    collapse_params = _load_or_fit_collapse_fragility(config, out)
    irreparable_params = _fit_irreparable_fragility(config, loss, out)
    has_collapse_curve = False
    has_irreparable_curve = False

    for system in systems:
        color = _darken(_system_color(system), 0.35)
        if x_column == "annual_frequency" and {"annual_frequency", "target_sa_g"}.issubset(loss.columns):
            system_points = (
                loss[loss["system"].astype(str) == system]
                .groupby("annual_frequency", as_index=False)["target_sa_g"]
                .mean()
            )
            system_points = system_points[system_points["annual_frequency"].astype(float).isin([float(v) for v in im_values])]
            system_points = system_points.sort_values("annual_frequency", ascending=False)
            sa_grid = system_points["target_sa_g"].to_numpy(dtype=float)
            x_grid = [_bar_axis_position(float(value), im_values) for value in system_points["annual_frequency"].to_numpy(dtype=float)]
        else:
            min_sa = max(0.01, min(im_values) * 0.60)
            max_sa = max(im_values) * 1.08
            sa_grid = np.linspace(min_sa, max_sa, 240)
            x_grid = [_bar_axis_position(sa, im_values) for sa in sa_grid]
        if len(sa_grid) == 0:
            continue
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
        if IRREPARABLE_RATIO_COLUMN in irreparable_row.columns and IRREPARABLE_RATIO_COLUMN in loss.columns:
            ratio = float(loss[IRREPARABLE_RATIO_COLUMN].astype(float).iloc[0])
            irreparable_row = irreparable_row[
                np.isclose(irreparable_row[IRREPARABLE_RATIO_COLUMN].astype(float), ratio)
            ]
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


def _plot_collapse_irreparable_probability(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    x_values: list[float],
    x_column: str,
    x_labels: list[str],
    out: Path,
    file_suffix: str = "",
    irreparable_ratio: float | None = None,
) -> None:
    """Doc."""

    if not x_values:
        return
    collapse_params = _load_or_fit_collapse_fragility(config, out)
    irreparable_params = _fit_irreparable_fragility(config, base, out)
    _style()
    fig, ax = _subplots()
    x_positions = np.arange(len(x_values), dtype=float)
    has_line = False
    for system in systems:
        system_color = _system_color(system)
        if x_column == "annual_frequency" and {"annual_frequency", "target_sa_g"}.issubset(base.columns):
            system_points = (
                base[base["system"].astype(str) == system]
                .groupby("annual_frequency", as_index=False)["target_sa_g"]
                .mean()
                .set_index("annual_frequency")
            )
            sa_values = np.asarray(
                [float(system_points.loc[value, "target_sa_g"]) if value in system_points.index else np.nan for value in x_values],
                dtype=float,
            )
        else:
            sa_values = np.asarray(x_values, dtype=float)

        collapse_row = collapse_params[collapse_params["system"].astype(str) == system]
        if not collapse_row.empty:
            collapse_probability = _lognormal_probability(
                sa_values,
                float(collapse_row.iloc[0]["median_g"]),
                float(collapse_row.iloc[0]["logstd"]),
            )
            ax.plot(
                x_positions,
                collapse_probability,
                color=system_color,
                linestyle="-",
                marker=_system_marker(system),
                linewidth=1.15,
                markersize=3.2,
                label=f"{_short_system_label(system)} collapse",
            )
            has_line = True

        irreparable_row = irreparable_params[irreparable_params["system"].astype(str) == system]
        if IRREPARABLE_RATIO_COLUMN in irreparable_row.columns and irreparable_ratio is not None:
            irreparable_row = irreparable_row[
                np.isclose(irreparable_row[IRREPARABLE_RATIO_COLUMN].astype(float), float(irreparable_ratio))
            ]
        if not irreparable_row.empty:
            irreparable_probability = _lognormal_probability(
                sa_values,
                float(irreparable_row.iloc[0]["median_g"]),
                float(irreparable_row.iloc[0]["logstd"]),
            )
            ax.plot(
                x_positions,
                irreparable_probability,
                color=system_color,
                linestyle="--",
                marker=_system_marker(system),
                linewidth=1.15,
                markersize=3.2,
                label=f"{_short_system_label(system)} irreparable",
            )
            has_line = True
    if not has_line:
        plt.close(fig)
        return
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=90, ha="center")
    ax.set_xlabel("Return period (years)" if x_column == "annual_frequency" else "Sa(T1) (g)")
    ax.set_ylabel("Probability")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    _add_return_period_lines(ax, x_values, config, x_column=x_column)
    ax.legend(loc="best", frameon=False)
    _save(fig, out / f"16_collapse_irreparable_probability{file_suffix}.pdf")


def _external_legend(ax: plt.Axes, handles: list, *, anchor_x: float = 1.16) -> None:
    """Doc."""

    ax.legend(
        handles=handles,
        frameon=False,
        ncol=1,
        loc="upper left",
        bbox_to_anchor=(anchor_x, 1.0),
        fontsize=DEFAULT_FONT_SIZE_PT,
        handlelength=1.2,
        handletextpad=0.35,
        labelspacing=0.22,
        borderaxespad=0.0,
    )


def _component_label(component_id: str) -> str:
    """把 pelicun 构件 ID 转成图中使用的短标签。"""

    text = str(component_id)
    pra_match = re.search(r"(PRA[1-8])", text)
    if pra_match:
        return pra_match.group(1)
    if text.startswith("CUSTOM.REPLACEABLE_ANGLE."):
        return text.replace("CUSTOM.REPLACEABLE_ANGLE.", "Angle ")
    if text == "CUSTOM.REPLACEABLE_ANGLE":
        return "Angle hinge"
    return text


def _design_level_targets(
    config: StudyConfig,
    im_values: list[float],
    system: str | None = None,
    x_column: str = "IM_g",
) -> list[dict[str, float | str]]:
    """?IM ?"""

    anchors_path = project_root() / "results" / "hazard_anchors.csv"
    if not anchors_path.exists() or not im_values:
        return []
    anchors = pd.read_csv(anchors_path)
    required = {"level", "sa_g", "annual_frequency"}
    if not required.issubset(anchors.columns):
        return []
    if system is not None and "system" in anchors.columns:
        anchors = anchors[anchors["system"].astype(str) == str(system)].copy()
    elif "system" in anchors.columns and config.systems:
        anchors = anchors[anchors["system"].astype(str) == str(config.systems[0])].copy()
    if anchors.empty:
        return []

    im_array = np.asarray(im_values, dtype=float)
    targets: list[dict[str, float | str]] = []
    anchors_by_level = {str(row.level): row for row in anchors.itertuples(index=False)}
    ordered_levels = [level for level in config.levels if level in anchors_by_level]
    for level in ordered_levels:
        row = anchors_by_level[level]
        target_sa = float(row.sa_g)
        annual_frequency = float(row.annual_frequency)
        selected_value = annual_frequency if x_column == "annual_frequency" else target_sa
        selected_im = float(im_array[np.argmin(np.abs(im_array - selected_value))])
        return_period = int(round(1.0 / annual_frequency)) if annual_frequency > 0.0 else 0
        targets.append(
            {
                "level": level,
                "target_sa_g": target_sa,
                "selected_im_g": selected_im,
                "selected_annual_frequency": selected_im if x_column == "annual_frequency" else annual_frequency,
                "return_period_year": return_period,
            }
        )
    return targets


def _extra_return_period_targets(
    im_values: list[float],
    selected_ims: set[float],
    system: str | None = None,
    x_column: str = "IM_g",
) -> list[dict[str, float | str]]:
    """按指定重现期补充代表损失强度点。

    当损失横轴采用共同年超越频率时，函数从已有损失目标强度表中读取
    各体系对应的 Sa，并在当前损失结果中选择最接近的年超越频率点。
    """

    if x_column != "annual_frequency" or not im_values:
        return []
    targets_path = project_root() / "results" / "loss_intensity_targets.csv"
    if not targets_path.exists():
        return []
    target_table = pd.read_csv(targets_path)
    required = {"annual_frequency", "target_sa_g"}
    if not required.issubset(target_table.columns):
        return []
    if system is not None and "system" in target_table.columns:
        target_table = target_table[target_table["system"].astype(str) == str(system)].copy()
    if target_table.empty:
        return []

    im_array = np.asarray(sorted(set(float(value) for value in im_values)), dtype=float)
    targets: list[dict[str, float | str]] = []
    for return_period in EXTRA_REPRESENTATIVE_RETURN_PERIODS:
        annual_frequency = 1.0 / float(return_period)
        selected_im = float(im_array[np.argmin(np.abs(im_array - annual_frequency))])
        key = round(selected_im, 8)
        if key in selected_ims:
            continue
        row_index = (target_table["annual_frequency"].astype(float) - selected_im).abs().idxmin()
        row = target_table.loc[row_index]
        selected_ims.add(key)
        targets.append(
            {
                "level": f"{return_period}-year",
                "target_sa_g": float(row["target_sa_g"]),
                "selected_im_g": selected_im,
                "selected_annual_frequency": selected_im,
                "return_period_year": int(return_period),
            }
        )
    return targets


def _representative_design_level_targets(
    config: StudyConfig,
    im_values: list[float],
    high_level_count: int = 3,
    system: str | None = None,
    x_column: str = "IM_g",
) -> list[dict[str, float | str]]:
    """Doc."""

    targets = _design_level_targets(config, im_values, system=system, x_column=x_column)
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
    targets.extend(_extra_return_period_targets(im_values, selected_ims, system=system, x_column=x_column))
    return targets


def _target_label(target: dict[str, float | str]) -> str:
    """?"""

    level = str(target["level"])
    selected_im = float(target["selected_im_g"])
    return_period = int(float(target.get("return_period_year", 0) or 0))
    if return_period > 0:
        if level in {"SLE", "DBE", "MCE"}:
            return f"{level} ({return_period}-year)"
        return f"{return_period}-year"
    if level.startswith("IM "):
        return f"IM = {selected_im:.2f} g"
    return f"{level}, IM = {selected_im:.2f} g"



def _compact_return_period_order_label(targets: list[dict[str, float | str]]) -> str:
    """生成楼层损失图右上角的紧凑柱状顺序说明。"""

    labels: list[str] = []
    for target in targets:
        return_period = int(float(target.get("return_period_year", 0) or 0))
        if return_period > 0:
            labels.append(str(return_period))
        else:
            labels.append(f"{float(target['selected_im_g']):.2f}g")
    return f"Order (yr): {', '.join(labels)}"
def _representative_target_colors(count: int) -> list[str]:
    """Doc."""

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
    """Doc."""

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
    x_column: str = "IM_g",
    *,
    show_legend: bool = True,
    x_limit: float | None = None,
) -> None:
    """Plot mean sequential repair time composition."""

    colors = _representative_target_colors(len(targets))
    line_styles = ["-", "--", "-.", ":", (0, (5, 1.5)), (0, (3, 1, 1, 1))]
    for index, (target, color) in enumerate(zip(targets, colors)):
        selected_im = float(target["selected_im_g"])
        group = system_loss[np.isclose(system_loss[x_column].astype(float), selected_im)]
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
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    if x_limit is not None and np.isfinite(x_limit) and x_limit > 0.0:
        ax.set_xlim(0.0, x_limit)
    else:
        ax.set_xlim(left=0.0)
    if show_legend:
        ax.legend(handlelength=1.5, labelspacing=0.18)


def _cdf_reference_axis_limit(
    system_loss: pd.DataFrame,
    targets: list[dict[str, float | str]],
    value_column: str,
    value_scale: float,
    x_column: str,
) -> float | None:
    """根据参考体系的 CDF 样本估计紧凑横轴上限。"""

    values: list[float] = []
    for target in targets:
        selected_im = float(target["selected_im_g"])
        group = system_loss[np.isclose(system_loss[x_column].astype(float), selected_im)]
        if group.empty or value_column not in group.columns:
            continue
        scaled = group[value_column].astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float) / value_scale
        values.extend(float(value) for value in scaled if np.isfinite(value) and value >= 0.0)
    if not values:
        return None
    # 使用高分位数压缩极端尾部，让 MRF 与 SC-HSF 的主体 CDF 更容易并排比较。
    limit = float(np.nanpercentile(np.asarray(values, dtype=float), 99.5)) * 1.05
    return max(limit, 1.0)


def _plot_repair_cdf_by_system(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    im_values: list[float],
    x_column: str,
    out: Path,
    file_suffix: str = "",
    irreparable_ratio: float | None = None,
) -> None:
    """绘制维修费用和维修时间 CDF，并统一不同体系的横轴范围。"""

    required = {"system", "IM_g", "repair_cost_total_usd", "repair_time_days"}
    if base.empty or not required.issubset(base.columns):
        return

    order = {"mrf": 23, "angle_mrf": 24, "model_SC_angle_mrf": 25}
    target_by_system = {
        system: _representative_design_level_targets(config, im_values, system=system, x_column=x_column)
        for system in systems
    }
    reference_system = "mrf" if "mrf" in target_by_system else next(iter(target_by_system), None)
    cost_limit = None
    time_limit = None
    if reference_system is not None:
        reference_loss = base[base["system"].astype(str) == reference_system].copy()
        reference_targets = target_by_system.get(reference_system, [])
        cost_limit = _cdf_reference_axis_limit(reference_loss, reference_targets, "repair_cost_total_usd", 1000.0, x_column)
        time_limit = _cdf_reference_axis_limit(reference_loss, reference_targets, "repair_time_days", 1.0, x_column)

    for system in systems:
        targets = target_by_system.get(system, [])
        if not targets:
            continue
        system_loss = base[base["system"].astype(str) == system].copy()
        if system_loss.empty:
            continue
        # 在固定画布内按坐标标题、刻度和副轴的实际尺寸自动分配边距。
        fig, axes = plt.subplots(1, 2, figsize=CDF_FIGURE_SIZE_IN, sharey=True, layout="constrained")
        _plot_loss_cdf_axis(
            axes[0],
            system_loss,
            targets,
            "repair_cost_total_usd",
            1000.0,
            "Repair cost (kUSD)",
            x_column,
            show_legend=False,
            x_limit=cost_limit,
        )
        _plot_loss_cdf_axis(
            axes[1],
            system_loss,
            targets,
            "repair_time_days",
            1.0,
            "Parallel repair time (days)",
            x_column,
            show_legend=False,
            x_limit=time_limit,
        )
        axes[1].set_ylabel("")
        handles, labels = axes[0].get_legend_handles_labels()
        _loss_ratio_axis(axes[0], config, "top")
        fig.suptitle(_system_label(system), fontsize=DEFAULT_FONT_SIZE_PT)
        # 自动布局主要预留标题的高度；窄面板中，过长的横轴标题在单位前换行。
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in axes:
            if ax.xaxis.label.get_window_extent(renderer).width > ax.get_window_extent(renderer).width:
                ax.set_xlabel(ax.get_xlabel().replace(" (", "\n("))
        if system == systems[0]:
            _save_shared_legend(handles, labels, out / f"cdf_legend{file_suffix}.pdf")
        _save(
            fig,
            out / f"{order.get(system, 25)}_repair_cost_time_cdf_{system}{file_suffix}.pdf",
            tight_layout=False,
            bbox_inches=fig.bbox_inches.frozen(),
        )

def _story_loss_targets(
    config: StudyConfig,
    im_values: list[float],
    system: str | None = None,
    x_column: str = "IM_g",
) -> list[dict[str, float | str]]:
    """ 5 ?"""

    design_targets = _design_level_targets(config, im_values, system=system, x_column=x_column)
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
    targets.extend(_extra_return_period_targets(im_values, selected_ims, system=system, x_column=x_column))
    return targets


def _parse_repair_sample_story(column: str) -> int | None:
    """Doc."""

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
    irreparable_residual_drift_ratio: float | None = None,
    annual_frequency: float | None = None,
) -> pd.DataFrame:
    """ pelicun ?
    ?``Cost-*`` ?    """

    output_dir = _existing_pelicun_case_output_dir(system, im_value, 1.0, 1.0, irreparable_residual_drift_ratio, annual_frequency)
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
    x_column: str,
    out: Path,
    file_suffix: str = "",
    irreparable_ratio: float | None = None,
) -> None:
    """绘制楼层维修费用分布图。"""

    order = {"mrf": 29, "angle_mrf": 30, "model_SC_angle_mrf": 31}
    for system in systems:
        targets = _story_loss_targets(config, im_values, system=system, x_column=x_column)
        if not targets:
            continue
        records = []
        for target_index, target in enumerate(targets):
            selected_im = float(target["selected_im_g"])
            target_sa = float(target.get("target_sa_g", selected_im))
            annual_frequency = float(target.get("selected_annual_frequency", np.nan)) if x_column == "annual_frequency" else None
            breakdown = _story_repair_cost_breakdown(config, system, target_sa, irreparable_ratio, annual_frequency)
            if breakdown.empty:
                continue
            breakdown = breakdown.copy()
            breakdown["target_index"] = target_index
            breakdown["label"] = _target_label(target)
            breakdown["IM_g"] = target_sa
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
        target_text = _compact_return_period_order_label(targets)
        ax.text(
            0.98,
            0.96,
            target_text,
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=DEFAULT_FONT_SIZE_PT,
            color="#555555",
        )
        _loss_ratio_axis(ax, config, "right")
        ax.legend(loc="upper left")
        _save(fig, out / f"{order.get(system, 31)}_story_repair_cost_breakdown_{system}{file_suffix}.pdf")

def _plot_component_contribution_axis(
    ax: plt.Axes,
    contribution: pd.DataFrame,
    system: str,
) -> None:
    """?
    ?pelicun  0?    """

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
    ax.tick_params(axis="x", labelsize=DEFAULT_FONT_SIZE_PT)
    ax.margins(x=0.01)


def _plot_component_loss_contributions(
    config: StudyConfig,
    systems: list[str],
    im_values: list[float],
    x_column: str,
    out: Path,
    file_suffix: str = "",
    irreparable_ratio: float | None = None,
) -> None:
    """ SLEBECE ?"""

    order = {"SLE": 20, "DBE": 21, "MCE": 22}
    # 旧版本每个水准把两个体系放在同一张图内；现在改成每个体系独立出图，
    # 因此先删除旧组合图，避免和新图混淆。
    for level in config.levels:
        old_path = out / f"component_loss_contribution_{level}{file_suffix}.pdf"
        old_zh_path = out / f"component_loss_contribution_{level}{file_suffix}_zh.svg"
        for path in (old_path, old_zh_path):
            if path.exists():
                path.unlink()
    for index, level in enumerate(config.levels, start=17):
        system_targets = {
            system: target
            for system in systems
            for target in _design_level_targets(config, im_values, system=system, x_column=x_column)
            if str(target["level"]) == str(level)
        }
        if not system_targets:
            continue
        return_period = int(next(iter(system_targets.values()))["return_period_year"])
        handles = [
            Patch(facecolor=color, edgecolor=_darken(color, 0.50), label=COMPONENT_CATEGORY_LABELS[category])
            for category, color in COMPONENT_CATEGORY_COLORS.items()
        ]
        # 先绘完当前回归周期的两个体系，再根据较高的柱统一纵轴。
        level_panels = []
        for system in systems:
            _style()
            fig, ax = plt.subplots(figsize=DEFAULT_FIGURE_SIZE_IN)
            target = system_targets.get(system)
            if target is None:
                _plot_component_contribution_axis(ax, pd.DataFrame(), system)
            else:
                selected_im = float(target["selected_im_g"])
                target_sa = float(target.get("target_sa_g", selected_im))
                annual_frequency = float(target.get("selected_annual_frequency", np.nan)) if x_column == "annual_frequency" else None
                contribution = component_repair_cost_contributions(
                    config,
                    system,
                    target_sa,
                    angle_cost_factor=1.0,
                    angle_time_factor=1.0,
                    irreparable_residual_drift_ratio=irreparable_ratio,
                    annual_frequency=annual_frequency,
                )
                _plot_component_contribution_axis(ax, contribution, system)
                ax.set_title(
                    f"{_system_label(system)}, Sa={target_sa:.3f} g; RP={float(target['return_period_year']):.0f} yr"
                )
            ax.set_xlabel("Component")
            ax.set_ylabel("Mean repair cost (kUSD)")
            ax.legend(handles=handles, loc="upper right", ncol=1, frameon=True, framealpha=0.82)
            fig.subplots_adjust(left=0.15, right=0.98, bottom=0.42, top=0.86)
            level_panels.append((system, fig, ax))
        shared_top = max(ax.get_ylim()[1] for _, _, ax in level_panels)
        for system, fig, ax in level_panels:
            ax.set_ylim(0, shared_top)
            figure_order = order.get(level, index)
            _save(
                fig,
                out / f"{figure_order}_component_loss_contribution_{level}_{system}{file_suffix}.pdf",
                tight_layout=False,
            )


def _loss_ratio_axis(ax, config, side, annual=False):
    """ax 为费用主轴，config 提供整栋重建成本，side 指定轴位置，annual 标识年化贡献。"""
    # 将千美元换算为整栋建筑重建成本的百分比。
    factor = 100_000 / hazus_replacement_parameters(config).replacement_cost_usd
    if annual:
        # 年化贡献以千分之一百分点为单位，即刻度 1 表示 0.001%/年。
        factor *= 1000
    transforms = (lambda cost: cost * factor, lambda percent: percent / factor)
    if side == "top":
        axis = ax.secondary_xaxis("top", functions=transforms)
        axis.set_xlabel("Loss ratio (%)")
    else:
        axis = ax.secondary_yaxis("right", functions=transforms)
        axis.set_ylabel(r"Loss ratio ($10^{-3}$ %/year)" if annual else "Loss ratio (%)")
        if annual:
            axis.tick_params(axis="y", labelrotation=90)
    axis.set_gid(f"loss-ratio-{side}")
    axis.tick_params(direction="in")


def _save_shared_legend(handles, labels, path):
    """handles 为图例符号，labels 为文字，path 为独立图例的输出路径。"""
    fig = plt.figure(figsize=(1, 0.4))
    fig.legend(handles, labels, loc="center", ncol=len(labels), frameon=False, handlelength=1.35, columnspacing=1.0)
    _save(fig, path, tight_layout=False)


def _save_bar_panel(fig, path):
    """fig 为费用或时间面板，path 为输出路径；保留相同的绘图区与页面尺寸。"""
    fig.subplots_adjust(left=0.14, right=0.85, bottom=0.32, top=0.95)
    _save(fig, path, tight_layout=False, bbox_inches=fig.bbox_inches.frozen())


def _plot_mean_repair_time(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    x_values: list[float],
    x_column: str,
    x_labels: list[str],
    out: Path,
    file_suffix: str = "",
    irreparable_ratio: float | None = None,
) -> None:
    """Doc."""

    required = {"system", x_column, *[column for column, _, _, _ in TIME_STACK_COLUMNS]}
    if not required.issubset(base.columns) or not x_values:
        return
    fig, ax = plt.subplots(figsize=MEAN_REPAIR_FIGURE_SIZE_IN)
    x = np.arange(len(x_values), dtype=float)
    width, offsets = _grouped_bar_layout(len(systems))
    summary = base.groupby(["system", x_column], as_index=False)[[column for column, _, _, _ in TIME_STACK_COLUMNS]].mean()
    for offset, system in zip(offsets, systems):
        system_summary = summary[summary["system"] == system].set_index(x_column)
        positions = x + offset
        bottom = np.zeros(len(x_values), dtype=float)
        for column, _, color, hatch in TIME_STACK_COLUMNS:
            values = np.array([float(system_summary.loc[value, column]) if value in system_summary.index else 0.0 for value in x_values])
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
    ax.set_xticklabels(x_labels, rotation=90, ha="center")
    ax.set_xlabel("Return period (years)" if x_column == "annual_frequency" else "Sa(T1) (g)")
    ax.set_ylabel("Mean sequential repair\ntime (days)")
    ax.tick_params(axis="y", labelrotation=90)
    _add_return_period_lines(ax, x_values, config, x_column=x_column)
    _save_shared_legend(component_handles, [handle.get_label() for handle in component_handles], out / f"mean_legend{file_suffix}.pdf")
    _save_bar_panel(fig, out / f"15_mean_repair_time{file_suffix}.pdf")


def _annual_frequency_increments(x_values: list[float], x_column: str) -> np.ndarray:
    """Doc."""

    if x_column != "annual_frequency" or not x_values:
        return np.ones(len(x_values), dtype=float)
    annual = np.asarray(x_values, dtype=float)
    order = np.argsort(-annual)
    sorted_annual = annual[order]
    sorted_delta = np.maximum(0.0, sorted_annual - np.r_[sorted_annual[1:], 0.0])
    delta = np.zeros_like(sorted_delta)
    delta[order] = sorted_delta
    return delta


def _plot_annual_loss_contribution(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    x_values: list[float],
    x_column: str,
    x_labels: list[str],
    out: Path,
    file_suffix: str = "",
    irreparable_ratio: float | None = None,
) -> None:
    """Doc."""

    required = {"system", x_column, *[column for column, _, _, _ in LOSS_STACK_COLUMNS]}
    if x_column != "annual_frequency" or not required.issubset(base.columns) or not x_values:
        return
    fig, ax = plt.subplots(figsize=ANNUAL_CONTRIBUTION_FIGURE_SIZE_IN)
    x = np.arange(len(x_values), dtype=float)
    delta_lambda = _annual_frequency_increments(x_values, x_column)
    width, offsets = _grouped_bar_layout(len(systems))
    summary = base.groupby(["system", x_column], as_index=False)[[column for column, _, _, _ in LOSS_STACK_COLUMNS]].mean()
    for offset, system in zip(offsets, systems):
        system_summary = summary[summary["system"] == system].set_index(x_column)
        positions = x + offset
        bottom = np.zeros(len(x_values), dtype=float)
        for column, _, color, hatch in LOSS_STACK_COLUMNS:
            conditional_cost = np.array(
                [float(system_summary.loc[value, column]) if value in system_summary.index else 0.0 for value in x_values],
                dtype=float,
            )
            values = conditional_cost * delta_lambda / 1000.0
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
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=90, ha="center")
    ax.set_xlabel("Return period (years)")
    ax.set_ylabel("Mean annual loss\ncontribution (kUSD/year)")
    ax.tick_params(axis="y", labelrotation=90)
    _add_return_period_lines(ax, x_values, config, x_column=x_column)
    _loss_ratio_axis(ax, config, "right", annual=True)
    _save_bar_panel(fig, out / f"17_annual_loss_contribution{file_suffix}.pdf")

def _plot_annual_time_contribution(
    config: StudyConfig,
    base: pd.DataFrame,
    systems: list[str],
    x_values: list[float],
    x_column: str,
    x_labels: list[str],
    out: Path,
    file_suffix: str = "",
) -> None:
    """绘制各强度区间对平均年维修时间的贡献图。

    输入为损失样本表中的条件平均顺序维修时间分项；函数按相邻危险性
    曲线年超越频率差进行加权，输出每个强度区间贡献的天/年。
    """

    required = {"system", x_column, *[column for column, _, _, _ in TIME_STACK_COLUMNS]}
    if x_column != "annual_frequency" or not required.issubset(base.columns) or not x_values:
        return

    fig, ax = plt.subplots(figsize=ANNUAL_CONTRIBUTION_FIGURE_SIZE_IN)
    x = np.arange(len(x_values), dtype=float)
    delta_lambda = _annual_frequency_increments(x_values, x_column)
    width, offsets = _grouped_bar_layout(len(systems))
    summary = base.groupby(["system", x_column], as_index=False)[[column for column, _, _, _ in TIME_STACK_COLUMNS]].mean()

    for offset, system in zip(offsets, systems):
        system_summary = summary[summary["system"] == system].set_index(x_column)
        positions = x + offset
        bottom = np.zeros(len(x_values), dtype=float)
        for column, _, color, hatch in TIME_STACK_COLUMNS:
            # 条件平均顺序维修时间乘以该强度区间的年发生频率，得到年均时间贡献。
            conditional_time = np.array(
                [float(system_summary.loc[value, column]) if value in system_summary.index else 0.0 for value in x_values],
                dtype=float,
            )
            values = conditional_time * delta_lambda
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
    ax.set_xticklabels(x_labels, rotation=90, ha="center")
    ax.set_xlabel("Return period (years)")
    ax.set_ylabel("Mean annual repair time\ncontribution (days/year)")
    ax.tick_params(axis="y", labelrotation=90)
    _add_return_period_lines(ax, x_values, config, x_column=x_column)
    _save_shared_legend(component_handles, [handle.get_label() for handle in component_handles], out / f"annual_legend{file_suffix}.pdf")
    _save_bar_panel(fig, out / f"18_annual_time_contribution{file_suffix}.pdf")


def plot_loss(config: StudyConfig, loss: pd.DataFrame, resilience: pd.DataFrame, out: Path) -> None:
    """Doc."""

    _style()
    if not loss.empty:
        loss_base = loss[loss["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in loss_base.columns:
            loss_base = loss_base[loss_base["angle_time_factor"] == 1.0]
        loss_base = _ensure_irreparable_ratio_column(_filter_configured_systems(loss_base, config), config)
        ratios = _configured_irreparable_ratios(config, loss_base)
        for ratio in ratios:
            base = _filter_irreparable_ratio(loss_base, config, ratio)
            if base.empty:
                continue
            x_column, x_values, x_labels = _loss_x_values(base)
            systems = _configured_systems(config, base["system"])
            if not systems:
                continue
            file_suffix = _scenario_suffix(ratio, _scenario_count(config, ratios))
            fig, ax = plt.subplots(figsize=MEAN_REPAIR_FIGURE_SIZE_IN)
            x = np.arange(len(x_values), dtype=float)
            width, offsets = _grouped_bar_layout(len(systems))
            summary = base.groupby(["system", x_column], as_index=False)[[column for column, _, _, _ in LOSS_STACK_COLUMNS]].mean()
            for offset, system in zip(offsets, systems):
                system_summary = summary[summary["system"] == system].set_index(x_column)
                positions = x + offset
                bottom = np.zeros(len(x_values), dtype=float)
                for column, _, color, hatch in LOSS_STACK_COLUMNS:
                    values = np.array([float(system_summary.loc[value, column]) if value in system_summary.index else 0.0 for value in x_values]) / 1000.0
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
            ax.set_xticks(x)
            ax.set_xticklabels(x_labels, rotation=90, ha="center")
            ax.set_xlabel("Return period (years)" if x_column == "annual_frequency" else "Sa(T1) (g)")
            ax.set_ylabel("Mean repair cost (kUSD)")
            ax.tick_params(axis="y", labelrotation=90)
            _add_return_period_lines(ax, x_values, config, x_column=x_column)
            _loss_ratio_axis(ax, config, "right")
            _save_bar_panel(fig, out / f"14_mean_repair_cost{file_suffix}.pdf")
            _plot_collapse_irreparable_probability(config, base, systems, x_values, x_column, x_labels, out, file_suffix, ratio)
            _plot_mean_repair_time(config, base, systems, x_values, x_column, x_labels, out, file_suffix, ratio)
            _plot_annual_loss_contribution(config, base, systems, x_values, x_column, x_labels, out, file_suffix, ratio)
            _plot_annual_time_contribution(config, base, systems, x_values, x_column, x_labels, out, file_suffix)
            _plot_repair_cdf_by_system(config, base, systems, x_values, x_column, out, file_suffix, ratio)
            _plot_story_loss_breakdown_by_system(config, systems, x_values, x_column, out, file_suffix, ratio)
            _plot_component_loss_contributions(config, systems, x_values, x_column, out, file_suffix, ratio)

    if not resilience.empty:
        resilience_base = resilience[resilience["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in resilience_base.columns:
            resilience_base = resilience_base[resilience_base["angle_time_factor"] == 1.0]
        resilience_base = _ensure_irreparable_ratio_column(_filter_configured_systems(resilience_base, config), config)
        ratios = _configured_irreparable_ratios(config, resilience_base)
        for ratio in ratios:
            base = _filter_irreparable_ratio(resilience_base, config, ratio)
            if base.empty:
                continue
            x_column, x_values, x_labels = _loss_x_values(base)
            fig, ax = _subplots()
            x_positions = np.arange(len(x_values), dtype=float)
            for system in _configured_systems(config, base["system"]):
                group = base[base["system"].astype(str) == system].copy()
                group = group.groupby(x_column, as_index=False)["resilience_index_365d"].mean()
                group = group.set_index(x_column)
                values = [float(group.loc[value, "resilience_index_365d"]) if value in group.index else np.nan for value in x_values]
                ax.plot(
                    x_positions,
                    values,
                    marker=_system_marker(system),
                    linestyle=_system_line_style(system),
                    color=_system_color(system),
                    label=_system_label(system),
                )
            ax.set_xticks(x_positions)
            ax.set_xticklabels(x_labels, rotation=90, ha="center")
            ax.set_xlabel("Return period (years)" if x_column == "annual_frequency" else "Sa(T1) (g)")
            ax.set_ylabel("Resilience index")
            ax.set_ylim(0.0, 1.02)
            ax.legend(loc="best")
            _save(fig, out / f"19_resilience_index{_scenario_suffix(ratio, _scenario_count(config, ratios))}.pdf")


def _plot_risk_exceedance(
    config: StudyConfig,
    frame: pd.DataFrame,
    threshold_column: str,
    threshold_scale: float,
    xlabel: str,
    output_path: Path,
    irreparable_ratio: float | None = None,
) -> None:
    """Doc."""

    required = {"system", threshold_column, "annual_frequency"}
    if frame.empty or not required.issubset(frame.columns):
        return
    base = frame[frame["angle_cost_factor"] == 1.0]
    if "angle_time_factor" in base.columns:
        base = base[base["angle_time_factor"] == 1.0]
    base = _ensure_irreparable_ratio_column(_filter_configured_systems(base, config), config)
    if irreparable_ratio is not None:
        base = _filter_irreparable_ratio(base, config, irreparable_ratio)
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
        x_raw = positive[threshold_column].astype(float).to_numpy() / float(threshold_scale)
        y_raw = positive["annual_frequency"].astype(float).to_numpy()
        x_plot, y_plot = _smooth_exceedance_curve(x_raw, y_raw)
        ax.plot(
            x_plot,
            y_plot,
            color=_system_color(system),
            linewidth=1.25,
            linestyle=_system_line_style(system),
            label=_system_label(system),
        )
    ax.set_xlabel(xlabel)
    ax.set_xlim(left=0.0)
    _format_annual_frequency_axis(ax, config)
    ax.legend(loc="best")
    if threshold_column == "repair_cost_threshold_usd":
        _loss_ratio_axis(ax, config, "top")
    # 两个面板留出相同的顶部空间，保持绘图区等高且底部对齐。
    fig.subplots_adjust(left=0.21, right=0.95, bottom=0.18, top=0.80)
    _save(fig, output_path, tight_layout=False, bbox_inches=fig.bbox_inches.frozen())


def _smooth_exceedance_curve(x_values: np.ndarray, annual_frequency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """?
    
     ``log(lambda)`` ?    """

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(annual_frequency, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & (y > 0.0)
    x = x[mask]
    y = y[mask]
    if x.size <= 2:
        return x, y
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    grouped = pd.DataFrame({"x": x, "y": y}).groupby("x", as_index=False)["y"].max()
    x = grouped["x"].to_numpy(dtype=float)
    y = grouped["y"].to_numpy(dtype=float)
    if x.size <= 2 or np.isclose(float(x.min()), float(x.max())):
        return x, y
    # ?    y = np.maximum.accumulate(y[::-1])[::-1]
    x_dense = np.linspace(float(x.min()), float(x.max()), 240)
    y_dense = np.exp(np.interp(x_dense, x, np.log(np.maximum(y, 1.0e-16))))
    y_dense = np.maximum.accumulate(y_dense[::-1])[::-1]
    return x_dense, y_dense


def plot_risk(config: StudyConfig, out: Path) -> None:
    """Doc."""

    risk_path = project_root() / "results" / "risk_summary.csv"
    cost_exc_path = project_root() / "results" / "risk_repair_cost_exceedance.csv"
    time_exc_path = project_root() / "results" / "risk_repair_time_exceedance.csv"
    if risk_path.exists():
        risk = pd.read_csv(risk_path)
        base = risk[risk["angle_cost_factor"] == 1.0]
        if "angle_time_factor" in base.columns:
            base = base[base["angle_time_factor"] == 1.0]
        base = _ensure_irreparable_ratio_column(_filter_configured_systems(base, config), config)
        ratios = _configured_irreparable_ratios(config, base)
        for ratio in ratios:
            scenario_base = _filter_irreparable_ratio(base, config, ratio)
            if scenario_base.empty:
                continue
            systems = _configured_systems(config, scenario_base["system"])
            scenario_base = scenario_base.set_index("system").loc[systems].reset_index()
            _style()
            fig, ax = _subplots()
            colors = [_system_color(system) for system in scenario_base["system"]]
            edges = [_darken(color, 0.45) for color in colors]
            ax.bar(
                [_short_system_label(system) for system in scenario_base["system"]],
                scenario_base["mean_annual_loss_usd"] / 1000.0,
                color=colors,
                edgecolor=edges,
                linewidth=0.35,
            )
            ax.set_ylabel("Mean annual loss (kUSD)")
            _save(fig, out / f"18_mean_annual_loss{_scenario_suffix(ratio, _scenario_count(config, ratios))}.pdf")
    if cost_exc_path.exists():
        cost_exc = pd.read_csv(cost_exc_path)
        ratios = _configured_irreparable_ratios(config, _ensure_irreparable_ratio_column(cost_exc, config))
        for ratio in ratios:
            _plot_risk_exceedance(
                config,
                cost_exc,
                "repair_cost_threshold_usd",
                1000.0,
                "Repair cost threshold (kUSD)",
                out / f"16_repair_cost_exceedance{_scenario_suffix(ratio, _scenario_count(config, ratios))}.pdf",
                ratio,
            )
    if time_exc_path.exists():
        time_exc = pd.read_csv(time_exc_path)
        ratios = _configured_irreparable_ratios(config, _ensure_irreparable_ratio_column(time_exc, config))
        for ratio in ratios:
            _plot_risk_exceedance(
                config,
                time_exc,
                "repair_time_threshold_days",
                1.0,
                "Repair time threshold (days)",
                out / f"17_repair_time_exceedance{_scenario_suffix(ratio, _scenario_count(config, ratios))}.pdf",
                ratio,
            )


def plot_drift_profiles(response: pd.DataFrame, config: StudyConfig, out: Path) -> None:
    """?"""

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
    """?"""

    root = project_root()
    out = root / "figures"
    _remove_legacy_generated_figures(out)
    response_path = root / "results" / "response_edp.csv"
    if response_path.exists():
        plot_drift_profiles(pd.read_csv(response_path), config, out)


def create_all_figures(config: StudyConfig) -> None:
    """?"""

    root = project_root()
    out = root / "figures"
    _remove_legacy_generated_figures(out)
    ida_path = root / "results" / "ida_results.csv"
    loss_path = root / "results" / "loss_results.csv"
    resilience_path = root / "results" / "resilience_results.csv"
    if ida_path.exists():
        ida = pd.read_csv(ida_path)
        plot_ida(config, ida, out)
        plot_node_rotation_boxplots(config, ida, out)
    plot_hazard(config, out)
    plot_mce_scaled_ground_motion_spectra(config, out)
    if loss_path.exists() and resilience_path.exists():
        plot_loss(config, pd.read_csv(loss_path), pd.read_csv(resilience_path), out)
    plot_risk(config, out)



