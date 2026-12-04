"""按中国规范谱生成体系相关危险性曲线。

使用流程：
1. 从 ``results/model_periods.csv`` 读取每个结构体系的一阶周期。
2. 根据配置中的设防烈度、设计地震分组、场地类别和阻尼比计算三水准规范谱 Sa。
3. 对每个体系分别用三水准 Sa-年超越频率锚点拟合 log-log 危险性曲线。

输入：
- ``StudyConfig`` 中的 ``hazard_code`` 和 ``hazard_return_periods_year``。
- 模型校核阶段输出的 ``results/model_periods.csv``。

输出：
- ``results/hazard_anchors.csv``：各体系三水准规范谱锚点。
- ``results/hazard_curve.csv``：各体系拟合后的危险性曲线。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .Alpha_CNcode import Alpha_CNcode, Tg_CNcode, alphaMax_CNcode
from .config import StudyConfig
from .utils import project_root


# 设防水准、重现期（年）和规范反应谱参数。
LEVELS = ["SLE", "DBE", "MCE"]
HAZARD_RETURN_PERIODS_YEAR = {"SLE": 50, "DBE": 475, "MCE": 2475}
SEISMIC_DESIGN_LEVEL = "8"
EQ_GROUP = "2"
SITE_CLASS = "2"
DAMPING_RATIO = 0.05
LEVEL_MAP = {"SLE": "minor", "DBE": "medium", "MCE": "major"}


@dataclass(frozen=True)
class HazardCurve:
    """危险性曲线拟合结果。

    ``anchors`` 为各体系 SLE/DBE/MCE 规范谱锚点；``curve`` 为对数空间拟合后的
    连续曲线。``fit_params`` 记录每个体系的拟合截距和斜率，便于结果追溯。
    """

    anchors: pd.DataFrame
    curve: pd.DataFrame
    fit_params: pd.DataFrame


def _system_periods(config: StudyConfig) -> pd.DataFrame:
    """读取当前配置体系的一阶周期，作为规范谱 Sa 的周期输入。"""

    periods_path = project_root() / "results" / "model_periods.csv"
    if not periods_path.exists():
        raise FileNotFoundError("缺少 results/model_periods.csv，无法进行规范谱危险性分析。")
    periods = pd.read_csv(periods_path)
    required = {"system", "T1_s", "material_config_signature"}
    if periods.empty or not required.issubset(periods.columns):
        raise ValueError("model_periods.csv 必须包含 system、T1_s 和材料配置签名列。")
    periods = periods[
        (periods["system"].astype(str).isin(config.systems))
        & (periods["material_config_signature"].astype(str) == config.materials.signature)
    ].copy()
    if periods.empty:
        raise ValueError("model_periods.csv 中没有当前体系和材料配置对应的周期结果。")
    if set(periods["system"].astype(str)) != set(config.systems):
        raise ValueError("model_periods.csv 未完整覆盖当前体系和材料配置。")
    return periods.loc[:, ["system", "T1_s"]]


def _fit_system_params(anchors: pd.DataFrame) -> tuple[float, float]:
    """对单个体系的三水准锚点进行 log-log 危险性曲线拟合。"""

    x = np.log(anchors["sa_g"].to_numpy(dtype=float))
    y = np.log(anchors["annual_frequency"].to_numpy(dtype=float))
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(intercept), float(slope)


def _sa_from_frequency(annual_frequency: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    """由拟合的 log-log 危险性曲线反算给定年超越频率对应的 Sa。"""

    lam = np.maximum(np.asarray(annual_frequency, dtype=float), 1.0e-16)
    return np.exp((np.log(lam) - float(intercept)) / float(slope))


def _frequency_from_sa(sa_g: np.ndarray | float, intercept: float, slope: float) -> np.ndarray:
    """由拟合的 log-log 危险性曲线计算给定 Sa 对应的年超越频率。"""

    sa = np.maximum(np.asarray(sa_g, dtype=float), 1.0e-16)
    return np.exp(float(intercept) + float(slope) * np.log(sa))


def build_hazard_curve(config: StudyConfig, period_ref_s: float | None = None) -> HazardCurve:
    """按 8 度设防等规范谱参数生成各体系自周期危险性曲线。

    参数 ``period_ref_s`` 仅为兼容旧调用保留；新流程始终读取每个体系自己的
    ``T1_s``，不再使用统一参考周期。
    """

    del period_ref_s
    code = config.hazard_code
    tg_s = Tg_CNcode(code.eq_group, code.site_class)
    if tg_s is None:
        raise ValueError(f"无法识别的场地参数：eq_group={code.eq_group}, site_class={code.site_class}")

    anchor_rows: list[dict[str, float | str]] = []
    for period_row in _system_periods(config).itertuples(index=False):
        system = str(period_row.system)
        period_s = float(period_row.T1_s)
        for level in config.levels:
            eq_level = code.level_map.get(level)
            if eq_level is None:
                raise ValueError(f"hazard_code.level_map 缺少 {level} 对应的规范水准。")
            alpha_max = alphaMax_CNcode(eq_level, code.seismic_design_level)
            if alpha_max is None:
                raise ValueError(
                    f"无法识别的设防烈度或地震水准：level={eq_level}, "
                    f"seismic_design_level={code.seismic_design_level}"
                )
            sa_g = float(Alpha_CNcode(period_s, tg_s, alpha_max, code.damping_ratio))
            anchor_rows.append(
                {
                    "system": system,
                    "level": level,
                    "code_level": eq_level,
                    "period_s": period_s,
                    "sa_g": sa_g,
                    "annual_frequency": 1.0 / float(config.hazard_return_periods_year[level]),
                    "return_period_year": float(config.hazard_return_periods_year[level]),
                    "seismic_design_level": code.seismic_design_level,
                    "eq_group": code.eq_group,
                    "site_class": code.site_class,
                    "tg_s": float(tg_s),
                    "alpha_max": float(alpha_max),
                    "damping_ratio": float(code.damping_ratio),
                }
            )

    anchors = pd.DataFrame(anchor_rows)
    max_sa_g = float(config.loss_intensity_grid.max_sa_g)
    curve_frames: list[pd.DataFrame] = []
    fit_rows: list[dict[str, float | str]] = []
    for system, group in anchors.groupby("system", sort=False):
        intercept, slope = _fit_system_params(group.sort_values("sa_g"))
        # 危险性曲线用于绘图和积分展示，采用连续 Sa 网格；损失分析的离散 λ 网格在 loss.py 中生成。
        sa_min = max(0.005, float(group["sa_g"].min()) * 0.5)
        sa_max = max(max_sa_g, sa_min * 1.1)
        sa_grid = np.geomspace(sa_min, sa_max, 160)
        annual_frequency = _frequency_from_sa(sa_grid, intercept, slope)
        curve = pd.DataFrame(
            {
                "system": system,
                "sa_g": sa_grid,
                "annual_frequency": annual_frequency,
                "return_period_year": 1.0 / annual_frequency,
            }
        )
        curve_frames.append(curve)
        fit_rows.append({"system": system, "intercept": intercept, "slope": slope})

    curve = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()
    fit_params = pd.DataFrame(fit_rows)
    return HazardCurve(anchors=anchors, curve=curve, fit_params=fit_params)


def write_hazard_outputs(hazard: HazardCurve, output_dir: Path) -> None:
    """将规范谱危险性锚点、曲线和拟合参数写入结果目录。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    hazard.anchors.to_csv(output_dir / "hazard_anchors.csv", index=False)
    hazard.curve.to_csv(output_dir / "hazard_curve.csv", index=False)
    hazard.fit_params.to_csv(output_dir / "hazard_fit_params.csv", index=False)
