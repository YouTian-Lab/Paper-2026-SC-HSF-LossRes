"""危险性曲线拟合与输出模块。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import StudyConfig
from .records import pseudo_spectral_acceleration_g, read_motion_csv, select_seed_records
from .utils import project_root


@dataclass(frozen=True)
class HazardCurve:
    """危险性拟合结果。

    anchors 为 SLE/DBE/MCE 锚点，curve 为对数空间拟合后的连续曲线。
    """

    anchors: pd.DataFrame
    curve: pd.DataFrame
    intercept: float
    slope: float


def build_hazard_curve(config: StudyConfig, period_ref_s: float | None = None) -> HazardCurve:
    """根据三水准地震动的中位谱加速度拟合幂律危险性曲线。"""

    if period_ref_s is None:
        periods_path = project_root() / "results" / "model_periods.csv"
        if periods_path.exists():
            periods = pd.read_csv(periods_path)
            systems = set(periods["system"].astype(str))
            configured_systems = [system for system in config.systems if system in systems]
            for candidate in ("model_SC_angle_mrf", "angle_mrf"):
                if candidate in configured_systems:
                    period_ref_s = float(periods.loc[periods["system"] == candidate, "T1_s"].iloc[0])
                    break
            else:
                if configured_systems:
                    system = configured_systems[0]
                    period_ref_s = float(periods.loc[periods["system"] == system, "T1_s"].iloc[0])
                else:
                    period_ref_s = float(periods.iloc[0]["T1_s"]) if not periods.empty else 1.2332
        else:
            period_ref_s = 1.2332

    anchor_rows = []
    for level in config.levels:
        sa_values = []
        for system in config.systems:
            for gm in select_seed_records(config, system, level=level):
                dt, acc = read_motion_csv(gm.path)
                sa_values.append(pseudo_spectral_acceleration_g(acc, dt, period_ref_s))
        median_sa = float(np.median(sa_values))
        annual_frequency = 1.0 / config.hazard_return_periods_year[level]
        anchor_rows.append({"level": level, "sa_g": median_sa, "annual_frequency": annual_frequency})
    anchors = pd.DataFrame(anchor_rows)
    x = np.log(anchors["sa_g"].to_numpy())
    y = np.log(anchors["annual_frequency"].to_numpy())
    slope, intercept = np.polyfit(x, y, deg=1)
    grid = np.geomspace(max(0.02, anchors["sa_g"].min() * 0.5), anchors["sa_g"].max() * 2.0, 100)
    curve = pd.DataFrame({"sa_g": grid, "annual_frequency": np.exp(intercept + slope * np.log(grid))})
    return HazardCurve(anchors=anchors, curve=curve, intercept=float(intercept), slope=float(slope))


def write_hazard_outputs(hazard: HazardCurve, output_dir: Path) -> None:
    """将危险性锚点和拟合曲线写入结果目录。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    hazard.anchors.to_csv(output_dir / "hazard_anchors.csv", index=False)
    hazard.curve.to_csv(output_dir / "hazard_curve.csv", index=False)
