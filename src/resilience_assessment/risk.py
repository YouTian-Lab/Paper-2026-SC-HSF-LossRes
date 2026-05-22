"""年化损失和风险曲线计算模块。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _interpolate_metric(loss_summary: pd.DataFrame, hazard_sa: np.ndarray, metric: str) -> np.ndarray:
    """把离散 IDA 强度点上的损失指标插值到危险性曲线强度点。"""

    im = loss_summary["IM_g"].astype(float).to_numpy()
    values = loss_summary[metric].astype(float).to_numpy()
    order = np.argsort(im)
    im = im[order]
    values = values[order]
    if len(im) == 1:
        return np.full_like(hazard_sa, values[0], dtype=float)
    return np.interp(hazard_sa, im, values, left=values[0], right=values[-1])


def build_risk_outputs(loss: pd.DataFrame, hazard_curve: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """基于损失结果和危险性曲线生成年化风险结果。

    返回年均损失汇总、修复费用年超越频率和修复时间年超越频率。
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    if loss.empty or hazard_curve.empty:
        empty = pd.DataFrame()
        return empty, empty, empty

    base = loss.groupby(["system", "angle_cost_factor", "angle_time_factor", "IM_g"], as_index=False).agg(
        repair_cost_total_usd=("repair_cost_total_usd", "mean"),
        repair_time_days=("repair_time_days", "mean"),
        recovery_time_days=("recovery_time_days", "mean"),
    )
    hazard = hazard_curve.sort_values("sa_g").reset_index(drop=True)
    sa = hazard["sa_g"].to_numpy(dtype=float)
    annual = hazard["annual_frequency"].to_numpy(dtype=float)
    d_lambda = np.maximum(0.0, -np.diff(annual, append=0.0))

    summary_rows = []
    cost_exc_rows = []
    time_exc_rows = []
    for (system, cost_factor, time_factor), group in base.groupby(["system", "angle_cost_factor", "angle_time_factor"]):
        cost = _interpolate_metric(group, sa, "repair_cost_total_usd")
        time = _interpolate_metric(group, sa, "repair_time_days")
        recovery = _interpolate_metric(group, sa, "recovery_time_days")
        summary_rows.append(
            {
                "system": system,
                "angle_cost_factor": cost_factor,
                "angle_time_factor": time_factor,
                "mean_annual_loss_usd": float(np.sum(cost * d_lambda)),
                "mean_annual_repair_time_days": float(np.sum(time * d_lambda)),
                "mean_annual_recovery_time_days": float(np.sum(recovery * d_lambda)),
            }
        )

        for threshold in np.linspace(0.0, max(float(np.max(cost)), 1.0), 30):
            mask = cost >= threshold
            mafe = float(np.max(annual[mask])) if np.any(mask) else 0.0
            cost_exc_rows.append(
                {
                    "system": system,
                    "angle_cost_factor": cost_factor,
                    "angle_time_factor": time_factor,
                    "repair_cost_threshold_usd": threshold,
                    "annual_frequency": mafe,
                }
            )
        for threshold in np.linspace(0.0, max(float(np.max(time)), 1.0), 30):
            mask = time >= threshold
            mafe = float(np.max(annual[mask])) if np.any(mask) else 0.0
            time_exc_rows.append(
                {
                    "system": system,
                    "angle_cost_factor": cost_factor,
                    "angle_time_factor": time_factor,
                    "repair_time_threshold_days": threshold,
                    "annual_frequency": mafe,
                }
            )

    summary = pd.DataFrame(summary_rows)
    cost_exc = pd.DataFrame(cost_exc_rows)
    time_exc = pd.DataFrame(time_exc_rows)
    summary.to_csv(output_dir / "risk_summary.csv", index=False)
    cost_exc.to_csv(output_dir / "risk_repair_cost_exceedance.csv", index=False)
    time_exc.to_csv(output_dir / "risk_repair_time_exceedance.csv", index=False)
    return summary, cost_exc, time_exc
