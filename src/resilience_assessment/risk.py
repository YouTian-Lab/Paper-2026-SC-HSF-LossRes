"""年化损失和风险曲线计算模块。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

IRREPARABLE_RATIO_COLUMN = "irreparable_residual_drift_ratio"


def _threshold_grid(values: np.ndarray, point_count: int = 240) -> np.ndarray:
    """根据损失样本生成平滑风险曲线使用的阈值网格。

    阈值从 0 开始，终点取样本最大值和 99.5% 分位值中的较大值，避免少量极端样本把
    横轴压得过宽；最终结果文件仍保存离散曲线点，绘图时可直接画成连续曲线。
    """

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return np.linspace(0.0, 1.0, point_count)
    upper = max(float(np.nanquantile(finite, 0.995)), float(np.nanmax(finite)), 1.0)
    return np.linspace(0.0, upper, max(2, int(point_count)))


def _sample_exceedance_curve(
    group: pd.DataFrame,
    value_column: str,
    threshold_column: str,
    scenario_values: dict,
) -> list[dict]:
    """用损失样本直接积分得到年超越频率曲线。

    对共同 λ 网格结果，年超越频率按
    λ_DV(x) = Σ P(DV > x | λ_i) Δλ_i
    计算，其中 Δλ_i 为相邻年均超越频率差。这样会比只用每个强度点均值判断超越更平滑，
    也更接近 FEMA P-58 风险曲线的概率积分含义。
    """

    if "annual_frequency" not in group.columns or value_column not in group.columns:
        return []
    thresholds = _threshold_grid(group[value_column].to_numpy(dtype=float))
    lambda_values = sorted(group["annual_frequency"].astype(float).dropna().unique(), reverse=True)
    if not lambda_values:
        return []
    annual = np.asarray(lambda_values, dtype=float)
    d_lambda = np.maximum(0.0, annual - np.r_[annual[1:], 0.0])
    samples_by_lambda = [
        group[np.isclose(group["annual_frequency"].astype(float), lam)][value_column].astype(float).to_numpy()
        for lam in lambda_values
    ]
    rows: list[dict] = []
    for threshold in thresholds:
        probabilities = np.asarray(
            [
                float(np.mean(samples >= threshold)) if samples.size else 0.0
                for samples in samples_by_lambda
            ],
            dtype=float,
        )
        rows.append(
            {
                **scenario_values,
                threshold_column: float(threshold),
                "annual_frequency": float(np.sum(probabilities * d_lambda)),
            }
        )
    return rows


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

    scenario_columns = ["system", "angle_cost_factor", "angle_time_factor"]
    if IRREPARABLE_RATIO_COLUMN in loss.columns:
        scenario_columns.append(IRREPARABLE_RATIO_COLUMN)
    group_columns = [*scenario_columns, "annual_frequency"] if "annual_frequency" in loss.columns else [*scenario_columns, "IM_g"]
    base = loss.groupby(group_columns, as_index=False).agg(
        IM_g=("IM_g", "mean"),
        repair_cost_total_usd=("repair_cost_total_usd", "mean"),
        repair_time_days=("repair_time_days", "mean"),
        repair_time_sequential_days=("repair_time_sequential_days", "mean"),
        recovery_time_days=("recovery_time_days", "mean"),
    )
    summary_rows = []
    cost_exc_rows = []
    time_exc_rows = []
    for keys, group in base.groupby(scenario_columns):
        key_values = dict(zip(scenario_columns, keys if isinstance(keys, tuple) else (keys,)))
        if "annual_frequency" in group.columns:
            group = group.sort_values("annual_frequency", ascending=False).reset_index(drop=True)
            annual = group["annual_frequency"].to_numpy(dtype=float)
            d_lambda = np.maximum(0.0, annual - np.r_[annual[1:], 0.0])
            cost = group["repair_cost_total_usd"].to_numpy(dtype=float)
            time = group["repair_time_days"].to_numpy(dtype=float)
            sequential_time = group["repair_time_sequential_days"].to_numpy(dtype=float)
            recovery = group["recovery_time_days"].to_numpy(dtype=float)
        else:
            system = str(key_values.get("system", ""))
            if "system" in hazard_curve.columns:
                hazard = hazard_curve[hazard_curve["system"].astype(str) == system].copy()
            else:
                hazard = hazard_curve.copy()
            hazard = hazard.sort_values("sa_g").reset_index(drop=True)
            if hazard.empty:
                continue
            sa = hazard["sa_g"].to_numpy(dtype=float)
            annual = hazard["annual_frequency"].to_numpy(dtype=float)
            d_lambda = np.maximum(0.0, -np.diff(annual, append=0.0))
            cost = _interpolate_metric(group, sa, "repair_cost_total_usd")
            time = _interpolate_metric(group, sa, "repair_time_days")
            sequential_time = _interpolate_metric(group, sa, "repair_time_sequential_days")
            recovery = _interpolate_metric(group, sa, "recovery_time_days")
        summary_rows.append(
            {
                **key_values,
                "mean_annual_loss_usd": float(np.sum(cost * d_lambda)),
                "mean_annual_repair_time_days": float(np.sum(time * d_lambda)),
                "mean_annual_repair_time_sequential_days": float(np.sum(sequential_time * d_lambda)),
                "mean_annual_recovery_time_days": float(np.sum(recovery * d_lambda)),
            }
        )

        if "annual_frequency" in loss.columns:
            scenario_loss = loss.copy()
            for column, value in key_values.items():
                if column in scenario_loss.columns:
                    if isinstance(value, str):
                        scenario_loss = scenario_loss[scenario_loss[column].astype(str) == value]
                    else:
                        scenario_loss = scenario_loss[np.isclose(scenario_loss[column].astype(float), float(value))]
            cost_exc_rows.extend(
                _sample_exceedance_curve(
                    scenario_loss,
                    "repair_cost_total_usd",
                    "repair_cost_threshold_usd",
                    key_values,
                )
            )
            time_exc_rows.extend(
                _sample_exceedance_curve(
                    scenario_loss,
                    "repair_time_days",
                    "repair_time_threshold_days",
                    key_values,
                )
            )
        else:
            for threshold in np.linspace(0.0, max(float(np.max(cost)), 1.0), 240):
                mask = cost >= threshold
                mafe = float(np.max(annual[mask])) if np.any(mask) else 0.0
                cost_exc_rows.append(
                    {
                        **key_values,
                        "repair_cost_threshold_usd": threshold,
                        "annual_frequency": mafe,
                    }
                )
            for threshold in np.linspace(0.0, max(float(np.max(time)), 1.0), 240):
                mask = time >= threshold
                mafe = float(np.max(annual[mask])) if np.any(mask) else 0.0
                time_exc_rows.append(
                    {
                        **key_values,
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
