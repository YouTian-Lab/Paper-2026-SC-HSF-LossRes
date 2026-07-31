"""功能恢复轨迹和韧性指数计算模块。

使用流程：输入逐样本 pelicun 并行维修时间，将维修完成状态定义为二元功能指标，
再逐样本积分并取平均得到 365 天韧性指数。输入为损失样本表，输出为分组韧性汇总表。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import StudyConfig

IRREPARABLE_RATIO_COLUMN = "irreparable_residual_drift_ratio"


def recovery_trajectory(recovery_time_days: float, horizon_days: int = 365) -> pd.DataFrame:
    """构造以维修完成状态表示的二元功能恢复曲线。"""

    days = np.arange(0, horizon_days + 1, dtype=float)
    function = np.where(days < recovery_time_days, 0.0, 1.0)
    return pd.DataFrame({"day": days, "functionality": function})


def resilience_index(recovery_time_days: float, horizon_days: int = 365) -> float:
    """用二元功能恢复曲线的解析积分计算单个样本的韧性指数。"""

    if horizon_days <= 0:
        raise ValueError("韧性积分观察期必须大于 0 天。")
    downtime = np.clip(float(recovery_time_days), 0.0, float(horizon_days))
    return float(1.0 - downtime / float(horizon_days))


def summarize_resilience(config: StudyConfig, loss: pd.DataFrame) -> pd.DataFrame:
    """按结构体系、强度和角钢费用/工期系数汇总恢复指标。"""

    if loss.empty:
        return pd.DataFrame()
    loss = loss[loss["system"].astype(str).isin(config.systems)].copy()
    if loss.empty:
        return pd.DataFrame()
    group_cols = ["system", "IM_g", "angle_cost_factor", "angle_time_factor"]
    if "annual_frequency" in loss.columns:
        group_cols.append("annual_frequency")
    if "return_period_year" in loss.columns:
        group_cols.append("return_period_year")
    if "target_sa_g" in loss.columns:
        group_cols.append("target_sa_g")
    if IRREPARABLE_RATIO_COLUMN in loss.columns:
        group_cols.append(IRREPARABLE_RATIO_COLUMN)
    rows = []
    for keys, group in loss.groupby(group_cols, dropna=False):
        key_values = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        recovery_samples = pd.to_numeric(group["repair_time_days"], errors="coerce").dropna()
        recovery = float(recovery_samples.mean())
        loss_ratio = float(pd.to_numeric(group["loss_ratio"], errors="coerce").mean())
        sample_resilience = [
            resilience_index(recovery_time, 365)
            for recovery_time in recovery_samples.to_numpy(dtype=float)
        ]
        rows.append(
            {
                **key_values,
                "mean_repair_cost_usd": float(group["repair_cost_total_usd"].mean()),
                "mean_repair_time_days": float(group["repair_time_days"].mean()),
                "mean_recovery_time_days": recovery,
                "mean_loss_ratio": loss_ratio,
                "resilience_index_365d": float(np.mean(sample_resilience)),
            }
        )
    return pd.DataFrame(rows)


def run_resilience_assessment(config: StudyConfig, loss: pd.DataFrame) -> pd.DataFrame:
    """基于损失样本执行独立的韧性评估。

    本函数是韧性模块的对外入口，输入为已经完成或复用的损失评估样本，输出为各结构体系、
    强度水平和角钢费用情景下的功能恢复与韧性指标汇总。
    """

    return summarize_resilience(config, loss)
