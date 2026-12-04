"""地震动记录读取、筛选和反应谱计算工具。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import StudyConfig
from .utils import project_root


# 可选设计水准分析所用的项目地震动目录。
GROUND_MOTION_DIR = "data/ground_motions"


@dataclass(frozen=True)
class GroundMotion:
    """单条地震动记录的索引信息。"""

    path: Path
    name: str
    level: str
    system: str


def ground_motion_root(config: StudyConfig, system: str) -> Path:
    """返回项目内指定结构体系的地震动目录。

    参数
    ----
    config:
        研究配置。
    system:
        结构体系名称。若该体系没有独立记录目录，则回退到兼容体系目录。
    """

    root = project_root() / config.ground_motion_dir
    preferred = root / system
    if preferred.exists():
        return preferred

    fallback_systems = {
        "model_SC_angle_mrf": ("angle_mrf", "mrf"),
    }
    for fallback in fallback_systems.get(system, ()): 
        candidate = root / fallback
        if candidate.exists():
            return candidate
    return preferred


def select_seed_records(
    config: StudyConfig,
    system: str,
    level: str = "SLE",
    max_records: int | None = None,
) -> list[GroundMotion]:
    """按结构体系和地震水准选择种子地震动。

    参数
    ----
    config:
        研究配置。
    system:
        结构体系名称。
    level:
        地震水准名称。
    max_records:
        可选的记录数量上限，主要用于快速验证。
    """

    folder = ground_motion_root(config, system) / level
    files = sorted(folder.glob("*.csv"))
    if max_records is not None:
        files = files[:max_records]
    return [GroundMotion(path=file, name=file.stem, level=level, system=system) for file in files]


def read_motion_csv(path: Path) -> tuple[float, np.ndarray]:
    """读取两列 CSV 地震动文件。

    文件第一列为时间，第二列为加速度，返回时间步长和加速度数组。
    """

    raw = np.loadtxt(path, delimiter=",")
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(f"Invalid ground motion CSV: {path}")
    dt = float(raw[1, 0] - raw[0, 0])
    return dt, raw[:, 1].astype(float)


def pseudo_spectral_acceleration_g(accel_g: np.ndarray, dt: float, period_s: float, damping: float = 0.05) -> float:
    """计算单自由度弹性伪谱加速度。

    这里使用平均加速度 Newmark 积分，输入和输出均采用 g 作为加速度单位。
    """

    if period_s <= 0.0:
        return float(np.max(np.abs(accel_g)))
    omega = 2.0 * np.pi / period_s
    mass = 1.0
    stiffness = omega * omega
    damping_c = 2.0 * damping * omega
    gamma = 0.5
    beta = 0.25
    ag = accel_g * 9.80665
    u = 0.0
    v = 0.0
    a_rel = -ag[0]
    max_abs_u = 0.0
    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = dt * (gamma / (2.0 * beta) - 1.0)
    k_eff = stiffness + a0 * mass + a1 * damping_c
    for value in ag[1:]:
        p_eff = -value + mass * (a0 * u + a2 * v + a3 * a_rel) + damping_c * (a1 * u + a4 * v + a5 * a_rel)
        u_new = p_eff / k_eff
        a_new = a0 * (u_new - u) - a2 * v - a3 * a_rel
        v_new = v + dt * ((1.0 - gamma) * a_rel + gamma * a_new)
        u, v, a_rel = u_new, v_new, a_new
        max_abs_u = max(max_abs_u, abs(u))
    return float((omega * omega * max_abs_u) / 9.80665)
