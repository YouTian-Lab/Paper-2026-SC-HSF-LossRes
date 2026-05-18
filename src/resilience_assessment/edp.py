"""从 OpenSees recorder 文件提取工程需求参数 EDP。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import StudyConfig
from .utils import safe_readtxt

G_MM = 9800.0


def _values(data: np.ndarray, *, has_time_if_cols: int | None = None) -> np.ndarray:
    """从 recorder 数据中剥离时间列并返回数值矩阵。"""

    if data.size == 0:
        return np.array([])
    if data.shape[1] == 1:
        return data[:, 0]
    if has_time_if_cols is not None and data.shape[1] == has_time_if_cols:
        return data[:, 1:]
    if data.shape[1] == 2:
        return data[:, 1]
    return data


def extract_edp(data_dir: Path, config: StudyConfig) -> dict[str, float]:
    """提取峰值层间位移角、残余层间位移角、楼层加速度等 EDP。

    参数
    ----
    data_dir:
        单条记录的 OpenSees recorder 输出目录。
    config:
        研究配置，用于层数和层高换算。
    """

    pid_by_story: list[float] = []
    ridr_by_story: list[float] = []
    floor_disp = safe_readtxt(data_dir / "Disp_Floors.txt")
    if floor_disp.size:
        disp_values = _values(floor_disp, has_time_if_cols=config.num_stories + 1)
        if disp_values.ndim == 1:
            disp_values = disp_values.reshape(-1, 1)
        previous = np.zeros(disp_values.shape[0])
        for story in range(1, config.num_stories + 1):
            current = disp_values[:, story - 1]
            drift_values = (current - previous) / config.story_heights_mm[story - 1]
            pid_by_story.append(float(np.nanmax(np.abs(drift_values))))
            ridr_by_story.append(float(abs(drift_values[~np.isnan(drift_values)][-1])))
            previous = current
    else:
        for story in range(1, config.num_stories + 1):
            drift = safe_readtxt(data_dir / f"Drift_Story{story}.txt")
            if drift.size:
                values = _values(drift)
                pid_by_story.append(float(np.nanmax(np.abs(values))))
                valid_values = values[~np.isnan(values)]
                ridr_by_story.append(float(abs(valid_values[-1])))
            else:
                pid_by_story.append(float("nan"))
                ridr_by_story.append(float("nan"))

    pfa_by_story: list[float] = []
    for story in range(1, config.num_stories + 1):
        accel = safe_readtxt(data_dir / f"Accel_Floor{story}.txt")
        if accel.size:
            values = _values(accel)
            pfa_by_story.append(float(np.nanmax(np.abs(values)) / G_MM))
        else:
            pfa_by_story.append(float("nan"))

    roof = safe_readtxt(data_dir / "Disp_Roof.txt")
    roof_drift = float("nan")
    if roof.size:
        roof_drift = float(np.nanmax(np.abs(_values(roof))) / config.total_height_mm)

    base = safe_readtxt(data_dir / "BaseReact.txt")
    base_shear_kn = float("nan")
    if base.size:
        base_values = _values(base, has_time_if_cols=6)
        if base_values.ndim == 1:
            base_values = base_values.reshape(-1, 1)
        base_shear_kn = float(np.nanmax(np.abs(np.nansum(base_values, axis=1))) / 1000.0)

    hinge_rot = safe_readtxt(data_dir / "Hinge_Rotation.txt")
    max_hinge_rotation = 0.0
    if hinge_rot.size:
        hinge_values = _values(hinge_rot)
        max_hinge_rotation = float(np.nanmax(np.abs(hinge_values)))

    result: dict[str, float] = {
        "max_pid": float(np.nanmax(pid_by_story)),
        "max_ridr": float(np.nanmax(ridr_by_story)),
        "max_pfa_g": float(np.nanmax(pfa_by_story)),
        "roof_drift": roof_drift,
        "base_shear_kn": base_shear_kn,
        "max_hinge_rotation": max_hinge_rotation,
    }
    for story, value in enumerate(pid_by_story, start=1):
        result[f"pid_story_{story}"] = value
    for story, value in enumerate(ridr_by_story, start=1):
        result[f"ridr_story_{story}"] = value
    for story, value in enumerate(pfa_by_story, start=1):
        result[f"pfa_story_{story}_g"] = value
    return result
