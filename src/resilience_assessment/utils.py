"""项目路径、文件读取和概率计算等通用工具。"""

from __future__ import annotations

from importlib import metadata
import math
from pathlib import Path

import numpy as np


def project_root() -> Path:
    """返回项目根目录。"""

    return Path(__file__).resolve().parents[2]


def ensure_project_dirs(root: Path) -> None:
    """创建研究工程约定的基础目录。"""

    for dirname in ["data", "docs", "figures", "results", "tmp"]:
        (root / dirname).mkdir(parents=True, exist_ok=True)


def installed_package_version(package_name: str) -> str:
    """返回当前虚拟环境中指定 Python 包的版本号。

    版本号会写入长耗时分析的缓存签名，避免升级第三方分析后端后误复用旧结果。
    """

    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "unknown"


def safe_readtxt(path: Path) -> np.ndarray:
    """安全读取 OpenSees 文本输出。

    文件不存在或为空时返回空矩阵，避免单条分析失败影响批量汇总。
    """

    if not path.exists() or path.stat().st_size == 0:
        return np.empty((0, 0))
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            values = []
            for item in line.split():
                try:
                    values.append(float(item))
                except ValueError:
                    continue
            if values:
                rows.append(values)
    if not rows:
        return np.empty((0, 0))
    width = max(len(row) for row in rows)
    data = np.full((len(rows), width), np.nan)
    for row_index, row in enumerate(rows):
        data[row_index, : len(row)] = row
    return data


def lognormal_exceedance(demand: float, median: float, beta: float) -> float:
    """计算对数正态易损函数的超越概率。"""

    if demand <= 0.0 or median <= 0.0:
        return 0.0
    z = (math.log(demand) - math.log(median)) / (beta * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))
