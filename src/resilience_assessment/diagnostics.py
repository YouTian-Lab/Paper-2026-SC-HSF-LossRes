"""单工况动力分析诊断工具。

本模块用于对指定体系、指定地震动和指定谱加速度强度进行一次独立的 OpenSeesPy
动力时程分析，并输出用于检查模型正确性的局部构件响应。当前主要服务于普通
MRF 的 IMK 梁端节点验证：读取一条 FEMA P-695 默认地震波，按模型一阶周期缩放
到目标 Sa，记录底层 8 个 IMK 梁端铰的转角-弯矩滞回曲线。

输入：
    - ``data/default_config.json`` 中的模型、材料和分析配置；
    - MDOFModel 内置 FEMA P-695 地震动；
    - 目标强度 ``target_sa_g``。

输出：
    - ``results/diagnostic_mrf_imk_1p2g_summary.csv``：单工况整体响应摘要；
    - ``results/diagnostic_mrf_imk_1p2g_bottom_hinge_hysteresis.csv``：底层铰逐时程滞回数据；
    - ``figures/diagnostic_mrf_imk_1p2g_bottom_hinge_hysteresis.pdf``：底层铰滞回图。
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openseespy.opensees as ops
import pandas as pd
from MDOFModel.analysis import IDA_2D as mdof_ida_2d
from MDOFModel.analysis import ReadRecord as mdof_read_record

from .config import StudyConfig
from .edp import extract_edp
from .ida import _record_name_from_path
from .models import model_mrf_imk, opensees_common
from .models.opensees_imk_common import MRF_BEAM_HINGE_ELE_BASE
from .records import pseudo_spectral_acceleration_g
from .runner import configure_common_recorders
from .utils import project_root


def _ops_path(path: Path) -> str:
    """把路径转换为 OpenSees recorder 更容易处理的项目相对路径。"""

    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return str(path)


def _safe_record_name(name: str) -> str:
    """把地震动名称转换为适合文件名使用的安全字符串。"""

    return "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in name)


def _select_fema_record_by_name(record_name: str | None = None) -> str:
    """选择一条 FEMA P-695 单分量记录，默认优先使用 IDA 中第一条 1.2g 成功记录。"""

    records = mdof_ida_2d.load_fema_records(bidir=False)
    if record_name is not None:
        for record in records:
            if _record_name_from_path(record) == record_name:
                return record
        raise ValueError(f"未在 FEMA P-695 默认记录中找到地震波：{record_name}")

    ida_path = project_root() / "results" / "ida_results.csv"
    if ida_path.exists():
        ida = pd.read_csv(ida_path)
        candidates = ida[
            (ida.get("system") == "mrf")
            & np.isclose(ida.get("IM_g", np.nan).astype(float), 1.2)
            & ida.get("success", False).astype(bool)
            & (~ida.get("collapse", True).astype(bool))
        ]
        if not candidates.empty and "record_x" in candidates.columns:
            selected_name = str(candidates.iloc[0]["record_x"])
            for record in records:
                if _record_name_from_path(record) == selected_name:
                    return record

    return records[0]


def _load_mdof_record(record_base_path: str, output_dir: Path) -> tuple[float, np.ndarray]:
    """用 MDOFModel 的 ReadRecord 工具读取 FEMA P-695 地震动，返回 dt 和 g 单位加速度。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    record_file = output_dir / "record_accel_g.txt"
    dt, _ = mdof_read_record.ReadRecord(record_base_path, record_file.as_posix())
    accel_g = np.loadtxt(record_file)
    if np.ndim(accel_g) == 0:
        accel_g = np.asarray([float(accel_g)])
    return float(dt), np.asarray(accel_g, dtype=float)


def _bottom_imk_hinge_tags() -> list[tuple[str, int]]:
    """返回底层 8 个 IMK 梁端铰的 EDP 名称和 OpenSees 单元编号。"""

    tags: list[tuple[str, int]] = []
    edp_index = 1
    for bay in range(1, 5):
        for side in (1, 2):
            tag = MRF_BEAM_HINGE_ELE_BASE + 1 * 100 + bay * 10 + side
            tags.append((f"PRA{edp_index}", tag))
            edp_index += 1
    return tags


def _recorder_rotation_column(values: np.ndarray, element_index: int, element_count: int) -> int:
    """返回指定 IMK 铰在 deformation recorder 中的转角列。"""

    column_count = int(values.shape[1])
    if column_count >= element_count * 3:
        return element_index * 3 + 2
    return element_index


def _recorder_moment_column(values: np.ndarray, element_index: int, element_count: int) -> int:
    """返回指定 IMK 铰在 force recorder 中的端部弯矩列。"""

    column_count = int(values.shape[1])
    if column_count >= element_count * 6:
        return element_index * 6 + 5
    if column_count >= element_count * 3:
        return element_index * 3 + 2
    return element_index


def _load_recorder_matrix(path: Path) -> np.ndarray:
    """读取 OpenSees recorder 输出并保证结果为二维数组。"""

    values = np.loadtxt(path)
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    return values


def _assemble_hinge_hysteresis(data_dir: Path, tags: list[tuple[str, int]]) -> pd.DataFrame:
    """把底层 IMK 铰 recorder 输出整理成长表，便于检查和绘图。"""

    rotations = _load_recorder_matrix(data_dir / "Bottom_IMK_Hinge_Rotation.txt")
    forces = _load_recorder_matrix(data_dir / "Bottom_IMK_Hinge_Force.txt")
    step_count = min(len(rotations), len(forces))
    rotations = rotations[:step_count, :]
    forces = forces[:step_count, :]
    rows: list[dict[str, float | int | str]] = []
    for index, (edp, tag) in enumerate(tags):
        rotation_col = _recorder_rotation_column(rotations, index, len(tags))
        moment_col = _recorder_moment_column(forces, index, len(tags))
        theta = rotations[:, rotation_col]
        moment_kn_m = forces[:, moment_col] / 1.0e6
        for step, (rotation, moment) in enumerate(zip(theta, moment_kn_m)):
            rows.append(
                {
                    "step": step,
                    "edp": edp,
                    "element": tag,
                    "rotation_rad": float(rotation),
                    "moment_kN_m": float(moment),
                }
            )
    return pd.DataFrame(rows)


def _plot_bottom_hinge_hysteresis(frame: pd.DataFrame, figure_path: Path) -> None:
    """绘制底层 8 个 IMK 梁端铰的转角-弯矩滞回曲线。"""

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(16 / 2.54, 8 / 2.54), sharex=True, sharey=True)
    color = "#fcbb44"
    for ax, (edp, group) in zip(axes.flat, frame.groupby("edp", sort=True)):
        ax.plot(group["rotation_rad"], group["moment_kN_m"], color=color, linewidth=0.8)
        ax.axhline(0.0, color="0.75", linewidth=0.5)
        ax.axvline(0.0, color="0.75", linewidth=0.5)
        ax.set_title(edp, fontsize=8)
        ax.tick_params(labelsize=7)
    fig.supxlabel("Rotation (rad)", fontsize=9)
    fig.supylabel("Moment (kN m)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figure_path)
    fig.savefig(figure_path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def run_mrf_imk_single_record_diagnostic(
    config: StudyConfig,
    target_sa_g: float = 1.2,
    record_name: str | None = None,
) -> dict[str, float | str | bool]:
    """运行普通 IMK 框架单条地震波动力分析，并输出底层 IMK 铰滞回曲线。

    参数
    ----
    config:
        研究配置对象，使用其中的材料、楼层和动力分析参数。
    target_sa_g:
        目标谱加速度，按普通 MRF 一阶周期 ``T1`` 缩放，单位为 g。
    record_name:
        FEMA P-695 记录名称；为 ``None`` 时自动选择已有 IDA 中 1.2g 成功记录的第一条。

    返回
    ----
    dict
        包含周期、缩放系数、最大层间位移角和输出文件路径的摘要。
    """

    root = project_root()
    record_base_path = _select_fema_record_by_name(record_name)
    selected_record_name = _record_name_from_path(record_base_path)
    safe_name = _safe_record_name(selected_record_name)
    data_dir = root / "tmp" / "diagnostics" / f"mrf_imk_{safe_name}_{target_sa_g:g}g"
    result_summary_path = root / "results" / "diagnostic_mrf_imk_1p2g_summary.csv"
    result_hysteresis_path = root / "results" / "diagnostic_mrf_imk_1p2g_bottom_hinge_hysteresis.csv"
    figure_path = root / "figures" / "diagnostic_mrf_imk_1p2g_bottom_hinge_hysteresis.pdf"
    data_dir.mkdir(parents=True, exist_ok=True)

    ops.wipe()
    summary: dict[str, float | str | bool] = {
        "system": "mrf",
        "model_variant": "imk",
        "record": selected_record_name,
        "target_sa_g": float(target_sa_g),
        "success": False,
        "message": "",
    }
    try:
        model_mrf_imk.build_model(config.materials)
        opensees_common.apply_gravity_pattern()
        opensees_common.run_gravity_analysis(constraint_handler="Transformation", system_name="BandGeneral")
        omegas, periods = opensees_common.run_modal_analysis(num_modes=5)
        opensees_common.apply_rayleigh_damping(omegas[0], omegas[1])

        dt, accel_g = _load_mdof_record(record_base_path, data_dir)
        seed_sa_g = pseudo_spectral_acceleration_g(accel_g, dt, float(periods[0]))
        scale = float(target_sa_g) / max(seed_sa_g, 1.0e-12)
        accel_file = data_dir / "scaled_record_input_g.txt"
        opensees_common.write_acceleration_series(accel_file, accel_g.tolist())

        motion_tag = 9001
        ops.timeSeries("Path", motion_tag, "-dt", dt, "-filePath", _ops_path(accel_file), "-factor", 9800.0 * scale)
        ops.pattern("UniformExcitation", 9002, 1, "-accel", motion_tag)
        configure_common_recorders(config, "mrf", data_dir, motion_tag, include_hinges=False)

        bottom_tags = _bottom_imk_hinge_tags()
        tag_values = [tag for _, tag in bottom_tags]
        ops.recorder(
            "Element",
            "-file",
            _ops_path(data_dir / "Bottom_IMK_Hinge_Rotation.txt"),
            "-ele",
            *tag_values,
            "deformation",
        )
        ops.recorder(
            "Element",
            "-file",
            _ops_path(data_dir / "Bottom_IMK_Hinge_Force.txt"),
            "-ele",
            *tag_values,
            "force",
        )

        opensees_common.configure_transient_analysis(system_name="UmfPack", max_iterations=1000)
        ok = opensees_common.run_transient_analysis(len(accel_g), dt, max_iterations=1000)
        edp = extract_edp(data_dir, config)
        hysteresis = _assemble_hinge_hysteresis(data_dir, bottom_tags)
        result_hysteresis_path.parent.mkdir(parents=True, exist_ok=True)
        hysteresis.to_csv(result_hysteresis_path, index=False, encoding="utf-8-sig")
        _plot_bottom_hinge_hysteresis(hysteresis, figure_path)

        summary.update(
            {
                "success": bool(ok == 0),
                "message": "ok" if ok == 0 else f"OpenSees analyze returned {ok}",
                "T1_s": float(periods[0]),
                "T2_s": float(periods[1]),
                "dt_s": float(dt),
                "num_steps": int(len(accel_g)),
                "seed_sa_g": float(seed_sa_g),
                "scale": float(scale),
                "scaled_pga_g": float(np.max(np.abs(accel_g)) * scale),
                "max_pid": float(edp["max_pid"]),
                "max_ridr": float(edp["max_ridr"]),
                "max_pfa_g": float(edp["max_pfa_g"]),
                "max_hinge_rotation_rad": float(hysteresis["rotation_rad"].abs().max()),
                "max_hinge_moment_kN_m": float(hysteresis["moment_kN_m"].abs().max()),
                "data_dir": str(data_dir),
                "hysteresis_csv": str(result_hysteresis_path),
                "figure_pdf": str(figure_path),
                "figure_png": str(figure_path.with_suffix(".png")),
            }
        )
    except Exception as exc:
        summary["message"] = repr(exc)
        raise
    finally:
        pd.DataFrame([summary]).to_csv(result_summary_path, index=False, encoding="utf-8-sig")
        ops.wipe()

    return summary
