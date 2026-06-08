"""OpenSeesPy 时程分析调度与 EDP 提取接口。"""

from __future__ import annotations

from pathlib import Path

import openseespy.opensees as ops

from .config import StudyConfig
from .edp import extract_edp
from .models import common_module_for_system, model_module_for_system
from .records import GroundMotion, read_motion_csv
from .utils import project_root


def _load_fem_modules(config: StudyConfig, system: str):
    """根据结构体系返回内置模型模块和共用分析函数。"""

    model = model_module_for_system(system, config.model_variant)
    return model, common_module_for_system(system)


def _ops_path(path: Path) -> str:
    """把文件路径转换为 OpenSees 更稳定的项目相对路径。"""

    try:
        return str(path.resolve().relative_to(project_root().resolve()))
    except ValueError:
        return str(path)


def _response_nodes_for_system(config: StudyConfig, system: str) -> tuple[list[int], int, list[int]]:
    if system == "model_SC_angle_mrf":
        floors = [story * 100 + 33 for story in range(1, config.num_stories + 1)]
        return floors, floors[-1], [11, 12, 13, 14, 15]
    floors = [story * 100 + 3 for story in range(1, config.num_stories + 1)]
    return floors, floors[-1], [1, 2, 3, 4, 5]


def configure_common_recorders(config: StudyConfig, system: str, data_dir: Path, motion_tag: int, include_hinges: bool) -> None:
    """配置两个模型共用的 OpenSees recorder。

    参数
    ----
    data_dir:
        当前记录的临时输出目录。
    motion_tag:
        地震动时间序列标签，用于保持 recorder 调用签名稳定。
    include_hinges:
        是否额外输出角钢零长度铰的转角和力。
    """

    floors, roof, base_nodes = _response_nodes_for_system(config, system)
    ops.recorder("Node", "-file", _ops_path(data_dir / "Disp_Floors.txt"), "-node", *floors, "-dof", 1, "disp")
    ops.recorder("Node", "-file", _ops_path(data_dir / "Disp_Roof.txt"), "-node", roof, "-dof", 1, "disp")
    for story, node in enumerate(floors, start=1):
        ops.recorder(
            "Node",
            "-file",
            _ops_path(data_dir / f"Accel_Floor{story}.txt"),
            "-node",
            node,
            "-dof",
            1,
            "accel",
        )
    ops.recorder("Node", "-file", _ops_path(data_dir / "BaseReact.txt"), "-node", *base_nodes, "-dof", 1, "reaction")
    if include_hinges:
        ops.recorder("Element", "-file", _ops_path(data_dir / "Hinge_Rotation.txt"), "-eleRange", 40000, 49999, "deformation")
        ops.recorder("Element", "-file", _ops_path(data_dir / "Hinge_Moment.txt"), "-eleRange", 40000, 49999, "force")


def run_single_motion(
    config: StudyConfig,
    system: str,
    record: GroundMotion,
    data_dir: Path,
    scale: float,
    motion_tag: int,
) -> dict[str, float | str | bool]:
    """对单条地震动执行非线性时程分析并返回 EDP 摘要。

    函数内部依次完成建模、重力分析、模态分析、Rayleigh 阻尼、地震动
    输入、recorder 设置、动力分析和 EDP 提取。
    """

    model, common = _load_fem_modules(config, system)
    data_dir.mkdir(parents=True, exist_ok=True)
    ops.wipe()
    status: dict[str, float | str | bool] = {
        "system": system,
        "level": record.level,
        "record": record.name,
        "scale": scale,
        "success": False,
        "collapse": False,
        "message": "",
    }
    try:
        model.build_model(config.materials)
        if system == "angle_mrf":
            common.assign_story_masses(master_y_mass=0.0, slave_y_mass=0.0)
            gravity_handler, system_name, modes = "Penalty", "UmfPack", 3
            transient_system, max_iter = "BandGeneral", 500
            damping_omegas = (0, 1)
        elif system == "model_SC_angle_mrf":
            gravity_handler, system_name, modes = "Plain", "BandGeneral", 3
            transient_system, max_iter = "UmfPack", 50
            damping_omegas = (0, 2)
        else:
            gravity_handler, system_name, modes = "Transformation", "BandGeneral", 5
            transient_system, max_iter = "UmfPack", 1000
            damping_omegas = (0, 1)
        common.apply_gravity_pattern()
        common.run_gravity_analysis(constraint_handler=gravity_handler, system_name=system_name)
        omegas, periods = common.run_modal_analysis(num_modes=modes)
        common.apply_rayleigh_damping(omegas[damping_omegas[0]], omegas[damping_omegas[1]])

        dt, acc = read_motion_csv(record.path)
        temp_file = data_dir / f"temp_accel_{motion_tag}.txt"
        common.write_acceleration_series(temp_file, acc.tolist())
        status["pga_g"] = float(max(abs(value) for value in acc) * scale)
        ops.timeSeries("Path", motion_tag, "-dt", dt, "-filePath", _ops_path(temp_file), "-factor", 9800.0 * scale)
        ops.pattern("UniformExcitation", 200, 1, "-accel", motion_tag)
        configure_common_recorders(config, system, data_dir, motion_tag, include_hinges=(system == "angle_mrf"))

        common.configure_transient_analysis(system_name=transient_system, max_iterations=max_iter)
        ok = common.run_transient_analysis(len(acc), dt, max_iterations=max_iter)
        status["success"] = ok == 0
        status["message"] = "ok" if ok == 0 else f"OpenSees analyze returned {ok}"
        status["T1_s"] = periods[0]
        status["T2_s"] = periods[1]
        edp = extract_edp(data_dir, config)
        status.update(edp)
        status["collapse"] = bool(ok != 0 or edp["max_pid"] >= config.loss.collapse_drift_ratio)
    except Exception as exc:
        status["message"] = repr(exc)
    finally:
        try:
            if "temp_file" in locals() and temp_file.exists():
                temp_file.unlink()
        except OSError:
            pass
        ops.wipe()
    return status


def run_time_history_set(
    config: StudyConfig,
    system: str,
    records: list[GroundMotion],
    output_root: Path,
    level: str,
    scale: float = 1.0,
) -> list[dict[str, float | str | bool]]:
    """批量运行一个结构体系在同一地震水准下的时程分析。"""

    rows = []
    for index, record in enumerate(records, start=1):
        data_dir = output_root / record.name
        row = run_single_motion(config, system, record, data_dir, scale=scale, motion_tag=index)
        row["level"] = level
        rows.append(row)
    return rows
