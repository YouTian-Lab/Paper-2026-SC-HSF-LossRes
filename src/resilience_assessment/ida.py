"""基于 MDOFModel 的增量动力分析（IDA）调度模块。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import MDOFModel
from MDOFModel.analysis import IDA as mdof_ida
from MDOFModel.analysis import ReadRecord as mdof_read_record
from MDOFModel.models.GeneralModelWrapper import GeneralModelWrapper

from .config import StudyConfig
from .models import model_angle_mrf, model_mrf, opensees_common
from .records import GroundMotion, pseudo_spectral_acceleration_g, read_motion_csv, select_seed_records
from .utils import project_root


G_FACTOR = 9800.0


@dataclass(frozen=True)
class PreparedRecord:
    """传递给 MDOFModel 的地震动记录索引。

    MDOFModel 的 ReadRecord 工具要求输入路径不带扩展名，并在内部自动查找
    ``.txt`` 或 ``.at2`` 文件。因此这里把项目内两列 CSV 记录复制为两列
    TXT，并把不带扩展名的路径交给 IDAAnalysis。
    """

    source: GroundMotion
    mdof_base_path: Path
    seed_sa_g: float


def _build_mrf_for_mdof() -> None:
    """建立普通 MRF 模型，供 GeneralModelWrapper 反复调用。"""

    model_mrf.build_model()


def _build_angle_mrf_for_mdof() -> None:
    """建立角钢 MRF 模型，并补充 MDOFModel 自动重力分析需要的楼层质量。"""

    model_angle_mrf.build_model()
    opensees_common.assign_story_masses(master_y_mass=0.0, slave_y_mass=0.0)


def create_general_model_wrapper(config: StudyConfig, system: str) -> GeneralModelWrapper:
    """按照 MDOFModel 示例创建通用 OpenSeesPy 模型适配器。

    参数
    ----
    config:
        研究配置对象。
    system:
        结构体系名称，当前支持 ``mrf`` 与 ``angle_mrf``。

    返回
    ----
    GeneralModelWrapper
        可由 ``MDOFModel.analysis.IDA.IDAAnalysis`` 直接操纵的模型对象。
    """

    floor_nodes = [story * 100 + 3 for story in range(1, config.num_stories + 1)]
    base_nodes = [1, 2, 3, 4, 5]
    build_func = _build_mrf_for_mdof if system == "mrf" else _build_angle_mrf_for_mdof
    wrapper = GeneralModelWrapper(
        build_model_func=build_func,
        floor_nodes=floor_nodes,
        story_heights=config.story_heights_mm,
        dof=1,
        base_nodes=base_nodes,
        g_factor=G_FACTOR,
    )
    # OpenSees 的 Path timeSeries 对中文工作目录不够稳健；这里只把求解器 scratch
    # 文件放到系统临时目录的 ASCII 子目录，正式输入、结果和图件仍保存在项目内。
    wrapper.TmpDir = Path(tempfile.gettempdir()) / "angle_frame_resilience" / "mdof_opensees" / system
    return wrapper


def _write_mdof_record(record: GroundMotion, target_base_path: Path) -> None:
    """把项目内 CSV 地震动写成 MDOFModel 可读取的两列 TXT 文件。"""

    dt, accel_g = read_motion_csv(record.path)
    time = np.arange(len(accel_g), dtype=float) * dt
    txt_path = target_base_path.with_suffix(".txt")
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(txt_path, np.column_stack([time, accel_g]), fmt="%.10e")


def prepare_mdof_records(
    config: StudyConfig,
    system: str,
    period_ref_s: float,
    max_records: int | None,
) -> list[PreparedRecord]:
    """选择种子记录并生成 MDOFModel IDA 所需的临时 TXT 输入。"""

    prepared: list[PreparedRecord] = []
    root = project_root()
    records = select_seed_records(config, system, level="SLE", max_records=max_records)
    for record in records:
        dt, accel_g = read_motion_csv(record.path)
        seed_sa_g = pseudo_spectral_acceleration_g(accel_g, dt, period_ref_s)
        if seed_sa_g <= 0.0:
            continue
        base_path = root / "tmp" / "mdof_records" / system / record.name
        _write_mdof_record(record, base_path)
        prepared.append(PreparedRecord(record, base_path, seed_sa_g))
    return prepared


def _use_fema_p695_default_records(config: StudyConfig) -> bool:
    """判断 IDA 是否使用 MDOFModel 内置 FEMA P-695 默认地震动。"""

    return config.ida_ground_motion_source.lower() in {
        "fema_p695",
        "fema_p695_default",
        "mdofmodel_default",
    }


def _default_fema_p695_record_paths(max_records: int | None = None) -> list[str]:
    """返回 MDOFModel 内置 FEMA P-695 默认记录的不带扩展名路径。"""

    fema_dir = Path(MDOFModel.__file__).parent / "Resources" / "FEMA_P-695_far-field_ground_motions"
    meta = pd.read_table(fema_dir / "MetaData.txt", sep=",")
    paths = [str(fema_dir / str(name).replace(".txt", "")) for name in meta["AccelXfile"].to_list()]
    return paths if max_records is None else paths[:max_records]


def _seed_sa_for_mdof_record(record_base_path: str, period_ref_s: float) -> float:
    """计算 MDOFModel 默认记录在参考周期处的原始谱加速度。"""

    with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        dt, _ = mdof_read_record.ReadRecord(record_base_path, temp_path.as_posix())
        accel_g = np.loadtxt(temp_path)
        if np.ndim(accel_g) == 0:
            accel_g = np.asarray([float(accel_g)])
        return pseudo_spectral_acceleration_g(np.asarray(accel_g, dtype=float), float(dt), period_ref_s)
    finally:
        temp_path.unlink(missing_ok=True)


def _parse_mdof_array(value: object) -> np.ndarray:
    """把 MDOFModel 输出中的数组列统一还原为 ``numpy.ndarray``。"""

    if isinstance(value, str):
        text = value.strip().strip("[]").replace(",", " ")
        return np.fromstring(text, sep=" ")
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=float)
    if pd.isna(value):
        return np.array([], dtype=float)
    return np.asarray([float(value)], dtype=float)


def _max_array_value(value: object) -> float:
    """返回数组型 EDP 列的最大绝对值。"""

    array = np.abs(_parse_mdof_array(value))
    return float(array.max()) if array.size else 0.0


def _add_story_columns(frame: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """从 MDOFModel 的数组列派生绘图和后续汇总常用的逐层 EDP 列。"""

    for idx, row in frame.iterrows():
        drift = _parse_mdof_array(row.get("MaxDrift"))
        accel = _parse_mdof_array(row.get("MaxAbsAccel")) / G_FACTOR
        res_drift = _parse_mdof_array(row.get("ResDrift"))
        max_res = float(np.max(np.abs(res_drift))) if res_drift.size else 0.0
        for story in range(1, config.num_stories + 1):
            frame.at[idx, f"pid_story_{story}"] = float(abs(drift[story - 1])) if story <= len(drift) else 0.0
            frame.at[idx, f"pfa_story_{story}_g"] = float(abs(accel[story - 1])) if story <= len(accel) else 0.0
            frame.at[idx, f"ridr_story_{story}"] = max_res
    return frame


def _normalize_mdof_ida(
    result: pd.DataFrame,
    config: StudyConfig,
    system: str,
    prepared_records: list[PreparedRecord] | None,
    period_ref_s: float,
) -> pd.DataFrame:
    """给 MDOFModel IDA 输出补充本项目统一使用的列名。"""

    frame = result.copy()
    prepared_records = prepared_records or []
    record_meta = {str(item.mdof_base_path): item for item in prepared_records}
    record_meta.update({item.mdof_base_path.resolve().as_posix(): item for item in prepared_records})
    seed_sa_cache: dict[str, float] = {}

    def _record_name(value: object) -> str:
        """返回统一的地震动记录名称。"""

        text = str(value)
        if text in record_meta:
            return record_meta[text].source.name
        normalized = Path(text).resolve().as_posix()
        if normalized in record_meta:
            return record_meta[normalized].source.name
        stem = Path(text).stem
        for item in prepared_records:
            if item.source.name == stem:
                return item.source.name
        return stem

    def _seed_sa(value: object) -> float:
        """返回记录的原始 Sa，用于保留 scale 输出列。"""

        text = str(value)
        if text in record_meta:
            return record_meta[text].seed_sa_g
        normalized = Path(text).resolve().as_posix()
        if normalized in record_meta:
            return record_meta[normalized].seed_sa_g
        if text not in seed_sa_cache:
            seed_sa_cache[text] = _seed_sa_for_mdof_record(text, period_ref_s)
        return seed_sa_cache[text]

    frame["system"] = system
    frame["IM_g"] = frame["IM"].astype(float)
    frame["record"] = frame["EQRecord"].map(_record_name)
    frame["seed_sa_g"] = frame["EQRecord"].map(_seed_sa)
    frame["scale"] = frame["IM_g"] / frame["seed_sa_g"]
    frame["success"] = frame["Iffinish"].astype(bool)
    frame["max_pid"] = frame["MaxDrift"].map(_max_array_value)
    frame["max_ridr"] = frame["ResDrift"].map(_max_array_value)
    frame["max_pfa_g"] = frame["MaxAbsAccel"].map(_max_array_value) / G_FACTOR
    frame["collapse"] = (~frame["success"]) | (frame["max_pid"] >= config.loss.collapse_drift_ratio)
    # 当前 MDOFModel 通用封装器不输出角钢铰转角，先用最大层间位移角作为角钢需求保守代理。
    frame["max_hinge_rotation"] = np.where(system == "angle_mrf", frame["max_pid"], 0.0)
    frame["source_backend"] = "MDOFModel.IDAAnalysis"
    return _add_story_columns(frame, config)


def _record_name_from_path(record_path: str) -> str:
    """从 MDOFModel 使用的不带扩展名路径中提取记录名。"""

    return Path(str(record_path)).stem


def _completed_records(existing: pd.DataFrame, system: str, im_values_g: list[float]) -> set[str]:
    """识别已经完成全部 IM 点的记录，供续跑时跳过。"""

    if existing.empty or "system" not in existing.columns or "record" not in existing.columns:
        return set()
    need = {float(value) for value in im_values_g}
    completed: set[str] = set()
    sub = existing.loc[existing["system"] == system]
    for record, group in sub.groupby("record"):
        have = {round(float(value), 8) for value in group["IM_g"].dropna().to_list()}
        target = {round(value, 8) for value in need}
        if target.issubset(have):
            completed.add(str(record))
    return completed


def _write_checkpoint(frames: list[pd.DataFrame], checkpoint_path: Path | None) -> None:
    """把当前已完成的 IDA 结果写入 checkpoint。"""

    if checkpoint_path is None or not frames:
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(checkpoint_path, index=False)


def _record_batches(records: list[str], batch_size: int) -> list[list[str]]:
    """按配置批量切分地震动记录。"""

    size = max(1, int(batch_size))
    return [records[index : index + size] for index in range(0, len(records), size)]


def expected_ida_case_index(config: StudyConfig) -> pd.MultiIndex:
    """返回当前配置下应有的 IDA ``system-record-IM`` 组合索引。

    该函数只做轻量的记录清单检查，不建立 OpenSees 模型，供 ``main.py`` 默认
    判断是否可以复用既有 IDA 结果。
    """

    case_tuples: list[tuple[str, str, float]] = []
    for system in config.systems:
        if _use_fema_p695_default_records(config):
            record_names = [
                _record_name_from_path(path)
                for path in _default_fema_p695_record_paths(config.ida_max_records)
            ]
        else:
            records = select_seed_records(config, system, level="SLE", max_records=config.ida_max_records)
            record_names = [record.name for record in records]
        for record_name in record_names:
            for im_value in config.ida_im_values_g:
                case_tuples.append((system, record_name, round(float(im_value), 8)))
    return pd.MultiIndex.from_tuples(case_tuples, names=["system", "record", "IM_g"])


def ida_results_are_complete(config: StudyConfig, ida_path: Path) -> bool:
    """检查现有 IDA 结果是否覆盖当前配置要求的全部工况。"""

    if not ida_path.exists():
        return False
    try:
        existing = pd.read_csv(ida_path)
    except Exception:
        return False
    required_columns = {"system", "record", "IM_g"}
    if existing.empty or not required_columns.issubset(existing.columns):
        return False

    expected = expected_ida_case_index(config)
    normalized = existing.loc[:, ["system", "record", "IM_g"]].copy()
    normalized["IM_g"] = normalized["IM_g"].astype(float).round(8)
    existing_index = pd.MultiIndex.from_frame(normalized.drop_duplicates())
    return expected.isin(existing_index).all()


def run_ida(
    config: StudyConfig,
    period_ref_s: float,
    im_values_g: list[float],
    max_records: int | None = None,
    checkpoint_path: Path | None = None,
) -> pd.DataFrame:
    """运行两个结构体系的 IDA 分析。

    本函数参考 MDOFModel 的 ``Example4_GeneralModel_IDA``，用
    ``GeneralModelWrapper`` 操纵既有 OpenSeesPy 模型，用 ``IDAAnalysis``
    负责记录缩放、逐 IM 分析和 EDP 提取。
    """

    frames: list[pd.DataFrame] = []
    existing = pd.DataFrame()
    if checkpoint_path is not None and checkpoint_path.exists():
        existing = pd.read_csv(checkpoint_path)
        if not existing.empty:
            frames.append(existing)

    for system in config.systems:
        if _use_fema_p695_default_records(config):
            prepared = None
            record_paths = _default_fema_p695_record_paths(max_records)
            record_names = [_record_name_from_path(path) for path in record_paths]
        else:
            prepared = prepare_mdof_records(config, system, period_ref_s, max_records)
            if not prepared:
                continue
            record_paths = [str(item.mdof_base_path) for item in prepared]
            record_names = [item.source.name for item in prepared]

        done = _completed_records(pd.concat(frames, ignore_index=True) if frames else existing, system, im_values_g)
        pending_paths = [path for path, name in zip(record_paths, record_names) if name not in done]
        if not pending_paths:
            continue

        for batch in _record_batches(pending_paths, config.ida_batch_size):
            wrapper = create_general_model_wrapper(config, system)
            analyzer = mdof_ida.IDAAnalysis(wrapper)
            raw = analyzer.Analyze(
                IM_list=[float(value) for value in im_values_g],
                period=float(period_ref_s),
                EQRecordfile_list=batch,
                DeltaT="AsInRecord",
                NumPool=min(max(1, config.ida_num_pool), len(batch)),
            )
            if prepared is None:
                prepared_batch = None
            else:
                prepared_map = {str(item.mdof_base_path): item for item in prepared}
                prepared_batch = [prepared_map[path] for path in batch if path in prepared_map]
            frames.append(_normalize_mdof_ida(raw, config, system, prepared_batch, period_ref_s))
            _write_checkpoint(frames, checkpoint_path)

    if not frames:
        return pd.DataFrame()
    final = pd.concat(frames, ignore_index=True)
    if {"system", "record", "IM_g"}.issubset(final.columns):
        final = final.drop_duplicates(subset=["system", "record", "IM_g"], keep="last").reset_index(drop=True)
    _write_checkpoint([final], checkpoint_path)
    return final
