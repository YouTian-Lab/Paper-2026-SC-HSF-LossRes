"""基于 MDOFModel 的增量动力分析（IDA）调度模块。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np
import openseespy.opensees as ops
import pandas as pd
import MDOFModel
from MDOFModel.analysis import IDA as mdof_ida
from MDOFModel.analysis import ReadRecord as mdof_read_record
from MDOFModel.models.GeneralModelWrapper import GeneralModelWrapper

from .components import angle_rotation_edp_types
from .config import StudyConfig
from .models import model_angle_mrf, model_mrf, opensees_common
from .records import GroundMotion, pseudo_spectral_acceleration_g, read_motion_csv, select_seed_records
from .utils import project_root


G_FACTOR = 9800.0
ANGLE_IDA_SCHEMA = "angle_rotation_pra8_v1"
BASE_IDA_SCHEMA = "standard_edp_v1"


def _angle_rotation_positions(config: StudyConfig) -> tuple[tuple[str, int, int], ...]:
    """按配置返回角钢节点铰 EDP 与模型梁端位置的对应关系。"""

    edp_types = angle_rotation_edp_types(config)
    positions = tuple(
        (bay, side)
        for bay in range(1, int(config.components.bay_count_per_frame) + 1)
        for side in (1, 2)
    )
    if int(config.custom_angle.hinge_positions_per_frame) != len(positions):
        raise ValueError("custom_angle.hinge_positions_per_frame 必须等于 components.bay_count_per_frame × 2。")
    if len(edp_types) != int(config.custom_angle.hinge_positions_per_frame):
        raise ValueError("custom_angle.edp_types 数量必须等于 custom_angle.hinge_positions_per_frame。")
    return tuple((edp, bay, side) for edp, (bay, side) in zip(edp_types, positions))


def _angle_rotation_attrs(config: StudyConfig) -> dict[str, str]:
    """返回 MDOFModel wrapper 中自定义角钢转角 EDP 的属性名。"""

    return {edp: f"PeakAngleRotationByStory{edp}" for edp in angle_rotation_edp_types(config)}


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


def _angle_hinge_tags_by_edp(config: StudyConfig) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """返回角钢零长度转动铰单元按梁端 EDP 分组后的标签。

    ``create_angle_beam_assemblies`` 中的标签规则为
    ``40000 + story * 100 + bay * 10 + side``，每层 4 跨、每跨左右两个
    可更换角钢转动铰。这里按 ``PRA1`` 至 ``PRA8`` 显式列出标签，保证
    recorder 输出列与后处理分组一致。
    """

    return tuple(
        (
            edp,
            tuple(
                40000 + story * 100 + bay * 10 + side
                for story in range(1, config.num_stories + 1)
            ),
        )
        for edp, bay, side in _angle_rotation_positions(config)
    )


@dataclass(frozen=True)
class AngleRotationRecorderSetup:
    """可被 multiprocessing pickle 的角钢转角 recorder 注册器。"""

    element_tags: tuple[int, ...]

    def __call__(self, tmp_dir: Path) -> None:
        """注册角钢零长度转动铰变形 recorder。"""
        ops.recorder(
            "Element",
            "-file",
            (tmp_dir / "angle_rotation.out").as_posix(),
            "-ele",
            *self.element_tags,
            "deformation",
        )


@dataclass(frozen=True)
class AngleRotationPostProcess:
    """可被 multiprocessing pickle 的角钢转角后处理器。"""

    num_stories: int
    element_tags: tuple[int, ...]
    edp_element_tags: tuple[tuple[str, tuple[int, ...]], ...]
    edp_types: tuple[str, ...]
    edp_attrs: dict[str, str]

    def __call__(self, model: GeneralModelWrapper, tmp_dir: Path) -> None:
        """读取转角 recorder，并汇总为每个梁端位置的逐层峰值转角。"""

        recorder_path = tmp_dir / "angle_rotation.out"
        if not recorder_path.exists() or recorder_path.stat().st_size == 0:
            for edp in self.edp_types:
                setattr(model, self.edp_attrs[edp], [0.0] * self.num_stories)
            return

        try:
            values = np.loadtxt(recorder_path)
        except Exception:
            for edp in self.edp_types:
                setattr(model, self.edp_attrs[edp], [0.0] * self.num_stories)
            return

        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.shape[1] < len(self.element_tags) and values.shape[0] == len(self.element_tags):
            values = values.T

        tag_index = {tag: index for index, tag in enumerate(self.element_tags)}
        for edp, tags in self.edp_element_tags:
            story_peak_rotations: list[float] = []
            attr_name = self.edp_attrs[edp]
            for tag in tags:
                index = tag_index.get(tag)
                if index is None or index >= values.shape[1]:
                    story_peak_rotations.append(0.0)
                    continue
                tag_values = np.abs(values[:, index])
                story_peak_rotations.append(float(np.nanmax(tag_values)) if tag_values.size else 0.0)
            setattr(model, attr_name, story_peak_rotations)


def _flatten_angle_hinge_tags(edp_tags: tuple[tuple[str, tuple[int, ...]], ...]) -> tuple[int, ...]:
    """按 recorder 需要的顺序展开角钢转角铰单元标签，并去除重复项。"""

    tags: list[int] = []
    seen: set[int] = set()
    for _, grouped_tags in edp_tags:
        for tag in grouped_tags:
            if tag in seen:
                continue
            seen.add(tag)
            tags.append(tag)
    return tuple(tags)


def _max_angle_rotation_from_row(row: pd.Series, config: StudyConfig) -> float:
    """返回一行 IDA 结果中 8 个梁端转角 EDP 的最大绝对值。"""

    values = [
        _max_array_value(row.get(edp))
        for edp in angle_rotation_edp_types(config)
        if edp in row.index
    ]
    return max(values) if values else 0.0


def _angle_edp_arrays(row: pd.Series, config: StudyConfig) -> dict[str, np.ndarray]:
    """把一行 IDA 结果中的 ``PRA1`` 至 ``PRA8`` 还原为数组。"""

    return {
        edp: _parse_mdof_array(row.get(edp))
        for edp in angle_rotation_edp_types(config)
        if edp in row.index
    }


def _configure_angle_rotation_edp(wrapper: GeneralModelWrapper, config: StudyConfig) -> None:
    """给角钢框架的 MDOFModel wrapper 增加自定义转角 EDP。

    MDOFModel 0.6.0 支持在 ``GeneralModelWrapper`` 上注册自定义 recorder 和
    后处理函数；这里把 4 跨左右梁端零长度转动铰分别汇总为 ``PRA1`` 至
    ``PRA8``，每个 EDP 都包含 1--6 层的峰值绝对转角。
    """

    edp_tags = _angle_hinge_tags_by_edp(config)
    all_tags = _flatten_angle_hinge_tags(edp_tags)
    edp_types = angle_rotation_edp_types(config)
    edp_attrs = _angle_rotation_attrs(config)
    wrapper.extra_recorder_setup = AngleRotationRecorderSetup(all_tags)
    wrapper.extra_post_process = AngleRotationPostProcess(config.num_stories, all_tags, edp_tags, edp_types, edp_attrs)


def _extra_edp_for_system(system: str, config: StudyConfig) -> dict[str, str] | None:
    """返回传给 MDOFModel IDA 的自定义 EDP 配置。"""

    if system == "angle_mrf":
        return _angle_rotation_attrs(config)
    return None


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
    if system == "angle_mrf":
        _configure_angle_rotation_edp(wrapper, config)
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
        angle_rotations = _angle_edp_arrays(row, config)
        max_res = float(np.max(np.abs(res_drift))) if res_drift.size else 0.0
        for story in range(1, config.num_stories + 1):
            frame.at[idx, f"pid_story_{story}"] = float(abs(drift[story - 1])) if story <= len(drift) else 0.0
            frame.at[idx, f"pfa_story_{story}_g"] = float(abs(accel[story - 1])) if story <= len(accel) else 0.0
            frame.at[idx, f"ridr_story_{story}"] = max_res
            story_angle_values: list[float] = []
            for edp, angle_rotation in angle_rotations.items():
                value = float(abs(angle_rotation[story - 1])) if story <= len(angle_rotation) else 0.0
                frame.at[idx, f"angle_rotation_{edp.lower()}_story_{story}"] = value
                story_angle_values.append(value)
            if story_angle_values:
                frame.at[idx, f"angle_rotation_story_{story}"] = max(story_angle_values)
    return frame


def _failed_mdof_rows(
    config: StudyConfig,
    system: str,
    record_paths: list[str],
    im_values_g: list[float],
    error: Exception,
) -> pd.DataFrame:
    """生成单个或少量失败 IDA 工况的占位结果。

    MDOFModel 在 recorder 后处理阶段偶尔会因为某个楼层文件行数不同而抛出异常。此时
    项目侧把对应 ``record-IM`` 标记为未完成，后续倒塌和损失流程会按失败工况处理，
    但不会让整组并行记录丢失。
    """

    zero_story = np.zeros(config.num_stories, dtype=float)
    rows: list[dict[str, object]] = []
    for record_path in record_paths:
        for im_value in im_values_g:
            row: dict[str, object] = {
                "IM": float(im_value),
                "EQRecord": record_path,
                "MaxDrift": zero_story.copy(),
                "MaxAbsAccel": zero_story.copy(),
                "MaxRelativeAccel": zero_story.copy(),
                "MaxAbsVel": zero_story.copy(),
                "ResDrift": zero_story.copy(),
                "Iffinish": False,
                "tCurrent": 0.0,
                "TotalTime": 0.0,
                "analysis_error": str(error),
            }
            if system == "angle_mrf":
                for edp in angle_rotation_edp_types(config):
                    row[edp] = zero_story.copy()
            rows.append(row)
    return pd.DataFrame(rows)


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
    if system == "angle_mrf":
        if set(angle_rotation_edp_types(config)).issubset(frame.columns):
            frame["max_hinge_rotation"] = frame.apply(lambda row: _max_angle_rotation_from_row(row, config), axis=1)
            frame["ida_edp_schema"] = ANGLE_IDA_SCHEMA
        else:
            frame["max_hinge_rotation"] = np.nan
            frame["ida_edp_schema"] = "missing_angle_rotation"
    else:
        frame["max_hinge_rotation"] = 0.0
        frame["ida_edp_schema"] = BASE_IDA_SCHEMA
    frame["source_backend"] = "MDOFModel.IDAAnalysis"
    return _add_story_columns(frame, config)


def _prepared_subset(
    prepared_map: dict[str, PreparedRecord],
    record_paths: list[str],
) -> list[PreparedRecord] | None:
    """返回当前记录集合对应的自备地震动元数据；FEMA 默认记录返回 ``None``。"""

    if not prepared_map:
        return None
    return [prepared_map[path] for path in record_paths if path in prepared_map]


def _run_mdof_ida_group(
    config: StudyConfig,
    system: str,
    period_ref_s: float,
    im_values_g: list[float],
    record_paths: list[str],
    prepared_map: dict[str, PreparedRecord],
) -> pd.DataFrame:
    """运行一组拥有相同缺失 IM 的 IDA，并在异常时自动隔离失败工况。

    正常路径保持多记录并行；若 MDOFModel 某个 worker 抛出异常，则先按记录拆分重试，
    若单条记录仍失败，再按 IM 拆分，最终只把真正异常的单点写为失败样本。
    """

    if not record_paths or not im_values_g:
        return pd.DataFrame()
    try:
        wrapper = create_general_model_wrapper(config, system)
        analyzer = mdof_ida.IDAAnalysis(wrapper)
        raw = analyzer.Analyze(
            IM_list=[float(value) for value in im_values_g],
            period=float(period_ref_s),
            EQRecordfile_list=record_paths,
            DeltaT="AsInRecord",
            NumPool=min(max(1, config.ida_num_pool), len(record_paths)),
            ExtraEDP=_extra_edp_for_system(system, config),
        )
        return _normalize_mdof_ida(
            raw,
            config,
            system,
            _prepared_subset(prepared_map, record_paths),
            period_ref_s,
        )
    except Exception as error:
        if len(record_paths) > 1:
            print(f"IDA 并行组失败，改为逐条记录隔离：{error}")
            frames = [
                _run_mdof_ida_group(config, system, period_ref_s, im_values_g, [record_path], prepared_map)
                for record_path in record_paths
            ]
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if len(im_values_g) > 1:
            record_name = _record_name_from_path(record_paths[0])
            print(f"IDA 记录 {record_name} 失败，改为逐 IM 隔离：{error}")
            frames = [
                _run_mdof_ida_group(config, system, period_ref_s, [im_value], record_paths, prepared_map)
                for im_value in im_values_g
            ]
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        print(f"IDA 工况失败并标记为未完成：{_record_name_from_path(record_paths[0])}, IM={im_values_g[0]:.3f}g")
        raw = _failed_mdof_rows(config, system, record_paths, im_values_g, error)
        return _normalize_mdof_ida(
            raw,
            config,
            system,
            _prepared_subset(prepared_map, record_paths),
            period_ref_s,
        )


def _record_name_from_path(record_path: str) -> str:
    """从 MDOFModel 使用的不带扩展名路径中提取记录名。"""

    return Path(str(record_path)).stem


def _ida_case_index_from_frame(frame: pd.DataFrame) -> pd.MultiIndex:
    """从 IDA 结果表中提取标准化的 ``system-record-IM`` 工况索引。

    ``IM_g`` 用 8 位小数归一，避免 CSV 浮点读写后因为极小误差导致缓存判断失效。
    """

    required_columns = {"system", "record", "IM_g"}
    if frame.empty or not required_columns.issubset(frame.columns):
        return pd.MultiIndex.from_tuples([], names=["system", "record", "IM_g"])
    normalized = frame.loc[:, ["system", "record", "IM_g"]].copy()
    normalized["system"] = normalized["system"].astype(str)
    normalized["record"] = normalized["record"].astype(str)
    normalized["IM_g"] = normalized["IM_g"].astype(float).round(8)
    return pd.MultiIndex.from_frame(normalized.drop_duplicates())


def _has_current_ida_edp_schema(row: pd.Series, config: StudyConfig) -> bool:
    """判断单行 IDA 结果是否满足当前体系需要的 EDP schema。"""

    system = str(row.get("system", ""))
    if system != "angle_mrf":
        return True
    if str(row.get("ida_edp_schema", "")) != ANGLE_IDA_SCHEMA:
        return False
    for edp in angle_rotation_edp_types(config):
        if edp not in row.index:
            return False
        rotation = _parse_mdof_array(row.get(edp))
        if rotation.size < config.num_stories or not np.all(np.isfinite(rotation[: config.num_stories])):
            return False
    return True


def _reusable_ida_case_index_from_frame(frame: pd.DataFrame, config: StudyConfig) -> pd.MultiIndex:
    """提取当前代码可复用的 IDA 工况索引。

    普通 MRF 的旧结果仍可复用；角钢 MRF 必须包含当前 ``PRA1`` 至 ``PRA8`` 转角 EDP schema，
    以避免继续使用过去以 ``max_pid`` 代理角钢转角的缓存。
    """

    if frame.empty or not {"system", "record", "IM_g"}.issubset(frame.columns):
        return pd.MultiIndex.from_tuples([], names=["system", "record", "IM_g"])
    reusable_mask = [_has_current_ida_edp_schema(row, config) for _, row in frame.iterrows()]
    return _ida_case_index_from_frame(frame.loc[reusable_mask])


def _missing_ims_by_record(
    existing: pd.DataFrame,
    config: StudyConfig,
    system: str,
    record_names: list[str],
    im_values_g: list[float],
) -> dict[str, list[float]]:
    """按记录列出仍需补算的 IM 点。

    增加新的 Sa 点时，已经完成的旧 ``system-record-IM`` 工况会直接复用，只把缺失的
    IM 列入待分析清单，避免整条地震动记录从头重跑。
    """

    target = {round(float(value), 8) for value in im_values_g}
    existing_index = _reusable_ida_case_index_from_frame(existing, config)
    missing: dict[str, list[float]] = {}
    for record_name in record_names:
        have = {
            float(index_value[2])
            for index_value in existing_index
            if index_value[0] == system and index_value[1] == str(record_name)
        }
        pending = sorted(target - have)
        if pending:
            missing[str(record_name)] = [float(value) for value in pending]
    return missing


def _write_checkpoint(frames: list[pd.DataFrame], checkpoint_path: Path | None) -> None:
    """把当前已完成的 IDA 结果写入 checkpoint。"""

    if checkpoint_path is None or not frames:
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(checkpoint_path, index=False)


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


def missing_ida_case_index(config: StudyConfig, ida_path: Path) -> pd.MultiIndex:
    """返回当前 IDA 结果文件中仍缺失的 ``system-record-IM`` 工况。

    该函数只读取已有 CSV，不触发 OpenSees 或 MDOFModel 分析，供主流程判断是否需要
    增量补算。
    """

    expected = expected_ida_case_index(config)
    if not ida_path.exists():
        return expected
    try:
        existing = pd.read_csv(ida_path)
    except Exception:
        return expected
    return expected.difference(_reusable_ida_case_index_from_frame(existing, config))


def ida_results_are_complete(config: StudyConfig, ida_path: Path) -> bool:
    """检查现有 IDA 结果是否覆盖当前配置要求的全部工况。"""

    return len(missing_ida_case_index(config, ida_path)) == 0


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

        current_existing = pd.concat(frames, ignore_index=True) if frames else existing
        missing_by_record = _missing_ims_by_record(current_existing, config, system, record_names, im_values_g)
        if not missing_by_record:
            continue

        # MDOFModel 对同一次 Analyze 调用使用同一组 IM_list。这里按“缺失 IM 组合”
        # 组织记录，避免把已有的旧 IM 点重复计算一遍。
        pending_by_im: dict[tuple[float, ...], list[str]] = {}
        for path, name in zip(record_paths, record_names):
            missing_ims = tuple(missing_by_record.get(str(name), []))
            if missing_ims:
                pending_by_im.setdefault(missing_ims, []).append(path)

        prepared_map = {str(item.mdof_base_path): item for item in prepared} if prepared is not None else {}
        for missing_ims, pending_paths in pending_by_im.items():
            frames.append(
                _run_mdof_ida_group(
                    config=config,
                    system=system,
                    period_ref_s=period_ref_s,
                    im_values_g=[float(value) for value in missing_ims],
                    record_paths=pending_paths,
                    prepared_map=prepared_map,
                )
            )
            _write_checkpoint(frames, checkpoint_path)

    if not frames:
        return pd.DataFrame()
    final = pd.concat(frames, ignore_index=True)
    if {"system", "record", "IM_g"}.issubset(final.columns):
        final = final.drop_duplicates(subset=["system", "record", "IM_g"], keep="last").reset_index(drop=True)
        keep_current_schema = [_has_current_ida_edp_schema(row, config) for _, row in final.iterrows()]
        final = final.loc[keep_current_schema].reset_index(drop=True)
    if "ida_edp_schema" not in final.columns:
        final["ida_edp_schema"] = ""
    final.loc[(final["system"].astype(str) != "angle_mrf") & (final["ida_edp_schema"].astype(str) == ""), "ida_edp_schema"] = BASE_IDA_SCHEMA
    _write_checkpoint([final], checkpoint_path)
    return final
