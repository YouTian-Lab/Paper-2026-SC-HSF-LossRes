"""基于 MDOFModel 的增量动力分析（IDA）调度模块。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import openseespy.opensees as ops
import pandas as pd
from MDOFModel.analysis import IDA_2D as mdof_ida_2d
from MDOFModel.analysis import ReadRecord as mdof_read_record
from MDOFModel.models.GeneralModelWrapper import GeneralModelWrapper

from .components import angle_rotation_edp_types, mrf_imk_rotation_edp_types, sc_angle_rotation_edp_types
from .config import MaterialConfig, StudyConfig
from .models import model_angle_mrf as model_angle_mrf_original
from .models import model_SC_angle_mrf as model_sc_angle_mrf_original
from .models import model_mrf as model_mrf_original, model_mrf_imk
from .models import common_module_for_system, opensees_common
from .models.opensees_imk_common import MRF_BEAM_HINGE_ELE_BASE
from .records import GroundMotion, pseudo_spectral_acceleration_g, read_motion_csv, select_seed_records
from .utils import installed_package_version, project_root


G_FACTOR = 9800.0
LEGACY_BASE_IDA_SCHEMA = "standard_edp_ida2d_bidir_v1"
LEGACY_ANGLE_IDA_SCHEMA = "angle_rotation_pra8_ida2d_bidir_v1"
IDA_PERIOD_POLICY = "MDOFModelAutoT1"
SC_IDA_RETRY_DELTA_T_VALUES = (0.005, 0.0025)


def effective_model_variant(config: StudyConfig, system: str) -> str:
    """返回指定体系实际使用的模型版本。

    ``model_variant=imk`` 只作用于普通 MRF；Angle-MRF 始终保留原始角钢节点铰，
    因此其 IDA 缓存和临时目录也按 ``original`` 处理。
    """

    if system in {"angle_mrf", "model_SC_angle_mrf"}:
        return "original"
    return config.model_variant


def base_ida_schema(config: StudyConfig, system: str = "mrf") -> str:
    """返回非角钢专属体系当前模型版本对应的 IDA EDP schema。"""

    return f"standard_edp_ida2d_bidir_{effective_model_variant(config, system)}_v1"


def angle_ida_schema(config: StudyConfig) -> str:
    """返回 Angle-MRF 当前模型版本对应的 IDA EDP schema。"""

    return f"angle_rotation_pra8_ida2d_bidir_{effective_model_variant(config, 'angle_mrf')}_v1"


def sc_angle_ida_schema(config: StudyConfig) -> str:
    """返回 SC 外侧角钢节点当前模型版本对应的 IDA EDP schema。"""

    return f"sc_outer_angle_pra4_ida2d_bidir_{effective_model_variant(config, 'model_SC_angle_mrf')}_v1"


def mrf_imk_ida_schema(config: StudyConfig) -> str:
    """返回普通 MRF 的 IMK 梁端转角 EDP schema。"""

    return f"mrf_imk_rotation_pra8_ida2d_bidir_{effective_model_variant(config, 'mrf')}_v2"


def _ida_schema_for_system(config: StudyConfig, system: str) -> str:
    """返回指定体系当前应使用的 IDA EDP schema。"""

    if system == "angle_mrf":
        return angle_ida_schema(config)
    if system == "model_SC_angle_mrf":
        return sc_angle_ida_schema(config)
    if system == "mrf" and effective_model_variant(config, system) == "imk":
        return mrf_imk_ida_schema(config)
    return base_ida_schema(config, system)


def _rotation_edp_types_for_system(config: StudyConfig, system: str) -> tuple[str, ...]:
    """返回指定体系需要输出的角钢转角 EDP 子集。"""

    if system == "mrf" and effective_model_variant(config, system) == "imk":
        return mrf_imk_rotation_edp_types(config)
    if system == "angle_mrf":
        return angle_rotation_edp_types(config)
    if system == "model_SC_angle_mrf":
        return sc_angle_rotation_edp_types(config)
    return tuple()


def compatible_ida_schemas(config: StudyConfig, system: str) -> tuple[str, ...]:
    """返回当前配置可复用的 IDA schema。

    ``model_variant`` 配置项加入前，原模型结果使用不带模型版本后缀的 schema。
    当某个体系实际使用 ``original`` 模型时，这些旧结果与当前模型物理含义一致，
    因此允许直接复用；普通 MRF 的 ``imk`` 模型必须使用带 ``imk`` 后缀的新 schema。
    """

    current = _ida_schema_for_system(config, system)
    if system == "model_SC_angle_mrf":
        return (current,)
    if effective_model_variant(config, system) == "original":
        legacy = LEGACY_ANGLE_IDA_SCHEMA if system == "angle_mrf" else LEGACY_BASE_IDA_SCHEMA
        return (current, legacy)
    return (current,)


def _ida_analysis_delta_t_signature(value: object) -> str:
    """返回用于缓存签名和结果表检查的动力分析步长标识。"""

    if isinstance(value, str) and value.strip().lower() == "asinrecord":
        return "AsInRecord"
    return f"{float(value):.8g}"


def _row_matches_ida_analysis_delta_t(row: pd.Series, config: StudyConfig) -> bool:
    """判断既有 IDA 结果行是否采用了当前配置的有限元分析步长。"""

    expected = _ida_analysis_delta_t_signature(config.ida_analysis_delta_t)
    if "ida_analysis_delta_t" not in row.index or pd.isna(row.get("ida_analysis_delta_t")):
        # 旧结果没有记录该列，等价于早期默认的 AsInRecord；若当前改为固定步长则不能复用。
        return expected == "AsInRecord"
    try:
        actual = _ida_analysis_delta_t_signature(row.get("ida_analysis_delta_t"))
    except (TypeError, ValueError):
        actual = str(row.get("ida_analysis_delta_t")).strip()
    return actual == expected


def _row_matches_mdofmodel_version(row: pd.Series) -> bool:
    """判断既有 IDA 行是否由当前环境中的 MDOFModel 版本生成。"""

    expected = installed_package_version("MDOFModel")
    if "mdofmodel_version" not in row.index or pd.isna(row.get("mdofmodel_version")):
        return False
    return str(row.get("mdofmodel_version")).strip() == expected


def _row_matches_ida_period_policy(row: pd.Series) -> bool:
    """检查 IDA 行是否采用 MDOFModel 自动一阶周期缩放策略。"""

    return str(row.get("ida_period_policy", "")).strip() == IDA_PERIOD_POLICY


def _row_matches_material_config(row: pd.Series, config: StudyConfig) -> bool:
    """检查既有 IDA 行是否采用当前钢材牌号配置。"""

    return str(row.get("material_config_signature", "")).strip() == config.materials.signature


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


def _rotation_edp_attrs(edp_types: tuple[str, ...]) -> dict[str, str]:
    """返回 MDOFModel wrapper 中自定义角钢转角 EDP 的属性名。"""

    return {edp: f"PeakAngleRotationByStory{edp}" for edp in edp_types}


@dataclass(frozen=True)
class PreparedRecord:
    """传递给 MDOFModel 的地震动记录索引。

    MDOFModel 的 ReadRecord 工具要求输入路径不带扩展名，并在内部自动查找
    ``.txt`` 或 ``.at2`` 文件。因此这里把项目内两列 CSV 记录复制为两列
    TXT，并把不带扩展名的路径交给 IDA_2D；项目内单分量记录会作为 X/Y 相同的记录对使用。
    """

    source: GroundMotion
    mdof_base_path: Path
    seed_sa_g: float


def _build_mrf_original_for_mdof(materials: MaterialConfig) -> None:
    """建立原始普通 MRF 模型，供 GeneralModelWrapper 反复调用。"""

    model_mrf_original.build_model(materials)


def _build_angle_mrf_original_for_mdof(materials: MaterialConfig) -> None:
    """建立原始角钢 MRF 模型，并补充 MDOFModel 自动重力分析需要的楼层质量。"""

    model_angle_mrf_original.build_model(materials)
    opensees_common.assign_story_masses(master_y_mass=0.0, slave_y_mass=0.0)


def _build_sc_angle_for_mdof(materials: MaterialConfig) -> None:
    """建立 SC angle 模型，供 GeneralModelWrapper 反复调用。"""

    model_sc_angle_mrf_original.build_model(materials)


def _build_mrf_imk_for_mdof(materials: MaterialConfig) -> None:
    """建立 IMK 普通 MRF 模型，供 GeneralModelWrapper 反复调用。"""

    model_mrf_imk.build_model(materials)


def _build_func_for_system(config: StudyConfig, system: str):
    """根据配置返回可 pickle 的顶层建模函数。"""

    if system == "angle_mrf":
        return partial(_build_angle_mrf_original_for_mdof, config.materials)
    if system == "model_SC_angle_mrf":
        return partial(_build_sc_angle_for_mdof, config.materials)
    if config.model_variant == "original":
        return partial(_build_mrf_original_for_mdof, config.materials)
    return partial(_build_mrf_imk_for_mdof, config.materials)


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


def _sc_angle_hinge_tags_by_edp(config: StudyConfig) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """返回 SC 外侧角钢节点按 EDP 分组后的零长度转角单元标签。"""

    return model_sc_angle_mrf_original.sc_outer_angle_hinge_tags_by_edp(config.num_stories)


def _mrf_imk_hinge_tags_by_edp(config: StudyConfig) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """返回普通 MRF 的 IMK 梁端铰单元按 PRA EDP 分组后的标签。"""

    return tuple(
        (
            edp,
            tuple(
                MRF_BEAM_HINGE_ELE_BASE + story * 100 + bay * 10 + side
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

    def _rotation_column_index(self, values: np.ndarray, element_index: int) -> int | None:
        """返回指定零长度单元在 recorder 输出中对应的转角列。

        角钢节点铰只在转动自由度建一个材料，``deformation`` 通常是一单元一列。
        普通 MRF 的 IMK 铰为了避免额外约束，同时在 1、2、3 自由度建材料，
        因而 OpenSees 会按每个单元输出 3 列 deformation；此时第 3 列才是转角。
        """

        element_count = len(self.element_tags)
        column_count = int(values.shape[1])
        if column_count >= element_count * 3:
            column_index = element_index * 3 + 2
        else:
            column_index = element_index
        return column_index if column_index < column_count else None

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
                element_index = tag_index.get(tag)
                if element_index is None:
                    story_peak_rotations.append(0.0)
                    continue
                column_index = self._rotation_column_index(values, element_index)
                if column_index is None:
                    story_peak_rotations.append(0.0)
                    continue
                tag_values = np.abs(values[:, column_index])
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

    values = []
    for edp in angle_rotation_edp_types(config):
        if f"{edp}_X" in row.index or f"{edp}_Y" in row.index:
            envelope = _array_envelope(row.get(f"{edp}_X"), row.get(f"{edp}_Y"))
            values.append(float(envelope.max()) if envelope.size else 0.0)
        elif edp in row.index:
            values.append(_max_array_value(row.get(edp)))
    return max(values) if values else 0.0


def _angle_edp_arrays(row: pd.Series, config: StudyConfig) -> dict[str, np.ndarray]:
    """把一行 IDA 结果中的 ``PRA1`` 至 ``PRA8`` 还原为逐层包络数组。"""

    arrays: dict[str, np.ndarray] = {}
    for edp in angle_rotation_edp_types(config):
        if f"{edp}_X" in row.index or f"{edp}_Y" in row.index:
            arrays[edp] = _array_envelope(row.get(f"{edp}_X"), row.get(f"{edp}_Y"))
        elif edp in row.index:
            arrays[edp] = np.abs(_parse_mdof_array(row.get(edp)))
    return arrays


def _configure_rotation_edp(
    wrapper: GeneralModelWrapper,
    config: StudyConfig,
    edp_tags: tuple[tuple[str, tuple[int, ...]], ...],
    edp_types: tuple[str, ...],
) -> None:
    """给 MDOFModel wrapper 增加指定角钢位点的自定义转角 EDP。"""

    all_tags = _flatten_angle_hinge_tags(edp_tags)
    edp_attrs = _rotation_edp_attrs(edp_types)
    wrapper.extra_recorder_setup = AngleRotationRecorderSetup(all_tags)
    wrapper.extra_post_process = AngleRotationPostProcess(config.num_stories, all_tags, edp_tags, edp_types, edp_attrs)


def _configure_angle_rotation_edp(wrapper: GeneralModelWrapper, config: StudyConfig) -> None:
    """给 Angle-MRF 的 wrapper 增加 PRA1--PRA8 自定义转角 EDP。"""

    _configure_rotation_edp(wrapper, config, _angle_hinge_tags_by_edp(config), angle_rotation_edp_types(config))


def _configure_sc_angle_rotation_edp(wrapper: GeneralModelWrapper, config: StudyConfig) -> None:
    """给 SC 体系的 wrapper 增加外侧四个位点自定义转角 EDP。"""

    _configure_rotation_edp(wrapper, config, _sc_angle_hinge_tags_by_edp(config), sc_angle_rotation_edp_types(config))


def _configure_mrf_imk_rotation_edp(wrapper: GeneralModelWrapper, config: StudyConfig) -> None:
    """给普通 MRF 的 IMK 模型增加 PRA1--PRA8 梁端转角 EDP。"""

    _configure_rotation_edp(wrapper, config, _mrf_imk_hinge_tags_by_edp(config), mrf_imk_rotation_edp_types(config))


def _extra_edp_for_system(system: str, config: StudyConfig) -> dict[str, str] | None:
    """返回传给 MDOFModel IDA 的自定义 EDP 配置。"""

    edp_types = _rotation_edp_types_for_system(config, system)
    return _rotation_edp_attrs(edp_types) if edp_types else None


def _wrapper_floor_nodes(config: StudyConfig, system: str) -> list[int]:
    if system == "model_SC_angle_mrf":
        common = common_module_for_system(system)
        return common.floor_nodes(config.num_stories)
    return [story * 100 + 3 for story in range(1, config.num_stories + 1)]


def _wrapper_base_nodes(system: str) -> list[int]:
    if system == "model_SC_angle_mrf":
        common = common_module_for_system(system)
        return common.base_nodes()
    return [1, 2, 3, 4, 5]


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
        可由 ``MDOFModel.analysis.IDA_2D.IDAAnalysis`` 直接操纵的模型对象。
    """

    floor_nodes = _wrapper_floor_nodes(config, system)
    base_nodes = _wrapper_base_nodes(system)
    build_func = _build_func_for_system(config, system)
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
    wrapper.TmpDir = (
        Path(tempfile.gettempdir())
        / "angle_frame_resilience"
        / "mdof_opensees"
        / effective_model_variant(config, system)
        / config.materials.signature
        / system
    )
    if system == "angle_mrf":
        _configure_angle_rotation_edp(wrapper, config)
    elif system == "model_SC_angle_mrf":
        _configure_sc_angle_rotation_edp(wrapper, config)
    elif system == "mrf" and effective_model_variant(config, system) == "imk":
        _configure_mrf_imk_rotation_edp(wrapper, config)
    return wrapper


def _retry_failed_sc_ida_rows(
    raw: pd.DataFrame,
    config: StudyConfig,
    system: str,
    period_ref_s: float,
) -> pd.DataFrame:
    """对 SC 结构中未收敛的 IDA 点使用更小步长重算。

    自复位体系含有缝隙、摩擦和预应力等强非线性机制。FEMA P-695 中部分记录原始
    步长为 0.02 s，直接作为 Newmark 分析步长时容易在强脉冲处出现数值不收敛，
    MDOFModel 会把该点标记为 ``Iffinish=False``。这里仅对这些失败点做小步长
    复算，避免把纯数值失败直接计入倒塌概率。
    """

    if system != "model_SC_angle_mrf" or raw.empty:
        return raw

    retried = raw.copy()
    if "ida_retry_delta_t" not in retried.columns:
        retried["ida_retry_delta_t"] = ""

    failed_indices = [index for index, row in retried.iterrows() if not _mdof_row_finished(row)]
    if not failed_indices:
        return retried

    extra_edp = _extra_edp_for_system(system, config)
    print(f"[IDA_2D] {system}: retry {len(failed_indices)} non-converged case(s) with smaller DeltaT", flush=True)
    for index in failed_indices:
        original_row = retried.loc[index].copy()
        record_x = str(original_row.get("EQRecord_X", original_row.get("EQRecord")))
        record_y_value = original_row.get("EQRecord_Y", None)
        record_y = None if pd.isna(record_y_value) else str(record_y_value)
        im_value = float(original_row["IM"])

        replacement: pd.Series | None = None
        for retry_delta_t in SC_IDA_RETRY_DELTA_T_VALUES:
            wrapper = create_general_model_wrapper(config, system)
            retry = mdof_ida_2d.IDA_1record(
                wrapper,
                [im_value],
                record_x,
                period_ref_s,
                record_y,
                DeltaT=retry_delta_t,
                ExtraEDP=extra_edp,
            )
            if retry.empty:
                continue
            replacement = retry.iloc[0].copy()
            replacement["ida_retry_delta_t"] = _ida_analysis_delta_t_signature(retry_delta_t)
            if _mdof_row_finished(replacement):
                break

        if replacement is None:
            continue
        for column in replacement.index:
            if column not in retried.columns:
                retried[column] = np.nan
        for column in retried.columns:
            if column in replacement.index:
                retried.at[index, column] = replacement[column]

    return retried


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

    paths = mdof_ida_2d.load_fema_records(bidir=False)
    return paths if max_records is None else paths[:max_records]


def _default_fema_p695_record_pairs(max_records: int | None = None) -> list[tuple[str, str]]:
    """返回 MDOFModel 内置 FEMA P-695 双向记录对的不带扩展名路径。

    ``IDA_2D`` 的双向模式强度指标为 X/Y 两个分量在参考周期处谱加速度的几何平均值，
    因此这里必须保持 FEMA P-695 元数据中的 X、Y 分量一一配对。
    """

    pairs = mdof_ida_2d.load_fema_records(bidir=True)
    return pairs if max_records is None else pairs[:max_records]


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


def _seed_sa_for_mdof_record_pair(
    record_pair: tuple[str, str],
    period_ref_s: float,
) -> tuple[float, float, float]:
    """计算记录对 X、Y 分量以及几何平均谱加速度，单位均为 g。"""

    sa_x = _seed_sa_for_mdof_record(record_pair[0], period_ref_s)
    sa_y = _seed_sa_for_mdof_record(record_pair[1], period_ref_s)
    sa_gm = float(np.sqrt(sa_x * sa_y)) if sa_x > 0.0 and sa_y > 0.0 else max(sa_x, sa_y, 1.0e-12)
    return float(sa_x), float(sa_y), sa_gm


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


def _array_envelope(value_x: object, value_y: object) -> np.ndarray:
    """按位置取两个方向数组的绝对值包络。"""

    array_x = np.abs(_parse_mdof_array(value_x))
    array_y = np.abs(_parse_mdof_array(value_y))
    if array_x.size == 0:
        return array_y
    if array_y.size == 0:
        return array_x
    size = max(array_x.size, array_y.size)
    envelope = np.zeros(size, dtype=float)
    envelope[: array_x.size] = np.maximum(envelope[: array_x.size], array_x)
    envelope[: array_y.size] = np.maximum(envelope[: array_y.size], array_y)
    return envelope


def _bool_like(value: object) -> bool:
    """把 MDOFModel 或 CSV 中的布尔字段统一转换为 bool。"""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    if value is None:
        return False
    return bool(value)


def _mdof_row_finished(row: pd.Series) -> bool:
    """判断一行 MDOFModel IDA 原始结果是否两个方向都完成。"""

    if not _bool_like(row.get("Iffinish", False)):
        return False
    if {"Iffinish_X", "Iffinish_Y"}.issubset(row.index):
        return _bool_like(row.get("Iffinish_X", False)) and _bool_like(row.get("Iffinish_Y", False))
    return True


def _is_bidir_ida_frame(frame: pd.DataFrame) -> bool:
    """判断 IDA 表是否为 ``IDA_2D`` 双向模式的 X/Y 输出格式。"""

    return {"EQRecord_X", "EQRecord_Y", "MaxDrift_X", "MaxDrift_Y"}.issubset(frame.columns)


def _add_story_columns(frame: pd.DataFrame, config: StudyConfig) -> pd.DataFrame:
    """从 MDOFModel 的数组列派生绘图和后续汇总常用的逐层 EDP 列。"""

    is_bidir = _is_bidir_ida_frame(frame)
    derived: dict[str, list[float]] = {}
    current_row_pos = 0

    def _append(column: str, value: float) -> None:
        """把派生列先缓存到字典，避免逐格写入造成 DataFrame 碎片化。"""

        if column not in derived:
            derived[column] = [0.0] * current_row_pos
        derived[column].append(float(value))

    for current_row_pos, (_, row) in enumerate(frame.iterrows()):
        if is_bidir:
            drift_x = np.abs(_parse_mdof_array(row.get("MaxDrift_X")))
            drift_y = np.abs(_parse_mdof_array(row.get("MaxDrift_Y")))
            drift = _array_envelope(row.get("MaxDrift_X"), row.get("MaxDrift_Y"))
            accel_x = np.abs(_parse_mdof_array(row.get("MaxAbsAccel_X"))) / G_FACTOR
            accel_y = np.abs(_parse_mdof_array(row.get("MaxAbsAccel_Y"))) / G_FACTOR
            accel = _array_envelope(row.get("MaxAbsAccel_X"), row.get("MaxAbsAccel_Y")) / G_FACTOR
            max_res = max(_max_array_value(row.get("ResDrift_X")), _max_array_value(row.get("ResDrift_Y")))
        else:
            drift_x = np.array([], dtype=float)
            drift_y = np.array([], dtype=float)
            accel_x = np.array([], dtype=float)
            accel_y = np.array([], dtype=float)
            drift = np.abs(_parse_mdof_array(row.get("MaxDrift")))
            accel = np.abs(_parse_mdof_array(row.get("MaxAbsAccel"))) / G_FACTOR
            res_drift = _parse_mdof_array(row.get("ResDrift"))
            max_res = float(np.max(np.abs(res_drift))) if res_drift.size else 0.0
        angle_rotations = _angle_edp_arrays(row, config)
        for story in range(1, config.num_stories + 1):
            _append(f"pid_story_{story}", float(drift[story - 1]) if story <= len(drift) else 0.0)
            _append(f"pfa_story_{story}_g", float(accel[story - 1]) if story <= len(accel) else 0.0)
            _append(f"ridr_story_{story}", max_res)
            if is_bidir:
                _append(f"pid_story_{story}_x", float(drift_x[story - 1]) if story <= len(drift_x) else 0.0)
                _append(f"pid_story_{story}_y", float(drift_y[story - 1]) if story <= len(drift_y) else 0.0)
                _append(f"pfa_story_{story}_x_g", float(accel_x[story - 1]) if story <= len(accel_x) else 0.0)
                _append(f"pfa_story_{story}_y_g", float(accel_y[story - 1]) if story <= len(accel_y) else 0.0)
            story_angle_values: list[float] = []
            for edp, angle_rotation in angle_rotations.items():
                value = float(angle_rotation[story - 1]) if story <= len(angle_rotation) else 0.0
                _append(f"angle_rotation_{edp.lower()}_story_{story}", value)
                story_angle_values.append(value)
            if story_angle_values:
                _append(f"angle_rotation_story_{story}", max(story_angle_values))
        expected_len = current_row_pos + 1
        for values in derived.values():
            if len(values) < expected_len:
                values.append(0.0)

    if not derived:
        return frame
    derived_frame = pd.DataFrame(derived, index=frame.index)
    return pd.concat([frame, derived_frame], axis=1)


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
    seed_pair_cache: dict[str, tuple[float, float, float]] = {}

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

    def _pair_name(row: pd.Series) -> str:
        """返回 IDA_2D 双向记录对的统一名称。"""

        name_x = _record_name(row.get("EQRecord_X"))
        name_y = _record_name(row.get("EQRecord_Y"))
        return name_x if name_x == name_y else f"{name_x}+{name_y}"

    def _seed_pair(row: pd.Series) -> tuple[float, float, float]:
        """返回 IDA_2D 双向记录对的 X/Y/几何平均原始 Sa。"""

        record_x = str(row.get("EQRecord_X"))
        record_y = str(row.get("EQRecord_Y"))
        key = f"{record_x}|{record_y}"
        if key not in seed_pair_cache:
            sa_x = _seed_sa(record_x)
            sa_y = _seed_sa(record_y)
            sa_gm = float(np.sqrt(sa_x * sa_y)) if sa_x > 0.0 and sa_y > 0.0 else max(sa_x, sa_y, 1.0e-12)
            seed_pair_cache[key] = (float(sa_x), float(sa_y), sa_gm)
        return seed_pair_cache[key]

    frame["system"] = system
    frame["ida_analysis_delta_t"] = _ida_analysis_delta_t_signature(config.ida_analysis_delta_t)
    frame["ida_period_policy"] = IDA_PERIOD_POLICY
    frame["period_ref_s"] = float(period_ref_s)
    for key, value in config.materials.as_dict().items():
        frame[key] = value
    frame["material_config_signature"] = config.materials.signature
    frame["IM_g"] = frame["IM"].astype(float)
    frame["success"] = frame["Iffinish"].astype(bool)
    if _is_bidir_ida_frame(frame):
        pair_seed = frame.apply(_seed_pair, axis=1)
        frame["record_x"] = frame["EQRecord_X"].map(_record_name)
        frame["record_y"] = frame["EQRecord_Y"].map(_record_name)
        frame["record"] = frame.apply(_pair_name, axis=1)
        frame["seed_sa_x_g"] = [value[0] for value in pair_seed]
        frame["seed_sa_y_g"] = [value[1] for value in pair_seed]
        frame["seed_sa_g"] = [value[2] for value in pair_seed]
        frame["scale"] = frame["IM_g"] / frame["seed_sa_g"]
        frame["max_pid_x"] = frame["MaxDrift_X"].map(_max_array_value)
        frame["max_pid_y"] = frame["MaxDrift_Y"].map(_max_array_value)
        frame["max_pid"] = frame[["max_pid_x", "max_pid_y"]].max(axis=1)
        frame["max_ridr_x"] = frame["ResDrift_X"].map(_max_array_value)
        frame["max_ridr_y"] = frame["ResDrift_Y"].map(_max_array_value)
        frame["max_ridr"] = frame[["max_ridr_x", "max_ridr_y"]].max(axis=1)
        frame["max_pfa_x_g"] = frame["MaxAbsAccel_X"].map(_max_array_value) / G_FACTOR
        frame["max_pfa_y_g"] = frame["MaxAbsAccel_Y"].map(_max_array_value) / G_FACTOR
        frame["max_pfa_g"] = frame[["max_pfa_x_g", "max_pfa_y_g"]].max(axis=1)
        frame["source_backend"] = "MDOFModel.IDA_2D.IDAAnalysis.bidir"
    else:
        frame["record"] = frame["EQRecord"].map(_record_name)
        frame["seed_sa_g"] = frame["EQRecord"].map(_seed_sa)
        frame["scale"] = frame["IM_g"] / frame["seed_sa_g"]
        frame["max_pid"] = frame["MaxDrift"].map(_max_array_value)
        frame["max_ridr"] = frame["ResDrift"].map(_max_array_value)
        frame["max_pfa_g"] = frame["MaxAbsAccel"].map(_max_array_value) / G_FACTOR
        frame["source_backend"] = "MDOFModel.IDA_2D.IDAAnalysis"
    frame["mdofmodel_version"] = installed_package_version("MDOFModel")
    frame["collapse"] = (~frame["success"]) | (frame["max_pid"] >= config.loss.collapse_drift_ratio)
    edp_types = _rotation_edp_types_for_system(config, system)
    if edp_types:
        has_angle_edp = (
            all(f"{edp}_X" in frame.columns and f"{edp}_Y" in frame.columns for edp in edp_types)
            if _is_bidir_ida_frame(frame)
            else set(edp_types).issubset(frame.columns)
        )
        if has_angle_edp:
            frame["max_hinge_rotation"] = frame.apply(lambda row: _max_angle_rotation_from_row(row, config), axis=1)
            frame["ida_edp_schema"] = _ida_schema_for_system(config, system)
        else:
            frame["max_hinge_rotation"] = np.nan
            frame["ida_edp_schema"] = f"missing_{system}_angle_rotation"
    else:
        frame["max_hinge_rotation"] = 0.0
        frame["ida_edp_schema"] = base_ida_schema(config, system)
    return _add_story_columns(frame, config)


def _record_name_from_path(record_path: str) -> str:
    """从 MDOFModel 使用的不带扩展名路径中提取记录名。"""

    return Path(str(record_path)).stem


def _record_pair_name(record_pair: tuple[str, str]) -> str:
    """从 X/Y 记录对中生成缓存和图表使用的记录名称。"""

    name_x = _record_name_from_path(record_pair[0])
    name_y = _record_name_from_path(record_pair[1])
    return name_x if name_x == name_y else f"{name_x}+{name_y}"


def _ida_raw_checkpoint_path(
    config: StudyConfig,
    system: str,
    period_ref_s: float,
    im_values_g: list[float],
    record_names: list[str],
    schema_override: str | None = None,
) -> Path:
    """返回 MDOFModel ``IDA_2D.Analyze`` 使用的原始断点续算文件路径。

    ``results/ida_results.csv`` 是项目统一结果表，会额外包含体系名、schema 和若干派生
    EDP 列；MDOFModel 的 ``output_csv`` 应保持它自己的原始格式。因此这里为每个体系
    单独保存原始 checkpoint，并把 IM 列表、记录集和 EDP schema 写入文件名签名，避免
    配置变化后误跳过旧工况。
    """

    schema = schema_override or _ida_schema_for_system(config, system)
    payload = {
        "backend": "MDOFModel.IDA_2D",
        "mdofmodel_version": installed_package_version("MDOFModel"),
        "schema": schema,
        "system": system,
        "period_policy": IDA_PERIOD_POLICY,
        "materials": config.materials.as_dict(),
        "material_config_signature": config.materials.signature,
        "model_t1_s": round(float(period_ref_s), 6),
        "analysis_delta_t": _ida_analysis_delta_t_signature(config.ida_analysis_delta_t),
        "im_values_g": [round(float(value), 8) for value in im_values_g],
        "record_names": list(record_names),
        "ground_motion_source": config.ida_ground_motion_source,
        "extra_edp": list(_rotation_edp_types_for_system(config, system)),
    }
    signature = hashlib.sha1(
        json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:12]
    return project_root() / "tmp" / "ida" / f"mdof_ida2d_{system}_{signature}.csv"


def _select_ida_raw_checkpoint(
    config: StudyConfig,
    system: str,
    period_ref_s: float,
    im_values_g: list[float],
    record_names: list[str],
) -> Path:
    """选择 MDOFModel 原始断点文件，优先使用当前 schema，必要时兼容旧 schema。"""

    current = _ida_raw_checkpoint_path(config, system, period_ref_s, im_values_g, record_names)
    if current.exists():
        return current
    for schema in compatible_ida_schemas(config, system)[1:]:
        legacy = _ida_raw_checkpoint_path(
            config,
            system,
            period_ref_s,
            im_values_g,
            record_names,
            schema_override=schema,
        )
        if legacy.exists():
            return legacy
    return current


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
    if not {"EQRecord_X", "EQRecord_Y", "MaxDrift_X", "MaxDrift_Y"}.issubset(row.index):
        return False
    if system == "model_SC_angle_mrf" and not _mdof_row_finished(row):
        retry_delta_t = row.get("ida_retry_delta_t", "")
        if pd.isna(retry_delta_t) or str(retry_delta_t).strip() == "":
            return False
    if str(row.get("ida_edp_schema", "")) not in compatible_ida_schemas(config, system):
        return False
    if not _row_matches_ida_analysis_delta_t(row, config):
        return False
    if not _row_matches_mdofmodel_version(row):
        return False
    if not _row_matches_ida_period_policy(row):
        return False
    if not _row_matches_material_config(row, config):
        return False
    edp_types = _rotation_edp_types_for_system(config, system)
    if not edp_types:
        return True
    for edp in edp_types:
        if f"{edp}_X" not in row.index or f"{edp}_Y" not in row.index:
            return False
        rotation_x = _parse_mdof_array(row.get(f"{edp}_X"))
        rotation_y = _parse_mdof_array(row.get(f"{edp}_Y"))
        if rotation_x.size < config.num_stories or rotation_y.size < config.num_stories:
            return False
        if not np.all(np.isfinite(rotation_x[: config.num_stories])):
            return False
        if not np.all(np.isfinite(rotation_y[: config.num_stories])):
            return False
    return True


def _reusable_ida_case_index_from_frame(frame: pd.DataFrame, config: StudyConfig) -> pd.MultiIndex:
    """提取当前代码可复用的 IDA 工况索引。

    角钢体系必须使用当前 IDA_2D 双向 schema，并包含当前要求的 X/Y 双向转角 EDP，
    以避免继续使用旧的二维缓存或转角代理结果。
    """

    if frame.empty or not {"system", "record", "IM_g"}.issubset(frame.columns):
        return pd.MultiIndex.from_tuples([], names=["system", "record", "IM_g"])
    reusable_mask = [_has_current_ida_edp_schema(row, config) for _, row in frame.iterrows()]
    return _ida_case_index_from_frame(frame.loc[reusable_mask])


def expected_ida_case_index(config: StudyConfig) -> pd.MultiIndex:
    """返回当前配置下应有的 IDA ``system-record-IM`` 组合索引。

    该函数只做轻量的记录清单检查，不建立 OpenSees 模型，供 ``main.py`` 默认
    判断是否可以复用既有 IDA 结果。
    """

    case_tuples: list[tuple[str, str, float]] = []
    for system in config.systems:
        if _use_fema_p695_default_records(config):
            record_names = [
                _record_pair_name(pair)
                for pair in _default_fema_p695_record_pairs(config.ida_max_records)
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
    调用 MDOFModel 原生断点续算。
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
    im_values_g: list[float],
    max_records: int | None = None,
    checkpoint_path: Path | None = None,
    restart: bool = False,
) -> pd.DataFrame:
    """运行两个结构体系的 IDA 分析。

    本函数参考 MDOFModel 0.8.1 的 ``IDA_2D`` 统一接口，用 ``GeneralModelWrapper`` 操纵既有
    OpenSeesPy 平面模型。每个 FEMA P-695 记录对会分别施加 X、Y 两个分量，IM 取两
    个分量在模型自动一阶周期处谱加速度的几何平均值。断点续算由 MDOFModel 的
    ``Analyze(output_csv=..., restart=...)`` 直接负责，项目侧只做结果标准化。
    """

    frames: list[pd.DataFrame] = []
    for system in config.systems:
        wrapper = create_general_model_wrapper(config, system)
        effective_period_s = float(wrapper.T1)
        if _use_fema_p695_default_records(config):
            prepared = None
            record_pairs = _default_fema_p695_record_pairs(max_records)
            record_names = [_record_pair_name(pair) for pair in record_pairs]
        else:
            prepared = prepare_mdof_records(config, system, effective_period_s, max_records)
            if not prepared:
                continue
            record_pairs = [(str(item.mdof_base_path), str(item.mdof_base_path)) for item in prepared]
            record_names = [item.source.name for item in prepared]

        if not record_pairs:
            continue

        raw_checkpoint = _select_ida_raw_checkpoint(config, system, effective_period_s, im_values_g, record_names)
        raw_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        print(
            "[IDA_2D] "
            f"{system}: T1 = {effective_period_s:.3f} s, "
            f"period policy = {IDA_PERIOD_POLICY}, "
            f"DeltaT = {_ida_analysis_delta_t_signature(config.ida_analysis_delta_t)} s, "
            f"records = {len(record_pairs)}, IM points = {len(im_values_g)}, "
            f"checkpoint = {raw_checkpoint.name}",
            flush=True,
        )
        analyzer = mdof_ida_2d.IDAAnalysis(wrapper)
        raw = analyzer.Analyze(
            IM_list=[float(value) for value in im_values_g],
            records=record_pairs,
            DeltaT=config.ida_analysis_delta_t,
            NumPool=min(max(1, config.ida_num_pool), len(record_pairs)),
            ExtraEDP=_extra_edp_for_system(system, config),
            output_csv=raw_checkpoint,
            restart=restart,
        )
        raw = _retry_failed_sc_ida_rows(raw, config, system, effective_period_s)
        raw.to_csv(raw_checkpoint, index=False, encoding="utf-8-sig")
        frames.append(
            _normalize_mdof_ida(
                raw,
                config,
                system,
                prepared,
                effective_period_s,
            )
        )

    if not frames:
        return pd.DataFrame()
    final = pd.concat(frames, ignore_index=True)
    if {"system", "record", "IM_g"}.issubset(final.columns):
        final = final.drop_duplicates(subset=["system", "record", "IM_g"], keep="last").reset_index(drop=True)
        keep_current_schema = [_has_current_ida_edp_schema(row, config) for _, row in final.iterrows()]
        final = final.loc[keep_current_schema].reset_index(drop=True)
    if "ida_edp_schema" not in final.columns:
        final["ida_edp_schema"] = ""
    for system in set(final["system"].astype(str)):
        mask = (final["system"].astype(str) == system) & (final["ida_edp_schema"].astype(str) == "")
        final.loc[mask, "ida_edp_schema"] = _ida_schema_for_system(config, system)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(checkpoint_path, index=False)
    return final
