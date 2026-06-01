"""单条地震动 IDA 步长敏感性测试脚本。

本脚本用于诊断固定有限元分析步长 ``0.2 s`` 是否导致 IDA 变形异常放大。
测试只取 FEMA P-695 默认记录列表中的第一条双向记录对，分别采用地震动原始步长
``AsInRecord`` 和固定步长 ``0.2`` 进行同一组 IM 的 IDA 分析，并输出对比表。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from resilience_assessment import workflow
from resilience_assessment.config import StudyConfig
from resilience_assessment.ida import run_ida
from resilience_assessment.utils import project_root


# 只测试一条记录对；MDOFModel 默认 FEMA P-695 列表第一条为 RSN68 双向记录对。
TEST_RECORD_COUNT = 1

# 选取少量关键 IM 点，包含当前结果中自复位角钢体系出现极端响应的 0.8g。
TEST_IM_VALUES_G = [0.04, 0.2, 0.4, 0.5, 0.8]

# 同时测试两个体系，便于确认异常是否只出现在自复位角钢体系。
TEST_SYSTEMS = ["mrf", "model_SC_angle_mrf"]

# 对比地震动原始步长和固定 0.2s 步长。
TEST_DELTA_T_VALUES = ["AsInRecord", 0.2]


def _reference_period_s(config: StudyConfig) -> float:
    """读取自复位角钢体系一阶周期作为 IDA 参考周期。"""

    root = project_root()
    periods_path = root / "results" / "model_periods.csv"
    if not periods_path.exists():
        workflow.check_models(config)
    periods = pd.read_csv(periods_path)
    return float(periods.loc[periods["system"] == "model_SC_angle_mrf", "T1_s"].iloc[0])


def _test_config(config: StudyConfig, delta_t: float | str) -> StudyConfig:
    """生成单条记录测试所需的配置副本。"""

    return replace(
        config,
        systems=TEST_SYSTEMS,
        ida_max_records=TEST_RECORD_COUNT,
        ida_num_pool=1,
        ida_analysis_delta_t=delta_t,
        ida_im_values_g=TEST_IM_VALUES_G,
    )


def _result_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """提取便于人工检查的关键 IDA 指标列。"""

    columns = [
        "analysis_delta_t",
        "system",
        "record",
        "IM_g",
        "success",
        "collapse",
        "max_pid",
        "max_ridr",
        "max_pfa_g",
        "max_hinge_rotation",
    ]
    available = [column for column in columns if column in frame.columns]
    return frame.loc[:, available].sort_values(["system", "analysis_delta_t", "IM_g"])


def _comparison_table(results: pd.DataFrame) -> pd.DataFrame:
    """生成 ``0.2s / AsInRecord`` 的关键响应比值表。"""

    metrics = ["max_pid", "max_ridr", "max_pfa_g", "max_hinge_rotation"]
    id_columns = ["system", "record", "IM_g"]
    pivot = results.pivot_table(index=id_columns, columns="analysis_delta_t", values=metrics, aggfunc="first")
    rows = []
    for index, values in pivot.iterrows():
        row = dict(zip(id_columns, index))
        for metric in metrics:
            original = float(values.get((metric, "AsInRecord"), 0.0))
            fixed = float(values.get((metric, "0.2"), 0.0))
            row[f"{metric}_AsInRecord"] = original
            row[f"{metric}_0.2s"] = fixed
            row[f"{metric}_ratio_0.2s_to_AsInRecord"] = fixed / original if original != 0.0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """运行单条地震动、两种步长的 IDA 对比测试。"""

    root = project_root()
    config = workflow.load_default_config()
    period_ref_s = _reference_period_s(config)

    frames = []
    for delta_t in TEST_DELTA_T_VALUES:
        case_config = _test_config(config, delta_t)
        print(f"[test] DeltaT = {delta_t}，记录数 = {TEST_RECORD_COUNT}，IM = {TEST_IM_VALUES_G}")
        frame = run_ida(
            config=case_config,
            period_ref_s=period_ref_s,
            im_values_g=TEST_IM_VALUES_G,
            max_records=TEST_RECORD_COUNT,
            checkpoint_path=None,
            restart=True,
        )
        frame["analysis_delta_t"] = "AsInRecord" if delta_t == "AsInRecord" else "0.2"
        frames.append(frame)

    results = pd.concat(frames, ignore_index=True)
    summary = _result_columns(results)
    comparison = _comparison_table(results)

    output_dir = root / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "test_single_record_ida_summary.csv"
    comparison_path = output_dir / "test_single_record_ida_comparison.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    comparison.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    print("\n[test] 关键响应汇总：")
    print(summary.to_string(index=False))
    print(f"\n[test] 已写出：{summary_path}")
    print(f"[test] 已写出：{comparison_path}")


if __name__ == "__main__":
    main()
