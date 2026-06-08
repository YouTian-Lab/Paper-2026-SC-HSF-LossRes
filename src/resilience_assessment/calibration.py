"""模型校核：执行重力分析和模态周期检查。"""

from __future__ import annotations

from pathlib import Path

import openseespy.opensees as ops
import pandas as pd

from .config import StudyConfig
from .models import common_module_for_system, model_module_for_system


def _load_modules(system: str, model_variant: str):
    """根据结构体系返回对应模型模块和共用 OpenSees 函数模块。"""

    model = model_module_for_system(system, model_variant)
    return model, common_module_for_system(system)


def run_period_check(config: StudyConfig, output_path: Path) -> pd.DataFrame:
    """完成两个结构体系的重力分析和模态分析。

    参数
    ----
    config:
        研究配置。
    output_path:
        周期校核结果 CSV 输出路径。
    """

    rows = []
    for system in config.systems:
        ops.wipe()
        model, common = _load_modules(system, config.model_variant)
        model.build_model(config.materials)
        if system == "angle_mrf":
            common.assign_story_masses(master_y_mass=0.0, slave_y_mass=0.0)
            gravity = ("Penalty", "UmfPack")
            modes = 3
        elif system == "model_SC_angle_mrf":
            gravity = ("Plain", "BandGeneral")
            modes = 3
        else:
            gravity = ("Transformation", "BandGeneral")
            modes = 5
        common.apply_gravity_pattern()
        common.run_gravity_analysis(*gravity)
        _, periods = common.run_modal_analysis(num_modes=modes)
        ops.wipe()
        rows.append(
            {
                "system": system,
                "T1_s": periods[0],
                "T2_s": periods[1],
                "T3_s": periods[2],
                **config.materials.as_dict(),
                "material_config_signature": config.materials.signature,
                "zhang_T1_s": 1.44 if system == "angle_mrf" else None,
                "zhang_T2_s": 0.46 if system == "angle_mrf" else None,
                "T1_error_vs_zhang_pct": (periods[0] / 1.44 - 1.0) * 100.0 if system == "angle_mrf" else None,
                "T2_error_vs_zhang_pct": (periods[1] / 0.46 - 1.0) * 100.0 if system == "angle_mrf" else None,
            }
        )
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
