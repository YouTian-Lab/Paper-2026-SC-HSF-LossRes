"""SC angle 模型共用的 OpenSees 分析辅助函数。"""

from __future__ import annotations

from pathlib import Path

import openseespy.opensees as ops

from . import opensees_common


GRAVITY_LOADS = (28126.0, 168756.0, 281260.0, 168756.0, 28126.0)


def floor_nodes(num_stories: int = 6) -> list[int]:
    return [story * 100 + 33 for story in range(1, num_stories + 1)]


def roof_node(num_stories: int = 6) -> int:
    return num_stories * 100 + 33


def base_nodes() -> list[int]:
    return [11, 12, 13, 14, 15]


def apply_gravity_pattern(pattern_tag: int = 101) -> None:
    """施加 SC angle 模型各层中线节点的竖向重力荷载。"""

    ops.timeSeries("Constant", pattern_tag)
    ops.pattern("Plain", pattern_tag, pattern_tag)
    for story in range(1, 7):
        for index, vertical_load in enumerate(GRAVITY_LOADS, start=1):
            node_tag = story * 100 + index * 10 + 3
            ops.load(node_tag, 0.0, -vertical_load, 0.0)


def assign_story_masses(master_y_mass: float, slave_y_mass: float) -> None:
    """SC angle 模型在 build_model 中已分配质量，这里保留空接口。"""

    return None


run_gravity_analysis = opensees_common.run_gravity_analysis
run_modal_analysis = opensees_common.run_modal_analysis
apply_rayleigh_damping = opensees_common.apply_rayleigh_damping
write_acceleration_series = opensees_common.write_acceleration_series
configure_transient_analysis = opensees_common.configure_transient_analysis
run_transient_analysis = opensees_common.run_transient_analysis
ensure_directory = opensees_common.ensure_directory


__all__ = [
    "apply_gravity_pattern",
    "assign_story_masses",
    "base_nodes",
    "configure_transient_analysis",
    "ensure_directory",
    "floor_nodes",
    "roof_node",
    "run_gravity_analysis",
    "run_modal_analysis",
    "run_transient_analysis",
    "write_acceleration_series",
    "apply_rayleigh_damping",
]