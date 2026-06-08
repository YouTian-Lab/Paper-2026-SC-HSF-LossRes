"""普通钢框架 MRF 的 OpenSeesPy 建模入口。"""

import openseespy.opensees as ops

from ..config import MaterialConfig
from .opensees_common import (
    assign_story_masses,
    create_columns,
    create_frame_nodes_and_constraints,
    create_standard_beams,
    define_geometric_transformations,
    define_materials_and_sections,
)


def build_model(materials: MaterialConfig | None = None) -> None:
    """建立普通钢框架模型。

    模型包括节点、楼层刚性约束、质量、材料截面、几何变换、柱和普通梁。
    """

    ops.model("basic", "-ndm", 2, "-ndf", 3)
    create_frame_nodes_and_constraints()
    assign_story_masses(master_y_mass=1.0e-9, slave_y_mass=1.0e-9)
    define_materials_and_sections(materials)
    define_geometric_transformations()
    create_columns()
    create_standard_beams()


if __name__ == "__main__":
    ops.wipe()
    build_model()
    print("Model_MRF OpenSeesPy build complete.")
