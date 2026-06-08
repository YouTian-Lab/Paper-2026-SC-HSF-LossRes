"""采用 IMK 梁端节点的普通钢框架 MRF 建模入口。"""

import openseespy.opensees as ops

from ..config import MaterialConfig
from .opensees_common import (
    assign_story_masses,
    create_columns,
    create_frame_nodes_and_constraints,
    define_geometric_transformations,
    define_materials_and_sections,
)
from .opensees_imk_common import create_mrf_imk_beams


def build_model(materials: MaterialConfig | None = None) -> None:
    """建立普通钢框架 IMK 节点模型。

    与原 ``model_mrf.py`` 不同，梁不再使用分布塑性 forceBeamColumn；
    每个梁端采用零长度 IMK 转动铰，中间梁段采用弹性梁单元。
    """

    ops.model("basic", "-ndm", 2, "-ndf", 3)
    create_frame_nodes_and_constraints()
    assign_story_masses(master_y_mass=1.0e-9, slave_y_mass=1.0e-9)
    define_materials_and_sections(materials)
    define_geometric_transformations()
    create_columns()
    create_mrf_imk_beams(materials)


if __name__ == "__main__":
    ops.wipe()
    build_model()
    print("Model_MRF_IMK OpenSeesPy build complete.")
