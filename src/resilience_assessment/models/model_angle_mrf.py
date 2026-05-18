"""可更换耗能角钢框架 Angle-MRF 的 OpenSeesPy 建模入口。"""

import openseespy.opensees as ops

from .opensees_common import (
    create_angle_beam_assemblies,
    create_columns,
    create_frame_nodes_and_constraints,
    define_geometric_transformations,
    define_materials_and_sections,
)


def build_model() -> None:
    """建立可更换耗能角钢钢框架模型。

    与普通 MRF 相比，梁端通过零长度转动弹簧模拟可更换耗能角钢部件。
    """

    ops.model("basic", "-ndm", 2, "-ndf", 3)
    create_frame_nodes_and_constraints()
    define_materials_and_sections()
    define_geometric_transformations()
    create_columns()
    create_angle_beam_assemblies()


if __name__ == "__main__":
    ops.wipe()
    build_model()
    print("Model_AngleMRF OpenSeesPy build complete.")
