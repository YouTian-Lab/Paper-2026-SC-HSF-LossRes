"""采用 IMK 角钢节点铰的可更换耗能角钢框架建模入口。"""

import openseespy.opensees as ops

from .opensees_common import (
    create_columns,
    create_frame_nodes_and_constraints,
    define_geometric_transformations,
    define_materials_and_sections,
)
from .opensees_imk_common import create_angle_imk_beam_assemblies


def build_model() -> None:
    """建立 Angle-MRF 的 IMK 节点模型。

    该模型保持原 Angle-MRF 的 4 跨 8 个梁端角钢节点铰布置和 40000 系列
    零长度铰单元标签，但材料改为 IMKBilin；角钢节点铰的初始刚度、
    屈服弯矩和屈服后刚度在 ``opensees_imk_common`` 中覆盖。
    """

    ops.model("basic", "-ndm", 2, "-ndf", 3)
    create_frame_nodes_and_constraints()
    define_materials_and_sections()
    define_geometric_transformations()
    create_columns()
    create_angle_imk_beam_assemblies()


if __name__ == "__main__":
    ops.wipe()
    build_model()
    print("Model_AngleMRF_IMK OpenSeesPy build complete.")
