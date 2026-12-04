"""6C 自复位角钢框架的 OpenSeesPy 建模入口。"""

import openseespy.opensees as ops

from ..config import MaterialConfig, default_material_config


BASE_NODE_X = {
    11: -9000.0,
    12: -7500.0,
    13: 0.0,
    14: 7500.0,
    15: 9000.0,
}
STORY_Y = {
    1: 5000.0,
    2: 9000.0,
    3: 13000.0,
    4: 17000.0,
    5: 21000.0,
    6: 25000.0,
}
INNER_COLUMN_X = {
    2: -7500.0,
    3: 0.0,
    4: 7500.0,
}
SIDE_BEAM_X = {
    1: -8750.0,
    2: -7750.0,
    3: 7750.0,
    4: 8750.0,
}
END_PLATE_X = {
    1: -7480.0,
    2: -20.0,
    3: 20.0,
    4: 7480.0,
}
ZONE_Y_OFFSETS = (-225.0, -193.0, 0.0, 193.0, 225.0)
MASS_VALUES = (2.87, 17.22, 28.70, 17.22, 2.87)

FY = default_material_config().main_frame_yield_strength_mpa
ES = default_material_config().elastic_modulus_mpa
STEEL_B = 0.0015
MAT_ID_STEEL = 11
COL_TRANSF_TAG = 1
BEAM_TRANSF_TAG = 2
PT_STEEL_TAG = 2
ENT_TAG = 3
T_TAG = 5
SC_ROTATIONAL_MATERIALS_Q235 = {
    1: (69578565.00, 82117296650.0),
    2: (69578565.00, 82117296650.0),
    3: (40402778.77, 82117296690.0),
    4: (40402778.77, 82117296690.0),
    5: (40402778.77, 82117296590.0),
    6: (40402778.77, 82117296590.0),
}
# 兼容既有调用；该常量表示 Zhang 原型中 Q235 FC-RSA 外侧角钢节点的基准参数。
SC_ROTATIONAL_MATERIALS = SC_ROTATIONAL_MATERIALS_Q235
SC_OUTER_ANGLE_EDP_BY_LINE = (("PRA1", 1), ("PRA2", 2), ("PRA7", 3), ("PRA8", 4))


def _integration_tag(section_tag: int) -> int:
    return 100 + section_tag


def _story_zone_y(story: int) -> list[float]:
    base_y = STORY_Y[story]
    return [base_y + offset for offset in ZONE_Y_OFFSETS]


def _define_nodes() -> None:
    for node_tag, x_coord in BASE_NODE_X.items():
        ops.node(node_tag, x_coord, 0.0)

    for story, y_coord in STORY_Y.items():
        ops.node(story * 100 + 13, -9000.0, y_coord)
        ops.node(story * 100 + 53, 9000.0, y_coord)

        for local_index, x_coord in SIDE_BEAM_X.items():
            node_tag = 900 + story * 10 + local_index
            ops.node(node_tag, x_coord, y_coord)
            ops.node(node_tag * 10 + 1, x_coord, y_coord)

        zone_y = _story_zone_y(story)
        for col in range(2, 5):
            x_coord = INNER_COLUMN_X[col]
            for offset_index, y_coord in enumerate(zone_y, start=1):
                node_tag = story * 100 + col * 10 + offset_index
                ops.node(node_tag, x_coord, y_coord)

        for line in range(1, 5):
            x_coord = END_PLATE_X[line]
            for offset_index, y_coord in enumerate(zone_y, start=1):
                node_tag = story * 1000 + line * 100 + offset_index * 10
                ops.node(node_tag, x_coord, y_coord)


def sc_rotational_materials(
    materials: MaterialConfig | None = None,
) -> dict[int, tuple[float, float]]:
    """返回当前角钢牌号对应的 FC-RSA 外侧角钢节点转动参数。

    基准屈服弯矩来自论文 Q235 角钢节点标定结果。改变角钢牌号时仅按屈服强度
    比例缩放屈服弯矩，初始刚度保持不变。
    """

    materials = materials or default_material_config()
    strength_ratio = materials.replaceable_angle_yield_strength_mpa / 235.0
    return {
        story: (yield_moment * strength_ratio, stiffness)
        for story, (yield_moment, stiffness) in SC_ROTATIONAL_MATERIALS_Q235.items()
    }


def _define_materials(materials: MaterialConfig | None = None) -> None:
    """定义主框架、PT、摩擦装置和外侧角钢节点材料。"""

    materials = materials or default_material_config()
    ops.uniaxialMaterial(
        "Steel01",
        MAT_ID_STEEL,
        materials.main_frame_yield_strength_mpa,
        materials.elastic_modulus_mpa,
        STEEL_B,
    )

    ops.uniaxialMaterial("Steel01", PT_STEEL_TAG, 1800.0, 198000.0, 0.0007)
    for story, initial_stress in ((1, 550.0), (2, 550.0), (3, 500.0), (4, 500.0), (5, 450.0), (6, 450.0)):
        ops.uniaxialMaterial("InitStressMaterial", 20 + story, PT_STEEL_TAG, initial_stress)

    ops.uniaxialMaterial("ENT", ENT_TAG, 1.0e8)

    friction_materials = {
        41: 400000.0,
        42: 400000.0,
        43: 384000.0,
        44: 384000.0,
        45: 320000.0,
        46: 320000.0,
    }
    for mat_tag, fy in friction_materials.items():
        ops.uniaxialMaterial("Steel02", mat_tag, fy, 849921.2598, 0.0)

    ops.uniaxialMaterial("Steel02", T_TAG, 47980.86124, 414375.8573, 0.0)

    for story, (fy, stiffness) in sc_rotational_materials(materials).items():
        mat_tag = 60 + story
        _define_fuse_angle_material(mat_tag, fy, stiffness, materials.sc_angle_fracture_rotation_rad)


def _define_fuse_angle_material(mat_tag: int, yield_moment: float, stiffness: float, fracture_rotation: float) -> None:
    """定义角钢转动材料：mat_tag 为对外编号，yield_moment 为屈服弯矩（N·mm），stiffness 为初始刚度（N·mm/rad），fracture_rotation 为对称断裂限值（rad）。"""
    # 内层保留原滞回本构；外层按局部相对转角截断，假定断裂后整个连接不再传递弯矩。
    steel_tag = 10000 + mat_tag
    ops.uniaxialMaterial("Steel02", steel_tag, yield_moment, stiffness, 0.01, 38.0, 0.965, 0.15)
    ops.uniaxialMaterial("MinMax", mat_tag, steel_tag, "-min", -fracture_rotation, "-max", fracture_rotation)


def build_sc_zero_length_rotational_hinge(
    *,
    mat_tag: int,
    element_tag: int,
    node_i: int,
    node_j: int,
    story: int,
    materials: MaterialConfig | None = None,
) -> None:
    """按指定楼层定义 SC 节点代表性零长度转动弹簧。"""

    materials = materials or default_material_config()
    fy, stiffness = sc_rotational_materials(materials)[int(story)]
    _define_fuse_angle_material(mat_tag, fy, stiffness, materials.sc_angle_fracture_rotation_rad)
    ops.element("zeroLength", element_tag, node_i, node_j, "-mat", mat_tag, "-dir", 6)


def sc_outer_angle_hinge_tags_by_edp(num_stories: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """返回 SC 体系外侧四个角钢节点按 EDP 分组后的零长度单元标签。"""

    return tuple(
        (
            edp_type,
            tuple(6100 + 10 * story + line for story in range(1, int(num_stories) + 1)),
        )
        for edp_type, line in SC_OUTER_ANGLE_EDP_BY_LINE
    )


def _define_sections() -> None:
    column_sections = {
        11: (400.0, 16.0, 250.0, 24.0),
        12: (400.0, 16.0, 250.0, 24.0),
        13: (400.0, 16.0, 200.0, 24.0),
        14: (400.0, 16.0, 200.0, 24.0),
        15: (350.0, 14.0, 200.0, 20.0),
        16: (350.0, 14.0, 200.0, 20.0),
    }
    beam_sections = {
        21: (450.0, 14.0, 250.0, 20.0),
        22: (450.0, 14.0, 250.0, 20.0),
        23: (450.0, 14.0, 250.0, 20.0),
        24: (450.0, 14.0, 250.0, 20.0),
        25: (450.0, 14.0, 250.0, 18.0),
        26: (450.0, 14.0, 250.0, 18.0),
    }

    for sec_tag, (depth, web_thickness, flange_width, flange_thickness) in column_sections.items():
        ops.section(
            "WFSection2d",
            sec_tag,
            MAT_ID_STEEL,
            depth,
            web_thickness,
            flange_width,
            flange_thickness,
            15,
            16,
        )
        ops.beamIntegration("Lobatto", _integration_tag(sec_tag), sec_tag, 4)
    for sec_tag, (depth, web_thickness, flange_width, flange_thickness) in beam_sections.items():
        ops.section(
            "WFSection2d",
            sec_tag,
            MAT_ID_STEEL,
            depth,
            web_thickness,
            flange_width,
            flange_thickness,
            15,
            16,
        )
        ops.beamIntegration("Lobatto", _integration_tag(sec_tag), sec_tag, 4)


def _define_transformations() -> None:
    ops.geomTransf("PDelta", COL_TRANSF_TAG)
    ops.geomTransf("Linear", BEAM_TRANSF_TAG)


def _create_primary_columns() -> None:
    ops.element("forceBeamColumn", 110, 11, 113, COL_TRANSF_TAG, _integration_tag(11))
    ops.element("forceBeamColumn", 150, 15, 153, COL_TRANSF_TAG, _integration_tag(11))
    for story in range(2, 7):
        lower_story = story - 1
        ops.element(
            "forceBeamColumn",
            story * 100 + 10,
            lower_story * 100 + 13,
            story * 100 + 13,
            COL_TRANSF_TAG,
            _integration_tag(11),
        )
        ops.element(
            "forceBeamColumn",
            story * 100 + 50,
            lower_story * 100 + 53,
            story * 100 + 53,
            COL_TRANSF_TAG,
            _integration_tag(11),
        )

    for column in range(2, 5):
        ops.element(
            "forceBeamColumn",
            100 + column * 10,
            10 + column,
            100 + column * 10 + 1,
            COL_TRANSF_TAG,
            _integration_tag(11),
        )
        for story in range(2, 7):
            previous_story = story - 1
            node_i = previous_story * 100 + column * 10 + 5
            node_j = story * 100 + column * 10 + 1
            ops.element(
                "forceBeamColumn",
                story * 100 + column * 10,
                node_i,
                node_j,
                COL_TRANSF_TAG,
                _integration_tag(11),
            )


def _create_column_zone_segments() -> None:
    section_by_story = {1: 11, 2: 12, 3: 13, 4: 13, 5: 13, 6: 13}
    for story in range(1, 7):
        sec_tag = section_by_story[story]
        for column in range(2, 5):
            for offset_index in range(1, 5):
                node_i = story * 100 + column * 10 + offset_index
                node_j = node_i + 1
                ops.element(
                    "forceBeamColumn",
                    node_i,
                    node_i,
                    node_j,
                    COL_TRANSF_TAG,
                    _integration_tag(sec_tag),
                )


def _create_end_plate_segments(materials: MaterialConfig | None = None) -> None:
    """建立端板刚性段，并用当前统一弹性模量定义其放大刚度。"""

    materials = materials or default_material_config()
    for story in range(1, 7):
        for line in range(1, 5):
            for offset_index in range(1, 5):
                node_i = story * 1000 + line * 100 + offset_index * 10
                node_j = node_i + 10
                ops.element(
                    "elasticBeamColumn",
                    node_i,
                    node_i,
                    node_j,
                    4720.0,
                    1000.0 * materials.elastic_modulus_mpa,
                    157333.3333,
                    COL_TRANSF_TAG,
                )


def _create_main_beams() -> None:
    for story in range(1, 7):
        for bay in range(2):
            tag = 1100 + 10 * story + bay + 1
            node_i = story * 1000 + (bay * 2 + 1) * 100 + 30
            node_j = story * 1000 + (bay * 2 + 2) * 100 + 30
            ops.element("forceBeamColumn", tag, node_i, node_j, BEAM_TRANSF_TAG, _integration_tag(21))


def _create_secondary_beams(materials: MaterialConfig | None = None) -> None:
    """建立 FC-RSA 弹性梁段。

    梁段钢材牌号由配置记录为 Q355；当前单元保持弹性，因此力学响应只使用
    各钢材牌号共同采用的弹性模量。
    """

    materials = materials or default_material_config()
    elastic_modulus = materials.elastic_modulus_mpa
    for story in range(1, 7):
        area = 13912.0 if story <= 2 else 10944.0
        inertia = 107621429.33 if story <= 2 else 84620288.00
        left_outer = story * 100 + 13
        left_inner = story * 100 + 23
        right_inner = story * 100 + 43
        right_outer = story * 100 + 53
        left_mid_1 = 900 + story * 10 + 1
        left_mid_2 = 900 + story * 10 + 2
        right_mid_1 = 900 + story * 10 + 3
        right_mid_2 = 900 + story * 10 + 4

        ops.element("elasticBeamColumn", 5100 + story * 10 + 1, left_outer, left_mid_1, area, elastic_modulus, inertia, BEAM_TRANSF_TAG)
        ops.element("elasticBeamColumn", 5100 + story * 10 + 2, left_mid_1 * 10 + 1, left_mid_2, area, elastic_modulus, inertia, BEAM_TRANSF_TAG)
        ops.element("elasticBeamColumn", 5100 + story * 10 + 3, left_mid_2 * 10 + 1, left_inner, area, elastic_modulus, inertia, BEAM_TRANSF_TAG)
        ops.element("elasticBeamColumn", 5100 + story * 10 + 4, right_inner, right_mid_1, area, elastic_modulus, inertia, BEAM_TRANSF_TAG)
        ops.element("elasticBeamColumn", 5100 + story * 10 + 5, right_mid_1 * 10 + 1, right_mid_2, area, elastic_modulus, inertia, BEAM_TRANSF_TAG)
        ops.element("elasticBeamColumn", 5100 + story * 10 + 6, right_mid_2 * 10 + 1, right_outer, area, elastic_modulus, inertia, BEAM_TRANSF_TAG)


def _create_pt_trusses() -> None:
    for story in range(1, 7):
        material_tag = 20 + story
        for segment in range(2):
            tag = 2100 + story * 10 + segment + 1
            node_i = story * 100 + (segment + 2) * 10 + 3
            node_j = story * 100 + (segment + 3) * 10 + 3
            ops.element("truss", tag, node_i, node_j, 3129.0, material_tag)


def _create_ent_links() -> None:
    for story in range(1, 7):
        for side_index in range(2):
            for corner in range(2):
                tag = 31000 + story * 100 + 10 * (2 * side_index + 1) + 4 * corner + 1
                node_i = story * 100 + 10 * (side_index + 2) + (4 * corner + 1)
                node_j = story * 1000 + 100 * (2 * side_index + 1) + (4 * corner + 1) * 10
                ops.element("twoNodeLink", tag, node_i, node_j, "-mat", ENT_TAG, "-dir", 1)

        for side_index in range(2):
            for corner in range(2):
                tag = 31000 + story * 100 + 10 * (side_index + 1) * 2 + 4 * corner + 1
                node_i = story * 100 + 10 * (side_index + 3) + (4 * corner + 1)
                node_j = story * 1000 + 100 * 2 * (side_index + 1) + (4 * corner + 1) * 10
                ops.element("twoNodeLink", tag, node_i, node_j, "-mat", ENT_TAG, "-dir", 1)


def _friction_material_for_story(story: int) -> int:
    if story <= 2:
        return 41
    return 42


def _create_friction_links() -> None:
    for story in range(1, 7):
        mat_tag = _friction_material_for_story(story)
        for side_index in range(2):
            for corner in range(2):
                tag = 41000 + story * 100 + 10 * (2 * side_index + 1) + 4 * corner + 1
                node_i = story * 100 + 10 * (side_index + 2) + (4 * corner + 1)
                node_j = story * 1000 + 100 * (2 * side_index + 1) + (4 * corner + 1) * 10
                ops.element("twoNodeLink", tag, node_i, node_j, "-mat", mat_tag, "-dir", 1)

        for side_index in range(2):
            for corner in range(2):
                tag = 41000 + story * 100 + 10 * (side_index + 1) * 2 + 4 * corner + 1
                node_i = story * 100 + 10 * (side_index + 3) + (4 * corner + 1)
                node_j = story * 1000 + 100 * 2 * (side_index + 1) + (4 * corner + 1) * 10
                ops.element("twoNodeLink", tag, node_i, node_j, "-mat", mat_tag, "-dir", 1)


def _create_t_links() -> None:
    for story in range(1, 7):
        for side_index in range(2):
            for offset in range(2):
                tag = 51000 + story * 100 + 10 * (2 * side_index + 1) + 2 * (offset + 1)
                node_i = story * 100 + 10 * (side_index + 2) + 2 * (offset + 1)
                node_j = story * 1000 + 100 * (2 * side_index + 1) + 2 * (offset + 1) * 10
                ops.element("twoNodeLink", tag, node_i, node_j, "-mat", T_TAG, "-dir", 1)

        for side_index in range(2):
            for offset in range(2):
                tag = 41000 + story * 100 + 10 * (side_index + 1) * 2 + 2 * (offset + 1)
                node_i = story * 100 + 10 * (side_index + 3) + 2 * (offset + 1)
                node_j = story * 1000 + 100 * 2 * (side_index + 1) + 2 * (offset + 1) * 10
                ops.element("twoNodeLink", tag, node_i, node_j, "-mat", T_TAG, "-dir", 1)


def _create_rotational_links() -> None:
    for story in range(1, 7):
        mat_tag = 60 + story
        for line in range(1, 5):
            tag = 6100 + 10 * story + line
            node_i = 900 + 10 * story + line
            node_j = 9000 + 100 * story + 10 * line + 1
            ops.element("zeroLength", tag, node_i, node_j, "-mat", mat_tag, "-dir", 6)
            ops.equalDOF(node_i, node_j, 1, 2)


def _apply_equal_dof_constraints() -> None:
    for story in range(1, 7):
        ops.equalDOF(story * 100 + 23, story * 1000 + 130, 2)
        ops.equalDOF(story * 100 + 33, story * 1000 + 230, 2)
        ops.equalDOF(story * 100 + 33, story * 1000 + 330, 2)
        ops.equalDOF(story * 100 + 43, story * 1000 + 430, 2)


def _assign_masses() -> None:
    for story in range(1, 7):
        for column_index, mass_value in enumerate(MASS_VALUES, start=1):
            node_tag = story * 100 + column_index * 10 + 3
            ops.mass(node_tag, mass_value, 1.0e-9, 1.0e-9)


def build_model(materials: MaterialConfig | None = None) -> None:
    """建立 6C 自复位角钢框架模型。"""

    ops.model("basic", "-ndm", 2, "-ndf", 3)
    _define_nodes()

    for node_tag in BASE_NODE_X:
        ops.fix(node_tag, 1, 1, 1)

    _define_materials(materials)
    _define_sections()
    _define_transformations()
    _create_primary_columns()
    _create_column_zone_segments()
    _create_end_plate_segments(materials)
    _create_main_beams()
    _create_secondary_beams(materials)
    _create_pt_trusses()
    _create_ent_links()
    _create_friction_links()
    _create_t_links()
    _create_rotational_links()
    _apply_equal_dof_constraints()
    _assign_masses()


if __name__ == "__main__":
    ops.wipe()
    build_model()
    print("Model_SC_angle_mrf OpenSeesPy build complete.")
