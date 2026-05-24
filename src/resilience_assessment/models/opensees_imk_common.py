"""IMK 梁端节点钢框架模型的共用建模函数。

本模块只服务新增的 IMK 模型文件，不修改原有 ``model_mrf.py``、
``model_angle_mrf.py`` 和 ``opensees_common.py``。柱仍沿用原模型的
非线性 forceBeamColumn；梁改为梁端零长度 IMK 转动铰与中部弹性梁段串联。
"""

from __future__ import annotations

from functools import lru_cache

import openseespy.opensees as ops

from .imk import build_imk_zero_length_hinge, generate_steel_w_imk_parameters
from .opensees_common import (
    BEAM_TRANSF_TAG,
    ES,
    FY,
    X_COORDS,
    Y_COORDS,
    beam_dimensions_for_story,
    get_beam_properties,
)

MRF_BEAM_HINGE_ELE_BASE = 42000
MRF_BEAM_HINGE_MAT_BASE = 32000
MRF_BEAM_INNER_NODE_BASE = 72000

ANGLE_HINGE_ELE_BASE = 40000
ANGLE_HINGE_MAT_BASE = 30000
ANGLE_HINGE_LEFT_OUT_NODE_BASE = 70000
ANGLE_HINGE_LEFT_IN_NODE_BASE = 80000
ANGLE_HINGE_RIGHT_IN_NODE_BASE = 90000
ANGLE_HINGE_RIGHT_OUT_NODE_BASE = 60000

RIGID_ARM_ELE_BASE = 50000
ELASTIC_BEAM_ELE_BASE = 20000

ANGLE_YIELD_MOMENT_FACTOR = 0.50
ANGLE_POST_YIELD_STIFFNESS_RATIO = 0.02
ANGLE_STIFFNESS_FACTOR = 10.0


def _bay_length(bay: int) -> float:
    """返回指定跨的柱中心距。"""

    return float(X_COORDS[bay] - X_COORDS[bay - 1])


def _beam_area(d: float, bf: float, tf: float, tw: float) -> float:
    """按矩形组合近似计算 W/H 型钢截面面积。"""

    return 2.0 * bf * tf + tw * (d - 2.0 * tf)


def _elastic_beam_properties(story: int) -> tuple[float, float]:
    """返回弹性梁段使用的截面面积和强轴惯性矩。"""

    d, bf, tf, tw = beam_dimensions_for_story(story)
    ix, _ = get_beam_properties(d, bf, tf, tw)
    return _beam_area(d, bf, tf, tw), ix


@lru_cache(maxsize=None)
def _cached_beam_imk_params(story: int, bay: int) -> tuple[tuple[str, float], ...]:
    """缓存每层每跨的普通梁端 IMK 参数，避免 IDA 中重复调用 osmg 回归。"""

    d, bf, tf, tw = beam_dimensions_for_story(story)
    params = generate_steel_w_imk_parameters(
        d=d,
        bf=bf,
        tf=tf,
        tw=tw,
        yield_stress_mpa=FY,
        element_length_mm=_bay_length(bay),
        section_name=f"WBeamS{story}B{bay}",
        warn=False,
    )
    return tuple(sorted((key, float(value)) for key, value in params.items()))


def _beam_imk_params(story: int, bay: int) -> dict[str, float]:
    """返回普通钢梁端节点 IMK 参数副本。"""

    return dict(_cached_beam_imk_params(story, bay))


def _angle_imk_params(story: int, bay: int) -> dict[str, float]:
    """返回角钢节点铰使用的 IMK 参数。

    塑性转角、循环退化等形状参数沿用同层同跨钢梁 IMK 回归值；初始刚度、
    屈服弯矩和屈服后刚度替换为角钢节点口径，以保持与可更换耗能节点的
    力学含义一致。
    """

    params = _beam_imk_params(story, bay)
    d, bf, tf, tw = beam_dimensions_for_story(story)
    ix, my_beam = get_beam_properties(d, bf, tf, tw)
    length = _bay_length(bay)
    angle_ke = ANGLE_STIFFNESS_FACTOR * ES * ix / length
    angle_my = ANGLE_YIELD_MOMENT_FACTOR * my_beam
    params["Ke"] = float(angle_ke)
    params["Fy_pos"] = float(angle_my)
    params["Fy_neg"] = float(angle_my)
    for suffix in ("pos", "neg"):
        dp = max(float(params[f"dp_{suffix}"]), 1.0e-8)
        params[f"FmaxFy_{suffix}"] = max(
            1.01,
            1.0 + ANGLE_POST_YIELD_STIFFNESS_RATIO * angle_ke * dp / angle_my,
        )
    return params


def _create_elastic_beam(ele_tag: int, node_i: int, node_j: int, story: int) -> None:
    """建立中部弹性梁段。"""

    area, ix = _elastic_beam_properties(story)
    ops.element("elasticBeamColumn", ele_tag, node_i, node_j, area, ES, ix, BEAM_TRANSF_TAG)


def create_mrf_imk_beams() -> None:
    """建立普通 MRF 的 IMK 梁端节点和中部弹性梁段。"""

    for story in range(1, 7):
        y = Y_COORDS[story]
        for bay in range(1, 5):
            node_col_l = story * 100 + bay
            node_col_r = story * 100 + bay + 1
            node_beam_l = MRF_BEAM_INNER_NODE_BASE + story * 100 + bay * 10 + 1
            node_beam_r = MRF_BEAM_INNER_NODE_BASE + story * 100 + bay * 10 + 2
            ops.node(node_beam_l, X_COORDS[bay - 1], y)
            ops.node(node_beam_r, X_COORDS[bay], y)
            ops.equalDOF(node_col_l, node_beam_l, 1, 2)
            ops.equalDOF(node_col_r, node_beam_r, 1, 2)

            params = _beam_imk_params(story, bay)
            ele_hinge_l = MRF_BEAM_HINGE_ELE_BASE + story * 100 + bay * 10 + 1
            ele_hinge_r = MRF_BEAM_HINGE_ELE_BASE + story * 100 + bay * 10 + 2
            mat_hinge_l = MRF_BEAM_HINGE_MAT_BASE + story * 100 + bay * 10 + 1
            mat_hinge_r = MRF_BEAM_HINGE_MAT_BASE + story * 100 + bay * 10 + 2
            build_imk_zero_length_hinge(
                mat_tag=mat_hinge_l,
                element_tag=ele_hinge_l,
                node_i=node_col_l,
                node_j=node_beam_l,
                imk_params=params,
            )
            build_imk_zero_length_hinge(
                mat_tag=mat_hinge_r,
                element_tag=ele_hinge_r,
                node_i=node_col_r,
                node_j=node_beam_r,
                imk_params=params,
            )
            _create_elastic_beam(ELASTIC_BEAM_ELE_BASE + story * 100 + bay, node_beam_l, node_beam_r, story)


def create_angle_imk_beam_assemblies(offset: float = 200.0) -> None:
    """建立 Angle-MRF 的角钢 IMK 节点铰、刚臂和中部弹性梁段。"""

    a_rigid = 1.0e5
    e_rigid = 2.0e5
    i_rigid = 1.0e8

    for story in range(1, 7):
        y = Y_COORDS[story]
        for bay in range(1, 5):
            x_left = X_COORDS[bay - 1]
            x_right = X_COORDS[bay]
            x_hinge_l = x_left + offset
            x_hinge_r = x_right - offset

            node_col_l = story * 100 + bay
            node_col_r = story * 100 + bay + 1
            node_hinge_l_out = ANGLE_HINGE_LEFT_OUT_NODE_BASE + story * 100 + bay
            node_hinge_l_in = ANGLE_HINGE_LEFT_IN_NODE_BASE + story * 100 + bay
            node_hinge_r_in = ANGLE_HINGE_RIGHT_IN_NODE_BASE + story * 100 + bay
            node_hinge_r_out = ANGLE_HINGE_RIGHT_OUT_NODE_BASE + story * 100 + bay

            ops.node(node_hinge_l_out, x_hinge_l, y)
            ops.node(node_hinge_l_in, x_hinge_l, y)
            ops.node(node_hinge_r_in, x_hinge_r, y)
            ops.node(node_hinge_r_out, x_hinge_r, y)
            ops.equalDOF(node_hinge_l_out, node_hinge_l_in, 1, 2)
            ops.equalDOF(node_hinge_r_out, node_hinge_r_in, 1, 2)

            ops.element(
                "elasticBeamColumn",
                RIGID_ARM_ELE_BASE + story * 100 + bay * 10 + 1,
                node_col_l,
                node_hinge_l_out,
                a_rigid,
                e_rigid,
                i_rigid,
                BEAM_TRANSF_TAG,
            )
            ops.element(
                "elasticBeamColumn",
                RIGID_ARM_ELE_BASE + story * 100 + bay * 10 + 2,
                node_hinge_r_out,
                node_col_r,
                a_rigid,
                e_rigid,
                i_rigid,
                BEAM_TRANSF_TAG,
            )

            params = _angle_imk_params(story, bay)
            build_imk_zero_length_hinge(
                mat_tag=ANGLE_HINGE_MAT_BASE + story * 100 + bay * 10 + 1,
                element_tag=ANGLE_HINGE_ELE_BASE + story * 100 + bay * 10 + 1,
                node_i=node_hinge_l_out,
                node_j=node_hinge_l_in,
                imk_params=params,
            )
            build_imk_zero_length_hinge(
                mat_tag=ANGLE_HINGE_MAT_BASE + story * 100 + bay * 10 + 2,
                element_tag=ANGLE_HINGE_ELE_BASE + story * 100 + bay * 10 + 2,
                node_i=node_hinge_r_out,
                node_j=node_hinge_r_in,
                imk_params=params,
            )
            _create_elastic_beam(ELASTIC_BEAM_ELE_BASE + story * 100 + bay, node_hinge_l_in, node_hinge_r_in, story)
