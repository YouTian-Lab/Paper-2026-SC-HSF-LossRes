"""普通 MRF 的 IMK 梁端节点建模函数。

本模块只服务 ``model_mrf_imk.py``，不修改原有 ``model_mrf.py``、
``model_angle_mrf.py`` 和 ``opensees_common.py``。柱仍沿用原模型的
非线性 forceBeamColumn；梁改为梁端零长度 IMK 转动铰与中部弹性梁段串联。
Angle-MRF 始终保留原始角钢节点铰，不在这里替换为 IMK。
"""

from __future__ import annotations

from functools import lru_cache

import openseespy.opensees as ops

from ..config import MaterialConfig, default_material_config
from .imk import build_imk_zero_length_hinge, generate_steel_w_imk_parameters, imk_damage_rotation_limit_states
from .opensees_common import (
    BEAM_TRANSF_TAG,
    X_COORDS,
    Y_COORDS,
    beam_dimensions_for_story,
    get_beam_properties,
)

MRF_BEAM_HINGE_ELE_BASE = 42000
MRF_BEAM_HINGE_MAT_BASE = 32000
MRF_BEAM_INNER_NODE_BASE = 72000

ELASTIC_BEAM_ELE_BASE = 20000
IMK_STIFFNESS_MODIFIER = 10.0
ELASTIC_BEAM_STIFFNESS_FACTOR = (IMK_STIFFNESS_MODIFIER + 1.0) / IMK_STIFFNESS_MODIFIER
IMK_TRANSLATIONAL_STIFFNESS = 1.0e12


def _bay_length(bay: int) -> float:
    """返回指定跨的柱中心距。"""

    return float(X_COORDS[bay] - X_COORDS[bay - 1])


def _beam_area(d: float, bf: float, tf: float, tw: float) -> float:
    """按矩形组合近似计算 W/H 型钢截面面积。"""

    return 2.0 * bf * tf + tw * (d - 2.0 * tf)


def _elastic_beam_properties(story: int) -> tuple[float, float]:
    """返回弹性梁段使用的截面面积和修正强轴惯性矩。"""

    d, bf, tf, tw = beam_dimensions_for_story(story)
    ix, _ = get_beam_properties(d, bf, tf, tw)
    return _beam_area(d, bf, tf, tw), ix * ELASTIC_BEAM_STIFFNESS_FACTOR


@lru_cache(maxsize=None)
def _cached_beam_imk_params(
    story: int,
    bay: int,
    yield_stress_mpa: float,
    elastic_modulus_mpa: float,
) -> tuple[tuple[str, float], ...]:
    """缓存每层每跨的普通梁端 IMK 参数，避免 IDA 中重复调用 osmg 回归。"""

    d, bf, tf, tw = beam_dimensions_for_story(story)
    params = generate_steel_w_imk_parameters(
        d=d,
        bf=bf,
        tf=tf,
        tw=tw,
        yield_stress_mpa=yield_stress_mpa,
        element_length_mm=_bay_length(bay),
        section_name=f"WBeamS{story}B{bay}",
        elastic_modulus_mpa=elastic_modulus_mpa,
        n_parameter=IMK_STIFFNESS_MODIFIER,
        warn=False,
    )
    return tuple(sorted((key, float(value)) for key, value in params.items()))


def _beam_imk_params(
    story: int,
    bay: int,
    materials: MaterialConfig | None = None,
) -> dict[str, float]:
    """返回普通钢梁端节点 IMK 参数副本。"""

    materials = materials or default_material_config()
    return dict(
        _cached_beam_imk_params(
            story,
            bay,
            materials.mrf_imk_beam_yield_strength_mpa(bay),
            materials.elastic_modulus_mpa,
        )
    )


def beam_imk_damage_rotation_limit_states(
    story: int,
    bay: int,
    materials: MaterialConfig | None = None,
) -> tuple[float, float, float]:
    """返回指定楼层、跨号的普通 MRF IMK 梁端节点转角损伤阈值。

    阈值由梁端 IMK 骨架参数直接计算，供损失评估中的
    ``CUSTOM.MRF_IMK_NODE`` 自定义构件使用。左右梁端共用同一跨梁的 IMK
    参数，因此同一 ``story-bay`` 的左右端阈值相同。
    """

    return imk_damage_rotation_limit_states(_beam_imk_params(story, bay, materials))


def _create_elastic_beam(
    ele_tag: int,
    node_i: int,
    node_j: int,
    story: int,
    materials: MaterialConfig,
) -> None:
    """建立中部弹性梁段。"""

    area, ix = _elastic_beam_properties(story)
    ops.element(
        "elasticBeamColumn",
        ele_tag,
        node_i,
        node_j,
        area,
        materials.elastic_modulus_mpa,
        ix,
        BEAM_TRANSF_TAG,
    )


def create_mrf_imk_beams(materials: MaterialConfig | None = None) -> None:
    """建立普通 MRF 的 IMK 梁端节点和中部弹性梁段。"""

    materials = materials or default_material_config()
    for story in range(1, 7):
        y = Y_COORDS[story]
        for bay in range(1, 5):
            node_col_l = story * 100 + bay
            node_col_r = story * 100 + bay + 1
            node_beam_l = MRF_BEAM_INNER_NODE_BASE + story * 100 + bay * 10 + 1
            node_beam_r = MRF_BEAM_INNER_NODE_BASE + story * 100 + bay * 10 + 2
            ops.node(node_beam_l, X_COORDS[bay - 1], y)
            ops.node(node_beam_r, X_COORDS[bay], y)

            params = _beam_imk_params(story, bay, materials)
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
                translational_stiffness=IMK_TRANSLATIONAL_STIFFNESS,
            )
            build_imk_zero_length_hinge(
                mat_tag=mat_hinge_r,
                element_tag=ele_hinge_r,
                node_i=node_col_r,
                node_j=node_beam_r,
                imk_params=params,
                translational_stiffness=IMK_TRANSLATIONAL_STIFFNESS,
            )
            _create_elastic_beam(
                ELASTIC_BEAM_ELE_BASE + story * 100 + bay,
                node_beam_l,
                node_beam_r,
                story,
                materials,
            )
