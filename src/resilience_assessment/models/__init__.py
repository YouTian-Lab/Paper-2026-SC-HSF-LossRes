"""项目内置的 OpenSeesPy 六层钢框架模型与建模辅助函数。"""

from .imk import build_imk_zero_length_hinge, generate_steel_w_imk_parameters


def model_module_for_system(system: str, model_variant: str = "imk"):
    """根据结构体系和模型版本返回对应的 OpenSeesPy 模型模块。

    Parameters
    ----------
    system:
        结构体系名称，支持 ``mrf``、``angle_mrf`` 和 ``model_SC_angle_mrf``。
    model_variant:
        模型版本。``imk`` 只把普通 MRF 的梁端替换为 IMK 节点；Angle-MRF
        和 SC angle 模型始终保留原始节点形式。``original`` 表示普通 MRF
        与 Angle-MRF 都使用原始模型。
    """

    if system == "model_SC_angle_mrf":
        from . import model_SC_angle_mrf

        return model_SC_angle_mrf

    variant = str(model_variant).strip().lower()
    if variant == "imk":
        from . import model_angle_mrf, model_mrf_imk

        if system == "mrf":
            return model_mrf_imk
        if system == "angle_mrf":
            return model_angle_mrf
        raise ValueError(f"未知结构体系：{system}")
    if variant == "original":
        from . import model_angle_mrf, model_mrf

        if system == "mrf":
            return model_mrf
        if system == "angle_mrf":
            return model_angle_mrf
        raise ValueError(f"未知结构体系：{system}")
    raise ValueError(f"未知模型版本：{model_variant}")


def common_module_for_system(system: str):
    """根据结构体系返回对应的分析辅助模块。"""

    if system == "model_SC_angle_mrf":
        from . import opensees_sc_angle_common

        return opensees_sc_angle_common

    from . import opensees_common

    return opensees_common


__all__ = [
    "build_imk_zero_length_hinge",
    "common_module_for_system",
    "generate_steel_w_imk_parameters",
    "model_module_for_system",
]
