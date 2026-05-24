"""项目内置的 OpenSeesPy 六层钢框架模型与建模辅助函数。"""

from .imk import build_imk_zero_length_hinge, generate_steel_w_imk_parameters


def model_module_for_system(system: str, model_variant: str = "imk"):
    """根据结构体系和模型版本返回对应的 OpenSeesPy 模型模块。

    Parameters
    ----------
    system:
        结构体系名称，支持 ``mrf`` 和 ``angle_mrf``。
    model_variant:
        模型版本。``imk`` 只把普通 MRF 的梁端替换为 IMK 节点；Angle-MRF
        始终保留原始角钢节点铰。``original`` 表示两个体系都使用原始模型。
    """

    variant = str(model_variant).strip().lower()
    if variant == "imk":
        from . import model_angle_mrf, model_mrf_imk

        return model_mrf_imk if system == "mrf" else model_angle_mrf
    if variant == "original":
        from . import model_angle_mrf, model_mrf

        return model_mrf if system == "mrf" else model_angle_mrf
    raise ValueError(f"未知模型版本：{model_variant}")


__all__ = [
    "build_imk_zero_length_hinge",
    "generate_steel_w_imk_parameters",
    "model_module_for_system",
]
