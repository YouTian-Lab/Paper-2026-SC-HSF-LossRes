"""可更换耗能角钢框架与普通钢框架韧性评估主程序。

主程序只描述研究流程，不放置具体计算实现。每个大步骤均调用
``src/resilience_assessment`` 中的工作流模块，以保持入口文件简洁。
"""

from __future__ import annotations
from pickle import TRUE

from resilience_assessment import workflow


def main(force_recompute_ida: bool = False, force_recompute_loss: bool = False) -> None:
    """按论文分析顺序运行完整研究流程。

    参数
    ----
    force_recompute_ida:
        默认为 ``False``。当已有 IDA 结果完整时直接复用；显式传入 ``True`` 时重算 IDA。
    force_recompute_loss:
        默认为 ``False``。当已有损失结果完整时直接复用；显式传入 ``True`` 时重算损失评估。
    """

    config = workflow.load_default_config()
    workflow.check_models(config)
    workflow.plot_model_stage(config)
    workflow.run_pushover_stage(config)
    workflow.run_ida_stage(config, force_recompute=force_recompute_ida)
    workflow.run_hazard_stage(config)
    workflow.run_loss_stage(config, force_recompute=force_recompute_loss)
    workflow.run_resilience_stage(config)
    workflow.run_risk_stage(config)
    workflow.make_figures(config)


if __name__ == "__main__":
    main(force_recompute_ida = TRUE, force_recompute_loss = TRUE)
