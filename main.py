"""可更换耗能角钢框架与普通钢框架韧性评估主程序。

主程序只描述研究流程，不放置具体计算实现。每个大步骤均调用
``src/resilience_assessment`` 中的工作流模块，以保持入口文件简洁。
"""

import sys

# 手动选择 IDA：False 复用已有汇总（没有则续算），None 直接从原生断点续算，True 忽略断点从头重算。
FORCE_RECOMPUTE_IDA = None
FORCE_RECOMPUTE_LOSS = False


def main(force_recompute_ida: bool | None = FORCE_RECOMPUTE_IDA, force_recompute_loss: bool = FORCE_RECOMPUTE_LOSS, *, cloudrun: bool = False, check_only: bool = False) -> None:
    """按论文分析顺序运行完整研究流程。

    参数
    ----
    force_recompute_ida:
        ``False`` 复用已有汇总（没有则续算），``None`` 直接续算，``True`` 从头重算。
    force_recompute_loss:
        默认为 ``False``。当已有损失结果完整时直接复用；显式传入 ``True`` 时重算损失评估。
    cloudrun:
        为真时在导入分析模块前下载或复用固定版本的云端数据库。
    check_only:
        为真时只检查云端依赖，不执行分析。
    """

    if cloudrun or check_only:
        from resilience_assessment import cloud_runtime

    if cloudrun:
        cloud_runtime.prepare_pelicun_data()
        cloud_runtime.suppress_dlml_update_notice()

    from resilience_assessment import workflow

    if check_only:
        cloud_runtime.check_environment()
        return

    config = workflow.load_default_config()
    workflow.check_models(config)
    # workflow.plot_model_stage(config)
    # workflow.run_pushover_stage(config)
    # workflow.run_ida_stage(config, force_recompute=force_recompute_ida)
    # workflow.run_hazard_stage(config)
    # workflow.run_loss_stage(config, force_recompute=force_recompute_loss)
    # workflow.run_resilience_stage(config)
    # workflow.run_risk_stage(config)
    workflow.make_figures(config)

if __name__ == "__main__":
    main(cloudrun="--cloudrun" in sys.argv[1:], check_only="--check" in sys.argv[1:])
