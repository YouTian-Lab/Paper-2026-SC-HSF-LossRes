"""为 main.py 的云端运行准备 pelicun 数据。

输入为锁定的 uv 环境；首次优先从项目自带的离线包 dlml_v2.1.0.zip 解压指定版本
DLML 数据到 pelicun（国内服务器连 GitHub 常被重置），离线包缺失时回退 GitHub 下载；
后续启动复用该环境中已完整的数据。
"""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import warnings
import zipfile


DLML_VERSION = "v2.1.0"
# 项目根目录下的离线数据包：由本地完整 DLML 目录压缩而来，随 cloudrun 增量上传
DLML_BUNDLE = Path(__file__).resolve().parents[2] / f"dlml_{DLML_VERSION}.zip"


def suppress_dlml_update_notice() -> None:
    """关闭固定版本 DLML 的升级提示；下载错误和其他警告不受影响。"""
    warnings.filterwarnings("ignore", message=r"^DLML data update available\.", module=r"^pelicun(?:\.|$)")


def _dlml_is_ready(target: Path) -> bool:
    """检查 target 中是否为指定版本，且清单内文件均存在。"""
    try:
        cache = json.loads((target / ".dlml_cache.json").read_text(encoding="utf-8"))
        manifest = (target / "model_files.txt").read_text(encoding="utf-8")
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    files = [line for line in map(str.strip, manifest.splitlines()) if line and not line.startswith("#")]
    return cache.get("version") == DLML_VERSION and bool(files) and all((target / name).is_file() and (target / name).stat().st_size > 0 for name in files)


def prepare_pelicun_data() -> None:
    """通过 pelicun 自带 CLI 下载固定版本；不触发默认的 latest 自动下载。"""
    package = Path(find_spec("pelicun").origin).parent
    target = package / "resources" / "DamageAndLossModelLibrary"
    if _dlml_is_ready(target):
        print(f"复用 pelicun DLML {DLML_VERSION}", flush=True)
        return

    # 缓存不完整时清掉元数据，避免 CLI 因提交号相同直接跳过下载。
    (target / ".dlml_cache.json").unlink(missing_ok=True)
    if DLML_BUNDLE.is_file():
        # 离线包优先：直接解压到 pelicun 资源目录，不依赖 GitHub 网络。
        print(f"从离线包解压 pelicun DLML {DLML_VERSION}……", flush=True)
        with zipfile.ZipFile(DLML_BUNDLE) as zf:
            zf.extractall(target)
    else:
        print(f"从 GitHub 下载 pelicun DLML {DLML_VERSION}……", flush=True)
        subprocess.run([sys.executable, "-m", "pelicun.cli", "dlml", "update", DLML_VERSION], check=True)
    if not _dlml_is_ready(target):
        raise RuntimeError(f"pelicun DLML {DLML_VERSION} 未完整下载：{target}")


def check_environment() -> None:
    """报告已成功导入的 OpenSees 和 MDOFModel 版本。"""
    import openseespy.opensees as ops
    from importlib.metadata import version

    print(f"OpenSees {ops.version()}, MDOFModel {version('MDOFModel')}", flush=True)
