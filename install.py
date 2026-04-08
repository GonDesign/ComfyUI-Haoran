"""
ComfyUI Manager 在安装/更新本节点包时会自动执行此文件。
使用当前 Python 环境（sys.executable）安装 requirements.txt 中的依赖，
确保依赖装到 ComfyUI 所在环境而非系统 Python。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

def install_requirements():
    pkg_dir = Path(__file__).resolve().parent
    req_file = pkg_dir / "requirements.txt"
    if not req_file.is_file():
        return
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(req_file)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        print("[ComfyUI-Haoran] install.py 安装依赖失败:", e)
    except Exception as e:
        print("[ComfyUI-Haoran] install.py 执行异常:", e)

if __name__ == "__main__":
    install_requirements()
