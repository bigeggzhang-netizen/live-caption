# -*- coding: utf-8 -*-
"""修复本机 CUDA 库加载问题(仅在本机 Smart App Control 拦截 pip 版 cuBLAS 时需要)。

背景:
1. 本机 SAC/WDAC 按哈希拦截了 pip 版 cublas64_12.dll(12.9.x) -> 换 NVIDIA 官方 12.8.3.14。
2. CTranslate2 用自己的方式加载 cublas,不查 add_dll_directory,
   必须把 cublas*.dll 放到 ctranslate2 包目录里。

正常机器不需要运行本脚本,pip 装的 nvidia-cublas-cu12 直接就能用。
"""
import glob
import io
import os
import shutil
import sys
import urllib.request
import zipfile

BASE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.join(sys.prefix, "Lib", "site-packages")
CUBLAS_BIN = os.path.join(SP, "nvidia", "cublas", "bin")
CT2_DIR = os.path.join(SP, "ctranslate2")
URL = "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.3.14-archive.zip"


def load_ok(path):
    import ctypes
    try:
        ctypes.CDLL(os.path.abspath(path))
        return True
    except OSError:
        return False


def main():
    target = os.path.join(CUBLAS_BIN, "cublas64_12.dll")
    if os.path.exists(target) and load_ok(target) and os.path.exists(os.path.join(CT2_DIR, "cublas64_12.dll")):
        print("cuBLAS 已可正常加载,无需修复。")
        return
    print("下载 NVIDIA 官方 cuBLAS 12.8.3.14 (~550MB) ...")
    zip_path = os.path.join(BASE, "cublas_redist.zip")
    urllib.request.urlretrieve(URL, zip_path)
    print("解压并部署 ...")
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.endswith(".dll"):
                data = zf.read(name)
                fname = os.path.basename(name)
                for dest in (CUBLAS_BIN, CT2_DIR):
                    with open(os.path.join(dest, fname), "wb") as f:
                        f.write(data)
    os.remove(zip_path)
    ok = load_ok(os.path.join(CUBLAS_BIN, "cublas64_12.dll"))
    print("部署完成,加载测试:", "OK" if ok else "仍失败,请反馈")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
