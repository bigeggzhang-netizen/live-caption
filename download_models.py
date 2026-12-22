# -*- coding: utf-8 -*-
"""首次安装:下载语音识别模型和翻译模型(只需运行一次)。"""
import os

BASE = os.path.dirname(os.path.abspath(__file__))

print(">>> 下载/校验 Whisper small 模型(约 500MB,只下载一次) ...")
from faster_whisper import WhisperModel

WhisperModel("small", device="cpu", compute_type="int8")
print("    Whisper 模型 OK")

print(">>> 下载 NLLB 本地翻译模型(日/英/韩 -> 简中,约 1.2GB) ...")
from huggingface_hub import snapshot_download

snapshot_download(
    "xxliam/koubox-nllb-600m-ja-en-ko-zh-oral-ct2",
    local_dir=os.path.join(BASE, "models", "nllb-ct2"),
)
print("    翻译模型 OK")

print(">>> 全部就绪!")
