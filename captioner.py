# -*- coding: utf-8 -*-
"""
实时字幕工具:捕获电脑正在播放的音频 -> Whisper 识别(日/英自动检测) -> NLLB 本地翻译为中文 -> 置顶悬浮字幕

用法:
  python captioner.py [模型名] [语言]   默认 small 模型、自动检测语言
  run.bat base en      更快,且强制按英语识别
  run.bat small ja     强制按日语识别

窗口按键:
  F9   切换鼠标点击穿透(穿透后鼠标可点击字幕后面的窗口,但无法拖动字幕)
  Esc  退出
"""
import collections
import ctypes
import glob
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk

import numpy as np

# 让 CTranslate2 能找到 pip 安装的 CUDA 运行库(cuBLAS/cuDNN),必须在导入 CT2 系库之前执行
# 注意:必须持有 add_dll_directory 返回的句柄对象,否则会被 GC 立即移除搜索路径
_dll_handles = [
    os.add_dll_directory(_p)
    for _p in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
    if os.path.isdir(_p)
]

import ctranslate2  # noqa: E402
import soundcard as sc  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

SAMPLE_RATE = 16000
WINDOW_SEC = 5.0     # 每次送给识别的音频窗口(秒),越大越准但越慢
STEP_SEC = 1.0       # 识别间隔(秒),即字幕延迟的主要来源
MIN_STEP_SEC = 0.25  # 识别本身耗时后至少再等的秒数
DISPLAY_LINES = 2    # 字幕窗保留的行数
FONT = ("Microsoft YaHei UI", 18)
FONT_SMALL = ("Microsoft YaHei UI", 11)

MODEL = sys.argv[1] if len(sys.argv) > 1 else None  # 缺省:GPU 用 medium,CPU 用 small
LANG_OVERRIDE = sys.argv[2] if len(sys.argv) > 2 else None  # 如 en / ja,强制识别语言
DEBUG = os.environ.get("CAPTION_DEBUG") == "1"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NLLB_DIR = os.path.join(BASE_DIR, "models", "nllb-ct2")

# 优先用 GPU;可用环境变量 CAPTION_DEVICE=cpu 强制 CPU
DEVICE = os.environ.get("CAPTION_DEVICE") or ("cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu")
WHISPER_CT = "int8_float16" if DEVICE == "cuda" else "int8"
if MODEL is None:
    MODEL = "medium" if DEVICE == "cuda" else "small"

# ---------------- 语音识别 ----------------
say_lock = threading.Lock()


def say(msg):
    with say_lock:
        print(msg, flush=True)


say(f"[1/3] 加载 Whisper 模型 {MODEL} (device={DEVICE}, {WHISPER_CT}) ...")
whisper = WhisperModel(MODEL, device=DEVICE, compute_type=WHISPER_CT)

say("[2/3] 打开系统音频环回捕获 ...")
try:
    default_speaker = sc.default_speaker()
    mic = sc.get_microphone(id=str(default_speaker.name), include_loopback=True)
    say(f"      捕获设备: {default_speaker.name}")
except Exception as e:
    say(f"!! 无法打开音频环回捕获: {e}")
    say("!! 请确认系统有默认扬声器/耳机输出,且当前有音频在播放。")
    sys.exit(1)

audio_buf = collections.deque(maxlen=int(SAMPLE_RATE * 60))
buf_lock = threading.Lock()
stop_event = threading.Event()
total_recorded = 0.0  # 已累计录到的秒数(用于时间对齐去重)

trans_queue = queue.Queue()  # 识别出的新句子 -> 翻译线程
disp_queue = queue.Queue()   # 原文+译文 -> UI


def capture_thread():
    """持续录制系统输出(环回),1 秒一块写入缓冲。"""
    global total_recorded
    with mic.recorder(samplerate=SAMPLE_RATE, channels=1) as rec:
        while not stop_event.is_set():
            try:
                data = rec.record(numframes=SAMPLE_RATE)
            except Exception:
                break
            mono = data[:, 0] if getattr(data, "ndim", 1) > 1 else data
            with buf_lock:
                audio_buf.extend(mono.tolist())
            total_recorded += 1.0


def norm(t):
    return re.sub(r"\s+", "", t).strip("。、,.!?!?:;〜~…「」『』")


recent_texts = collections.deque(maxlen=12)
emitted_until = 0.0


def transcribe_loop():
    """每隔约 STEP_SEC 秒取最近 WINDOW_SEC 秒音频做识别,只增量输出新句子。"""
    global emitted_until
    while not stop_event.is_set():
        t0 = time.time()
        with buf_lock:
            if len(audio_buf) < int(SAMPLE_RATE * WINDOW_SEC):
                time.sleep(0.5)
                continue
            audio = np.fromiter(audio_buf, dtype=np.float32)[-int(SAMPLE_RATE * WINDOW_SEC):]
        # 整段静音直接跳过:不给幻觉留机会
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms < 0.002:
            if DEBUG:
                say(f"  [dbg] 静音窗口 rms={rms:.5f}, buf={len(audio_buf)}")
            time.sleep(STEP_SEC)
            continue
        win_end = total_recorded
        win_start = win_end - WINDOW_SEC
        try:
            t1 = time.time()
            segments, info = whisper.transcribe(
                audio,
                language=LANG_OVERRIDE or None,   # 自动检测 ja / en(可用参数强制)
                task="transcribe",
                vad_filter=True,                  # 过滤静音,减少幻觉
                condition_on_previous_text=False,  # 防止幻觉跨窗口级联
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6,
                beam_size=5,
            )
            new_end = emitted_until
            n_all = n_kept = 0
            for seg in segments:
                n_all += 1
                abs_start = win_start + seg.start
                abs_end = win_start + seg.end
                text = seg.text.strip()
                if not text:
                    continue
                # 静音/低置信片段不接受:既不上屏,也不推进时间轴
                if seg.no_speech_prob > 0.5 or seg.avg_logprob < -1.0:
                    if DEBUG:
                        say(f"  [dbg] 过滤片段 no_speech={seg.no_speech_prob:.2f} logprob={seg.avg_logprob:.2f}: {text[:30]}")
                    continue
                if abs_start < emitted_until - 0.3:   # 已经输出过的部分
                    continue
                ntext = norm(text)
                if ntext and ntext in recent_texts:   # 重叠窗口带来的重复
                    continue
                recent_texts.append(ntext)
                n_kept += 1
                say(f"[{info.language}] {text}")
                trans_queue.put((text, info.language))
                new_end = max(new_end, abs_end)
            emitted_until = max(emitted_until, new_end)
            if DEBUG:
                say(f"  [dbg] 窗口 rms={rms:.4f} 识别耗时={time.time()-t1:.2f}s 片段 {n_kept}/{n_all} lang={info.language}")
        except Exception as e:
            say(f"识别出错: {e}")
        # 自适应节奏:识别越快,出字幕越及时;同时避免空转烧 CPU
        elapsed = time.time() - t0
        time.sleep(max(MIN_STEP_SEC, STEP_SEC - elapsed))


# ---------------- 本地翻译(独立子进程,完全离线) ----------------
# 注:翻译模型放在独立子进程里跑。本机 CTranslate2 在同一进程加载第二个
# CUDA 模型会导致 cuBLAS 加载失败,拆进程后各自独立;顺带获得崩溃隔离。
class TranslatorClient:
    def __init__(self):
        import json
        import subprocess
        self._json = json
        self.proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", os.path.join(BASE_DIR, "translator_process.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", cwd=BASE_DIR,
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"翻译子进程启动失败: {ready!r}")

    def translate(self, text, lang):
        req = self._json.dumps({"text": text, "lang": lang}, ensure_ascii=False)
        self.proc.stdin.write(req + "\n")
        self.proc.stdin.flush()
        resp = self._json.loads(self.proc.stdout.readline())
        return resp.get("zh", "(翻译失败)")

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass


def translate_loop():
    say("      启动本地翻译子进程 ...")
    translator = TranslatorClient()
    say("TRANSLATOR READY")
    while not stop_event.is_set():
        try:
            text, lang = trans_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            zh = translator.translate(text, lang)
        except Exception as e:
            say(f"翻译出错: {e}")
            zh = "(翻译失败)"
        say(f"  [中] {zh}")
        disp_queue.put((text, zh))


# ---------------- 悬浮字幕窗 ----------------
def make_overlay():
    root = tk.Tk()
    root.title("实时字幕")
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.93)
    root.configure(bg="black")
    root.geometry("920x170+180+620")

    lines = []          # [(原文, 中文)]
    state = {"click_through": False}

    zh_labels, orig_labels = [], []
    for i in range(DISPLAY_LINES):
        zh = tk.Label(root, text="", fg="white", bg="black",
                      font=FONT, justify="center", wraplength=880)
        zh.pack(fill="x", pady=(10 if i == 0 else 2, 0))
        orig = tk.Label(root, text="", fg="#999999", bg="black",
                        font=FONT_SMALL, justify="center", wraplength=880)
        orig.pack(fill="x")
        zh_labels.append(zh)
        orig_labels.append(orig)
    hint = tk.Label(root, text="F9 点击穿透  |  Esc 退出", fg="#555555", bg="black", font=("Microsoft YaHei UI", 9))
    hint.pack(side="bottom", pady=2)

    def poll():
        try:
            while True:
                item = disp_queue.get_nowait()
                lines.append(item)
                del lines[:-DISPLAY_LINES]
        except queue.Empty:
            pass
        shown = lines[-DISPLAY_LINES:]
        shown = [("", "正在监听系统音频…")] if not shown else shown
        for i in range(DISPLAY_LINES):
            orig, zh_text = shown[i] if i < len(shown) else ("", "")
            zh_labels[i].config(text=zh_text)
            orig_labels[i].config(text=orig)
        root.after(200, poll)

    def toggle_clickthrough(_event=None):
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x80000
        WS_EX_TRANSPARENT = 0x20
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        style = ctypes.windll.user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
        if state["click_through"]:
            style &= ~WS_EX_TRANSPARENT
        else:
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
        ctypes.windll.user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)
        state["click_through"] = not state["click_through"]
        hint.config(text=("F9 取消穿透 | Esc 退出" if state["click_through"] else "F9 点击穿透 | Esc 退出"))

    root.bind("<F9>", toggle_clickthrough)
    root.bind("<Escape>", lambda _e: (stop_event.set(), root.destroy()))
    root.after(200, poll)
    return root


def main():
    say("[3/3] 启动翻译线程与字幕界面 ...")
    say("      播放日语或英语音频即可看到中文字幕。")
    for target in (capture_thread, transcribe_loop, translate_loop):
        threading.Thread(target=target, daemon=True).start()
    make_overlay().mainloop()
    stop_event.set()


if __name__ == "__main__":
    main()
