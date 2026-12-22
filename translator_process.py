# -*- coding: utf-8 -*-
"""独立翻译子进程:从 stdin 读 JSON 行 {"text": ..., "lang": ...},向 stdout 写 {"zh": ...}。

主进程通过 captioner.py 的 TranslatorClient 调用。单独成进程是因为
本机 CTranslate2 在同一进程加载第二个 CUDA 模型会导致 cuBLAS 加载失败,
拆成两个进程后各自独立,问题消失。
"""
import glob
import json
import os
import sys

# 必须持有 add_dll_directory 返回的句柄对象,否则会被 GC 立即移除搜索路径
_dll_handles = [
    os.add_dll_directory(_p)
    for _p in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
    if os.path.isdir(_p)
]

import ctranslate2  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "nllb-ct2")
LANG = {"ja": "jpn_Jpan", "en": "eng_Latn", "ko": "kor_Hang"}


def main():
    device = os.environ.get("CAPTION_DEVICE") or ("cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu")
    compute_type = "float16" if device == "cuda" else "int8"
    ct2 = ctranslate2.Translator(MODEL_DIR, device=device, compute_type=compute_type)
    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    lang_ids = {k: tok.token_to_id(v) for k, v in LANG.items()}
    print("READY", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            text, lang = req.get("text", ""), req.get("lang", "")
            src = LANG.get(lang)
            if not src:
                zh = text
            else:
                ids = tok.encode(text, add_special_tokens=True).ids
                ids[0] = lang_ids[lang]
                tokens = [tok.id_to_token(i) for i in ids]
                r = ct2.translate_batch(
                    [tokens],
                    target_prefix=[["zho_Hans"]],
                    beam_size=4,
                    max_decoding_length=128,
                    repetition_penalty=1.2,
                )
                hyp = r[0].hypotheses[0]
                if hyp and hyp[0] == "zho_Hans":
                    hyp = hyp[1:]
                zh = tok.decode([tok.token_to_id(p) for p in hyp], skip_special_tokens=True).strip()
                zh = zh.replace("潤", "润")
            print(json.dumps({"zh": zh}, ensure_ascii=False), flush=True)
        except Exception as e:  # 单行失败不拖垮整个进程
            print(json.dumps({"zh": "(翻译失败)", "error": str(e)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
