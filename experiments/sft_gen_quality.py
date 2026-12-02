# -*- coding: utf-8 -*-
"""SFT 模型实际生成质量探针（用 continue_training_sft.generate_test 的采样参数）。

对照三组 prompt：
- 域内：训练混合里的问题
- 域外同格式：未参与混合的 step_sft_chunk99 里的真实问题
- 域外通用：常识/代码/创作/翻译

同时报告：是否在 <|im_end|> 停止、生成长度、distinct-1/2、最大重复 5-gram，
以及输出里是字面 "\\n" 还是真实换行。

运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_gen_quality.py
"""
import sys
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import tokenizers

from models import MyLM, MyLMArgs
from utils import TextGenerator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOK_PATH = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"
tok = tokenizers.Tokenizer.from_file(str(TOK_PATH))
IM_END = tok.token_to_id("<|im_end|>")
IM_START = tok.token_to_id("<|im_start|>")

cfg = json.loads((ROOT / "model/config_sft_ca8conv4_synthetic_mix_nano2.json").read_text())
cfg.pop("conv_bias", None)
model = MyLM(MyLMArgs(**cfg)).to(DEVICE).eval()
sd = torch.load(ROOT / "model/model_sft_ca8conv4_synthetic_mix_nano2.pth",
                map_location="cpu", weights_only=False)
sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
model.load_state_dict(sd, strict=True)
gen = TextGenerator(model, tok, DEVICE, padding_side="none")
print(f"[model] loaded, params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# 从 chunk99 抽真实 OOD 问题
ood_qs = []
for line in (ROOT / "train_text/SFT/step_sft_chunk99_zh_sft.txt").read_text(
        encoding="utf-8", errors="ignore").split("\n"):
    m = re.search(r"<\|im_start\|>user\\n(.*?)<\|im_end\|>", line)
    if m and 5 < len(m.group(1)) < 80:
        ood_qs.append(m.group(1).strip())
    if len(ood_qs) >= 3:
        break

PROMPTS = [
    ("域内", "如何平衡工作与生活中的日常事务？"),
    ("域内", "有哪些技巧可以帮助快速整理杂乱的文件？"),
    ("域内", "如何提高睡眠质量？"),
] + [("域外同格式(chunk99)", q) for q in ood_qs] + [
    ("域外通用", "中国的首都是哪里？"),
    ("域外通用", "请解释什么是量子纠缠。"),
    ("域外通用", "用Python写一个快速排序函数。"),
    ("域外通用", "写一首关于秋天的五言绝句。"),
    ("域外通用", "把“今天天气很好”翻译成英文。"),
]

SEP = "\\n"


def chat(q):
    return f"<|im_start|>user{SEP}{q}<|im_end|>{SEP}<|im_start|>assistant{SEP}"


def metrics(text):
    ids = tok.encode(text).ids
    n = len(ids)
    if n == 0:
        return dict(n=0, d1=0.0, d2=0.0, max5=0)
    d1 = len(set(ids)) / n
    grams = [tuple(ids[i:i + 2]) for i in range(max(0, n - 1))]
    d2 = len(set(grams)) / max(len(grams), 1)
    # 最大重复 5-gram 次数
    g5 = [tuple(ids[i:i + 5]) for i in range(max(0, n - 4))]
    from collections import Counter
    max5 = max(Counter(g5).values()) if g5 else 0
    return dict(n=n, d1=d1, d2=d2, max5=max5)


def run(q, greedy=False):
    p = chat(q)
    out = gen.generate(
        p, gen_seq_len=200,
        temperature=1.0 if greedy else 0.7,
        top_k=1 if greedy else 20,
        top_p=None if greedy else 0.95,
        repetition_penalty=1.0 if greedy else 1.1,
        frequency_penalty=0.0 if greedy else 1.2,
        print_out=False, eos_id=IM_END,
    )
    body = out[len(p):]
    n_gen = len(tok.encode(out).ids) - len(tok.encode(p).ids)
    stopped = n_gen < 200
    m = metrics(body)
    return body, stopped, n_gen, m


print("=" * 110)
print("[gen] 采样参数 = 交互测试默认值 (T=0.7, top_k=20, top_p=0.95, rep=1.1, freq=1.2)")
for tag, q in PROMPTS:
    body, stopped, n_gen, m = run(q, greedy=False)
    print("-" * 110)
    print(f"[{tag}] Q: {q}")
    print(f"  stopped={stopped} gen_tokens={n_gen} distinct1={m['d1']:.2f} "
          f"distinct2={m['d2']:.2f} max5gram={m['max5']} "
          f"real_newline={chr(10) in body} literal_nl={'\\\\n' in body}")
    print(f"  A: {body!r}")

print("=" * 110)
print("[gen] 贪心（top_k=1）对照：前 4 条")
for tag, q in PROMPTS[:4]:
    body, stopped, n_gen, m = run(q, greedy=True)
    print("-" * 110)
    print(f"[{tag}] Q: {q}")
    print(f"  stopped={stopped} gen_tokens={n_gen} distinct1={m['d1']:.2f} "
          f"distinct2={m['d2']:.2f} max5gram={m['max5']}")
    print(f"  A: {body!r}")

print("=" * 110)
