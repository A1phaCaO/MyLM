# -*- coding: utf-8 -*-
"""量化「截断样本」在训练中的真实权重：
- 被 MAX_TOKENS=768 头部截断（无 <|im_end|>）的样本占多少条、占多少 token
- 这些样本的 user 提示是否还在（头部截断保留开头 → 在）
- 若改为「保留 user 提示 + 回答前缀 + 补 <|im_end|>」能救回多少

运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_trunc_weight.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import tokenizers

tok = tokenizers.Tokenizer.from_file(str(ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"))
lines = [l.strip() for l in (ROOT / "data/data_sft_synthetic_mix768.txt")
         .read_text(encoding="utf-8", errors="ignore").split("\n") if l.strip()]

IM_S, IM_E = "<|im_start|>", "<|im_end|>"

closed_tok = open_tok = 0
n_closed = n_open = 0
n_open_with_user = 0
n_open_multi = 0
lens = []
open_lens = []

def strip_literal_nl(s: str) -> str:
    """去掉行尾的字面分隔符 \\n（反斜杠+n），它不是真实换行，strip() 不会去掉。"""
    while s.endswith("\\n"):
        s = s[:-2]
    return s


for line in lines:
    n = len(tok.encode(line).ids)
    lens.append(n)
    body = strip_literal_nl(line)
    is_closed = body.endswith(IM_E)
    if is_closed:
        n_closed += 1
        closed_tok += n
    else:
        n_open += 1
        open_tok += n
        open_lens.append(n)
        if IM_S + "user" in line:
            n_open_with_user += 1
        if line.count(IM_S) > 2:
            n_open_multi += 1

lens = np.asarray(lens)
open_lens = np.asarray(open_lens)
tot = closed_tok + open_tok
print(f"样本 {len(lines)}  总 token {tot:,}")
print(f"闭合样本   {n_closed:>6} ({n_closed/len(lines)*100:5.2f}%)  token {closed_tok:>9,} ({closed_tok/tot*100:5.2f}%)")
print(f"未闭合样本 {n_open:>6} ({n_open/len(lines)*100:5.2f}%)  token {open_tok:>9,} ({open_tok/tot*100:5.2f}%)")
print(f"  其中仍保留 user 提示: {n_open_with_user} ({n_open_with_user/max(n_open,1)*100:.1f}%)")
print(f"  其中多轮(>2 im_start): {n_open_multi}")
print()
print(f"全样本长度: p50={np.percentile(lens,50):.0f} p90={np.percentile(lens,90):.0f} "
      f"p99={np.percentile(lens,99):.0f} max={lens.max()}")
print(f"未闭合长度: p50={np.percentile(open_lens,50):.0f} "
      f"p90={np.percentile(open_lens,90):.0f} max={open_lens.max()}")
print()
print("结论：SFT 训练 token 中约 "
      f"{open_tok/tot*100:.0f}% 来自「没有 <|im_end|>、回答被截断」的样本。")
