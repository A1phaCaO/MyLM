# -*- coding: utf-8 -*-
"""SFT 样本截断审计：generate_dataset_sft.py 的 768 token 上限把多少条对话
变成了「未闭合的 assistant 回答」，以及这些样本在训练里占多大比重。

判据：
- 样本解码后是否以 <|im_end|> 结尾（闭合）
- 最后一个 assistant 回合是否有 <|im_end|>
- 样本 token 数是否 >= 768（被截断）
- 回答被截断时，截断点是否在句子中间（最后一个字符不是句末标点）

运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_truncation_audit.py
"""
import sys
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import tokenizers

TOK_PATH = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"
DATA = ROOT / "data/data_sft_synthetic_mix768.txt"
tok = tokenizers.Tokenizer.from_file(str(TOK_PATH))
IM_END = "<|im_end|>"
IM_START = "<|im_start|>"
SENT_END = set("。！？!?…；;\n ”’\"')）】》")

lines = [l.strip() for l in DATA.read_text(encoding="utf-8", errors="ignore").split("\n") if l.strip()]
print(f"样本数={len(lines)}")

n_closed = 0
n_unclosed = 0
n_multi_turn = 0
n_trunc_cap = 0
n_cut_mid_sentence = 0
n_answer_empty = 0
n_no_assistant = 0
last_char = Counter()
ans_len_when_cut = []

for line in lines:
    ids = tok.encode(line).ids
    n = len(ids)
    if n >= 768:
        n_trunc_cap += 1
    starts = line.count(IM_START)
    ends = line.count(IM_END)
    if starts > 2:
        n_multi_turn += 1
    if IM_START + "assistant" not in line:
        n_no_assistant += 1
        continue
    closed = line.endswith(IM_END + "\\n") or line.endswith(IM_END)
    if closed:
        n_closed += 1
    else:
        n_unclosed += 1
        # 最后一个 assistant 回合是否闭合
        tail = line[line.rfind(IM_START + "assistant"):]
        if IM_END in tail:
            # 最后一个 assistant 之前已闭合，但尾部有别的残缺内容
            pass
        # 回答最后字符
        m = re.search(re.escape(IM_START) + r"assistant\\n(.*)$", line, re.S)
        if m:
            ans = m.group(1)
            if not ans.strip():
                n_answer_empty += 1
            else:
                last_char[ans.strip()[-1]] += 1
                if ans.strip()[-1] not in SENT_END:
                    n_cut_mid_sentence += 1
                    ans_len_when_cut.append(len(ans))

print("-" * 80)
print(f"以 <|im_end|> 结尾（闭合）: {n_closed} ({n_closed/len(lines)*100:.2f}%)")
print(f"未闭合:                   {n_unclosed} ({n_unclosed/len(lines)*100:.2f}%)")
print(f"其中回答为空:             {n_answer_empty}")
print(f"其中截断点不在句末标点:   {n_cut_mid_sentence} "
      f"({n_cut_mid_sentence/max(1,n_unclosed)*100:.2f}% of unclosed)")
print(f"token 数 >= 768（触顶）:   {n_trunc_cap} ({n_trunc_cap/len(lines)*100:.2f}%)")
print(f"多轮（>2 个 im_start）:    {n_multi_turn} ({n_multi_turn/len(lines)*100:.2f}%)")
print(f"无 assistant 回合:        {n_no_assistant}")
print(f"未闭合样本的回答末尾字符 Top10: {last_char.most_common(10)}")
if ans_len_when_cut:
    a = np.asarray(ans_len_when_cut)
    print(f"句中截断样本的回答字符长度: mean={a.mean():.0f} p50={np.percentile(a,50):.0f} "
          f"p90={np.percentile(a,90):.0f} max={a.max()}")

# 训练集实际会怎么处理这些样本：右 pad + 左截断到 769
print("-" * 80)
print("说明：SFTTextDataset._pad_pair 对 right padding 做 ids[-769:]（保尾部），")
print("      因此 token 数 > 769 的样本会丢掉开头（含 <|im_start|>user 提示）。")
over = [len(tok.encode(l).ids) for l in lines]
over = np.asarray(over)
print(f"  >769 token 的样本: {(over > 769).sum()} ({(over > 769).mean()*100:.2f}%)  "
      f">=769: {(over >= 769).sum()} ({(over >= 769).mean()*100:.2f}%)")
