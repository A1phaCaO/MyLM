# -*- coding: utf-8 -*-
"""诊断训练端 1092 token 样本的来源：逐行 token 长度 vs dataset 实际样本长度。"""
import sys
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer
from dataset import SFTTextDataset
from chatml_format import unescape_text

TOK = ROOT / "tokenizer/bbpe_tokenizer_7k_261201_900M.json"
DATA = ROOT / "data/data_sft_synth_mix_768v2.txt"
tok = Tokenizer.from_file(str(TOK))

# 1) 逐行（存储层）token 长度
raw_lines = DATA.read_text(encoding="utf-8", errors="ignore").split("\n")
lines = [l for l in raw_lines if l.strip()]
print(f"文件行数={len(lines)}")
real = [unescape_text(l.strip()) for l in lines]
lens = [len(tok.encode(t).ids) for t in real]
print(f"逐行(还原后) token: max={max(lens)} >768={sum(1 for x in lens if x>768)} "
      f">769={sum(1 for x in lens if x>769)}")

# 2) dataset 实际样本长度
ds = SFTTextDataset(str(DATA), str(TOK), seq_max_len=768, padding_side="right")
print(f"dataset 样本数={len(ds)}  (文件行数={len(lines)})")
over = []
for i in range(len(ds)):
    s, e = ds.samples[i]
    body = ds.data_dir
    with open(body, "rb") as f:
        f.seek(s)
        txt = unescape_text(f.read(e - s).decode("utf-8", errors="ignore"))
    n = len(tok.encode(txt).ids)
    if n > 769:
        over.append((n, i, s, e, txt))
print(f"dataset 中 >769 token 的样本数={len(over)}")
for n, i, s, e, txt in over[:5]:
    print("-" * 100)
    print(f"  样本#{i} token={n} 偏移=({s},{e})  im_start数={txt.count('<|im_start|>')} "
          f"im_end数={txt.count('<|im_end|>')}  真实行数≈{txt.count(chr(10))}")
    print(f"  开头: {txt[:180]!r}")
    print(f"  结尾: {txt[-180:]!r}")
