# -*- coding: utf-8 -*-
"""统计字面 "\\n"（反斜杠+n）在 SFT 数据中的出现量，估算用 2 token 表示换行的成本。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tokenizers

tok = tokenizers.Tokenizer.from_file(str(ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"))
ESC = "\\" + "n"          # 字面：反斜杠 + n
lines = [l for l in (ROOT / "data/data_sft_synthetic_mix768.txt")
         .read_text(encoding="utf-8", errors="ignore").split("\n") if l.strip()]

n_nl = sum(l.count(ESC) for l in lines)
n_tok = sum(len(tok.encode(l).ids) for l in lines)
print(f"样本 {len(lines)}")
print(f"字面 \\n 出现次数: {n_nl:,}")
print(f"总 token:         {n_tok:,}")
print(f"平均每条样本:     {n_nl/len(lines):.1f} 个")
print(f"若换行为单 token 可省: {n_nl:,} token ({n_nl/n_tok*100:.2f}%)")
