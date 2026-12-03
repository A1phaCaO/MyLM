# -*- coding: utf-8 -*-
"""定量确认 <|unk|> 的来源与影响：
1. SFT 数据里 <|unk|> 的真实占比、对应哪些字符
2. decode([3]) 为空串意味着什么（生成时静默丢字）
3. 实际生成输出的原始字节（到底有没有换行）

运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_unk_probe.py
"""
import sys
import json
import collections
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import tokenizers

from models import MyLM, MyLMArgs
from utils import TextGenerator

TOK = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"
tok = tokenizers.Tokenizer.from_file(str(TOK))
UNK = tok.token_to_id("<|unk|>")

lines = [l.strip() for l in (ROOT / "data/data_sft_synthetic_mix768.txt")
         .read_text(encoding="utf-8", errors="ignore").split("\n") if l.strip()]
print(f"样本数={len(lines)}")

n_unk_tok = 0
n_tok = 0
n_line_with_unk = 0
unk_chars = collections.Counter()
for line in lines:
    enc = tok.encode(line)
    n_tok += len(enc.ids)
    c = enc.ids.count(UNK)
    n_unk_tok += c
    if c:
        n_line_with_unk += 1
print(f"token 总数={n_tok:,}  <|unk|> 数={n_unk_tok:,} "
      f"({n_unk_tok/n_tok*100:.3f}%)  含 unk 的行={n_line_with_unk} "
      f"({n_line_with_unk/len(lines)*100:.2f}%)")

# 找出哪些字符会被编成 unk：逐字符编码
print("\n[chars] 逐字符扫描（取前 2000 行），列出会被编成 <|unk|> 的字符")
seen = collections.Counter()
for line in lines[:2000]:
    for ch in set(line):
        if ch in seen:
            continue
        if len(tok.encode(ch).ids) == 1 and tok.encode(ch).ids[0] == UNK:
            seen[ch] = 0
    for ch in line:
        if ch in seen:
            seen[ch] += 1
for ch, c in seen.most_common(40):
    print(f"  {ch!r} U+{ord(ch):04X}  出现 {c} 次")

print("\n[decode] <|unk|> 的解码行为")
print("  decode([3]) =", repr(tok.decode([3])))
print("  decode([3,3]) =", repr(tok.decode([3, 3])))
print("  decode('a' + unk + 'b') =", repr(tok.decode(tok.encode("a").ids + [3] + tok.encode("b").ids)))

# ---- 生成原始字节
cfg = json.loads((ROOT / "model/config_sft_ca8conv4_synthetic_mix_nano2.json").read_text())
cfg.pop("conv_bias", None)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MyLM(MyLMArgs(**cfg)).to(DEVICE).eval()
sd = torch.load(ROOT / "model/model_sft_ca8conv4_synthetic_mix_nano2.pth",
                map_location="cpu", weights_only=False)
sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
model.load_state_dict(sd, strict=True)
gen = TextGenerator(model, tok, DEVICE, padding_side="none")

SEP = "\\n"
q = "有哪些技巧可以帮助快速整理杂乱的文件？"
prompt = f"<|im_start|>user{SEP}{q}<|im_end|>{SEP}<|im_start|>assistant{SEP}"
out = gen.generate(prompt, gen_seq_len=120, temperature=0.7, top_k=20, top_p=0.95,
                   repetition_penalty=1.1, frequency_penalty=1.2,
                   print_out=False, eos_id=tok.token_to_id("<|im_end|>"))
body = out[len(prompt):]
print("\n[gen] body 原始字符（repr）:")
print(" ", repr(body[:300]))
print("[gen] body 中：")
print("   真实换行 \\n :", body.count("\n"))
print("   字面 反斜杠+n :", body.count("\\n"))
print("   回车 \\r      :", body.count("\r"))
print("   <|unk|> 文本 :", body.count("<|unk|>"))

# 直接看 token id
ids = tok.encode(out).ids
print(f"[gen] 生成段 token 数={len(ids)}  其中 unk={ids.count(UNK)}")
print(f"[gen] 最后 20 个 token: {[tok.id_to_token(i) for i in ids[-20:]]}")
