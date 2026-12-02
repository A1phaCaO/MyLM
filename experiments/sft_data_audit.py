# -*- coding: utf-8 -*-
"""SFT 数据/分词器体检：定位「预训练 -> SFT 外推变差」的数据侧原因。

检查项：
1. tokenizer 对真实换行(0x0A)、字面 "\\n"、ChatML 标记的编码/解码行为，
   以及 prompt 的 encode->decode 往返是否一致（generate_test 按字符切片依赖它）。
2. SFT 数据文件结构：行数、非法行、真实换行、字面 \\n、角色回合数、空回答。
3. token 长度分布 / assistant 回答长度分布 / 去重与模板重复度。
4. 用 SFTTextDataset 真实逻辑抽检 loss mask：统计被监督 token 占比，
   并把「被监督 token 解码出的文本」打印出来，确认 mask 覆盖的确实是回答正文。

运行（仓库根）：$env:PYTHONUTF8='1'; uv run python experiments/sft_data_audit.py
"""
import sys
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import tokenizers

TOK_PATH = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"
DATA_PATH = ROOT / "data/data_sft_synthetic_mix768.txt"

tok = tokenizers.Tokenizer.from_file(str(TOK_PATH))
print("=" * 100)
print(f"[tokenizer] vocab_size={len(tok.get_vocab())}")
for name in ["<|endoftext|>", "<|beginoftext|>", "<|pad|>", "<|unk|>",
             "<|im_end|>", "<|im_start|>"]:
    print(f"  {name:<16} id={tok.token_to_id(name)}")

print("-" * 100)
print("[tokenizer] 换行相关编码（id / token 文本 / 解码结果）")
cases = {
    "真实换行 a\\nb": "a\nb",
    "字面反斜杠n a\\\\nb": "a\\nb",
    "assistant 头+真实换行": "<|im_start|>assistant\n",
    "assistant 头+字面\\n": "<|im_start|>assistant\\n",
    "正文多段(真实换行)": "第一段\n\n第二段",
    "正文多段(字面\\n)": "第一段\\n\\n第二段",
}
for label, s in cases.items():
    ids = tok.encode(s).ids
    toks = [tok.id_to_token(i) for i in ids]
    dec = tok.decode(ids, skip_special_tokens=False)
    print(f"  {label:<24} ids={ids}")
    print(f"  {'':<24} tokens={toks}")
    print(f"  {'':<24} decode={dec!r}  roundtrip={dec == s}")

prompt = "<|im_start|>user\\n你好<|im_end|>\\n<|im_start|>assistant\\n"
dec_prompt = tok.decode(tok.encode(prompt).ids, skip_special_tokens=False)
print(f"  generate_test prompt roundtrip: {dec_prompt == prompt}")
if dec_prompt != prompt:
    print(f"    prompt   ={prompt!r}")
    print(f"    decoded  ={dec_prompt!r}")

# ---------------------------------------------------------------- 文件结构
print("=" * 100)
print(f"[file] {DATA_PATH}")
raw_bytes = DATA_PATH.read_bytes()
text = raw_bytes.decode("utf-8", errors="ignore")
lines = [l for l in text.split("\n") if l.strip()]
print(f"  总行数(非空)={len(lines)}  字节={len(raw_bytes)/1e6:.2f}MB")

n_real_nl = sum(1 for l in lines if "\n" in l)  # split 后恒为 0，仅占位
n_cr = sum(1 for l in lines if "\r" in l)
n_literal_nl = sum(1 for l in lines if "\\n" in l)
n_start = sum(1 for l in lines if l.startswith("<|im_start|>"))
n_has_assistant = sum(1 for l in lines if "<|im_start|>assistant" in l)
n_has_user = sum(1 for l in lines if "<|im_start|>user" in l)
n_has_system = sum(1 for l in lines if "<|im_start|>system" in l)
n_endoftext = sum(1 for l in lines if "<|endoftext|>" in l)
print(f"  以 <|im_start|> 开头: {n_start} ({n_start/len(lines)*100:.2f}%)  "
      f"含 assistant: {n_has_assistant} ({n_has_assistant/len(lines)*100:.2f}%)")
print(f"  含 user: {n_has_user}  含 system: {n_has_system}  含 <|endoftext|>: {n_endoftext}")
print(f"  含字面 '\\n': {n_literal_nl} ({n_literal_nl/len(lines)*100:.2f}%)  "
      f"含 '\\r': {n_cr}")

im_start = "<|im_start|>"
n_im_start = [l.count(im_start) for l in lines]
n_im_end = [l.count("<|im_end|>") for l in lines]
print(f"  每条对话 <|im_start|> 数: mean={np.mean(n_im_start):.2f} "
      f"p50={np.percentile(n_im_start,50):.0f} max={max(n_im_start)}")
print(f"  每条对话 <|im_end|> 数:   mean={np.mean(n_im_end):.2f} "
      f"p50={np.percentile(n_im_end,50):.0f} max={max(n_im_end)}")
unbalanced = sum(1 for a, b in zip(n_im_start, n_im_end) if a != b)
print(f"  start/end 数量不等的对话: {unbalanced} ({unbalanced/len(lines)*100:.2f}%)")

# 空回答 / 极短回答（字符级）
empty_ans = 0
ans_chars = []
user_chars = []
for l in lines:
    for m in re.finditer(re.escape(im_start) + r"assistant\\n(.*?)(?=<\|im_end\|>)", l, re.S):
        a = m.group(1)
        ans_chars.append(len(a))
        if len(a.strip()) == 0:
            empty_ans += 1
    for m in re.finditer(re.escape(im_start) + r"user\\n(.*?)(?=<\|im_end\|>)", l, re.S):
        user_chars.append(len(m.group(1)))
print(f"  assistant 回合数={len(ans_chars)}  空回答={empty_ans}")
if ans_chars:
    q = np.percentile(ans_chars, [1, 5, 25, 50, 75, 95, 99])
    print(f"  回答字符长度 p1/p5/p25/p50/p75/p95/p99 = "
          f"{'/'.join(f'{x:.0f}' for x in q)}  mean={np.mean(ans_chars):.1f}")
if user_chars:
    q = np.percentile(user_chars, [1, 5, 25, 50, 75, 95, 99])
    print(f"  问题字符长度 p1/p5/p25/p50/p75/p95/p99 = "
          f"{'/'.join(f'{x:.0f}' for x in q)}  mean={np.mean(user_chars):.1f}")

# ---------------------------------------------------------------- token 统计
print("-" * 100)
print("[tokens] 全量编码统计（约需数十秒）")
enc_all = tok.encode_batch(lines, show_progress=False) if False else None
lens = []
unk_hits = 0
for l in lines:
    ids = tok.encode(l).ids
    lens.append(len(ids))
    if tok.token_to_id("<|unk|>") in ids:
        unk_hits += 1
lens = np.asarray(lens)
print(f"  token 长度 mean={lens.mean():.1f} "
      f"p50/p90/p95/p99/max={np.percentile(lens,50):.0f}/"
      f"{np.percentile(lens,90):.0f}/{np.percentile(lens,95):.0f}/"
      f"{np.percentile(lens,99):.0f}/{lens.max()}")
print(f"  含 <|unk|> 的行: {unk_hits} ({unk_hits/len(lines)*100:.2f}%)")
print(f"  >768 token 的行: {(lens > 768).sum()} ({(lens > 768).mean()*100:.2f}%)"
      f"  >4096: {(lens > 4096).sum()}")

# ---------------------------------------------------------------- 重复度
print("-" * 100)
print("[dedup] 重复度")
dup_line = len(lines) - len(set(lines))
print(f"  完全重复行: {dup_line} ({dup_line/len(lines)*100:.2f}%)")

users = []
for l in lines:
    m = re.search(re.escape(im_start) + r"user\\n(.*?)(?=<\|im_end\|>)", l, re.S)
    if m:
        users.append(m.group(1).strip())
cu = Counter(users)
print(f"  user 问题数={len(users)}  唯一={len(cu)}  重复率={(1-len(cu)/max(1,len(users)))*100:.2f}%")
print("  出现最多的 user 问题 Top5:")
for u, c in cu.most_common(5):
    print(f"    {c:>4}x {u[:60]!r}")

# ---------------------------------------------------------------- mask 抽检
print("=" * 100)
print("[mask] 用 SFTTextDataset 真实逻辑抽检")
from dataset import SFTTextDataset

ds = SFTTextDataset(
    str(DATA_PATH),
    tokenizer_path=str(TOK_PATH),
    seq_max_len=768,
    downsample=1.0,
    padding_side="right",
    shuffle_seed=42,
)
print(f"  样本数={len(ds)}")

rng = random.Random(0)
sample_idx = rng.sample(range(len(ds)), min(300, len(ds)))
fracs = []
zero_rows = 0
sup_chars = []
for i in sample_idx:
    inputs, outputs, mask = ds[i]
    m = mask.numpy()
    n_sup = int((m > 0).sum())
    n_valid = int((inputs.numpy() != 0).sum())
    fracs.append(n_sup / max(n_valid, 1))
    if n_sup == 0:
        zero_rows += 1
    sup_chars.append(n_sup)
fracs = np.asarray(fracs)
print(f"  监督 token / 有效 token: mean={fracs.mean()*100:.2f}% "
      f"p5={np.percentile(fracs,5)*100:.2f}% p95={np.percentile(fracs,95)*100:.2f}%")
print(f"  监督 token 数: mean={np.mean(sup_chars):.1f} p5={np.percentile(sup_chars,5):.0f} "
      f"p50={np.percentile(sup_chars,50):.0f} p95={np.percentile(sup_chars,95):.0f}")
print(f"  零监督样本: {zero_rows}/{len(sample_idx)}")

print("-" * 100)
print("[mask] 抽 3 条样本，打印被监督 token 解码文本（应等于 assistant 回答 + <|im_end|>）")
for i in rng.sample(range(len(ds)), 3):
    inputs, outputs, mask = ds[i]
    ids = inputs.numpy()
    m = mask.numpy()
    sup_ids = ids[m > 0].tolist()
    print(f"  --- sample {i}  supervised={int((m>0).sum())} tokens")
    print(f"      监督文本: {tok.decode(sup_ids, skip_special_tokens=False)!r}")
    full = tok.decode(ids.tolist(), skip_special_tokens=False)
    print(f"      全输入前 160 字符: {full[:160]!r}")

print("=" * 100)
