# -*- coding: utf-8 -*-
"""验证 generate_dataset_sft.py 的头部截断不会再出现 decode→encode 变长（768→770）。

只抽取相关函数单测，不跑整条数据管线。
运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_head_trunc_length_check.py
"""
import sys
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

src = (ROOT / "generate_dataset_sft.py").read_text(encoding="utf-8")
tree = ast.parse(src)
names = {"split_by_turns", "decode_head_safe", "truncate_line"}
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]

tok = Tokenizer.from_file(str(ROOT / "tokenizer/bbpe_tokenizer_7k_261201_900M.json"))
ns = {
    "tokenizer": tok,
    "MAX_TOKENS": 768,
    "MIN_TOKENS": 8,
    "TRUNCATE_AT_TURN": True,
    "SPLIT_REMAINDER": False,
    "ASSISTANT_HEAD": "<|im_start|>assistant",
}
exec(compile(ast.Module(body=nodes, type_ignores=[]), "<extracted>", "exec"), ns)
decode_head_safe = ns["decode_head_safe"]
truncate_line = ns["truncate_line"]

# 单轮超长：user 短问题 + 很长的 assistant 回答（含 emoji/多字节字符）
long_ans = ("这是一段很长的回答，包含emoji😀和多种字符。" * 200)
line = ("<|im_start|>user\n短问题<|im_end|>\n"
        "<|im_start|>assistant\n" + long_ans + "<|im_end|>\n")
enc = tok.encode(line)
print(f"原始 token 数 = {len(enc.ids)}")

print("=" * 90)
print("[1] decode_head_safe：各预算下往返后长度必须 <= 预算")
for budget in (768, 700, 512, 128, 64, 16):
    text = decode_head_safe(enc, budget)
    back_len = len(tok.encode(text).ids)
    print(f"  budget={budget:<4} -> re-encoded={back_len:<4} "
          f"user提示保留={text.startswith('<|im_start|>user')}")
    assert back_len <= budget, (budget, back_len)

print("=" * 90)
print("[2] truncate_line 的 head 分支：输出往返后 <= MAX_TOKENS")
# TRUNCATE_AT_TURN=False 直接走 head 分支
ns["TRUNCATE_AT_TURN"] = False
results = truncate_line(line, enc)
for text, kind in results:
    n = len(tok.encode(text).ids)
    print(f"  kind={kind:<6} re-encoded={n} (上限 {ns['MAX_TOKENS']}) "
          f"user提示保留={text.startswith('<|im_start|>user')}")
    assert kind == "head"
    assert n <= ns["MAX_TOKENS"]
    assert text.startswith("<|im_start|>user")

print("=" * 90)
print("通过：头部截断后重新编码不会超过 seq_max_len，user 提示不会被左截断丢掉。")
