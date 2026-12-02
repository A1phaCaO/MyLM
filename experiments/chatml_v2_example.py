# -*- coding: utf-8 -*-
"""同一条文本走完 v1 / v2 全流程，逐步打印真实字符串与 token id。

不训练任何东西：新 tokenizer 用内存里给旧词表加 Ċ/č 来模拟。
运行：$env:PYTHONUTF8='1'; uv run python experiments/chatml_v2_example.py
"""
import sys
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer
from chatml_format import format_chatml, unescape_text, escape_text

OLD = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"

# 同一条样本：user 里有真实换行，assistant 里既有真实换行，也有代码中的字面 \n
USER = '请解释这行代码：\nprint("a\\nb")'
ASSIST = '它会输出两行：\n第一行 a\n第二行 b\n注意代码里的 \\n 是字面量，不是换行。'


def old_escape(t):
    """旧版 data_process 的转义：只处理换行，不处理反斜杠"""
    return t.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")


def show(title, s):
    print(f"  {title:<22} {s!r}")


print("=" * 110)
print("【0】真实原始文本（模型应该看到、用户应该拿到的东西）")
show("user content", USER)
show("assistant content", ASSIST)
print("  → user 里有 1 个真实换行；assistant 里有 4 个真实换行 + 1 处字面反斜杠 n")

print("=" * 110)
print("【1】存储成一行（训练数据文件里到底长什么样）")
old_line = (f"<|im_start|>user\\n{old_escape(USER)}<|im_end|>\\n"
            f"<|im_start|>assistant\\n{old_escape(ASSIST)}<|im_end|>\\n")
new_line = format_chatml([("user", USER), ("assistant", ASSIST)])
show("v1 存储行", old_line)
show("v2 存储行", new_line)
print("  差异：v1 把代码里的 \\ 原样留下；v2 先把它写成 \\\\，因此可还原")

print("=" * 110)
print("【2】读回内存（读取端做不做 unescape）")
old_mem = old_line.strip()            # v1：直接读，不还原
new_mem = unescape_text(new_line.strip())  # v2：还原
show("v1 内存文本", old_mem)
show("v2 内存文本", new_mem)
print("  差异：v1 内存里所有换行还是 2 个字符；v2 内存里是真实 0x0A")

# ---- 构造模拟「重训后」的 tokenizer：只加 Ċ/č，不训练
d = json.loads(OLD.read_text(encoding="utf-8"))
v = d["model"]["vocab"]
nid = max(v.values()) + 1
v["Ċ"] = nid
v["č"] = nid + 1
d["model"]["vocab_size"] = nid + 2

with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "tok.json"
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tok_old = Tokenizer.from_file(str(OLD))
    tok_new = Tokenizer.from_file(str(p))
    unk = tok_old.token_to_id("<|unk|>")

    print("=" * 110)
    print("【3】tokenize（同一段 assistant 回答）")
    o = tok_old.encode(old_mem)
    n = tok_new.encode(new_mem)
    print(f"  v1 token 数={len(o.ids)}  v2 token 数={len(n.ids)}  "
          f"省下 {len(o.ids)-len(n.ids)} 个 token")
    # 定位 assistant 回答开头附近
    oi = o.ids
    ni = n.ids
    print("  v1 片段 token:", o.tokens[:14])
    print("  v2 片段 token:", n.tokens[:14])

    print("  ---- 换行本身 ----")
    for label, tok in [("v1 真实换行 '\\n'", tok_old), ("v2 真实换行 '\\n'", tok_new)]:
        e = tok.encode("\n")
        print(f"  {label:<18} ids={e.ids} tokens={e.tokens} "
              f"decode={tok.decode(e.ids)!r}")
    print(f"  v1 里 <|unk|> id={unk}，v2 里该 id 仍是 {tok_new.id_to_token(unk)}")

    print("=" * 110)
    print("【4】用户输入真实换行时")
    q = "请分点：\n1. A\n2. B"
    for label, tok in [("v1", tok_old), ("v2", tok_new)]:
        e = tok.encode(q)
        back = tok.decode(e.ids)
        print(f"  {label}: ids={e.ids[:12]}...  unk={e.ids.count(unk)}  "
              f"decode={back!r}")
    print("  → v1 真实换行变 <|unk|>，decode 成空串，用户内容静默丢失")

    print("=" * 110)
    print("【5】生成输出后的后处理")
    # 模型输出：v1 用字面 \n 做段落，v2 用真实 Ċ 做段落；两版正文里代码都是字面 \n
    v1_body = '它会输出两行：\\n第一行 a\\n注意代码里的 \\n 是字面量。'
    v2_body = '它会输出两行：\n第一行 a\n注意代码里的 \\n 是字面量。'
    v1_after = v1_body.replace("\\n", "\n")   # run_model_for_chat.py 旧版
    v2_after = v2_body                         # 新版：不再 replace
    show("v1 生成 body", v1_body)
    show("v1 replace 后", v1_after)
    show("v2 生成 body", v2_body)
    show("v2 直接展示", v2_after)
    print("  → v1 把代码里的字面 \\n 也变成了真换行，代码被破坏（不可逆）")
    print("  → v2 段落是真换行、代码里的字面 \\n 保持原样")

print("=" * 110)
