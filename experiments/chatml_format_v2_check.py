# -*- coding: utf-8 -*-
"""ChatML v2（存储转义 + 真实换行 token）纯逻辑校验，**不训练任何模型/tokenizer**。

做法：在内存里把现役 tokenizer 的 vocab 加上一个 `Ċ` 条目来模拟「重训后支持换行」
的 tokenizer（不落盘到 tokenizer/ 目录），然后用它验证：
1. chatml_format 的转义往返（含字面反斜杠、CRLF、emoji）
2. `encode('\\n')` 是独立单 token 且 decode 可还原
3. SFTTextDataset 能正确 unescape、命中 assistant 前缀、把换行计入监督

运行：$env:PYTHONUTF8='1'; uv run python experiments/chatml_format_v2_check.py
"""
import sys
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer
import numpy as np

from chatml_format import (
    escape_text, unescape_text, format_chatml, parse_chatml,
)

OLD_TOK = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"

print("=" * 100)
print("[1] chatml_format 转义往返")
cases = [
    "第一行\n第二行",
    "a\\nb（字面反斜杠+n）",
    "路径 C:\\Users\\test\n下一行",
    "a\r\nb\rc",
    "emoji 😀🚀 中文",
    "前后都有空格  ",
    "<|im_start|>assistant\n回答\n第二段",
]
for s in cases:
    esc = escape_text(s)
    back = unescape_text(esc)
    ok = back == s.replace("\r\n", "\n").replace("\r", "\n")
    print(f"  {'OK ' if ok else 'FAIL'} {s!r} -> {esc!r} -> {back!r}")
    assert ok

print("-" * 100)
print("[2] ChatML 拼装/解析")
turns = [
    ("user", "请分点回答：\n1. 什么是光合作用？\n2. 条件是什么？"),
    ("assistant", "原理如下：\n第一点……\n第二点……"),
]
line = format_chatml(turns)
print("  存储行:", repr(line))
assert "\n" not in line, "存储行里不能有真实换行"
parsed = parse_chatml(line)
for (r1, c1), (r2, c2) in zip(turns, parsed):
    c1n = c1.replace("\r\n", "\n").replace("\r", "\n")
    assert (r1, c1n) == (r2, c2), (r1, c2)
print("  解析还原 OK:", [(r, repr(c[:30])) for r, c in parsed])

print("-" * 100)
print("[3] 模拟「重训后」tokenizer（内存加 Ċ，不训练、不落盘到 tokenizer/）")
d = json.loads(OLD_TOK.read_text(encoding="utf-8"))
vocab = d["model"]["vocab"]
new_id = max(vocab.values()) + 1
vocab["Ċ"] = new_id           # 换行字节 0x0A 的 ByteLevel 表示
vocab["č"] = new_id + 1       # 回车字节 0x0D（真实重训会用全字节表，这里一并补上）
d["model"]["vocab_size"] = new_id + 2

with tempfile.TemporaryDirectory() as td:
    tok_path = Path(td) / "tok_nl_check.json"
    tok_path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tok = Tokenizer.from_file(str(tok_path))

    nl = tok.encode("\n")
    print(f"  encode('\\n') -> ids={nl.ids} tokens={nl.tokens}")
    assert len(nl.ids) == 1 and nl.ids[0] == new_id
    assert tok.decode(nl.ids) == "\n"

    for s in cases:
        ids = tok.encode(s).ids
        got = tok.decode(ids, skip_special_tokens=False)
        # tokenizer 本身是无损的：CRLF/CR 原样往返（存储层 escape_text 才做归一化）
        assert got == s, f"{s!r} -> {got!r}"
    print("  关键文本往返 OK（含换行 / 反斜杠 / emoji / CRLF）")

    print("-" * 100)
    print("[4] SFTTextDataset 读取转义存储 + mask")
    from dataset import SFTTextDataset

    data_path = Path(td) / "sft_v2_check.txt"
    # 存储层：样本内换行是字面 \n，字面反斜杠转义成 \\
    s1 = format_chatml([
        ("user", "你好"),
        ("assistant", "第一行\n第二行"),
    ])
    s2 = format_chatml([
        ("user", "请写代码"),
        ("assistant", "print(\"a\\nb\")\n完成"),
    ])
    data_path.write_text(s1 + "\n" + s2 + "\n", encoding="utf-8")
    print("  数据行:", repr(s1))

    ds = SFTTextDataset(str(data_path), str(tok_path),
                        seq_max_len=256, padding_side="right")
    print(f"  样本数={len(ds)}")
    assert len(ds) == 2
    for i in range(len(ds)):
        inp, tgt, msk = ds[i]
        assert inp.shape == (256,) and tgt.shape == (256,) and msk.shape == (256,)
        n_sup = int(msk.sum())
        sup_ids = tgt[msk > 0].tolist()
        print(f"  样本{i}: 监督 token={n_sup} 其中换行 token={sup_ids.count(new_id)}")
        assert n_sup > 0
        assert sup_ids.count(new_id) >= 1, "回答内的换行应被计入 loss"

    # 末位 <|im_end|> 是否被监督
    inp, tgt, msk = ds[0]
    im_end_id = tok.token_to_id("<|im_end|>")
    im_pos = (tgt == im_end_id).nonzero().flatten().tolist()
    print(f"  <|im_end|> 位置={im_pos}  对应 mask={[float(msk[p]) for p in im_pos]}")
    assert any(float(msk[p]) > 0 for p in im_pos)

print("=" * 100)
print("全部校验通过。注意：本脚本只验证逻辑，未训练/保存任何 tokenizer 或模型。")
