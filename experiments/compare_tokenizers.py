# -*- coding: utf-8 -*-
"""对比现役 tokenizer 与用户刚训的 custom tokenizer 的真实配置/换行行为。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
from tokenizers import Tokenizer

names = [
    "tokenizer/bbpe_tokenizer_7k_260723_xl.json",
    "tokenizer/bbpe_tokenizer_7k_261201_900M.json",
]

for name in names:
    p = ROOT / name
    if not p.exists():
        continue
    print("=" * 100)
    print(name)
    d = json.loads(p.read_text(encoding="utf-8"))
    print("  model.type      :", d["model"]["type"])
    print("  normalizer      :", d.get("normalizer", {}).get("type"))
    pt = d.get("pre_tokenizer", {})
    print("  pre_tokenizer   :", pt.get("type"),
          [x.get("type") for x in pt.get("pretokenizers", [])])
    dec = d.get("decoder") or {}
    print("  decoder         :", dec.get("type", "(无)"))
    print("  vocab size      :", len(d["model"]["vocab"]))
    print("  added tokens    :", [(t["id"], t["content"]) for t in d.get("added_tokens", [])[:8]])

    vocab = d["model"]["vocab"]
    print("  'Ċ' in vocab    :", "Ċ" in vocab, vocab.get("Ċ"))
    print("  '\\n'(真换行) in vocab:", "\n" in vocab, vocab.get("\n"))
    print("  'ĉ' in vocab    :", "ĉ" in vocab, vocab.get("ĉ"))

    t = Tokenizer.from_file(str(p))
    unk = t.token_to_id("<|unk|>")
    for label, s in [("真换行", "\n"), ("字面\\n", "\\n"),
                     ("CRLF", "\r\n"), ("中文", "你好"), ("emoji", "😀")]:
        e = t.encode(s)
        print(f"  encode({label:<8}) -> ids={e.ids[:10]} tokens={e.tokens[:10]} "
              f"unk={e.ids.count(unk) if unk is not None else 'n/a'} "
              f"decode={t.decode(e.ids, skip_special_tokens=False)!r}")
