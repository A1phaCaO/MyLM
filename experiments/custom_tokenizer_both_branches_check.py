# -*- coding: utf-8 -*-
"""用极小语料验证 train_tokenizer_custom.py 的 BBPE=True / False 两条路径都正确。

不启动正式训练（正式语料是 data/tokenizer_data.txt 943MB）。
运行：$env:PYTHONUTF8='1'; uv run python experiments/custom_tokenizer_both_branches_check.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train_tokenizer_custom as mod
from tokenizers import Tokenizer

CORPUS = (
    "你好，世界！\n"
    "第一段\n第二段\n\n"
    "a\nb\na b\n"
    'print("a\\nb")\r\n'
    "<|im_start|>assistant\n回答\n"
    "  indented line\n"
    "emoji 😀\n"
) * 20

for bbpe in (False, True):
    print("=" * 100)
    print(f"[branch] BBPE={bbpe}")
    mod.BBPE = bbpe
    mod.VOCAB_SIZE = 400          # 缩小，避免 205MB pair_table 和长时间训练
    mod.MIN_FREQUENCY = 2

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "corpus.txt"
        src.write_bytes(CORPUS.encode("utf-8"))
        out = Path(td) / "tok.json"

        normalizer, pretok = mod.build_preprocessor()
        word_freq = mod.count_word_frequencies(normalizer, pretok, str(src))
        vocab = mod.build_initial_vocab(word_freq, mod.SPECIAL_TOKENS, mod.LIMIT_ALPHABET)
        merges = mod.train_bpe(word_freq, vocab, mod.VOCAB_SIZE, mod.MIN_FREQUENCY)
        mod.build_and_save_tokenizer(vocab, merges, mod.SPECIAL_TOKENS, str(out))

        tok = Tokenizer.from_file(str(out))
        mod.validate_tokenizer(tok)

        print(f"  vocab={len(tok.get_vocab())} merges={len(merges)}")
        tc = json.loads(tok.to_str())
        print(f"  pre_tokenizer={tc['pre_tokenizer']['type']} "
              f"decoder={(tc.get('decoder') or {}).get('type')}")

        e = tok.encode("\n")
        print(f"  encode('\\n') -> ids={e.ids} tokens={e.tokens}")
        assert e.ids and e.ids[0] != tok.token_to_id("<|unk|>")

        for s in ["你\n好", 'print("a\\nb")', "<|im_start|>assistant\n回答"]:
            ids = tok.encode(s).ids
            back = tok.decode(ids, skip_special_tokens=False)
            print(f"  {s!r:<38} -> {back!r}")
            assert back == s, (s, back)

print("=" * 100)
print("两条路径均通过。")
