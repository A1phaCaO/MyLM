# -*- coding: utf-8 -*-
"""训练 BBPE（ByteLevel BPE）tokenizer。

关键约定
========
1. **训练语料必须保留换行**。旧版把每行 ``line.strip()`` 后再喂给 trainer，导致
   换行字节 ``0x0A`` 从未出现过，词表里没有 ``Ċ``；之后任何真实换行都会被编码成
   ``<|unk|>``，而 ``<|unk|>`` 解码为空串 → 内容静默丢失。
   现在每行保留结尾换行（``line.rstrip("\\r\\n") + "\\n"``），换行成为正常 token。
2. **initial_alphabet 用 ByteLevel 全字节表**，保证 256 个字节都能表示，
   tokenizer 对任意文本可逆（没有 UNK）。这是 GPT-2 / tiktoken 的原始设计。
3. 训练结束后自动做往返校验，失败直接抛错，避免再产出一个「缺换行」的 tokenizer。

运行：``$env:PYTHONUTF8='1'; uv run python train_tokenizer.py``
"""

import string

import torch
import tokenizers
from tokenizers import (
    Tokenizer,
    Regex,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)

BBPE = True  # 是否使用 ByteLevel BPE

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|beginoftext|>",
    "<|pad|>",
    "<|unk|>",
    "<|im_end|>",
    "<|im_start|>",
]

VOCAB_SIZE = 7168
# 与 train_tokenizer_custom.py 用同一份语料（pack_txt.py 产出的 ~900M token）
INPUT_PATH = r"data\tokenizer_data.txt"
# 新文件名：不覆盖现役 tokenizer（旧 tokenizer 没有换行 token，两者数据格式不兼容）
OUTPUT_PATH = r"tokenizer/bbpe_tokenizer_7k_261201_900M.json"

# 1. 初始化 BPE 模型
tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>", cache_capacity=0))

if BBPE:
    tokenizer.normalizer = normalizers.NFC()
else:
    tokenizer.normalizer = normalizers.NFKD()

# 2. 设置预分词器
if BBPE:
    # 这个正则把 [\r\n]+ 单独隔离成 pre-token，配合 ByteLevel 后换行必然是
    # 独立 token（Ċ / č），不会被 BPE 合并进相邻词，assistant 前缀定位可靠。
    PRETOKENIZE_REGEX = (
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)"""
        r"""|[^\r\n\p{L}\p{M}]+"""
        r"""|\p{N}"""
        r"""| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"""
        r"""|\s*[\r\n]+"""
        r"""|\s+(?!\S)"""
        r"""|\s+"""
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX),
                             behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    # 全字节表：保证 0x00-0xFF 都能表示，任意 UTF-8 文本（含换行/emoji）可逆
    initial_alphabet = pre_tokenizers.ByteLevel.alphabet()
else:
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    initial_alphabet = (list(string.ascii_letters) + list(string.digits) + ["\n"])

print(f"initial_alphabet: {len(initial_alphabet)} 个字符")

# 3. 定义训练器
trainer = trainers.BpeTrainer(
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=initial_alphabet,
    vocab_size=VOCAB_SIZE,
    limit_alphabet=65535,
    min_frequency=2,
    show_progress=True,
)


# 4. 加载训练语料：**保留换行**
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, file_path, batch_size):
        self.batch_size = batch_size
        self.lines = []
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                # 只去掉行尾的 CR/LF，再补一个 LF：
                # 这样换行字节会进入训练语料，且不会因为 strip() 丢掉行首空白
                self.lines.append(line.rstrip("\r\n") + "\n")

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        return self.lines[idx: idx + self.batch_size]


dataset = TextDataset(INPUT_PATH, batch_size=1)
dataset_len = len(dataset)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=None)

tokenizer.train_from_iterator(dataloader, trainer=trainer, length=dataset_len)

if BBPE:
    tokenizer.post_processor = processors.ByteLevel(
        add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()


# 5. 保存前自检：每个字符都能往返，且换行是独立单 token
def _validate(tok: tokenizers.Tokenizer) -> None:
    vocab = tok.get_vocab()
    unk_id = tok.token_to_id("<|unk|>")
    problems = []

    # 5.1 全字节覆盖
    missing = [c for c in pre_tokenizers.ByteLevel.alphabet() if c not in vocab]
    if missing:
        problems.append(f"缺少 {len(missing)} 个字节 token，例如 {missing[:8]}")

    # 5.2 换行必须是单 token 且可逆
    nl = tok.encode("\n")
    if len(nl.ids) != 1:
        problems.append(f"换行不是单 token：{nl.tokens}")
    if unk_id is not None and unk_id in nl.ids:
        problems.append("换行被编码成 <|unk|>")

    # 5.3 关键文本往返（换行 / CRLF / 制表符 / emoji / 中文 / 反斜杠）
    cases = [
        "a\nb",
        "第一段\n\n第二段",
        "a\r\nb",
        "a\tb",
        "emoji 😀🚀",
        "反斜杠 \\ 和字面 \\n",
        "<|im_start|>assistant\n你好",
    ]
    for s in cases:
        ids = tok.encode(s).ids
        if unk_id is not None and unk_id in ids:
            problems.append(f"{s!r} 编码出 <|unk|>")
            continue
        back = tok.decode(ids, skip_special_tokens=False)
        if back != s:
            problems.append(f"{s!r} 往返失败：{back!r}")

    # 5.4 ChatML 前缀必须由「角色 + 独立换行」构成
    head = tok.encode("<|im_start|>assistant\n")
    if len(head.ids) < 3:
        problems.append(f"assistant 前缀 token 数异常：{head.tokens}")

    if problems:
        for p in problems:
            print(f"  [FAIL] {p}")
        raise RuntimeError(
            "tokenizer 自检失败，拒绝保存。请检查训练语料是否保留换行。")

    print("  [OK] 全字节覆盖、换行单 token、关键文本往返通过")
    print(f"  vocab_size={len(vocab)}  "
          f"换行 token={nl.tokens} id={nl.ids}")


print("tokenizer 自检中...")
_validate(tokenizer)

# 6. 保存分词器
tokenizer.save(OUTPUT_PATH)
print(f"已保存：{OUTPUT_PATH}")
