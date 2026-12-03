# -*- coding: utf-8 -*-
"""ChatML 文本的「存储转义」与「消息拼接」工具（纯标准库，无第三方依赖）。

分层约定（重要，改动前先读）
============================

SFT 数据按「一行一个样本」存储，而一条样本内部天然含换行。若把真实换行直接写进
文件，一条样本会被拆成多行，行偏移索引（``dataset.SFTTextDataset``）就会错位。

因此本项目采用**两层表示**，与业界 JSONL 的做法一致：

- **存储层**（``*.txt`` / 数据集文件）：一行一个样本。
  样本内部 ``\\n``（反斜杠 + n，两个字符）表示换行，
  ``\\\\``（两个反斜杠）表示字面反斜杠。
- **tokenize 层**：永远使用还原后的**真实字符**（真实换行 ``0x0A``）。

转义只解决「一行一个样本」的存储问题，不参与模型语义。tokenizer 必须能表示
真实换行（byte-level BPE 的 ``Ċ``），否则真实换行会退化成 ``<|unk|>``，而
``<|unk|>`` 解码为空串，内容会静默消失。

历史兼容
--------
早期数据只转义了 ``\\n``、没有转义字面反斜杠。``unescape_text`` 对未识别的
``\\x`` 原样保留，因此能正确读取旧文件；新写出的文件则两者都转义，可逆。
"""

# 存储层里消息分隔符的写法（两个字符：反斜杠 + n）
ESCAPED_NL = "\\" + "n"
# 真实消息分隔符
MESSAGE_SEP = "\n"

# ChatML 控制符
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def normalize_newlines(text: str) -> str:
    """把 CRLF / CR 统一成 LF。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def escape_text(text: str) -> str:
    """真实文本 → 存储层表示（单行，可逆）。

    顺序很重要：必须先转义反斜杠，再转义换行，否则新产生的 ``\\n`` 会被二次转义。
    """
    text = normalize_newlines(text or "")
    return text.replace("\\", "\\\\").replace("\n", ESCAPED_NL)


def unescape_text(text: str) -> str:
    """存储层表示 → 真实文本。

    支持：
    - ``\\n``  → 换行
    - ``\\\\`` → 字面反斜杠
    - 其他 ``\\x`` → 原样保留（兼容早期只转义换行的数据）
    """
    if "\\" not in text:
        return text
    out = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def format_chatml(turns, trailing_sep: bool = True) -> str:
    """把 [(role, content), ...] 拼成**存储层**的一段 ChatML 文本（不含行尾真实换行）。

    Args:
        turns: 消息列表，content 为**真实文本**（内部换行会被正确转义）。
        trailing_sep: 是否在最后一条消息后保留分隔符（与历史数据一致，默认 True）。

    返回示例::

        <|im_start|>user\\n问题<|im_end|>\\n<|im_start|>assistant\\n回答<|im_end|>\\n
    """
    parts = []
    for role, content in turns:
        body = escape_text(content or "")
        parts.append(f"{IM_START}{role}{ESCAPED_NL}{body}{IM_END}{ESCAPED_NL}")
    if not parts:
        return ""
    line = "".join(parts)
    if not trailing_sep:
        line = line[: -len(ESCAPED_NL)]
    return line


def parse_chatml(line: str):
    """存储层一行 → [(role, content), ...]，content 为**真实文本**。

    只做结构切分，不校验角色白名单；无法解析时返回空列表。
    """
    out = []
    rest = line
    while True:
        start = rest.find(IM_START)
        if start < 0:
            break
        end = rest.find(IM_END, start)
        if end < 0:
            break
        chunk = rest[start + len(IM_START):end]
        if ESCAPED_NL in chunk:
            role, body = chunk.split(ESCAPED_NL, 1)
        else:
            role, body = chunk, ""
        out.append((role.strip(), unescape_text(body)))
        rest = rest[end + len(IM_END):]
    return out
