# -*- coding: utf-8 -*-
"""SFT 数据的「题型/文风」集中度审计：解释模型为什么只会套模板、外推差。

统计：
- user 问题的开头/疑问类型分布（如何/什么/请/有哪些/...）
- assistant 回答的开头短语、Markdown/列表使用率、句数、字符多样性
- 回答里最高频的 4-gram（模板句）

运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_style_audit.py
"""
import sys
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data/data_sft_synthetic_mix768.txt"
IM_START = "<|im_start|>"
USER_RE = re.compile(re.escape(IM_START) + r"user\\n(.*?)(?=<\|im_end\|>)", re.S)
ANS_RE = re.compile(re.escape(IM_START) + r"assistant\\n(.*?)(?=<\|im_end\|>|$)", re.S)

lines = [l.strip() for l in DATA.read_text(encoding="utf-8", errors="ignore").split("\n") if l.strip()]
users, answers = [], []
for l in lines:
    users.extend(USER_RE.findall(l))
    answers.extend(ANS_RE.findall(l))
print(f"样本={len(lines)} user={len(users)} assistant={len(answers)}")

print("=" * 100)
print("[question] user 问题开头 Top20")
q_prefix = Counter()
for u in users:
    u = u.strip()
    for p in ["如何", "什么", "为什么", "请", "有哪些", "怎么", "怎样", "是否", "能否",
              "可以", "帮我", "我想", "你好", "解释", "介绍", "写", "给", "分析",
              "对比", "总结", "翻译"]:
        if u.startswith(p):
            q_prefix[p] += 1
            break
    else:
        q_prefix["其他"] += 1
for k, c in q_prefix.most_common(20):
    print(f"  {k:<8} {c:>6} ({c/len(users)*100:5.1f}%)")

print("-" * 100)
print("[question] 疑问类型（包含关键词，可重叠）")
for k, pat in [("如何/怎么", r"如何|怎么|怎样"), ("是什么/什么是", r"是什么|什么是"),
               ("为什么", r"为什么"), ("有哪些/哪些", r"有哪些|哪些"),
               ("请/帮我", r"^请|帮我"), ("是否/能否", r"是否|能否"),
               ("多少/几", r"多少|几[个种岁]"), ("英文/翻译", r"英文|翻译")]:
    c = sum(1 for u in users if re.search(pat, u))
    print(f"  {k:<14} {c:>6} ({c/len(users)*100:5.1f}%)")

print("-" * 100)
print("[answer] 回答开头短语 Top20")
a_prefix = Counter()
for a in answers:
    a = a.strip()
    for p in ["首先", "以下", "可以", "需要", "在", "这", "我们", "要", "为了",
              "**", "#", "-", "1.", "好的", "是的", "当然", "根据", "通过",
              "提高", "保持", "学习", "工作"]:
        if a.startswith(p):
            a_prefix[p] += 1
            break
    else:
        a_prefix["其他"] += 1
for k, c in a_prefix.most_common(20):
    print(f"  {k:<8} {c:>6} ({c/len(answers)*100:5.1f}%)")

print("-" * 100)
print("[answer] 文风/结构")
n = len(answers)
stats = {
    "含 **加粗**": sum(1 for a in answers if "**" in a),
    "含列表(\\n1. / \\n- )": sum(1 for a in answers if re.search(r"\\n\s*(\d+\.|-|\*)", a)),
    "含 '首先/其次/最后'": sum(1 for a in answers if re.search(r"首先|其次|最后", a)),
    "含 '总之/综上/总结'": sum(1 for a in answers if re.search(r"总之|综上|总结", a)),
    "含 '\\n\\n' 分段": sum(1 for a in answers if "\\n\\n" in a),
    "含英文单词": sum(1 for a in answers if re.search(r"[A-Za-z]{3,}", a)),
    "含数字": sum(1 for a in answers if re.search(r"\d", a)),
}
for k, c in stats.items():
    print(f"  {k:<24} {c:>6} ({c/n*100:5.1f}%)")

sent_counts = []
char_types = []
for a in answers:
    sents = [s for s in re.split(r"[。！？!?\n]", a) if s.strip()]
    sent_counts.append(len(sents))
    if a:
        char_types.append(len(set(a)) / len(a))
import numpy as np
sc = np.asarray(sent_counts)
ct = np.asarray(char_types)
print(f"  句子数 mean={sc.mean():.1f} p50={np.percentile(sc,50):.0f} p90={np.percentile(sc,90):.0f}")
print(f"  字符多样性(unique/total) mean={ct.mean():.3f} p10={np.percentile(ct,10):.3f}")

print("-" * 100)
print("[answer] 最高频 4-gram（中文，去掉空白/标点后）Top20")
grams = Counter()
for a in answers:
    s = re.sub(r"[\s。，、！？；：,.!?;:…\-—*#>`|（）()\[\]【】\"'“”‘’\\n]", "", a)
    for i in range(len(s) - 3):
        grams[s[i:i + 4]] += 1
for g, c in grams.most_common(20):
    print(f"  {g}  {c}")

print("=" * 100)
