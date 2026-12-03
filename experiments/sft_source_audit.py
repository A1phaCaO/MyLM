# -*- coding: utf-8 -*-
"""SFT 混合数据来源/质量审计。

输出 data_sft_synthetic_mix768.txt 的每一行来自 generate_dataset_sft.py 的
SFT_PATH_DICT。本脚本按内容哈希回溯来源，并统计各来源的回答质量信号：
- 回答长度、极短回答比例
- 模板化/自我重复（同一回答内句子重复、整段回答跨样本重复）
- 低质量话术（"让我先…"、"抱歉/无法/作为AI"、只有标点、明显截断）
- 是否出现真实换行（会被 tokenizer 编码成 <|unk|>）

运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_source_audit.py
"""
import sys
import re
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data/data_sft_synthetic_mix768.txt"
SOURCES = {
    "synthetic_sft_latest": ROOT / "train_text/SFT/synthetic_sft_latest.txt",
    "step_chunk96": ROOT / "train_text/SFT/step_sft_chunk96_zh_sft.txt",
    "step_chunk97": ROOT / "train_text/SFT/step_sft_chunk97_zh_sft.txt",
    "step_chunk98": ROOT / "train_text/SFT/step_sft_chunk98_zh_sft.txt",
    "step_chunk99(未入混合)": ROOT / "train_text/SFT/step_sft_chunk99_zh_sft.txt",
}

IM_START = "<|im_start|>"
ANS_RE = re.compile(re.escape(IM_START) + r"assistant\\n(.*?)(?=<\|im_end\|>)", re.S)
USER_RE = re.compile(re.escape(IM_START) + r"user\\n(.*?)(?=<\|im_end\|>)", re.S)

BAD_PATTERNS = {
    "让我先/搜索记忆": re.compile(r"让我(先|从|来|想想|搜索)"),
    "抱歉/无法/作为AI": re.compile(r"(抱歉|无法|作为(一个)?(AI|人工智能|语言模型)|我不能)"),
    "只有标点/空白": re.compile(r"^[\s。，、！？；：,.!?;:…\-—*#>`|]*$"),
    "以问句结尾(疑似复读问题)": re.compile(r"[？?]\s*$"),
    "含<|im_start|>/<|im_end|>": re.compile(r"<\|im_(start|end)\|>"),
}


def h(s: str) -> str:
    return hashlib.md5(s.encode("utf-8", "ignore")).hexdigest()


def self_repeat_ratio(ans: str) -> float:
    """回答内句子重复率：重复出现的句子 token 数 / 总句子 token 数。"""
    sents = [s.strip() for s in re.split(r"[。！？!?\n]", ans) if s.strip()]
    if len(sents) < 2:
        return 0.0
    c = Counter(sents)
    dup = sum(len(s) for s, n in c.items() if n > 1)
    return dup / max(sum(len(s) for s in sents), 1)


# 源文件哈希表
src_hash = {}
src_lines = defaultdict(int)
for name, path in SOURCES.items():
    if not path.exists():
        print(f"  [warn] 源文件不存在: {path}")
        continue
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            src_lines[name] += 1
            src_hash.setdefault(h(line), name)

print("=" * 110)
print("[sources] 源文件行数（去空行）")
for name, n in src_lines.items():
    print(f"  {name:<28} {n:>8}")

# 输出文件逐行归属
out_lines = [l.strip() for l in OUT.read_text(encoding="utf-8", errors="ignore").split("\n") if l.strip()]
print(f"\n[output] {OUT.name}: {len(out_lines)} 行")

by_src = defaultdict(list)
unmatched = 0
for line in out_lines:
    s = src_hash.get(h(line))
    if s is None:
        unmatched += 1
        s = "unmatched"
    by_src[s].append(line)
print(f"  无法回溯来源: {unmatched} ({unmatched/len(out_lines)*100:.2f}%)")
for name, lines in sorted(by_src.items(), key=lambda kv: -len(kv[1])):
    print(f"  {name:<28} {len(lines):>7} ({len(lines)/len(out_lines)*100:5.1f}%)")

# 逐来源质量统计
print("=" * 110)
print("[quality] 各来源回答质量")
hdr = (f"{'来源':<26}{'条数':>7}{'回合':>6}{'回答字符p50':>12}{'短回答%':>9}"
       f"{'自重复%':>9}{'让我先%':>9}{'抱歉无法%':>10}{'仅标点%':>9}{'问句结尾%':>10}")
print(hdr)
print("-" * 110)

all_answers = Counter()
for name, lines in sorted(by_src.items(), key=lambda kv: -len(kv[1])):
    answers = []
    for line in lines:
        answers.extend(ANS_RE.findall(line))
    if not answers:
        continue
    lens = sorted(len(a) for a in answers)
    p50 = lens[len(lens) // 2]
    n = len(answers)
    short = sum(1 for a in answers if len(a.strip()) < 20) / n * 100
    selfrep = sum(1 for a in answers if self_repeat_ratio(a) > 0.35) / n * 100
    bad = {k: sum(1 for a in answers if p.search(a)) / n * 100
           for k, p in BAD_PATTERNS.items()}
    all_answers.update(answers)
    print(f"{name:<26}{len(lines):>7}{n:>6}{p50:>12}"
          f"{short:>8.1f}%{selfrep:>8.1f}%{bad['让我先/搜索记忆']:>8.1f}%"
          f"{bad['抱歉/无法/作为AI']:>9.1f}%{bad['只有标点/空白']:>8.1f}%"
          f"{bad['以问句结尾(疑似复读问题)']:>9.1f}%")

print("-" * 110)
tot_ans = sum(all_answers.values())
dup_ans = sum(c for c in all_answers.values() if c > 1)
print(f"[cross-sample] 回答总数={tot_ans}  唯一={len(all_answers)}  "
      f"重复出现样本占比={(tot_ans-len(all_answers))/max(tot_ans,1)*100:.1f}%  "
      f"重复 token 占比={dup_ans/max(tot_ans,1)*100:.1f}%")
print("  出现最多的完整回答 Top5:")
for a, c in all_answers.most_common(5):
    print(f"    {c:>4}x {a[:70]!r}")

# 输出文件中真实换行/CR
raw = OUT.read_bytes()
n_crlf = raw.count(b"\r\n")
n_lf = raw.count(b"\n")
print(f"\n[bytes] CRLF={n_crlf}  LF={n_lf}  行数={n_lf}  "
      f"（每行末尾 \\r 会被 __getitem__ 的 strip() 去掉，但 generate_dataset_sft "
      f"写文件时仍会制造 CRLF）")
print("=" * 110)
