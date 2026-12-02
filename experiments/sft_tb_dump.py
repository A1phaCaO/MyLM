# -*- coding: utf-8 -*-
"""导出 SFT TensorBoard 标量（train/val loss、top1、entropy、lr）为 CSV/Markdown，
用于判断是否过拟合 / 灾难性遗忘。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

dirs = sorted((ROOT / "logs/sft").glob("sft_ca8conv4_synthetic_mix_nano2_*"))
if not dirs:
    dirs = sorted((ROOT / "logs/sft").glob("sft_ca8conv4_synthetic_mix_nano_*"))
print("log dirs:", [d.name for d in dirs])
tags = ["Loss/train", "Loss/val", "Val/ppl", "Val/top1_acc", "Val/top5_acc",
        "Val/entropy", "LearningRate/Muon", "LearningRate/AdamW"]

rows = []
for d in dirs:
    ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
    ea.Reload()
    avail = set(ea.Tags().get("scalars", []))
    for tag in tags:
        if tag not in avail:
            continue
        for e in ea.Scalars(tag):
            rows.append({"run": d.name, "tag": tag, "step": e.step, "value": e.value})

df = pd.DataFrame(rows)
out_csv = ROOT / "experiments/results/sft_tb_scalars.csv"
df.to_csv(out_csv, index=False)
print(f"saved {out_csv} ({len(df)} rows)")

for run, g in df.groupby("run"):
    print("=" * 100)
    print(run)
    for tag in ["Loss/train", "Loss/val", "Val/top1_acc", "Val/entropy"]:
        gg = g[g.tag == tag]
        if gg.empty:
            continue
        # 每 5 个点抽样打印
        step = 1 if len(gg) <= 12 else max(1, len(gg) // 10)
        pts = gg.iloc[::step]
        print(f"  {tag:<16} n={len(gg):<4} "
              + " ".join(f"{int(r.step)}:{r.value:.4f}" for r in pts.itertuples()))
