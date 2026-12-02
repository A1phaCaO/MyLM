# -*- coding: utf-8 -*-
"""导出预训练 run 的 Loss/val、top1 曲线，确认基座模型本身是否欠训练。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

dirs = [d for d in sorted((ROOT / "logs").glob("dense_ca8conv4_261007_*")) if d.is_dir()]
print("runs:", [d.name for d in dirs])
for d in dirs:
    ea = EventAccumulator(str(d), size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))
    print("=" * 90)
    print(d.name)
    for tag in ["Loss/train", "Loss/val", "Val/top1_acc", "Val/entropy", "Val/ppl"]:
        if tag not in tags:
            continue
        s = ea.Scalars(tag)
        step = max(1, len(s) // 8)
        pts = s[::step]
        print(f"  {tag:<14} n={len(s):<4} " +
              " ".join(f"{e.step}:{e.value:.4f}" for e in pts))
