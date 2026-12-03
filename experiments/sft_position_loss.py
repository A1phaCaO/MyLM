# -*- coding: utf-8 -*-
"""按位置分桶的 loss：检查 SFT 模型在 384->768 的「长度外推」是否失效，
以及 <|im_end|> 停止符的 loss / 概率是否明显偏低（模型学不会停）。

注意：logits 形状 B*L*V，必须小 batch 累加，否则 171x768x7160 直接爆显存。

运行：$env:PYTHONUTF8='1'; uv run python experiments/sft_position_loss.py
"""
import sys
import json
import gc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import tokenizers

from models import MyLM, MyLMArgs
from dataset import SFTTextDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOK_PATH = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"
tok = tokenizers.Tokenizer.from_file(str(TOK_PATH))
VOCAB = len(tok.get_vocab())
IM_END = tok.token_to_id("<|im_end|>")

BUCKETS = [(0, 128), (128, 256), (256, 384), (384, 512), (512, 640), (640, 768)]
crit = nn.CrossEntropyLoss(reduction="none")
BATCH = 8


def build(cfg_path, weight_path):
    cfg = json.loads((ROOT / cfg_path).read_text())
    cfg.pop("conv_bias", None)
    m = MyLM(MyLMArgs(**cfg)).to(DEVICE).eval()
    sd = torch.load(ROOT / weight_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    return m


ds = SFTTextDataset(str(ROOT / "data/data_sft_synthetic_mix768.txt"),
                    tokenizer_path=str(TOK_PATH), seq_max_len=768,
                    downsample=1.0, padding_side="right", shuffle_seed=None)
torch.manual_seed(42)
val_len = int(len(ds) * 0.01)
tr_len = len(ds) - val_len
_, val_ds = torch.utils.data.random_split(ds, [tr_len, val_len])
print(f"val samples={len(val_ds)}")

batch = [val_ds[i] for i in range(len(val_ds))]
inp = torch.stack([b[0] for b in batch]).to(DEVICE)
tgt = torch.stack([b[1] for b in batch]).to(DEVICE)
msk = torch.stack([b[2] for b in batch]).to(DEVICE)
print(f"input shape={tuple(inp.shape)}")


@torch.inference_mode()
def eval_model(m):
    L = min(768, m.args.seq_max_len)
    n = inp.shape[0]
    bsum = np.zeros(len(BUCKETS))
    bcnt = np.zeros(len(BUCKETS))
    im_sum = im_cnt = ot_sum = ot_cnt = 0.0
    p_im_vals = []
    for i in range(0, n, BATCH):
        i_ = inp[i:i + BATCH, :L]
        t_ = tgt[i:i + BATCH, :L]
        k_ = msk[i:i + BATCH, :L]
        with torch.autocast(str(DEVICE), dtype=torch.bfloat16):
            out = m(i_, padding_mask=(i_ != 0))
            lp = crit(out.reshape(-1, VOCAB), t_.reshape(-1)).reshape(t_.shape)
        # 分桶
        for bi, (a, b) in enumerate(BUCKETS):
            if a >= L:
                continue
            b2 = min(b, L)
            sl = lp[:, a:b2] * k_[:, a:b2]
            bsum[bi] += float(sl.sum())
            bcnt[bi] += float(k_[:, a:b2].sum())
        # im_end vs 其他
        im_mask = (t_ == IM_END) & (k_ > 0)
        im_sum += float(lp[im_mask].sum())
        im_cnt += int(im_mask.sum())
        ot_mask = (k_ > 0) & ~im_mask
        ot_sum += float(lp[ot_mask].sum())
        ot_cnt += int(ot_mask.sum())
        # 只在 im_end 目标位置算概率，避免存全量 probs
        if im_mask.any():
            probs = torch.softmax(out.float(), dim=-1)
            p_im_vals.append(probs[..., IM_END][im_mask].cpu())
        del out, lp
    p_im = torch.cat(p_im_vals) if p_im_vals else torch.zeros(0)
    return L, bsum, bcnt, im_sum, im_cnt, ot_sum, ot_cnt, p_im


print("=" * 110)
print("[position] SFT val 上按位置分桶的 token 加权 CE")
print(f"{'model':<10}" + "".join(f"{a}-{b:<8}" for a, b in BUCKETS) +
      "  im_end_loss  other_loss  P(im_end)|target")
for name, cfg, w in [
    ("pretrain", "model/config_dense_ca8conv4_261007.json",
     "model/model_dense_ca8conv4_261007.pth"),
    ("sft", "model/config_sft_ca8conv4_synthetic_mix_nano2.json",
     "model/model_sft_ca8conv4_synthetic_mix_nano2.pth"),
]:
    m = build(cfg, w)
    L, bsum, bcnt, im_sum, im_cnt, ot_sum, ot_cnt, p_im = eval_model(m)
    vals = []
    for bi, (a, b) in enumerate(BUCKETS):
        if a >= L or bcnt[bi] == 0:
            vals.append("    n/a   ")
        else:
            vals.append(f"{bsum[bi]/bcnt[bi]:9.4f}")
    im_loss = im_sum / max(im_cnt, 1)
    ot_loss = ot_sum / max(ot_cnt, 1)
    p_mean = float(p_im.mean()) if len(p_im) else float("nan")
    p_med = float(p_im.median()) if len(p_im) else float("nan")
    print(f"{name:<10}" + "".join(vals) +
          f"  {im_loss:11.4f}  {ot_loss:10.4f}  {p_mean:.3f}/{p_med:.3f}")
    del m
    gc.collect()
    torch.cuda.empty_cache()

print("-" * 110)
print("[position] val 的 token 数按桶")
for bi, (a, b) in enumerate(BUCKETS):
    print(f"  {a:>3}-{b:<3} tokens={int(bcnt[bi]) if bcnt[bi] else 0:>7}")

print("-" * 110)
print("[stop] 每个 val 样本末尾的停止符监督情况")
n_last_imend = 0
for i in range(len(val_ds)):
    t = tgt[i].cpu().numpy()
    k = msk[i].cpu().numpy()
    valid = np.flatnonzero(k > 0)
    if len(valid) and t[valid[-1]] == IM_END:
        n_last_imend += 1
print(f"  最后被监督 token 是 <|im_end|> 的样本: {n_last_imend}/{len(val_ds)} "
      f"({n_last_imend/len(val_ds)*100:.1f}%)")
print("=" * 110)
