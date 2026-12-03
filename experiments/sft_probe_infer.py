# -*- coding: utf-8 -*-
"""预训练 vs SFT 模型对照探针。

目的：用可复现的数字回答「预训练 -> SFT 外推为什么变差」：
1. 在 SFT 训练分布内(留出 1% val)、训练分布外(未参与混合的 chunk99)、
   预训练分布(pretrain npy 抽样) 上分别算 token 级 loss，判断
   - 是否过拟合（train/val 差距）
   - 是否灾难性遗忘（SFT 模型在 pretrain 分布上的 loss 是否显著升高）
   - 是否分布外泛化差（chunk99 vs 训练源）
2. 同一批 prompt（域内 / 域外 / 真实换行）下两模型的贪心输出对照。

运行（仓库根）：$env:PYTHONUTF8='1'; uv run python experiments/sft_probe_infer.py
"""
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import tokenizers

from models import MyLM, MyLMArgs
from dataset import SFTTextDataset, PretrainTokenIDDataset
from utils import TextGenerator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOK_PATH = ROOT / "tokenizer/bbpe_tokenizer_7k_260723_xl.json"
tok = tokenizers.Tokenizer.from_file(str(TOK_PATH))
VOCAB = len(tok.get_vocab())
IM_END = tok.token_to_id("<|im_end|>")

SFT_CFG = json.loads((ROOT / "model/config_sft_ca8conv4_synthetic_mix_nano2.json").read_text())
PRE_CFG = json.loads((ROOT / "model/config_dense_ca8conv4_261007.json").read_text())


def build_args(cfg):
    kw = dict(cfg)
    kw.pop("conv_bias", None)  # 字段存在但构造器不吃（MyLMArgs 有默认）
    return MyLMArgs(**kw)


def load_weights(model, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    dropped = [k for k in sd if k not in keep]
    missing, unexpected = model.load_state_dict(keep, strict=False)
    print(f"  [load] {Path(path).name}: kept={len(keep)}/{len(sd)} "
          f"dropped={len(dropped)} missing={len(missing)} unexpected={len(unexpected)}")
    if dropped:
        print(f"  [load] dropped sample: {dropped[:4]}")
    return model


print("=" * 100)
print("[build] pretrain model")
pre_args = build_args(PRE_CFG)
pre_model = MyLM(pre_args).to(DEVICE).eval()
load_weights(pre_model, ROOT / "model/model_dense_ca8conv4_261007.pth")

print("[build] SFT model")
sft_args = build_args(SFT_CFG)
sft_model = MyLM(sft_args).to(DEVICE).eval()
load_weights(sft_model, ROOT / "model/model_sft_ca8conv4_synthetic_mix_nano2.pth")

# ---------------------------------------------------------------- loss 对照
crit = nn.CrossEntropyLoss(reduction="none")


@torch.inference_mode()
def sft_loss(model, ds, n_max=None, bs=8, seq_len=None):
    """SFTTextDataset 上的 token 加权 loss（与训练同口径：mask 加权）。

    seq_len: 截到前 seq_len 个位置（pretrain 模型 RoPE 只到 384，需与 SFT
    模型在同样长度上比较；右 pad 数据内容在头部，截断不改变前缀语义）。
    """
    n = len(ds) if n_max is None else min(n_max, len(ds))
    tot_loss = 0.0
    tot_tok = 0
    for i in range(0, n, bs):
        batch = [ds[j] for j in range(i, min(i + bs, n))]
        inp = torch.stack([b[0] for b in batch]).to(DEVICE)
        tgt = torch.stack([b[1] for b in batch]).to(DEVICE)
        msk = torch.stack([b[2] for b in batch]).to(DEVICE)
        if seq_len is not None:
            inp, tgt, msk = inp[:, :seq_len], tgt[:, :seq_len], msk[:, :seq_len]
        with torch.autocast(str(DEVICE), dtype=torch.bfloat16):
            out = model(inp, padding_mask=(inp != 0))
            lp = crit(out.reshape(-1, VOCAB), tgt.reshape(-1))
        tot_loss += float((lp * msk.reshape(-1)).sum())
        tot_tok += int(msk.sum())
    return tot_loss / max(tot_tok, 1), tot_tok


@torch.inference_mode()
def pretrain_loss(model, rows, seq_len=384, bs=8):
    """npy 行上按「target != 0」计 CE（近似 PretrainTokenIDDataset 的 mask）。"""
    tot_loss = 0.0
    tot_tok = 0
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        inp = torch.from_numpy(chunk[:, :seq_len].astype(np.int64)).to(DEVICE)
        tgt = torch.from_numpy(chunk[:, 1:seq_len + 1].astype(np.int64)).to(DEVICE)
        msk = (tgt != 0).float()
        with torch.autocast(str(DEVICE), dtype=torch.bfloat16):
            out = model(inp, padding_mask=(inp != 0))
            lp = crit(out.reshape(-1, VOCAB), tgt.reshape(-1))
        tot_loss += float((lp * msk.reshape(-1)).sum())
        tot_tok += int(msk.sum())
    return tot_loss / max(tot_tok, 1), tot_tok


print("=" * 100)
print("[loss] 数据集构造")
# 训练分布内：复现 PreTrainer 的 99/1 划分
sft_ds = SFTTextDataset(str(ROOT / "data/data_sft_synthetic_mix768.txt"),
                        tokenizer_path=str(TOK_PATH), seq_max_len=768,
                        downsample=1.0, padding_side="right", shuffle_seed=None)
torch.manual_seed(42)
val_len = int(len(sft_ds) * 0.01)
tr_len = len(sft_ds) - val_len
tr_ds, val_ds = torch.utils.data.random_split(sft_ds, [tr_len, val_len])
print(f"  SFT: total={len(sft_ds)} train={tr_len} val={val_len}")

# 训练分布外：chunk99（未出现在 generate_dataset_sft 的混合列表里）
ood_ds = SFTTextDataset(str(ROOT / "train_text/SFT/step_sft_chunk99_zh_sft.txt"),
                        tokenizer_path=str(TOK_PATH), seq_max_len=768,
                        downsample=1.0, padding_side="right", shuffle_seed=None)
print(f"  OOD(chunk99): {len(ood_ds)} 条")

pre_npy = np.load(ROOT / "data/large_data384v1.npy", mmap_mode="r")
rng = np.random.RandomState(0)
pre_idx = rng.choice(pre_npy.shape[0], size=512, replace=False)
pre_rows = np.asarray(pre_npy[np.sort(pre_idx)], dtype=np.int64)
print(f"  pretrain npy: shape={pre_npy.shape}, eval rows=512")

print("-" * 100)
print("[loss] 结果（token 加权 CE；SFT 数据集统一截到 384 位置，与 pretrain 同长可比）")
res = {}
for name, model in [("pretrain", pre_model), ("sft", sft_model)]:
    t0 = time.time()
    l_in, n_in = sft_loss(model, tr_ds, n_max=512, seq_len=384)
    l_val, n_val = sft_loss(model, val_ds, n_max=None, seq_len=384)
    l_ood, n_ood = sft_loss(model, ood_ds, n_max=512, seq_len=384)
    l_pre, n_pre = pretrain_loss(model, pre_rows)
    res[name] = dict(in_domain=l_in, sft_val=l_val, ood_chunk99=l_ood, pretrain=l_pre)
    print(f"  {name:<9} in_domain={l_in:.4f} sft_val={l_val:.4f} "
          f"ood_chunk99={l_ood:.4f} pretrain={l_pre:.4f}  "
          f"tokens(in/val/ood/pre)={n_in}/{n_val}/{n_ood}/{n_pre} "
          f"({time.time()-t0:.1f}s)")

# SFT 模型在完整 768 上下文上的额外参考（pretrain 无法跑到 768）
l_full, n_full = sft_loss(sft_model, val_ds, n_max=None, seq_len=None)
print(f"  sft(768)  sft_val_full={l_full:.4f} tokens={n_full}")
res["sft"]["sft_val_768"] = l_full

print("-" * 100)
print("[loss] SFT 相对 pretrain 的变化（+ 变差 / - 变好）")
for k in ["in_domain", "sft_val", "ood_chunk99", "pretrain"]:
    d = res["sft"][k] - res["pretrain"][k]
    print(f"  {k:<12} {res['pretrain'][k]:.4f} -> {res['sft'][k]:.4f}  Δ={d:+.4f}")

# ---------------------------------------------------------------- 生成对照
print("=" * 100)
print("[gen] 贪心输出对照（top_k=1；SFT 在 <|im_end|> 停止）")
gen_pre = TextGenerator(pre_model, tok, DEVICE, padding_side="none")
gen_sft = TextGenerator(sft_model, tok, DEVICE, padding_side="none")


def chat_prompt(q, sep="\\n"):
    return (f"<|im_start|>user{sep}{q}<|im_end|>{sep}"
            f"<|im_start|>assistant{sep}")


PROMPTS = [
    ("域内-见过", "不同写作风格如何影响读者感受？"),
    ("域内-见过", "学习数学的不同方法有哪些？"),
    ("域内-未见过", "如何提高睡眠质量？"),
    ("域外-常识", "中国的首都是哪里？"),
    ("域外-数学", "1+1等于几？"),
    ("域外-知识", "请解释什么是量子纠缠。"),
    ("域外-代码", "用Python写一个快速排序函数。"),
    ("域外-创作", "写一首关于秋天的五言绝句。"),
    ("域外-翻译", "把“今天天气很好”翻译成英文。"),
    ("多轮", "你好"),
]

for tag, q in PROMPTS:
    prompt = chat_prompt(q)
    print("-" * 100)
    print(f"[{tag}] Q: {q}")
    out_pre = gen_pre.generate(prompt, gen_seq_len=80, temperature=1.0, top_k=1,
                               top_p=None, repetition_penalty=1.0,
                               frequency_penalty=0.0, print_out=False)
    txt_pre = out_pre[len(prompt):]
    out_sft = gen_sft.generate(prompt, gen_seq_len=80, temperature=1.0, top_k=1,
                               top_p=None, repetition_penalty=1.0,
                               frequency_penalty=0.0, print_out=False,
                               eos_id=IM_END)
    txt_sft = out_sft[len(prompt):]
    print(f"  pretrain: {txt_pre!r}")
    print(f"  sft     : {txt_sft!r}")

# ---------------------------------------------------------------- 换行敏感性
print("=" * 100)
print("[newline] 真实换行 prompt vs 字面 \\n prompt（SFT 模型）")
q = "请分点回答：\n1. 什么是光合作用？\n2. 它需要什么条件？"
for label, sep in [("真实换行", "\n"), ("字面\\n", "\\n")]:
    prompt = chat_prompt(q if sep == "\n" else q.replace("\n", "\\n"), sep)
    ids = tok.encode(prompt).ids
    n_unk = ids.count(tok.token_to_id("<|unk|>"))
    out = gen_sft.generate(prompt, gen_seq_len=80, temperature=1.0, top_k=1,
                           top_p=None, repetition_penalty=1.0,
                           frequency_penalty=0.0, print_out=False, eos_id=IM_END)
    print(f"  [{label}] prompt tokens={len(ids)} 其中 <|unk|>={n_unk}")
    print(f"    out: {out[len(prompt):]!r}")

# ---------------------------------------------------------------- 保存
out_md = ROOT / "experiments/results" / f"sft_probe_{time.strftime('%Y%m%d-%H%M%S')}.md"
lines = ["# pretrain vs SFT probe", "", "## loss (token-weighted CE)", "",
         "| model | in_domain | sft_val | ood_chunk99 | pretrain |",
         "|---|---|---|---|---|"]
for name in ["pretrain", "sft"]:
    r = res[name]
    lines.append(f"| {name} | {r['in_domain']:.4f} | {r['sft_val']:.4f} | "
                 f"{r['ood_chunk99']:.4f} | {r['pretrain']:.4f} |")
lines += ["", "## delta (sft - pretrain)", ""]
for k in ["in_domain", "sft_val", "ood_chunk99", "pretrain"]:
    lines.append(f"- {k}: {res['sft'][k] - res['pretrain'][k]:+.4f}")
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("=" * 100)
print(f"saved {out_md}")
