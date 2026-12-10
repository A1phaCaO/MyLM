"""TextGenerator 惩罚采样语义校验（对照 llama.cpp / vLLM / HuggingFace）。

无 pytest，纯断言脚本：
    uv run python experiments/gen_penalty_check.py
加 --real 再跑一次现役 sftv3 权重的真实生成冒烟（CPU/GPU 自动选择）：
    uv run python experiments/gen_penalty_check.py --real

参考实现口径：
- llama.cpp llama_sampler_penalties_apply:
  logit>0 ? logit/rep : logit*rep；再减去 count*freq + (count>0)*pres
- vLLM apply_all_penalties / HF RepetitionPenaltyLogitsProcessor:
  同样的乘性 repetition；presence/frequency 是 OpenAI 语义
- frequency_penalty 也用业界口径：原始出现次数 × 系数（默认 0）。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse
import json
from types import SimpleNamespace

import torch
import torch.nn as nn

from models import MyLM, MyLMArgs
from tokenizers import Tokenizer
from utils import TextGenerator, _apply_penalties


class _EncodeResult:
    def __init__(self, ids):
        self.ids = ids


class _CharTokenizer:
    """a..h 的桩 tokenizer，让生成序列可逐 token 断言。"""

    def __init__(self, vocab_size=8):
        self.vocab_size = vocab_size

    def encode(self, text):
        return _EncodeResult([ord(c) - ord("a") for c in text])

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i + ord("a")) for i in ids)

    def get_vocab_size(self):
        return self.vocab_size


class _StaticModel(nn.Module):
    """每步返回同一份 logits 的桩模型；b/c 两个候选可控惩罚效果。"""

    def __init__(self, logits, seq_max_len=16):
        super().__init__()
        self.args = SimpleNamespace(seq_max_len=seq_max_len, pad_id=0)
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, ids, padding_mask=None):
        # clone：惩罚会原地改 logits，不能让写回污染 fixed_logits（真实模型每次
        # forward 产出新 tensor，这里只是桩）。
        return self.fixed_logits.view(1, 1, -1).expand(
            ids.shape[0], ids.shape[1], -1).clone()


def check_penalty_math():
    logits = torch.tensor([2.0, -1.0, 0.5, 3.0, -2.0])
    context = [0, 0, 2, 3]
    rep, freq, pres = 1.5, 0.5, 0.25

    # 独立参考实现（llama.cpp 乘性规则 + 业界原始次数频率口径）
    expected = logits.clone()
    for token in set(context):
        count = context.count(token)
        value = expected[token]
        expected[token] = value / rep if value > 0 else value * rep
        expected[token] -= freq * count
        expected[token] -= pres

    got = _apply_penalties(
        logits.clone(), context,
        repetition_penalty=rep, frequency_penalty=freq, presence_penalty=pres)
    assert torch.allclose(got, expected, atol=1e-6), (got, expected)

    # frequency 单独校验：出现 2 次的 id0 减 1.0，出现 1 次的 id2/id3 各减 0.5
    freq_only = _apply_penalties(logits.clone(), context, 1.0, 0.5, 0.0)
    freq_expected = logits.clone()
    freq_expected[0] -= 1.0
    freq_expected[2] -= 0.5
    freq_expected[3] -= 0.5
    assert torch.allclose(freq_only, freq_expected, atol=1e-6)

    # 全关时原样返回；负 presence 是「鼓励重复」，不该报错
    assert _apply_penalties(logits, [], 1.0, 0.0, 0.0) is logits
    boosted = _apply_penalties(logits.clone(), context, 1.0, 0.0, -0.5)
    assert boosted[0] > logits[0] and boosted[2] > logits[2]
    print("[math] repetition / frequency / presence 公式一致 OK")


def check_generate_semantics():
    # prompt "a" -> id 0；b(id1)=5，c(id2)=4，其余 -4
    base = [-4.0, 5.0, 4.0] + [-4.0] * 5
    generator = TextGenerator(
        _StaticModel(base), _CharTokenizer(), "cpu", padding_side="none")

    kwargs = dict(gen_seq_len=4, temperature=0, top_k=None, top_p=None,
                  frequency_penalty=0.0, print_out=False)
    plain = generator.generate("a", repetition_penalty=1.0,
                               presence_penalty=0.0, **kwargs)
    by_rep = generator.generate("a", repetition_penalty=2.0,
                                presence_penalty=0.0, **kwargs)
    by_pres = generator.generate("a", repetition_penalty=1.0,
                                 presence_penalty=3.0, **kwargs)
    assert plain == "abbbb", plain
    assert by_rep == "abcbb", by_rep
    assert by_pres == "abcbb", by_pres
    print(f"[gen] 无惩罚={plain}  repetition={by_rep}  presence={by_pres} OK")

    # 采样路径（temperature/top_k/top_p 都生效）不应产出 NaN 或空串
    torch.manual_seed(0)
    sampled = generator.generate(
        "a", gen_seq_len=4, temperature=0.7, top_k=2, top_p=0.5,
        repetition_penalty=1.1, frequency_penalty=0.5, presence_penalty=0.5,
        print_out=False)
    assert len(sampled) == 5 and set(sampled[1:]) <= {"b", "c"}, sampled
    print(f"[gen] 采样链 temperature->top_k->top_p OK: {sampled}")

    for bad in (
        dict(temperature=-1.0), dict(top_p=1.2), dict(top_k=0),
        dict(repetition_penalty=0.0), dict(presence_penalty=float("nan")),
    ):
        try:
            generator.generate("a", gen_seq_len=1, print_out=False, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法参数未被拒绝: {bad}")
    print("[gen] 参数校验 OK")


def check_real():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_path = ROOT / "model/config_flash_261201_sftv3.json"
    weight_path = ROOT / "model/model_dense_flash_ca8conv4_261201_sftv3.pth"
    tok_path = ROOT / "tokenizer/bbpe_tokenizer_7k_261201_900M.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    args = MyLMArgs(**{k: v for k, v in cfg.items()
                       if k in MyLMArgs.__dataclass_fields__})
    tokenizer = Tokenizer.from_file(str(tok_path))

    model = MyLM(args).to(device)
    raw = torch.load(weight_path, map_location=device, weights_only=False)
    state = raw["model_state_dict"] if "model_state_dict" in raw else raw
    stripped = {}
    for key, value in state.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        stripped[key] = value
    state = stripped
    for key in [k for k in state if k.endswith("attn.cos_cached")
                or k.endswith("attn.sin_cached")]:
        del state[key]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[real] device={device} missing={len(missing)} unexpected={len(unexpected)}")

    generator = TextGenerator(model, tokenizer, device, padding_side="none")
    out = generator.generate(
        "你好", gen_seq_len=12, temperature=0.8, top_k=20, top_p=0.95,
        repetition_penalty=1.0, presence_penalty=1.5,  # frequency 默认 0
        print_out=False)
    assert isinstance(out, str) and out
    print(f"[real] 真实生成冒烟 OK: {out[:120]!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="附带真实权重生成冒烟")
    parsed = parser.parse_args()
    check_penalty_math()
    check_generate_semantics()
    if parsed.real:
        check_real()
    print("全部通过")


if __name__ == "__main__":
    main()
