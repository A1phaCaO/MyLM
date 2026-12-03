# SFT「外推效果不好」诊断报告

> **复现说明（ChatML v2 迁移后）**：本报告的数字全部来自迁移**前**的旧 tokenizer
> （`bbpe_tokenizer_7k_260723_xl.json`，无换行 token）与旧数据
> （`data_sft_synthetic_mix768.txt`）。迁移后 `SFTTextDataset` 会在构造期硬性拒绝
> 无换行 token 的 tokenizer，因此下面依赖 `SFTTextDataset` 的复现命令
> （`sft_position_loss.py`、`sft_probe_infer.py`）需先切回旧 tokenizer/旧数据，
> 或按新数据重跑；纯文本审计脚本可直接运行。

日期：2026-11-30
产物脚本：`experiments/sft_data_audit.py`、`sft_source_audit.py`、`sft_style_audit.py`、
`sft_truncation_audit.py`、`sft_trunc_weight.py`、`sft_probe_infer.py`、
`sft_position_loss.py`、`sft_gen_quality.py`、`sft_unk_probe.py`、`sft_tb_dump.py`、
`pretrain_tb_dump.py`
日志：`experiments/results/*.log`

---

## 0. 结论先说

不是「SFT 把预训练模型练坏了」。实测 SFT 后在预训练分布上的 loss 只涨了 **+0.081**，
灾难性遗忘很轻；SFT 的 train/val loss 也几乎重合（2.4651 / 2.4617），没有过拟合。

真正的问题是三条叠在一起：

1. **基座本身太弱，SFT 学不到知识只能学文风。**
   预训练 56k 步时 val loss 2.92、top1 44.7%、ppl 18.6，曲线还在下降。
   34.4M 参数 + 7160 词表，模型没有「中国首都是北京」这类事实。
   SFT 只能教它「回答长什么样」，教不了「回答什么」。所以输出是
   「结构完美、内容瞎编」——`中国的首都是"东南亚"` 就是这么来的。

2. **SFT 数据是单一合成文风，且 60% 的训练 token 来自「没有结束符」的截断样本。**
   模型学到的是模板（`以下几个 / 关键在于 / 主要体现在`）和「无限往下列」，
   不是「答完就停」。

3. **tokenizer 里根本没有换行 token**，全链路靠字面 `\n` 冒充换行。
   真实换行输入会被编码成 `<|unk|>` 并静默消失，生成结果里也只有字面 `\n`。

---

## 1. 数字证据

### 1.1 灾难性遗忘 / 过拟合：都不是主因

在 384 位置截断后对比（保证两模型可比，pretrain RoPE 只到 384）：

| 模型 | SFT 训练分布内 | SFT 验证集 | chunk99（未参与混合） | 预训练分布 |
|---|---|---|---|---|
| pretrain | 3.3705 | 3.3611 | 3.6149 | 2.8998 |
| sft | 2.4651 | 2.4617 | 3.0305 | 2.9809 |
| Δ | **-0.905** | **-0.899** | -0.584 | **+0.081** |

- 预训练分布 loss 只涨 0.08 → **遗忘可忽略**。
- train ≈ val → **没过拟合**。
- 但域内 2.47 与 chunk99 3.03 差 **0.56 nat** → 模型学到的是「这一批合成数据的分布」，
  不是可迁移能力。

### 1.2 长度外推（384 → 768）

SFT 模型在 SFT val 上按位置分桶的 token 加权 CE：

| 位置 | 0-128 | 128-256 | 256-384 | 384-512 | 512-640 | 640-768 |
|---|---|---|---|---|---|---|
| SFT | 2.2396 | 2.5351 | 2.6915 | 2.6669 | 2.6696 | **2.7372** |

跨过 384 后没有断崖，说明「在 768 内」是能用的；但整条曲线单调上升，
说明 RoPE 没有做过长度扩展（base 未调、无继续预训练），
**超过 768 会继续恶化**，这才是「外推」真正的天花板。

### 1.3 停止符

- `<|im_end|>` 的 loss = 0.8331，目标位置平均 P(im_end) = 0.856（中位数 0.996）。
- 只有 **66.1%** 的 val 样本「最后一个被监督 token 是 `<|im_end|>`」。

模型学会了「该停的时候停」，但训练数据里大量样本根本没有「停」这个示范。

---

## 2. 数据问题（按严重度排序）

### 2.1 【严重】29.66% 的样本、59.77% 的训练 token 没有 `<|im_end|>`

`generate_dataset_sft.py` 的 `truncate_line()` 在**单轮对话**（user + 超长 assistant）
时会走到兜底分支 `head`：

```python
if prefix and prefix[-1].startswith("<|im_start|>assistant"):  # 不满足
    ...
return [(tokenizer.decode(enc.ids[:MAX_TOKENS], ...), "head")]
```

头部截断只保留前 768 token，**不会补 `<|im_end|>`**。

实测（`sft_trunc_weight.py`）：

```
闭合样本    12154 (70.34%)  token 2,648,898 (40.23%)
未闭合样本   5125 (29.66%)  token 3,935,973 (59.77%)
  其中仍保留 user 提示: 5125 (100.0%)
  其中多轮: 0
```

未闭合样本长度 p50 = 768（全部顶格）。也就是说：
**超过一半的监督 token 在教模型「话说一半就没了，不用收尾」。**

这直接解释了生成时的两种症状：
- 停不下来（`用Python写一个快速排序函数` → 200 token 还在「步骤13：创建列表表…」）；
- 停下来了也是硬切（`如何提高睡眠质量` 第 10 条断在「持续练习有助于巩固」）。

**修法**：这一版先保留原有的 `LONG_MODE="truncate"/"drop"` 开关不变（truncate 走原实现：多轮在 assistant 回合边界截断、单轮回退头部截断；drop 直接丢弃）。补 `<|im_end|>` 会教「半句就停」，不补会教「永远不停」，两种都需要后续靠数据配比解决。

### 2.2 【严重】数据是单一合成文风，覆盖极窄

`sft_style_audit.py`：

- 回答 62.5% 含 `**加粗**`，62.9% 含字面 `\n` 列表，73.0% 含 `\n\n` 分段；
- 最高频 4-gram：`以下几个`(1583)、`关键在于`(1557)、`人工智能`(1331)、
  `传统文化`(1292)、`主要体现在`(1198)、`以下是一`(1175)；
- 问题开头 36.3% 是「如何/怎么」，`英文/翻译` 只占 0.4%；
- 问题字符长度 p50 = **19 字**（极短），回答 p50 = 244 字；
- 多轮对话只占 1.72%。

来源回溯（`sft_source_audit.py`）：17279 行里 58.2% 直接命中 `synthetic_sft_latest.txt`，
31.5% 是它的截断变体（哈希对不上），3.5%+3.4%+3.3% 来自 chunk96/97/98 ——
**全部来自同一条合成数据管线**。没有真实人类对话、没有代码、没有数学、没有英文。

模型于是把「如何体 + 加粗小标题 + 编号列表」当成了唯一解，
遇到任何问题都套这个壳。

### 2.3 【中】SFT 验证集是同分布 1%，不能证明泛化

`valset_rate=0.01` → 171 条，从同一个 shuffle 过的文件里 `random_split` 出来。
2.46 的 val loss 只说明「在这批合成数据上拟合得好」，与「外推」无关。

### 2.4 【中】139 条样本丢了 user 提示

`_pad_pair` 右 pad 时执行 `ids[-max_len:]`（保留尾部），
而 `generate_dataset_sft.py` 的头部截断再 decode→encode 可能产生 >769 token。
实测 `>769 token` 的样本 100 条、`>=769` 139 条（0.8%）。
这些样本的开头（含 `<|im_start|>user`）被切掉，变成「只有回答没有问题」。

---

## 3. Tokenizer / 换行问题

实测（`sft_unk_probe.py`）：

```
vocab size 7160
'\n'   -> [3] ['<|unk|>']
'\\n'  -> [65, 83] ['\\', 'n']
'Ċ' in vocab: False     'Ġ' in vocab: True
decode([3]) = ''        decode('a' + unk + 'b') = 'ab'
```

- `train_tokenizer.py` 训练前 `line.strip()` 掉了换行，**词表里没有 `Ċ`**。
- 因此**整个 SFT 管线用字面 `\n`（反斜杠 + n）当消息分隔符**。
- 生成结果里段落分隔也是字面 `\n`（实测 body 中 `\n` 计数 5，真实换行 0）。
  在普通聊天 UI 里就是一行长文夹着可见的 `\n`。
- 用户输入真实换行 → `<|unk|>` → `decode` 成空串，**内容静默丢失**。
- 预训练数据里 `<|unk|>` 数量为 **0**（`large_data384v1.npy` 前 500 万 token 抽样），
  说明预训练语料也是逐行 strip 的、从未见过换行。

这是全链路的结构性缺陷，不是某个脚本的 bug。修法二选一：

1. **重训 tokenizer**，保留换行（不要 `strip()`，或用 `keep_newlines`），
   然后重跑 `generate_dataset_v3.py` + `generate_dataset_sft.py` + 预训练。
   代价大但一次解决。
2. **短期**：在推理入口把用户真实换行替换成字面 `\n`，输出再把字面 `\n` 还原成
   真实换行。只治展示，不治模型（模型仍然没有「换行」这个概念，学不到段落结构）。

---

## 4. 代码层面的问题清单

| # | 位置 | 问题 | 严重度 |
|---|---|---|---|
| 1 | `generate_dataset_sft.py:130-131` | 单轮超长走头部截断且不补 `<|im_end|>` → 29.7% 样本 / 59.8% token 无终止符 | 高 |
| 2 | `train_tokenizer.py` | 训练语料 `strip()` 掉换行，词表无 `Ċ`，真实换行变成 `<|unk|>` 并解码为空 | 高 |
| 3 | `generate_dataset_sft.py:13-15` docstring | 声称「SFTTextDataset 读取时全局还原为真实换行」，实际 `self.msg_sep = "\\n"` 并未还原，文档误导 | 中 |
| 4 | `dataset.py:583-611` `_skip_msg_sep` | 分隔符尾字符 `n` 与回答首字符合并时被计入回答，多算 1 token（`'。n'`、`'？n'`） | 低（已知妥协） |
| 5 | `dataset.py:557-558` `_pad_pair` | 右 pad 仍左截断保尾部，139 条 >769 token 样本丢 user 提示 | 低 |
| 6 | `continue_training_sft.py:52` | 注释写 `seq_max_len=768` 但正文说「扩到 512」，pretrain 说 256，实际 384 | 低（文档） |
| 7 | `continue_training_sft.py:61` | `min_learning_rate=2e-5` 注释写「衰减到峰值 LR 的 50%」，实为 10% | 低（文档） |
| 8 | `generate_dataset_sft.py:79` | `FILTER_INVALID=False`，依赖上游干净；当前数据确实 100% 合法开头 | 低 |
| 9 | `continue_training_sft.py:85` | SFT `dropout=0.0`，17k 样本 2 epoch，风格过拟合风险偏高（实测 train≈val，暂未爆） | 低 |
| 10 | `continue_training_sft.py:51` | `val_interval_step=300` → 全程只有 11 个验证点，曲线分辨率低 | 低 |

### 不是 bug 的地方（已核对）

- `SFTTrainer.load_checkpoint` 在裸模型 `_orig_mod` 上按 shape 过滤 RoPE buffer
  （384→768）后重建，实现正确；权重 `163/163` 全部加载，无静默丢键。
- `_build_sft_mask` 抽检 50 条，50 条都覆盖到 assistant 正文，平均 353.8 个监督 token，
  无零监督样本；`<|im_end|>` 被正确计入监督。
- `PreTrainer` 的确定性续训（`shuffle=False` + 固定 seed 排列）在 SFT 下同样生效。
- SFT 数据去重（`DEDUP=True`）后完全重复行只有 1 条，问题唯一率 99.85%。

---

## 5. 建议的修复顺序

**P0（改完就能看到明显改善，成本低）**

1. 修 `truncate_line`：单轮超长改为「保留 user + 回答前缀 + 补 `<|im_end|>`」，
   重新生成 `data_sft_synthetic_mix768.txt`。预计能让「停不下来 / 半句硬切」大幅减少。
2. 推理入口做字面 `\n` ↔ 真实换行的双向替换，至少让输出在 UI 里正常换行。

**P1（决定上限）**

3. 扩 SFT 数据：加入真实对话（`Infinity-Instruct` 等已在本地的文件）、
   代码/数学/英文/翻译/多轮，把「如何体」占比压到 30% 以下。
   目标：域内与 chunk99 的 loss 差距从 0.56 压到 0.2 以内。
4. 补一段「长上下文继续预训练」（256→768，RoPE base 调大或 YaRN），
   再做 SFT，避免 384→768 纯外推。

**P2（结构性）**

5. 重训 tokenizer 保留换行，重跑预训练。这是唯一能真正让模型学会段落结构的路。
6. 提升基座：34.4M / 7160 词表在当前数据量下已经接近能力上限
   （56k 步 val loss 仍以 ~0.0001/step 下降）。想让它「知道事实」，
   要么加参数，要么加高质量预训练 token，SFT 数据再怎么调也补不上。

---

## 6. 复现命令

```powershell
$env:PYTHONUTF8='1'
uv run python experiments/sft_data_audit.py
uv run python experiments/sft_source_audit.py
uv run python experiments/sft_style_audit.py
uv run python experiments/sft_truncation_audit.py
uv run python experiments/sft_trunc_weight.py
uv run python experiments/sft_probe_infer.py
uv run python experiments/sft_position_loss.py   # 已改小 batch，不再爆显存
uv run python experiments/sft_gen_quality.py
uv run python experiments/sft_unk_probe.py
uv run python experiments/sft_tb_dump.py
uv run python experiments/pretrain_tb_dump.py
```
