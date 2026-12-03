# ChatML v2 迁移说明（代码已改完，未启动任何重训）

## 核心改动

把「转义」从 **tokenizer 层** 移回 **存储层**：

| 层 | v1（旧） | v2（新） |
|---|---|---|
| 存储文件 | 样本内换行写成字面 `\n`（2 字符） | 同样用字面 `\n`，**但字面反斜杠也转义成 `\\`**，可逆 |
| tokenizer 输入 | 直接喂字面 `\n`（2 token） | 读取时还原成真实换行，换行是独立 1 token `Ċ` |
| tokenizer 词表 | 无 `Ċ`，真实换行 → `<|unk|>` → 解码空串 | ByteLevel 全 256 字节表，任意文本无损往返 |
| 预训练语料 | 每行 `strip("\n")`，模型从未见过换行 | 每行保留结尾换行，模型在预训练阶段就学到段落边界 |
| ChatML 提示 | 用字面 `\n` 拼 | 用真实换行拼 |
| 停止符 | 29.7% 样本头部截断后无 `<|im_end|>` | 恢复原有 `LONG_MODE=truncate/drop` 开关：truncate 走原实现（回合边界截断 / 头部截断），drop 直接丢弃 |
| 数据长度上限 | `MAX_TOKENS=768`，每条白丢一个监督位 | `MAX_TOKENS=769 = seq_max_len+1`，样本刚好装满 768 长度模型 |
| 读取行尾 | `raw.strip()` 会吃掉内容尾部空格，改变 BPE 合并使 769→770 | 只 `rstrip("\r\n")` 去掉行分隔符，保留内容空格 |

## 改了哪些文件

新增：
- `chatml_format.py`：无依赖的 `escape_text` / `unescape_text` / `format_chatml` / `parse_chatml`
- `experiments/chatml_format_v2_check.py`：纯逻辑校验（内存给旧 tokenizer 加 `Ċ` 模拟新词表，**不训练、不落盘**）

核心管线：
- `train_tokenizer.py`：**BBPE=True 分支**（标准 HF BpeTrainer 实现），保留换行 + 全字节表 + 保存前往返自检
- `train_tokenizer_custom.py`：**自写 BPE 训练器**，两条分支都已修好（见下），输出路径改为与 `train_tokenizer.py` 同一个文件
- `generate_dataset_v3.py`：保留换行、tokenizer 换行能力检查
- `generate_dataset_sft.py`：读写转义、token 计数改在真实文本上（`truncate`/`drop` 开关保持原实现）
- `dataset.py SFTTextDataset`：读取时 unescape、真实换行锚点、删掉 `_skip_msg_sep` 的逐 token decode 补丁、tokenizer 换行硬检查、超长样本警告
- `continue_training_sft.py`：新 tokenizer 路径、真实换行提示、词表不一致时硬报错、注释订正
- `pre_train.py` / `arch_test.py`：tokenizer 路径

数据与推理：
- `data_process/extract_zh_sft.py`、`extract_zh_step_sft.py`、`generate_synthetic_data.py`、`范文集_script.py`、`extracting_json.py`：改用 `escape_text`（补反斜杠转义）
- `tools/model_tools/run_model_for_chat.py`、`run_model_for_state.py`、`find_similar_words.py`：真实换行、新 tokenizer 路径

## `train_tokenizer_custom.py` 的两条分支

原文件里 `BBPE=False`，实际训出的 `bpe_tokenizer_7k_260724_xl.json` 是坏的：
`BertPreTokenizer` 直接吞掉换行（`encode("\n") -> []`），而且没有 decoder
（`decode(["你","好"]) -> "你 好"`）。改成：

| 分支 | 归一化 / 预分词 | decoder | 换行 token |
|---|---|---|---|
| `BBPE=True` | NFC + Split(Regex) + ByteLevel | ByteLevel | `Ċ`（全 256 字节表） |
| `BBPE=False` | NFKD + Split(Regex) | BPEDecoder | 字面 `\n`（在 initial_alphabet 中） |

两条分支共同改动：
- 语料读取 `line.strip()` → `line.rstrip("\r\n") + "\n"`（保留换行）
- `BBPE=True` 的 `initial_alphabet` 从空集改为 `ByteLevel.alphabet()`（256 字节）
- `OUTPUT_PATH` 改为 `tokenizer/bbpe_tokenizer_7k_261201_900M.json`，两条路径产物可互换
- 新增 `validate_tokenizer()`，保存后强制自检，失败抛错

验证脚本：`experiments/custom_tokenizer_both_branches_check.py`（极小语料，不启动正式训练），
日志 `experiments/results/custom_tokenizer_both_branches_check.log`：
两条分支均 `[OK] 换行 -> ['Ċ'] / ['\n']`，`'你\n好'`、代码文本、ChatML 前缀全部无损往返。

下游所有换行检查都是 `tokenizer.encode("\n").ids` 驱动的（不是硬编码 `Ċ` 的 id），
所以两分支产物都能直接用，无需改配置。

## 重新训练的正确顺序

1. `uv run python train_tokenizer.py`
   → `tokenizer/bbpe_tokenizer_7k_261201_900M.json`（约 7160 词表，含 `Ċ`/`č`）

2. `uv run python generate_dataset_v3.py`
   → `data/large_data384v2.npy`（含真实换行 token）

3. 重训 pretrain：`$env:PYTHONUTF8='1'; uv run python pre_train.py`
   → 新权重（vocab 自动注入），更新 `model/config_*.json` 与权重文件名

4. 把 `data_process/` 产出的 SFT 源文件用新版脚本重新生成（如需），
   然后 `uv run python generate_dataset_sft.py`
   → `data/data_sft_synth_mix_768v2.txt`（按 `LONG_MODE` 决定截断或丢弃）

5. 把 `continue_training_sft.py` 的 `train_from` 改成第 3 步的新 pretrain 权重，再跑 SFT
   → 如果忘了改，`SFTTrainer.load_checkpoint` 会直接报「词表不一致」，不会再静默随机初始化

6. 更新 `tools/model_tools/run_model_for_chat.py` / `run_model_for_state.py` 里的
   `config_dir` 和权重路径，指向新模型

## 验证（不需要训练）

```powershell
$env:PYTHONUTF8='1'
uv run python -m py_compile chatml_format.py train_tokenizer.py generate_dataset_v3.py `
  generate_dataset_sft.py dataset.py continue_training_sft.py pre_train.py arch_test.py `
  tools/model_tools/run_model_for_chat.py tools/model_tools/run_model_for_state.py `
  data_process/extract_zh_sft.py data_process/extract_zh_step_sft.py `
  data_process/generate_synthetic_data.py "data_process/范文集_script.py" `
  data_process/extracting_json.py
uv run python experiments/chatml_format_v2_check.py
```

已验证结果见 `experiments/results/chatml_format_v2_check.log`：
- 转义往返（换行 / 字面反斜杠 / CRLF / emoji）全 OK
- ChatML 拼装/解析还原 OK
- `encode('\n')` → 单 token `Ċ`，decode 还原 OK
- `SFTTextDataset` 抽检 2/2 命中 assistant 正文，回答内换行计入 loss，
  `<|im_end|>` mask = 1

## 注意

- 本迁移的代码改动与 tokenizer/数据/预训练产物的实际执行是分开提交的：
  `tokenizer/bbpe_tokenizer_7k_261201_900M.json`、`data/large_data384v2.npy`、
  `data/data_sft_synth_mix_768v2.txt`、`model/model_dense_flash_ca8conv4_261201.pth`
  均已在本机生成，但数据与权重被 gitignore，不在版本库内。
- `pyproject.toml` / `uv.lock` 的改动（torch 2.13+cu132 → 2.15+cu134）是本次任务之前就存在的，未触碰。
- `AGENTS.md` 里关于 tokenizer 文件名 / 词表大小的描述需要在重训完成后手动更新。
- 旧模型/旧 tokenizer 文件都保留着，没有删除；新 tokenizer 用新文件名，可随时对比。
  （`tokenizer/bpe_tokenizer_7k_260724_xl.json` 曾被一次误跑的 `train_tokenizer_custom.py`
  覆盖，已还原为版本库内容——它是无引用的字符级分词器，不参与任何管线。）
