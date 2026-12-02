import torch
import collections
from utils import DebugTimer
from chatml_format import unescape_text
from tqdm import tqdm
import tokenizers
import json
import sys
import random
import numpy as np
from typing import Optional

# import tracemalloc


class PretrainTextDataset(torch.utils.data.Dataset):
    """
    流式文本数据集，避免将整个数据集加载到内存中
    只存储文件路径和行位置信息，在需要时才读取特定行
    返回格式：(input, output, mask)，其中mask为loss mask，包括pad mask
    """

    def __init__(
        self,
        data_dir: str,
        tokenizer: tokenizers.Tokenizer,
        seq_max_len: int = 192,
        downsample: int = 1,
        batch: bool = None,  # 兼容性参数
        re_tokenize: bool = False,
        padding_side: str = "right",
    ):
        super().__init__()
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.seq_max_len = seq_max_len
        self.re_tokenize = re_tokenize
        self.padding_side = padding_side

        # 构建行索引，只存储行的偏移位置而不是内容
        self.line_offsets = []
        self._build_line_index(downsample)

    def _build_line_index(self, downsample: int):
        """构建行偏移索引，避免加载整个文件"""
        with open(self.data_dir, "rb") as f:
            offset = 0
            line_count = 0
            while True:
                self.line_offsets.append(offset)
                line = f.readline()
                if not line:
                    break

                offset += len(line)
                line_count += 1
            self.line_offsets = random.sample(
                self.line_offsets, k=int(len(self.line_offsets) * downsample)
            )

    def pad_seq(
        self,
        seq: list[int],
        max_len: int,
        truncation=True,
        padding_value=0,
        padding_side="left",
    ):
        """
        对序列进行填充
        Args:
            seq: 序列
            max_len: 最大长度
            padding_value: 填充值
            padding_side: 填充方向
        Returns:
            填充后的序列
        """
        # 截断
        if truncation:
            if padding_side == "right":
                seq = seq[:max_len]
            elif padding_side == "left":
                seq = seq[-max_len:]
            else:
                raise ValueError("padding_side must be 'left' or 'right'")

        # 填充
        if len(seq) < max_len:
            if padding_side == "left":
                seq = [padding_value] * (max_len - len(seq)) + seq
            elif padding_side == "right":
                seq = seq + [padding_value] * (max_len - len(seq))
            else:
                raise ValueError("padding_side must be 'left' or 'right'")

        return seq

    def _create_loss_mask(
        self, padded_seq: list[int], padding_value: int = 0
    ) -> list[int]:
        """
        创建loss mask，用于标识需要计算loss的位置
        Args:
            padded_seq: 填充后的序列
            padding_value: padding的值（通常为0）
        Returns:
            mask: 有效位置为1，padding位置为0
        """
        return [0 if token == padding_value else 1 for token in padded_seq]

    def __len__(self):
        return len(self.line_offsets)

    def __getitem__(self, index):
        """
        根据索引获取数据样本，只在需要时读取特定行
        返回格式：(input, output, mask)
        """
        # 根据索引定位并读取特定行
        with open(self.data_dir, "r", encoding="utf-8") as f:
            f.seek(self.line_offsets[index])
            line = f.readline().strip()

        # 进行tokenization
        if self.re_tokenize:
            # 如果需要重新分词，直接使用原始字符串
            raw = self.tokenizer.encode(line).ids
        else:
            # 如果使用预分词数据，需要先将字符串分割成列表
            raw = self.tokenizer.encode(line.split(" "), is_pretokenized=True).ids

        raw = self.pad_seq(
            raw,
            max_len=self.seq_max_len,
            truncation=True,
            padding_value=0,
            padding_side=self.padding_side,
        )

        # 将列表转换为tensor
        raw_tensor = torch.tensor(raw, dtype=torch.long)

        inputs = raw_tensor[:-1].contiguous()
        outputs = raw_tensor[1:].contiguous()

        # 生成loss mask（对应output位置）
        mask = self._create_loss_mask(outputs.cpu().tolist())
        mask_tensor = torch.tensor(mask, dtype=torch.float32)

        return (inputs, outputs, mask_tensor)


class PretrainTokenIDDataset(torch.utils.data.Dataset):
    """
    二进制 token ID 数据集（配合 generate_dataset_v3.py 产物）。
    直接从 .npy (2D uint16, shape=(N, SENTENCE_MAXLEN)) 加载，mmap 流式访问。
    无需 tokenizer，__getitem__ 不做任何编码。
    返回格式：(input, output, mask)，mask 基于 pad_value=0。

    约定：存储长度 = seq_max_len + 1（因 __getitem__ 做 [:-1]/[1:] 切片）。
    若存储长度 > seq_max_len + 1，truncate；若 < seq_max_len + 1，pad。
    推荐：生成时 SENTENCE_MAXLEN = 训练 seq_max_len + 1，loader 无需 pad。
    """

    def __init__(
        self,
        data_dir: str,
        seq_max_len: int = 192,
        downsample: int = 1,
        padding_side: str = "right",
        pad_value: int = 0,
        dtype=np.uint16,
        shuffle_seed: Optional[int] = None,
        eos_value: int = 0,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.seq_max_len = seq_max_len
        self.padding_side = padding_side
        self.pad_value = pad_value
        self.dtype = dtype
        # EOS 与 pad 同为 id 0 时，按 token 值生成的 mask 会把所有 EOS 一起清零，
        # 模型永远学不会"停"，因此需要按位置区分末尾 EOS 与对齐 pad（见 _create_mask_from_ids）
        self.eos_value = eos_value
        # mmap 流式加载：不会一次性把整个文件读进内存
        self.data = np.load(data_dir, mmap_mode="r")
        self.n_samples = self.data.shape[0]
        self.storage_len = self.data.shape[1]   # SENTENCE_MAXLEN，通常 = seq_max_len + 1
        # 下采样：随机抽取索引（与 PretrainTextDataset 行为对齐）
        if downsample != 1:
            k = int(self.n_samples * downsample)
            self.indices = random.sample(range(self.n_samples), k)
        else:
            self.indices = list(range(self.n_samples))
        # 固定种子 shuffle：perm 由种子完全决定，跨进程可复现，
        # 断点续训时只需按已消费位置继续（配合 DataLoader shuffle=False），
        # 不会再像 RandomSampler 那样生成全新排列导致已训数据重复。
        self.perm = None
        self.shuffle_seed = shuffle_seed
        if shuffle_seed is not None:
            self.set_permute_seed(shuffle_seed)

    def set_permute_seed(self, seed: int):
        """重设 shuffle 种子（每个 epoch 换一个新种子即可得到不同排列）。
        用独立 RandomState，不消耗训练全局 RNG。
        """
        self.shuffle_seed = seed
        rng = np.random.RandomState(int(seed))
        self.perm = rng.permutation(self.n_samples).astype(np.int64)
        return self

    def __getstate__(self):
        """序列化时丢弃 memmap：numpy 2.x 的 memmap 已无自定义 __reduce__，
        pickle 会把整个文件内容拷成 bytes（730MB 级），经 Windows spawn 管道
        传输会触发 OSError: [Errno 22]。其余属性（indices/perm 等）照常序列化。
        """
        state = self.__dict__.copy()
        state.pop("data", None)
        return state

    def __setstate__(self, state):
        """反序列化时按 data_dir 重新打开 memmap（mmap 惰性映射，开销可忽略）。"""
        self.__dict__.update(state)
        self.data = np.load(self.data_dir, mmap_mode="r")

    def pad_seq(
        self,
        seq: np.ndarray,
        max_len: int,
        padding_value: int = 0,
        padding_side: str = "right",
    ) -> np.ndarray:
        """对序列进行截断+填充（与 PretrainTextDataset.pad_seq 逻辑一致）"""
        if padding_side == "right":
            seq = seq[:max_len]
            if len(seq) < max_len:
                seq = np.concatenate(
                    [seq, np.full(max_len - len(seq), padding_value, dtype=seq.dtype)]
                )
        elif padding_side == "left":
            seq = seq[-max_len:]
            if len(seq) < max_len:
                seq = np.concatenate(
                    [np.full(max_len - len(seq), padding_value, dtype=seq.dtype), seq]
                )
        else:
            raise ValueError("padding_side must be 'left' or 'right'")
        return seq

    def _create_mask_from_ids(self, raw_ids) -> list[int]:
        """按 id 序列生成 mask，长度 = len(raw_ids)；mask[i] = 「预测 raw[i+1] 是否计 loss」。

        EOS 与 pad 同为 id 0 时，纯按值判定会把段落结束符一起清零（模型学不会"停"），
        因此按位置补回监督：
        - 找最后一个非 pad 位置 last（pad_seq 用右填充，有效区段从 0 开始）
        - 若 raw[last] 就是正文末尾、紧跟其后的 raw[last+1] 是 EOS，则 mask[last] = 1
          （这正是「正文后首个 EOS」，旧实现里它会被当成 pad 清零）
        - 若末尾 token 本身是 EOS（它没有下一个预测位），无从补，保持原样
        - 左填充（旧兼容路径）不满足上述前提，退回纯按值判定
        __getitem__ 取本函数返回值的 [:-1]（末位没有预测目标），与 outputs 等长。
        """
        n = len(raw_ids)
        mask = self._create_loss_mask(raw_ids, padding_value=self.pad_value)
        if not n or self.padding_side != "right":
            return mask
        last = n - 1
        while last >= 0 and int(raw_ids[last]) == int(self.pad_value):
            last -= 1
        if last >= 0 and last + 1 < n and int(raw_ids[last + 1]) == int(self.eos_value):
            mask[last] = 1
        mask[-1] = 0
        return mask

    def _create_loss_mask(self, padded_seq, padding_value: int = 0) -> list[int]:
        """生成 loss mask：有效位置为 1，padding 位置为 0。

        只按 token 值判定：EOS 与 pad 同值（都用 id 0）时结束符也会被清零，
        因此「末尾 EOS 计入监督」的位置修正由 _create_mask_from_ids 完成。
        """
        return [0 if int(t) == padding_value else 1 for t in padded_seq]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        """
        根据索引获取数据样本，只在需要时读取对应行（mmap）
        返回格式：(input, output, mask)
        """
        # 从 mmap 拷出一行（转为本机 dtype）
        src = self.indices[index]
        if self.perm is not None:
            src = int(self.perm[src])
        row = np.array(self.data[src], dtype=self.dtype)
        # 截断/填充到 seq_max_len + 1（因为后续 [:-1]/[1:] 切片会少 1）
        target_len = self.seq_max_len + 1
        raw = self.pad_seq(
            row,
            max_len=target_len,
            padding_value=self.pad_value,
            padding_side=self.padding_side,
        )
        raw_tensor = torch.tensor(raw, dtype=torch.long)

        inputs = raw_tensor[:-1].contiguous()   # length = seq_max_len
        outputs = raw_tensor[1:].contiguous()    # length = seq_max_len

        # 生成 loss mask（对应 output 位置，mask[i] 预测 raw[i+1]）：
        # 统一由 _create_mask_from_ids 产出，避免两处口径不一致。
        # 该函数返回长度 = len(raw) = seq_max_len+1，末位无对应目标（函数内已置 0），
        # 必须切掉才能与 inputs/outputs 的 seq_max_len 对齐，否则训练时 shape 不匹配。
        mask = self._create_mask_from_ids(raw_tensor.tolist())[:-1]
        mask_tensor = torch.tensor(mask, dtype=torch.float32)

        return (inputs, outputs, mask_tensor)


class SFTTextDataset(torch.utils.data.Dataset):
    """
    SFT（指令微调）数据集：基于 PretrainTextDataset 流式索引改造，
    接口对齐 PretrainTokenIDDataset（返回 inputs/outputs/mask 三元组）。

    数据格式（一行一个样本，样本内转义）
    ------------------------------------
    - 文件里样本内部换行写成字面 ``\\n``（反斜杠+n），字面反斜杠写成 ``\\\\``
    - 读取时由 ``chatml_format.unescape_text`` 还原成**真实字符**再 tokenize
    - 存储转义只是为了让「一行一个样本」的行偏移索引成立，与模型语义无关
    - ``_build_sample_index`` 严格按行切分，不再跨行合并（旧状态机会把以 user
      结尾的残缺行并进下一行，拼出上千 token 的样本）

    样本切分规则：上个 assistant 回合以 <|im_end|> 闭合后，出现 <|im_start|> 即
    开始新样本。注意：文本流没有对话边界标记，消息级换行的多轮对话会在第一个
    assistant 回答后拆成多个单轮样本（对 SFT 训练无害，每个片段仍是完整对话）；
    单行完整对话不受影响，整行作为一个样本。

    集成 SFT loss mask 生成（对齐 Qwen 最新版 ChatML 语义）：
    - assistant 回答正文 = 1（计 loss）
    - 回答末尾 <|im_end|> = 1：模型必须学会生成它才会停
    - <|im_start|> / 角色词 / 分隔符 = 0：格式化前缀不是训练目标
    - user/system 内容、pad = 0
    - pad 复用 <|endoftext|>（id=0，对齐 Qwen 的 pad_token；tokenizer 里的
      <|pad|>(id=2) 是保留字段，不用于训练）；SFT 数据不含 <|endoftext|>，
      因此该兜底不影响 <|im_end|> 的监督
    - 固定种子 shuffle：续训按已消费位置继续，数据不重复

    注意：tokenizer 以路径传入并在内部独立加载，避免训练时
    TextGenerator 修改同一实例 padding/truncation 配置导致编码异常。
    """

    def __init__(
        self,
        data_dir: str,
        tokenizer_path: str,
        seq_max_len: int = 256,
        downsample: float = 1.0,
        padding_side: str = "right",
        pad_value: int = 0,
        shuffle_seed: Optional[int] = None,
        # 真实换行（0x0A）作为消息分隔符：tokenizer 必须是「保留换行」重训版本，
        # 换行编码为独立 token Ċ。存储层的字面 \n 在 __getitem__ 里已还原。
        assistant_prefix: str = "<|im_start|>assistant\n",
        mark_special_tokens: bool = True,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.tokenizer = tokenizers.Tokenizer.from_file(tokenizer_path)
        self.seq_max_len = seq_max_len
        self.padding_side = padding_side
        self.pad_value = pad_value
        self.mark_special_tokens = mark_special_tokens
        self._trunc_warned = False

        # 换行能力检查：旧 tokenizer 没有 Ċ，真实换行会退化成 <|unk|>（解码为空），
        # 导致 assistant 前缀匹配失败、mask 全 0 且 loss 照降——必须在构建期拦下。
        nl_ids = self.tokenizer.encode("\n").ids
        unk_id = self.tokenizer.token_to_id("<|unk|>")
        if len(nl_ids) != 1 or nl_ids[0] == unk_id:
            raise RuntimeError(
                f"tokenizer 不支持真实换行：encode('\\n')={nl_ids} "
                f"{self.tokenizer.encode(chr(10)).tokens}。\n"
                f"请用 train_tokenizer.py 重训一个保留换行的 tokenizer，"
                f"并把 TrainingConfig.tokenizer_dir 指向它。"
            )
        self.nl_ids = np.asarray(nl_ids, dtype=np.int64)

        # 预计算特殊 token id 序列（mask 生成时做子序列匹配）
        self.im_start_ids = np.asarray(
            self.tokenizer.encode("<|im_start|>").ids, dtype=np.int64)
        self.im_end_ids = np.asarray(
            self.tokenizer.encode("<|im_end|>").ids, dtype=np.int64)
        # 消息分隔符 = 真实换行（tokenizer 的 Split 预分词器把 [\r\n]+ 隔离，
        # 因此换行必然是独立 token，前缀匹配不会跨 token 合并）
        self.msg_sep = "\n"
        _head = (assistant_prefix[:-len(self.msg_sep)]
                 if assistant_prefix.endswith(self.msg_sep) else assistant_prefix)
        self._prefix_has_sep = _head != assistant_prefix
        self.assistant_head_ids = np.asarray(
            self.tokenizer.encode(_head).ids, dtype=np.int64)
        self.assistant_prefix_ids = np.asarray(
            self.tokenizer.encode(assistant_prefix).ids, dtype=np.int64)

        # 构建样本索引（chatml 结构感知，只存字节偏移不读内容）
        self.samples = []
        self._build_sample_index(downsample)
        self.indices = list(range(len(self.samples)))
        # 固定种子 shuffle（与 PretrainTokenIDDataset 相同机制）
        self.perm = None
        self.shuffle_seed = None
        if shuffle_seed is not None:
            self.set_permute_seed(shuffle_seed)

    def _build_sample_index(self, downsample: float):
        """按行切分样本：新存储格式约定「一行 = 一条完整对话」。

        downsample 语义（对齐 generate_dataset_v3）：
        - (0, 1): 降采样，随机抽取该百分比的行
        - 1     : 不采样，全量
        - > 1   : 重复（repeat）int(downsample) 次

        旧实现用 ChatML 状态机跨行合并：只有「上一行最后一个角色是 assistant」
        才切新样本。数据里存在以 user 结尾的残缺行，会被并入下一行，拼出
        上千 token 的样本（实测 132 条，最长 2082 token），训练端左截断后
        丢掉 user 提示。现在存储格式已明确一行一样本，这里只按行偏移切分。
        只存字节偏移，不读内容。
        """
        samples = []
        # 二进制模式：字节偏移跨 open 安全（文本模式 tell/seek 是代理值,重开文件会错位）
        with open(self.data_dir, "rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    samples.append((pos, f.tell()))

        if downsample < 1:
            samples = random.sample(samples, max(1, int(len(samples) * downsample)))
        elif downsample > 1:
            samples = samples * int(downsample)
        self.samples = samples

        # ---- 静默失效保护：确认数据格式与 SFT mask 约定一致 ----
        # SFT mask 依赖「助手前缀 + 换行 token」定位回答正文。若数据/分词器不匹配
        # （例如存储层没还原转义、或 tokenizer 缺换行 token），前缀永远匹配不上 →
        # 每个样本回答正文 mask 全 0 → 模型只训到结构特殊 token（灾难性且静默）。
        # 构建期即拦下，避免 loss 照降、人看不出。
        prefix = self.assistant_prefix_ids
        if prefix is None or len(prefix) == 0:
            raise ValueError(
                "assistant_prefix 编码为空，无法生成 SFT mask；"
                "请检查 tokenizer 是否注册了 <|im_start|> 等特殊 token"
            )
        im_start_id = self.tokenizer.token_to_id("<|im_start|>")
        if im_start_id is None or int(im_start_id) not in prefix.tolist():
            raise ValueError(
                "assistant_prefix 未包含 <|im_start|> token，请检查 tokenizer 配置"
            )
        K = min(50, len(self.samples))
        if K == 0:
            raise ValueError("数据集为空（0 个样本），请检查数据文件与切分规则")
        hit = 0
        sup_tokens = 0
        for si in range(K):
            s, e = self.samples[si]
            with open(self.data_dir, "rb") as f:
                f.seek(s)
                txt = unescape_text(
                    f.read(e - s).decode("utf-8", errors="ignore").rstrip("\r\n"))
            ids = np.asarray(self.tokenizer.encode(txt).ids, dtype=np.int64)
            # 用训练实际使用的定位逻辑自检（而不是完整 prefix 匹配），
            # 保证「抽检通过」== 「回答正文真的有 loss」
            spans = self._find_answer_spans(ids)
            if len(spans) > 0:
                hit += 1
                sup_tokens += sum(b - a for a, b in spans)
        if hit == 0:
            raise RuntimeError(
                f"SFT mask 自检失败：抽检 {K} 个样本中 0 个能匹配到 assistant 前缀 "
                f"{prefix.tolist()}。\n"
                f"请检查：1) {self.data_dir} 是否用 chatml_format 转义存储；"
                f"2) tokenizer 是否为保留换行的重训版本（换行必须是独立 token）。"
            )
        if hit < K:
            print(
                f"[SFT 警告] 抽检 {K} 个样本仅 {hit} 个命中 assistant 前缀，"
                f"其余可能无 assistant 回合或格式不规整。"
            )
        if hit > 0:
            print(
                f"[SFT 自检] 抽检 {K} 个样本，{hit} 个含 assistant 回答正文，"
                f"平均每样本 {sup_tokens / max(1, hit):.1f} 个 token 计入 loss。"
            )

    def set_permute_seed(self, seed: int):
        """重设 shuffle 种子（每个 epoch 换新种子得到不同排列）。
        用独立 RandomState，不消耗训练全局 RNG。
        """
        self.shuffle_seed = seed
        rng = np.random.RandomState(int(seed))
        self.perm = rng.permutation(len(self.indices)).astype(np.int64)
        return self

    def pad_seq(
        self,
        seq: np.ndarray,
        max_len: int,
        padding_value: int = 0,
        padding_side: str = "right",
    ) -> np.ndarray:
        """截断+填充（与 PretrainTokenIDDataset.pad_seq 逻辑一致）"""
        if padding_side == "right":
            seq = seq[:max_len]
            if len(seq) < max_len:
                seq = np.concatenate(
                    [seq, np.full(max_len - len(seq), padding_value,
                                  dtype=seq.dtype)])
        elif padding_side == "left":
            seq = seq[-max_len:]
            if len(seq) < max_len:
                seq = np.concatenate(
                    [np.full(max_len - len(seq), padding_value,
                             dtype=seq.dtype), seq])
        else:
            raise ValueError("padding_side must be 'left' or 'right'")
        return seq

    def _pad_pair(
        self,
        ids: np.ndarray,
        mask: np.ndarray,
    ):
        """ids 与其 loss mask 同步截断+填充（长度=seq_max_len+1，后续 [:-1]/[1:] 切片少 1）。
        mask 先于截断生成，保证保留尾部（assistant 回答）时 loss 标记不丢失。

        SFT 截断策略：无论 pad 方向，始终左截断（保留尾部 = assistant 回答）。
          - right pad：左截断 + 右填充 → pad 在尾部，causal mask 天然隔离，
            不再依赖 seq_mask 的零假设（attn_bias 可学习偏置会破坏该假设）。
          - left  pad：左截断 + 左填充（旧行为，保留兼容）。
        """
        max_len = self.seq_max_len + 1
        pad_v = self.pad_value
        if self.padding_side == "right":
            # 左截断：保留尾部（assistant 回答）；右填充：pad 加在尾部
            ids = ids[-max_len:]
            mask = mask[-max_len:]
            if len(ids) < max_len:
                n = max_len - len(ids)
                ids = np.concatenate([ids, np.full(n, pad_v, dtype=ids.dtype)])
                mask = np.concatenate([mask, np.zeros(n, dtype=mask.dtype)])
        elif self.padding_side == "left":
            ids = ids[-max_len:]
            mask = mask[-max_len:]
            if len(ids) < max_len:
                n = max_len - len(ids)
                ids = np.concatenate([np.full(n, pad_v, dtype=ids.dtype), ids])
                mask = np.concatenate([np.zeros(n, dtype=mask.dtype), mask])
        else:
            raise ValueError("padding_side must be 'left' or 'right'")
        return ids, mask

    @staticmethod
    def _find_subseq(seq: np.ndarray, sub: np.ndarray) -> np.ndarray:
        """返回 sub 在 seq 中的所有匹配起始位置（np.int64 数组）"""
        n = len(sub)
        if n == 0 or len(seq) < n:
            return np.array([], dtype=np.int64)
        windows = np.lib.stride_tricks.sliding_window_view(seq, n)
        return np.flatnonzero((windows == sub).all(axis=1))

    def _skip_msg_sep(self, seq: np.ndarray, p: int) -> int:
        """从下标 p 起消费消息分隔符（真实换行 token），返回回答首个 token 下标。

        tokenizer 的 Split 预分词器把 [\\r\\n]+ 隔离成独立 pre-token，ByteLevel
        再映射为 Ċ/č，因此换行必然是**独立单 token**，不会与相邻字符合并
        （旧的字面 `\\n` 方案会让分隔符尾字符 'n' 并进回答首字符，实测约 20%
        的回合因此丢失 loss）。这里做精确匹配，匹配不上则返回 p 走兜底。
        """
        m = len(self.nl_ids)
        if m and p + m <= len(seq) and np.array_equal(seq[p:p + m], self.nl_ids):
            return p + m
        return p

    def _find_answer_spans(self, seq: np.ndarray):
        """返回所有 assistant 回合回答正文的 (start, end) 下标区间（end 不含 <|im_end|>）。

        用锚点 <|im_start|>assistant 定位回合，再用 _skip_msg_sep 消费换行 token
        得到正文起点。换行独立成 token 后，锚点也可以直接包含换行，两种写法等价；
        这里保留「锚点 + 精确跳过」的写法，便于未来更换分隔符。
        """
        spans = []
        anchor = self.assistant_head_ids
        n = len(seq)
        if n == 0 or len(anchor) == 0:
            return spans
        for s in self._find_subseq(seq, anchor):
            p = int(s) + len(anchor)
            if self._prefix_has_sep:
                p = self._skip_msg_sep(seq, p)
            # 找该轮最近的 <|im_end|>（只在该轮剩余部分找，避免跨轮）
            ends = self._find_subseq(seq[p:], self.im_end_ids)
            end = n if len(ends) == 0 else int(p + ends[0])
            if end > p:
                spans.append((p, end))
        return spans

    def _build_sft_mask(self, raw_ids: np.ndarray) -> np.ndarray:
        """生成 SFT loss mask（float32，长度=len(raw_ids)，对应 output 位置）：
        - assistant 回答正文（角色标记之后、<|im_end|> 之前）= 1
        - <|im_end|> = 1：模型必须学会生成它才会停
        - <|im_start|> / 角色词 / 分隔符 = 0：对齐 Qwen 最新版 ChatML，
          只有 content 是训练目标，格式化前缀不是
        - user/system 内容、pad = 0
        多轮对话：每个 assistant 段分别处理；
        无 <|im_end|> 时以序列末尾兜底（末尾可能是被截断的回答）。
        """
        n = len(raw_ids)
        mask = np.zeros(n, dtype=np.float32)
        seq = np.asarray(raw_ids, dtype=np.int64)

        # 1) 结束符 <|im_end|> 计入监督
        if self.mark_special_tokens:
            for p in self._find_subseq(seq, self.im_end_ids):
                mask[p:p + len(self.im_end_ids)] = 1.0

        # 2) assistant 回答正文置 1（不覆盖特殊 token 已置 1 的位置，两者区域不重叠）
        for span_start, span_end in self._find_answer_spans(seq):
            mask[span_start:span_end] = 1.0

        # 3) 兜底：pad 区强制 0。pad 复用 <|endoftext|>（id=0，对齐 Qwen 的
        #    pad_token），SFT 数据里不出现该 token，因此不影响 <|im_end|> 的监督
        mask[seq == self.pad_value] = 0.0
        return mask

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        """
        读取样本段 → tokenize → pad(seq_max_len+1) → inputs/outputs + SFT mask
        返回 (inputs, outputs, mask)，接口对齐 PretrainTokenIDDataset。
        """
        src = self.indices[index]
        if self.perm is not None:
            src = int(self.perm[src])
        start, end = self.samples[src]
        # 二进制模式按字节偏移读取（与索引构建一致，跨 open 安全）
        with open(self.data_dir, "rb") as f:
            f.seek(start)
            raw = f.read(end - start).decode("utf-8", errors="ignore")
        # 只去掉存储层的行分隔符 CR/LF，**不要 strip 内容里的首尾空格**：
        # 内容换行在存储层是转义的字面 \n，真实 CR/LF 只可能是文件行分隔符。
        # 旧版 strip() 会吃掉内容尾部空格，改变 BPE 合并结果，token 数可能从
        # 769 涨到 770（实测 19 条），训练端再左截断就会丢掉 user 提示。
        text = unescape_text(raw.rstrip("\r\n"))
        if not text:
            # 空样本兜底：用 assistant 前缀而非 <|endoftext|>（id=0=pad，
            # _build_sft_mask 末尾 mask[seq==pad]=0 会把整个 mask 清零，
            # 导致样本静默零贡献）
            text = "<|im_start|>assistant\n"
        ids = self.tokenizer.encode(text).ids
        if len(ids) > self.seq_max_len + 1 and not self._trunc_warned:
            print(
                f"[SFT 警告] 样本 token 数 {len(ids)} > {self.seq_max_len + 1}，"
                f"将被左截断（会丢掉开头的 user 提示）。"
                f"请检查 generate_dataset_sft.py 的 MAX_TOKENS 是否与 "
                f"seq_max_len={self.seq_max_len} 对齐。"
            )
            self._trunc_warned = True

        # 在完整序列上生成 mask，再与 ids 同步截断+pad：
        # 否则左截断切掉 assistant 前缀后，回答正文会失去 loss 标记
        ids_arr = np.asarray(ids, dtype=np.int64)
        mask_arr = self._build_sft_mask(ids_arr)
        raw, mask_raw = self._pad_pair(ids_arr, mask_arr)
        raw_tensor = torch.tensor(raw, dtype=torch.long)

        inputs = raw_tensor[:-1].contiguous()
        outputs = raw_tensor[1:].contiguous()

        # 在完整 raw 上生成 mask，切片取 outputs 对应位置
        mask = torch.tensor(mask_raw[1:], dtype=torch.float32)
        return (inputs, outputs, mask)


class RuntimeTextDatasetV4(torch.utils.data.Dataset):
    def __init__(
        self,
        data_dir: str,
        tokenizer: tokenizers.Tokenizer,
        seq_max_len: int = 192,
        downsample: int = 1,
        re_tokenize: bool = False,
        batch: bool = None,  # 兼容性参数
        padding_side: str = "right",
    ):
        """初始化模型。

        Args:
            data_dir (str): 数据目录的路径。
            seq_max_len (int): 序列的最大长度。
            vocab_size (int): 词汇表的大小。
            downsample (int): 数据下采样率，控制是否对数据进行下采样。
            batch (bool): 是否使用batch流程，速度提升但无进度条

        Returns:
            None
        """
        super().__init__()
        self.batch_pipeline = batch
        self.tokenizer = tokenizer
        self.padding_side = padding_side
        self.seq_max_len = seq_max_len
        self.load_and_preprocess_data(
            data_dir, downsample
        )  # 加载并预处理数据目录中的数据
        self.re_tokenize = re_tokenize
        print(sys.getsizeof(self.raw_data))

    def pad_seq(
        self,
        seq: list[int],
        max_len: int,
        truncation=True,
        padding_value=0,
        padding_side="left",
    ):
        """
        对序列进行填充
        Args:
            seq: 序列
            max_len: 最大长度
            padding_value: 填充值
            padding_side: 填充方向
        Returns:
            填充后的序列
        """
        # 截断
        if truncation:
            if padding_side == "right":
                seq = seq[:max_len]
            elif padding_side == "left":
                seq = seq[-max_len:]
            else:
                raise ValueError("padding_side must be 'left' or 'right'")

        # 填充
        if len(seq) < max_len:
            if padding_side == "left":
                seq = [padding_value] * (max_len - len(seq)) + seq
            elif padding_side == "right":
                seq = seq + [padding_value] * (max_len - len(seq))
            else:
                raise ValueError("padding_side must be 'left' or 'right'")

        return seq

    @DebugTimer("加载并生成训练数据")
    def load_and_preprocess_data(self, data_dir, downsample):
        """
        加载并预处理数据目录中的文本数据，将其编码为token序列，并生成输入输出对

        参数：
            data_dir (str): 文本数据文件路径，每行一个样本
            downsample (float|bool): 下采样率，数值类型时按间隔采样，布尔值时控制是否启用采样


        返回值：
            None: 处理结果存储在类的input_data和output_data属性中
        """
        # 逐行读取文件并按指定采样率抽取数据行，避免一次性加载整个文件到内存
        self.input_data = []
        self.output_data = []
        self.raw_data = []
        self.word2idx = self.tokenizer.get_vocab()

        line_count = 0

        with open(data_dir, encoding="utf-8") as f:
            data_len = sum(1 for line in f)
            f.seek(0)
            for line in tqdm(f, total=data_len):
                if line_count % downsample == 0:  # 实现下采样功能
                    # 单条处理模式
                    line_ = line.strip()
                    self.raw_data.append(line_)
                line_count += 1
        # self.raw_data = torch.tensor(self.raw_data, dtype=torch.long)

    def __len__(self):
        return len(self.raw_data)

    def __getitem__(self, index):
        """
        根据索引获取数据样本
        参数:
            index (int): 索引值
        返回值:
            tuple: 输入数据和输出数据的元组，以tensor形式表示
        """
        # 根据是否需要重新分词来决定如何处理数据
        if self.re_tokenize:
            # 如果需要重新分词，直接使用原始字符串
            raw = self.tokenizer.encode(self.raw_data[index]).ids
        else:
            # 如果使用预分词数据，需要先将字符串分割成列表
            raw = self.tokenizer.encode(
                self.raw_data[index].split(" "), is_pretokenized=True
            ).ids

        raw = self.pad_seq(
            raw,
            max_len=self.seq_max_len,
            truncation=True,
            padding_value=0,
            padding_side=self.padding_side,
        )

        # 将列表转换为tensor
        raw_tensor = torch.tensor(raw, dtype=torch.long)

        return (raw_tensor[:-1].contiguous(), raw_tensor[1:].contiguous())


class TextDatasetV4(torch.utils.data.Dataset):
    def __init__(
        self,
        data_dir: str,
        tokenizer: tokenizers.Tokenizer,
        downsample: int,
        seq_max_len: int = None,  # 兼容性参数
        re_tokenize=False,
        batch=True,
        padding_side="right",
    ):
        """初始化模型。

        Args:
            data_dir (str): 数据目录的路径。
            vocab_size (int): 词汇表的大小。
            downsample (float或bool): 数据下采样率，控制是否对数据进行下采样。
            batch (bool): 是否使用batch流程，速度提升但无进度条

        Returns:
            None
        """
        super().__init__()
        self.batch_pipeline = batch
        self.tokenizer = tokenizer
        self.padding_side = padding_side

        self.load_and_preprocess_data(
            data_dir, downsample, re_tokenize
        )  # 加载并预处理数据目录中的数据

        self.pad_data()  # 将预处理后的数据编码为词汇表索引

        self.seq_max_len = len(
            self.raw_data[0]
        )  # 设置最大序列长度（padding后所有序列长度一致）

    @DebugTimer("加载并生成训练数据")
    def load_and_preprocess_data(self, data_dir, downsample, re_tokenize):
        """
        加载并预处理数据目录中的文本数据，将其编码为token序列，并生成输入输出对

        参数：
            data_dir (str): 文本数据文件路径，每行一个样本
            downsample (float|bool): 下采样率，数值类型时按间隔采样，布尔值时控制是否启用采样
            re_tokenize (bool): 是否重新进行分词处理。若为False则假定数据已用空格预分词
            batch (bool): 是否启用批量处理流程

        返回值：
            None: 处理结果存储在类的input_data和output_data属性中
        """
        # 逐行读取文件并按指定采样率抽取数据行，避免一次性加载整个文件到内存
        self.input_data = []
        self.output_data = []
        self.raw_data = []
        self.word2idx = self.tokenizer.get_vocab()
        unk_token = json.loads(self.tokenizer.to_str())["model"]["unk_token"]

        line_count = 0

        with open(data_dir, encoding="utf-8") as f:
            data_len = sum(1 for line in f)
            f.seek(0)
            for line in tqdm(f, total=data_len):
                if line_count % downsample == 0:  # 实现下采样功能
                    if re_tokenize:
                        # 重新分词处理
                        if self.batch_pipeline:
                            # 批量处理模式下先收集数据
                            self.raw_data.append(line.strip())
                        else:
                            # 单条处理模式
                            line_ = line.strip()
                            line_ = torch.tensor(self.tokenizer.encode(line_).ids)
                            self.raw_data.append(line_)
                    else:
                        # 预分词数据处理
                        if self.batch_pipeline:
                            # 批量处理模式下先收集数据
                            self.raw_data.append(line.split(" "))
                        else:
                            # 单条处理模式
                            line_ = []
                            for i in line.split(" "):
                                try:
                                    line_.append(self.word2idx[i])
                                except KeyError:
                                    line_.append(self.word2idx[unk_token])

                            self.raw_data.append(line_)
                # if line_count == 80_0000:
                #     tracemalloc.start()
                # if line_count % 10_0000 == 9_9999 and line_count > 80_0000:
                #     # 获取当前内存快照
                #     current, peak = tracemalloc.get_traced_memory()
                #     print(f"当前内存使用: {current / 1024 / 1024:.2f} MB")
                #     print(f"峰值内存使用: {peak / 1024 / 1024:.2f} MB")

                #     # 查看内存分配最多的前5行代码
                #     snapshot = tracemalloc.take_snapshot()
                #     top_stats = snapshot.statistics('lineno')

                #     print("内存分配最多的前5行:")
                #     for stat in top_stats[:5]:
                #         print(stat)
                # line_count += 1

        # 如果是批量处理模式，现在进行批量编码
        if self.batch_pipeline and self.raw_data:
            if re_tokenize:
                # 对原始文本进行批量编码
                lines_stripped = [line.strip() for line in self.raw_data]
                encoded_lines = self.tokenizer.encode_batch_fast(lines_stripped)
            else:
                # 对预分词数据进行批量编码
                encoded_lines = self.tokenizer.encode_batch_fast(
                    self.raw_data, is_pretokenized=True
                )

            # 重新构建input_data和output_data
            self.raw_data = [torch.tensor(line.ids) for line in tqdm(encoded_lines)]

    @DebugTimer("编码数据")
    def pad_data(self):
        if self.batch_pipeline:
            ...
        # 确保所有元素都是张量而不是列表
        self.raw_data = [
            torch.tensor(line) if not isinstance(line, torch.Tensor) else line
            for line in self.raw_data
        ]
        self.raw_data = torch.nn.utils.rnn.pad_sequence(
            self.raw_data, batch_first=True, padding_side=self.padding_side
        )

    def __len__(self):
        return len(self.raw_data)

    def __getitem__(self, index):
        """
        根据索引获取数据样本
        参数:
            index (int): 索引值
        返回值:
            tuple: 输入数据和输出数据的元组，以tensor形式表示
        """

        return (
            self.raw_data[index][:-1].clone().detach(),
            self.raw_data[index][1:].clone().detach().long(),
        )


class TextDatasetV3(torch.utils.data.Dataset):
    def __init__(self, data_dir, vocab_size, downsample):
        """初始化模型。

        Args:
            data_dir (str): 数据目录的路径。
            vocab_size (int): 词汇表的大小。
            downsample (float或bool): 数据下采样率，控制是否对数据进行下采样。

        Returns:
            None
        """
        super().__init__()
        self.tokenizer = lambda x: x.split(" ")  # 定义基于空格的简单分词器
        self.load_and_preprocess_data(
            data_dir, downsample
        )  # 加载并预处理数据目录中的数据
        self.build_vocab(vocab_size)  # 根据指定大小构建词汇表
        self.encode_data()  # 将预处理后的数据编码为词汇表索引
        self.seq_max_len = len(
            self.input_data[0]
        )  # 设置最大序列长度（padding后所有序列长度一致）

    @DebugTimer("加载并生成训练数据")
    def load_and_preprocess_data(self, data_dir, downsample):
        with open(data_dir, encoding="utf-8") as f:
            lines = f.read().splitlines()[::downsample]
        self.input_data = [self.tokenizer(line)[:-1] for line in lines]
        self.output_data = [self.tokenizer(line)[1:] for line in lines]

    @DebugTimer("构建词典")
    def build_vocab(self, vocab_size):
        all_words = [
            word for line in self.input_data + self.output_data for word in line
        ]
        word_counts = collections.Counter(all_words).most_common(vocab_size)
        self.vocab = Vocab(word_counts, specials=["<PAD>", "<UNK>"])
        self.word2index = self.vocab.stoi
        self.index2word = self.vocab.itos
        self.word_nums = len(self.vocab)

    @DebugTimer("编码数据")
    def encode_data(self):
        word2index = self.word2index
        self.input_data = [
            torch.tensor(
                [word2index.get(word, self.vocab.default_index) for word in sentence]
            )
            for sentence in tqdm(self.input_data)
        ]
        self.output_data = [
            torch.tensor(
                [word2index.get(word, self.vocab.default_index) for word in sentence]
            )
            for sentence in tqdm(self.output_data)
        ]

        self.input_data = torch.nn.utils.rnn.pad_sequence(
            self.input_data, batch_first=True
        )
        self.output_data = torch.nn.utils.rnn.pad_sequence(
            self.output_data, batch_first=True
        )

    def __len__(self):
        return len(self.input_data)

    def __getitem__(self, index):
        """
        根据索引获取数据样本
        参数:
            index (int): 索引值
        返回值:
            tuple: 输入数据和输出数据的元组，以tensor形式表示
        """
        return (
            self.input_data[index].clone().detach(),
            self.output_data[index].clone().detach().long(),
        )


class Vocab:
    def __init__(self, word_counts, specials=["<PAD>", "<UNK>"]):

        # 先添加特殊token到词典
        self.stoi = {}
        self.itos = []
        for special in specials:
            self.stoi[special] = len(self.stoi)

        # 添加普通单词
        for word, _ in word_counts:
            self.stoi.setdefault(word, len(self.stoi))

        # 设置默认索引为`<UNK>`的索引
        self.itos = list(self.stoi.keys())
        self.default_index = self.stoi["<UNK>"]

    def __call__(self, word):
        """
        调用这个方法比直接调用
        self.stoi.get(word, self.default_index)
        慢很多...
        """
        # 如果单词不在词典中，返回`<UNK>`的索引
        return self.stoi.get(word, self.default_index)

    def __len__(self):
        return len(self.stoi)

    def build_from_dict(self, word_dict):
        self.stoi = word_dict
        self.itos = list(self.stoi.keys())
        self.default_index = self.stoi["<UNK>"]


if __name__ == "__main__":
    import time

    dataset = PretrainTextDataset(
        r"data_large_ChatML.txt",
        downsample=10,
        tokenizer=tokenizers.Tokenizer.from_file(r"tokenizer/bpe_tokenizer_6k_0724_ChatML.json"),
        re_tokenize=False,
        # batch=True,
        seq_max_len=192,
        padding_side="left",
    )
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=32, shuffle=True, pin_memory=False, num_workers=0
    )
    t1 = time.perf_counter()
    for i, (inputs, targets) in enumerate(train_loader):
        if i % 100 == 0:
            print((time.perf_counter() - t1) * 10, "ms")
            t1 = time.perf_counter()
