# 手册 01 · 神经音频编解码器与语音 Tokenizer 源码复现（HB-01）

🌐 **简体中文** ｜ [English](../research_en/01_codecs_and_tokenizers.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：学完正文第 2～3 章的梅尔谱、RVQ 与 FSQ 原理，想在真实开源编解码器上看到离散码矩阵，或遇到采样率错配、轴序转置与音质劣化卡点时看这篇。
> - **看完能解决什么**：亲手在普通笔记本上把 24 kHz 波形压成 `(1, 8, 25)` 离散码并还原试听，同时掌握 7 款主流编解码器的张量契约与商用许可边界。
> - **10 分钟最小跑通路径**：只跑 §1 的 20 行 `kyutai/mimi` Hello-World（CPU 即可运行），观察 `Q=8` 与 `Q=16` 的码率与重建音质差异。
> - **什么情况可以先跳过**：如果你只调用云端全模态 API 或只做纯文本端微调，可以先跳过 §4.2～§4.7 的 6 套扩展配方与 §5 选型字典，等需要自选编解码器时再回查。

> **手册定位**（信息截止日期：2026-12-25）：本手册对应正文[第 2 章](../../../../chapters/02_acoustic-frontends-ssl.md)与[第 3 章](../../../../chapters/03_neural-codecs-tokenizers.md)，按**“20 行最小可运行实例 → 核心源码逐行解剖 → 关键参数红线表 → 后置全景选型与许可字典”**四步展开，帮助初学者先在普通笔记本上亲手把 24 kHz 波形压成 `(1, 8, 25)` 离散码矩阵，再由点及面掌握 7 个旗舰编解码器、跨仓张量桥接与 SSL 编码器谱系。
>
> **证据徽章与权威口径**：本页按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；所有源码仓与许可条款对齐 [`SOURCES.lock.json`](../SOURCES.lock.json)，完整定量榜单以 [`docs/source-authority.md`](../../../../docs/source-authority.md) 与 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) Matrix 3 为准。其中 **Mimi 8-cb** 在 §6.1 主表统一锚定 **Llasa Tab. 1**（`PESQ-WB 2.25 / NB 2.80 / STOI 0.91 / UTMOS 3.56 / SIM 0.73`），另列 SAC Tab. 1 复测（`2.26 / 2.80 / 0.91 / 3.63 / 0.74`）作跨协议对照。

---

## 1. 20 行可运行 Hello-World `[Tier 0 CPU 可跑]`

先跳过庞大的模型选型表，在普通笔记本 CPU 上直接跑通一个真实的神经音频编解码闭环。本仓库已自带 2.0 s 确定性测试音频 [`codes/chapters/ch00/audio/ch00_pcm_16bit.wav`](../audio/ch00_pcm_16bit.wav)（16 kHz），重采样至 24 kHz 后恰好为 `48,000 = 25 × 1920` 个采样点，零残余帧即可送入 `kyutai/mimi` 编码并还原对比波形。

首先在仓库外部创建一个轻量隔离环境（不要安装到根目录零 GPU 主 `.venv`）。首次运行会从 Hugging Face 自动拉取 `kyutai/mimi` 权重（约 `385 MiB`）；国内网络环境建议预先设置镜像源与缓存目录。在普通笔记本 CPU 上，模型加载通常耗时 `2～5 s`，完成 `2.0 s` 音频在 `Q=8` 与 `Q=16` 两档下的编解码合计约 `3～10 s`（配备 NVIDIA GPU 时全程低于 `1 s`）：

```bash
# 在仓库外创建独立虚拟环境（CPU 笔记本即可运行，有 NVIDIA GPU 会自动加速）
uv venv ~/venvs/omni-codecs-2026 --python 3.11
source ~/venvs/omni-codecs-2026/bin/activate
uv pip install "torch>=2.4" "torchaudio>=2.4" "soundfile" "transformers>=4.49"

# 国内网络建议提前配置镜像与持久化缓存，避免权重拉取超时
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=~/cache/hf
```

将下面 20 行主脚本与单声道加载辅助函数一起保存为 `hello_mimi.py` 并运行，即可亲眼观察离散码本矩阵形状、前 5 帧语义 token 编号以及 8 码本与 16 码本的码率差异：

```python
import soundfile as sf
import torch
import torchaudio
from transformers import MimiModel


def load_mono_audio(path: str, target_sr: int) -> torch.Tensor:
    """加载单声道 float32 波形，返回 canonical 形状 (1, 1, T_wav) 且幅值落在 [-1, 1]。"""
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    return wav.to(torch.float32).clamp(-1.0, 1.0).unsqueeze(0)


device = "cuda" if torch.cuda.is_available() else "cpu"
model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
wav_24k = load_mono_audio("codes/chapters/ch00/audio/ch00_pcm_16bit.wav", 24000)
n_frames = wav_24k.shape[-1] // 1920  # 48000 // 1920 = 25 帧 (12.5 Hz)
wav_24k = wav_24k[:, :, : n_frames * 1920].to(device)

with torch.no_grad():
    for n_q in (8, 16):
        codes = model.encode(wav_24k, num_quantizers=n_q).audio_codes  # (1, Q, 25)
        uniq = int(codes[:, 0, :].unique().numel())
        bitrate = 12.5 * n_q * 11 / 1000.0  # 每码本 log2(2048) = 11 bit
        recon = model.decode(codes).audio_values.squeeze().cpu().numpy()
        sf.write(f"out_mimi_q{n_q}.wav", recon, 24000)
        print(f"[Mimi Q={n_q:2d}] shape={tuple(codes.shape)} | {bitrate:.2f} kbps | sem[:5]={codes[0, 0, :5].tolist()} | uniq_sem={uniq}/25")
```

预期终端输出格式如下（整数编号随权重版本微调，形状与码率精确一致）：

```text
[Mimi Q= 8] shape=(1, 8, 25)  | 1.10 kbps | sem[:5]=[1421, 883, 1904, 512, 77] | uniq_sem=19/25
[Mimi Q=16] shape=(1, 16, 25) | 2.20 kbps | sem[:5]=[1421, 883, 1904, 512, 77] | uniq_sem=19/25
```

> **动手验证两个直觉**：第一，对比两行输出的 `sem[:5]`，会发现 `Q=8` 与 `Q=16` 的第 0 层语义 token 完全相同，说明 Mimi 推理截断不会改写前层码字；第二，依次试听 `out_mimi_q8.wav` 与 `out_mimi_q16.wav`，再对照仓库自带的纯 NumPy 试听对照 [`ch03_rvq_q1_50bps.wav`](../../ch03/audio/ch03_rvq_q1_50bps.wav) 至 [`ch03_rvq_q4_200bps.wav`](../../ch03/audio/ch03_rvq_q4_200bps.wav)，即可直观感受多级残差如何逐层补回泛音与清晰度。

---

## 2. 核心源码逐行解剖：Split-RVQ、8D FSQ 与轴序桥接（`[A-一手源码核验]`）

跑通黑盒调用后，我们需要打开两套最具代表性的上游源码，把正文第 3 章的数学公式与真实张量流逐行对上号：一套是低帧率多码本标杆 **Mimi Split-RVQ**，另一套是免码表平坦单流标杆 **NeuCodec / S3 Tokenizer 8D FSQ**。

### 2.1 Mimi 因果 SEANet 与 Split-RVQ（`kyutai-labs/moshi`）

在 [`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) 的 `moshi/models/compression.py`（`MimiModel`）与 `moshi/quantization/vq.py`（`SplitResidualVectorQuantizer`）中，一段 2.0 s、24 kHz 波形经历五步严格因果变换：

```text
波形 (1, 1, 48000) @ 24 kHz
  ─► 1. 因果 SEANet 下采样 (4, 5, 6, 8) = 960x ─► (1, 512, 50) @ 25 Hz
  ─► 2. 8 层因果 Transformer (滑窗 250 帧 = 10.0 s @ 25 Hz) ─► (1, 512, 50)
  ─► 3. 步长 2 因果卷积降采样 ─► (1, 512, 25) @ 12.5 Hz (累计 1920x = 80 ms/帧)
  ─► 4. Split-RVQ 并行分流:
        ├─ 语义支路 rvq_first (1-VQ, V=2048, WavLM-Large L6 余弦蒸馏) ─► z_sem (1, 512, 25)
        └─ 声学支路 rvq_rest  (7~31 级 RVQ, V=2048, 直接量化原潜态 z_e) ─► z_ac  (1, 512, 25)
  ─► 5. 潜空间相加 z_hat = z_sem + z_ac ─► 逆序因果解码恢复 24 kHz 波形
```

下面精简还原 `SplitResidualVectorQuantizer.forward()` 的核心控制流，并在行尾标注其与本书 Layer-1 纯 NumPy 实现 [`ch03/core/vq_rvq_fsq.py`](../../ch03/core/vq_rvq_fsq.py) 的一一对应关系：

```python
# 源码解剖：kyutai-labs/moshi -> moshi/quantization/vq.py (SplitResidualVectorQuantizer)
# 对应 Layer-1 纯 NumPy 核：ch03/core/vq_rvq_fsq.py::split_rvq_encode_decode & wavlm_cosine_distillation_loss
class SplitResidualVectorQuantizerAnatomy(torch.nn.Module):
    def forward(self, z_e: torch.Tensor, n_q: int = 8):
        # z_e 形状为 (B, D=512, T=25)，对应 12.5 Hz 因果潜态
        # 1) 语义支路：独立输入投影 + 1 层 VQ（训练期对标 WavLM-Large 第 6 层特征）
        sem_out = self.rvq_first(z_e, n_q=1)             # codes_sem: (B, 1, T), z_sem: (B, D, T)

        # 2) 声学支路：关键差异在于输入仍是原始 z_e，而非残差 (z_e - z_sem)！
        #    这样避免了 WavLM 语义损失强行污染声学残差的空间分布
        ac_out = self.rvq_rest(z_e, n_q=n_q - 1)         # codes_ac: (B, Q-1, T), z_ac: (B, D, T)

        # 3) 两路独立输出投影后在潜空间直接相加，再拼接为完整 (B, Q, T) 码本序列
        z_hat = sem_out.quantized + ac_out.quantized     # (B, D, T) -> 送入因果解码器
        codes = torch.cat([sem_out.codes, ac_out.codes], dim=1)  # (B, Q, T)
        return z_hat, codes
```

> **为什么不直接把语义量化后的残差传给声学 RVQ？** 经典串行 RVQ 中，第 1 级强行拟合 WavLM 语义特征会丢弃大量说话人基频与音色信息，导致后续声学支路在扭曲的残差坐标系上反复补偿；Split-RVQ 让两条支路拥有各自独立的输入/输出线性投影，在解耦语义与音色的同时仍支持推理期任意截断 `n_q`。

### 2.2 NeuCodec 与 S3 Tokenizer 的 8D FSQ 源码解剖

如果不想在语言模型里维护 8 层或 16 层延迟码本，另一种主流路线是用 **有限标量量化（FSQ）** 把连续潜态直接压进单流平坦词表。[`neuphonic/neucodec`](https://github.com/neuphonic/neucodec)（8D `[4]*8`，词表 `65,536`）与 [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) 的 S3 Tokenizer v2/v3（8D `[3]*8`，词表 `6,561`）核心逻辑完全无须维护可学习码表向量，整个量化与打包只需十余行代码（对应 [`ch03/core/vq_rvq_fsq.py`](../../ch03/core/vq_rvq_fsq.py) 中的 `fsq_encode_decode`）：

```python
# 源码解剖：NeuCodec (L=[4]*8 -> 65536) / S3 Tokenizer v2-v3 (L=[3]*8 -> 6561)
# 对应 Layer-1 纯 NumPy 核：ch03/core/vq_rvq_fsq.py::fsq_encode_decode
def fsq_forward_anatomy(z_e: torch.Tensor, levels: tuple[int, ...] = (4,) * 8):
    # z_e 形状 (B, T, 8)：编码器末端先经线性层压缩至 8 维低维瓶颈
    lv = torch.tensor(levels, device=z_e.device, dtype=z_e.dtype)
    half_width = (lv - 1.0) / 2.0                        # L=4 时为 1.5；L=3 时为 1.0

    # 1) 有界压缩：用 tanh 将任意实数映射到 [-half_width, +half_width]
    bounded = torch.tanh(z_e) * half_width

    # 2) 就近取整 + STE 直通估计器：前向输出离散格点，反向梯度直接绕过 round()
    rounded = torch.round(bounded + half_width) - half_width
    z_q_ste = bounded + (rounded - bounded).detach()     # 数值恒等于 rounded，梯度等于 d(bounded)

    # 3) 混合基数进制打包：将 8 维离散数字 [0..L-1] 唯一编码为单个整数 token ID
    digits = torch.clamp(torch.round(bounded + half_width).long(), 0, lv.long() - 1)
    strides = torch.cumprod(torch.tensor([1, *levels[:0:-1]], device=z_e.device), 0).flip(0)
    token_ids = (digits * strides).sum(dim=-1)           # (B, T)，单流直接输入标准文本 LLM
    return z_q_ste / half_width, token_ids               # 归一化回 [-1, 1] 送入声码器
```

FSQ 逐轴取整，省去最近邻检索和可学习码表。编码器仍可能把大量样本映到同一格。复现时可在同一批输入上同时统计出现过的码字数和码字熵。这里每个坐标占两位，翻转一位只改变一个坐标。波形失真还取决于该位的权重和解码器对这个坐标的敏感度。

实际跨库复现时还须盯住两处易踩细节：一是字节序方向——上文 `strides = ...flip(0)` 一行采用大端步长，而 `neucodec` 与 `vector-quantize-pytorch` 均采用小端打包 `cumprod([1, *levels[:-1]])`，混用大小端解包会把 8 个坐标静默反转；二是偶数级取整偏移——当 `L=4` 时，`torch.round(0 + 1.5)` 按“四舍六入五留双”落到 `2`，会在零点引入半格不对称，复现权重时须沿用 Mentzer 等人的偶数级偏置与收缩约定。

### 2.3 张量轴序桥接与静默转置故障演示（`N9`）

不同开源仓库对离散码本的轴序约定严重分裂。在阅读完整适配器之前，先看一个 10 行故障反例：假设 2.0 s 音频经 Mimi 编码得到 `(1, 8, 25)`，而下游模块按时间主轴 `(B, T, Q)` 排布成了 `(1, 25, 8)`——若不检查就送入期望 `(B, Q, T)` 的解码器，会发生什么？

```python
# 静默轴序错位反例（遵循附录 A 规则 N9）
codes_mimi = torch.randint(0, 2048, (1, 8, 25))   # 正确：(B=1, Q=8 码本, T=25 帧 = 2.0 s)
codes_wrong = codes_mimi.transpose(1, 2)          # 错位：(1, 25, 8) —— 被误读为 25 层码本、仅 8 帧 (0.64 s)！

# 更隐蔽的死角：恰好录制 0.64 s 音频 (8 帧 @ 12.5 Hz) 且使用 8 码本时，
# (B, Q, T) = (1, 8, 8) 与 (B, T, Q) = (1, 8, 8) 形状完全一致，任何基于 shape 的自动推断都会失效！
```

只需记住**两套阵营口诀**即可避开 90% 的维度事故：

- **码本在前 `(B, Q, T)` 阵营**：`Mimi`、`EnCodec`、`DAC`、`NeuCodec`（单码本 `(B, 1, T)`）、`MOSS-Audio-Tokenizer`（`(Q, B, T)`）。
- **时间在前 `(B, T, Q)` 阵营**：`Qwen-TTS-Tokenizer-12Hz`、MusicGen 延迟网格、本书零 GPU 核 `ch03`/`ch04`（`(T, Q)`）。

下表给出 7 个核心复现对象与本书零 GPU 核的精确张量契约：

| 编解码器 / 封装接口 | 编码输入波形轴序 | 编码输出离散码轴序 | 码本数 $Q$ 与索引范围 | 解码输出波形轴序 | 帧步长（采样点数） |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Mimi (`moshi` / HF `MimiModel`)** | `(B, 1, T_wav)` | **`(B, Q, T)`** | $Q \in [1, 32]$（默认 8），`0..2047` | `(B, 1, T_wav)` | 1,920 (@24 kHz) |
| **CosyVoice 高层封装** | 16 kHz 单声道波形 | `(B,T)` 及有效 token 数 | 单流，0..6560 | 流匹配与 HiFT 解码 | 25 Hz 时 640 点 |
| **S3Tokenizer C1-20** | `(B,128,T_mel)` 与长度 | token 编号与有效长度 | 单流 | 仅提取 token | 以有效长度为准 |
| **X-Codec 2.0 (`xcodec2`)** | `(B, T_wav)` | **`(B, 1, T)`** 或 `(B, T)` | $Q = 1$，`0..65535`（8D FSQ $4^8$） | `(B, 1, T_wav)` | 320 (@16 kHz) |
| **Qwen-TTS-Tokenizer-12Hz** | 波形与掩码 | `(T_i,16)` 列表 | 16 层，`0..2047` | 批量解码由 `(B,T,16)` 还原波形 | 24 kHz 时 1920 点 |
| **FocalCodec / -Stream** | `(B, T_wav)` | **`(B, T)`**（单流 BSQ） | $Q = 1$，`0..8191` / `65535` | `(B, T_wav)` @16 kHz | 320 / 640 / 1,280 |
| **MOSS-Audio-Tokenizer (CAT)** | `(B, C, T_wav)` | **`(Q, B, T)`**（可切片前 $k$ 层） | $Q \le 32$，`0..1023` | `(B, C, T_wav)` @24/48 kHz | 1,920 (@24k) / 3,840 (@48k) |
| **NeuCodec** | `(B, 1, T_wav)` | **`(B, 1, T)`** | $Q = 1$，`0..65535`（8D FSQ `[4]*8`） | `(B, 1, T_wav)` @24 kHz | 320 (@16k) / 480 (@24k) |
| **本书零 GPU 核 (`math_foundations`)** | `(T_wav,)` | **`(T, Q)`**（延迟矩阵同轴） | 任意 $Q$ | `(T_wav,)` | 可配置 |

先拆封装，再查[附录 A §21.2](../../../../chapters/21_appendix-symbols-math.md#sec-21-2)。下列编号对应[源码锁表](../SOURCES.lock.json)。

| 接口位置 | 需要保留的信息 |
|---|---|
| 波形 | CosyVoice 高层路径读取单声道样点。调用私有前端前须核对具体版本。 |
| 梅尔谱与补齐 | C1-20 `9bf5d845` 的 `utils.py`。把每条 `(T_i,128)` 转置为 `(128,T_i)`，再沿时间轴右补齐。两条示例保留长度 `[250,173]`。 |
| 量化 | C1-20 的 `model.py` 接收 `(2,128,250)` 和长度。遮去补齐帧，码序列按返回的有效长度读取。只做 reshape 会错位。 |
| 分段 | C1-03 `0e2d0aed` 的 EnCodec 返回 `(codes,scale)` 列表。保留分段次序和各段可选缩放因子，段内码才是 `(B,Q,T)`。 |
| 解码 | C3-02 `022e286b` 的 Qwen 按有效掩码裁剪并转置，编码返回逐条矩阵。高层解码保留列表封装，底层批量解码需沿时间补齐并保留裁剪长度。 |

跨仓库组装管线时，先记住下面 15 行“核心用法 + 3 行故障反例”速览即可覆盖日常 90% 的桥接需求：

```python
# 核心用法：显式声明 src_layout，把任意仓库输出统一规整为 (B, Q, T) 再按需转 (B, T, Q)
codes_bqt = to_canonical_bqt(mimi_codes, expected_q=8, vocab_size=2048, src_layout="BQT")
codes_btq = bqt_to_btq(codes_bqt)  # 对齐 MusicGen Delay / Qwen3 Talker 的 (B, T, Q)
moss_bqt = to_canonical_bqt(moss_codes, expected_q=8, vocab_size=1024, src_layout="QBT")

# 3 行故障反例：0.64 s 音频 (T=8) 配 Q=8 时形状为 (1, 8, 8)，不显式给 src_layout 会立即报错拦停
square_codes = torch.randint(0, 2048, (1, 8, 8))
# to_canonical_bqt(square_codes, expected_q=8, vocab_size=2048)            # -> ValueError: 方形 3D 歧义！
safe_codes = to_canonical_bqt(square_codes, expected_q=8, vocab_size=2048, src_layout="BTQ")
```

<details><summary>展开查看：完整防御性轴序转换工具函数（含全部边界检查）</summary>

```python
import torch


def to_canonical_bqt(
    codes: torch.Tensor,
    expected_q: int,
    vocab_size: int,
    src_layout: str | None = None,
) -> torch.Tensor:
    """将 1D-3D 离散码本规整为 (B, Q, T) 并校验非空、轴序与词表上界（遵循附录 A 规则 N9）。"""
    if codes.numel() == 0:
        raise ValueError("离散码本张量不能为空 (numel == 0)")

    if src_layout is not None:
        layout = src_layout.upper()
        if layout == "T":
            if codes.ndim != 1 or expected_q != 1:
                raise ValueError(f"src_layout='T' 要求 1D 且 expected_q=1，收到 {tuple(codes.shape)}, q={expected_q}")
            codes = codes.unsqueeze(0).unsqueeze(0)
        elif layout == "BT":
            if codes.ndim != 2 or expected_q != 1:
                raise ValueError(f"src_layout='BT' 要求 2D 且 expected_q=1，收到 {tuple(codes.shape)}, q={expected_q}")
            codes = codes.unsqueeze(1)
        elif layout == "TQ":
            if codes.ndim != 2 or codes.shape[1] != expected_q:
                raise ValueError(f"src_layout='TQ' 与形状 {tuple(codes.shape)} (expected_q={expected_q}) 不匹配")
            codes = codes.transpose(0, 1).unsqueeze(0).contiguous()
        elif layout == "QT":
            if codes.ndim != 2 or codes.shape[0] != expected_q:
                raise ValueError(f"src_layout='QT' 与形状 {tuple(codes.shape)} (expected_q={expected_q}) 不匹配")
            codes = codes.unsqueeze(0)
        elif layout == "BQT":
            if codes.ndim != 3 or codes.shape[1] != expected_q:
                raise ValueError(f"src_layout='BQT' 与形状 {tuple(codes.shape)} (expected_q={expected_q}) 不匹配")
        elif layout == "BTQ":
            if codes.ndim != 3 or codes.shape[2] != expected_q:
                raise ValueError(f"src_layout='BTQ' 与形状 {tuple(codes.shape)} (expected_q={expected_q}) 不匹配")
            codes = codes.transpose(1, 2).contiguous()
        elif layout == "QBT":
            if codes.ndim != 3 or codes.shape[0] != expected_q:
                raise ValueError(f"src_layout='QBT' 与形状 {tuple(codes.shape)} (expected_q={expected_q}) 不匹配")
            codes = codes.transpose(0, 1).contiguous()
        else:
            raise ValueError(f"不支持的 src_layout={src_layout!r}（可选 T/BT/TQ/QT/BQT/BTQ/QBT）")
    elif codes.ndim == 1:
        if expected_q != 1:
            raise ValueError(f"1D 张量仅适用于单码本 expected_q=1，收到 expected_q={expected_q}")
        codes = codes.unsqueeze(0).unsqueeze(0)
    elif codes.ndim == 2:
        if expected_q == 1:
            if codes.shape[0] != 1 and codes.shape[1] == 1:
                raise ValueError(
                    f"二维单码本形状 {tuple(codes.shape)} 存在 (B, T)/(T, Q) 歧义，请显式传入 src_layout='BT' 或 'TQ'"
                )
            codes = codes.unsqueeze(1)
        elif codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"方形 2D 形状 {tuple(codes.shape)} 存在 (T, Q)/(Q, T) 歧义，请显式传入 src_layout"
            )
        elif codes.shape[1] == expected_q:
            codes = codes.transpose(0, 1).unsqueeze(0).contiguous()
        elif codes.shape[0] == expected_q:
            codes = codes.unsqueeze(0)
        else:
            raise ValueError(f"无法消歧二维形状 {tuple(codes.shape)} (expected_q={expected_q})")
    elif codes.ndim == 3:
        if expected_q > 1 and codes.shape[0] == expected_q and codes.shape[1] == expected_q:
            raise ValueError(
                f"三维形状 {tuple(codes.shape)} 存在 (B, Q, T)/(Q, B, T) 歧义，请显式传入 src_layout='BQT' 或 'QBT'"
            )
        elif expected_q > 1 and codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"方形 3D 形状 {tuple(codes.shape)} 存在 (B, Q, T)/(B, T, Q) 歧义，请显式传入 src_layout"
            )
        elif expected_q > 1 and codes.shape[0] == expected_q and codes.shape[2] == expected_q:
            raise ValueError(
                f"三维形状 {tuple(codes.shape)} 存在 (Q, B, T)/(B, T, Q) 歧义，请显式传入 src_layout='QBT' 或 'BTQ'"
            )
        elif codes.shape[1] == expected_q:
            pass
        elif codes.shape[2] == expected_q:
            codes = codes.transpose(1, 2).contiguous()
        else:
            if codes.shape[0] == expected_q:
                raise ValueError(
                    f"三维形状 {tuple(codes.shape)} 首轴匹配 expected_q={expected_q}，若为 (Q, B, T) 请显式传入 src_layout='QBT'"
                )
            raise ValueError(f"三维形状 {tuple(codes.shape)} 不含码本轴 expected_q={expected_q}")
    else:
        raise ValueError(f"仅支持 1D-3D 离散码本张量，收到 {codes.ndim}D")

    codes = codes.to(torch.long)
    if int(codes.min()) < 0 or int(codes.max()) >= vocab_size:
        raise ValueError(f"码本索引越界：[{int(codes.min())}, {int(codes.max())}]，词表上限 {vocab_size}")
    return codes


def bqt_to_btq(codes_bqt: torch.Tensor) -> torch.Tensor:
    """转换为时间主轴 (B, T, Q)，直接对齐 MusicGen Delay 与 Qwen3 Talker 帧布局。"""
    return codes_bqt.transpose(1, 2).contiguous()
```

</details>

---

## 3. 关键参数红线表：为什么设它与设错的故障后果

工程复现中超过一半的听感异常（变调、语速异常、高频刺耳、分块咔哒声或重建 WER 骤升）并非权重损坏，而是关键参数或契约错配所致。下表总结 8 条高频红线：

| 参数 / 开关 | 为什么要设它 | 设错会触发什么故障 |
| :--- | :--- | :--- |
| **`target_sr` 重采样（`16 kHz` vs `24 kHz`）** | 神经编解码器卷积步长与共振峰先验绑定在训练采样率上 | 把 16 kHz 直接送入 24 kHz Mimi/Qwen-TTS 会被当作 1.5 倍加速高音调，音素全面崩坏；反之 24 kHz 进 16 kHz X-Codec 2.0 会令共振峰下移至 0.67 倍 |
| **异构编解码采样率对齐（`16k -> 24k`）** | S3 Tokenizer 与 NeuCodec 编码侧接收 16 kHz，但解码侧输出 24 kHz | 直接拿 16 kHz 参考与 24 kHz 重建算 PESQ-WB/STOI 会报长度错或得出虚假低分（PESQ-WB 强制双方统一为 16 kHz） |
| **分块长度为步长整数倍（`1920` / `1440` / `320`）** | Mimi/MOSS-CAT 12.5 Hz 单帧严格对应 1920 样本，LongCat 对应 1440 样本 | 非整数倍分块会在尾部自动补零，块与块拼接处产生周期性咔哒爆音（可试听 `ch03_chunk_hard_click.wav`） |
| **`num_quantizers` 显式声明（`6`/`8`/`16`/`32`）** | Mimi 与 MOSS-CAT 单个权重支持推理期自由截断码本层数 | 未记录实际码本层数会导致横向对比口径漂移，例如误把 6 码本 0.83 kbps 与 2.20 kbps 竞品直接比拼 PESQ |
| **`src_layout` 显式传参** | 不同仓库混用 `(B, Q, T)`、`(B, T, Q)` 与 `(Q, B, T)` | 遇到 `T == Q` 方形张量时无法靠维度长度区分轴序，静默转置后会把码本轴当时间轴解码为无意义噪声 |
| **Mimi 250 帧滑窗时钟基准（`25 Hz`）** | Mimi 的 `encoder_transformer` 位于步长 2 下采样之前，运行在 25 Hz | 误按 12.5 Hz 推算会把实际 **`10.0 s`** 滑窗高估为 20 s，长音频流式缓存管理出错 |
| **梅尔滤波器标度（`Slaney` vs `HTK`）** | 提取 S3 Tokenizer 128 维 Log-Mel 或自训声码器须与训练前端完全一致 | 前端 `librosa` 等面积 Slaney 与等峰高 HTK 混用，高频通道将出现超过 10 dB 能量倾斜（见[第 2 章图 9](../../../../figures/fig09_ch02_htk_vs_slaney_mel.png)） |
| **权重非商用隔离（`X-Codec 2.0` / `EnCodec`）** | 二者代码为 MIT，但官方预训练权重为 **CC-BY-NC-4.0** | 商业产品误用预训练权重将触发合规阻断；商用单码本应直接改用 Apache-2.0 且无 NC 污染的 **NeuCodec** |

> **EnCodec 与 Mimi 步长速查备忘**：`EnCodec` 24 kHz 单声道因果编码器下采样步长为 `(2, 4, 5, 8)`（解码器逆序 `(8, 5, 4, 2)`），且其 48 kHz 立体声版为**非因果**模式；`Mimi` 编码器下采样步长为 `(4, 5, 6, 8)` 加 Transformer 后置步长 `2`，总下采样率 `1920×`。

---

## 4. 七大编解码器隔离环境最小复现配方（`[C-隔离环境复现配方]`）

> **新手选读提示（首选 1 套 vs 其余按需查表）**：不必一次装齐全部 7 套环境。初次上手只需跑通 **§4.1 Mimi**（单 `transformers` 依赖、CPU 可跑），即可完整理解因果编码与截断码本；其余 **§4.2～§4.7** 视具体业务按需独立建 venv 查表运行——商用单码本优先看 **§4.7 NeuCodec**，中文流式 TTS 看 **§4.2 S3 Tokenizer** 或 **§4.4 Qwen-TTS-12Hz**，通用音频全能因果看 **§4.6 MOSS-Audio-Tokenizer**。

先在教材根目录执行 `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"`，再切换目录。各段独立导入[输入模块](../handbook_inputs.py)，在加载权重前解析随书 WAV 或 `OMNI_WAV` 指定的绝对路径。需要转换波形时，在隔离环境安装相配的 Torch 与 torchaudio。§4.2 仅提取 token。

### 4.1 Mimi（Kyutai 12.5 Hz 因果 Split-RVQ）

- **官方仓库**：[`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) · Hugging Face：`kyutai/mimi`
- **关键结构**：24 kHz 因果 SEANet `(4, 5, 6, 8)` 下采样至 **25 Hz**，经 8 层因果 Transformer（`d=512`，8 头，`250` 帧滑窗 = **`10.0 s` @ 25 Hz**），再过步长 2 因果卷积降至 **12.5 Hz**（累积 $1920\times$）→ 1 语义 VQ（WavLM-Large L6 蒸馏）+ 7～31 级并行声学 RVQ。

```bash
# 方式 A：通过 Hugging Face Transformers（零编译，推荐快速复现）
pip install "transformers>=4.49" "torch>=2.4" "torchaudio>=2.4" "soundfile"
# 方式 B：官方原生流式包（支持 streaming_forever 环形状态缓存）
pip install moshi
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from transformers import MimiModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()

# 输入严格为 24 kHz 单声道，长度截齐到 1920 样本整数倍
wav_24k = load_mono_audio(audio_path, target_sr=24000)
n_frames = wav_24k.shape[-1] // 1920
wav_24k = wav_24k[:, :, : n_frames * 1920].to(device)

with torch.no_grad():
    for n_q in (8, 16):
        enc = model.encode(wav_24k, num_quantizers=n_q)
        codes = enc.audio_codes  # (B=1, Q=n_q, T=n_frames)
        bitrate_kbps = 12.5 * n_q * 11 / 1000.0
        recon = model.decode(codes).audio_values.squeeze().cpu().numpy()
        print(f"[Mimi n_q={n_q}] codes={tuple(codes.shape)}, bitrate={bitrate_kbps:.2f} kbps")
        sf.write(f"out_mimi_q{n_q}.wav", recon, 24000)
```

> **流式分块状态与环形缓存要点**：即便每个分块严格按 `1920` 采样点的整数倍切分，在循环里反复调用无状态 `model.encode(chunk)` 仍会在块边界产生爆音与潜态漂移——因为 SEANet 因果卷积缓存与 8 层 Transformer 的 250 帧 KV 环形缓存每次都会归零重启。实时流式推理必须开启跨块状态保持：官方 `moshi` 包在 `with mimi.streaming(batch_size=1):` 上下文中逐帧步进；Hugging Face 路径需在每次调用间显式透传 `padding_cache` 与 `encoder_past_key_values`，并在解码端首包按因果 `ConvTranspose1d` 群延迟裁剪前导样本，才能对齐逐块波形相位。

### 4.2 S3 Tokenizer / CosyVoice 3（25 Hz 有监督 8 维 FSQ）

- **官方仓库**：[`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) · 独立轻量封装：[`xingchensong/S3Tokenizer`](https://github.com/xingchensong/S3Tokenizer)（Apache-2.0）
- **关键结构与版本演进**：`v1` 采用 50/25 Hz 单码本 VQ（$V=4096$）；`v2` 在 SenseVoice-Large 内部插入 8D FSQ（$L=[3]^8 \implies V=6561$，25 Hz）；`v3`（CosyVoice 3）把 25 Hz 的 8D FSQ 移至 MinMo 语音编码器并扩展多任务监督，由块感知因果 OT-CFM + HiFTNet 解码为 24 kHz 语音。

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
pip install -r requirements.txt
# 仅提取 25 Hz S3 Tokenizer v2/v3 token 时，也可在隔离环境中安装社区独立封装 s3tokenizer
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import sys
import torch

# 在克隆的 CosyVoice 仓库根目录下运行
sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import CosyVoice2  # CosyVoice 3 沿用同族前端提取接口

model_dir = "pretrained_models/CosyVoice2-0.5B"
cosy = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=torch.cuda.is_available())

# 16 kHz 输入特征提取 -> 25 Hz 单流离散语义 token (B, T)
prompt_16k = load_mono_audio(audio_path, target_sr=16000).squeeze(0)
speech_token, token_len = cosy.frontend._extract_speech_token(prompt_16k)
print(f"[S3 Tokenizer] codes={tuple(speech_token.shape)}, vocab<=6561, rate≈25 Hz")
# 注：S3 Tokenizer 仅保留语言语义，需配合目标音色提示经流匹配模块还原 24 kHz 波形
```

### 4.3 X-Codec 2.0（50 Hz 单码本 65,536 词表 FSQ）

- **官方仓库**：[`zhenye234/X-Codec-2.0`](https://github.com/zhenye234/X-Codec-2.0) · Hub：[`HKUSTAudio/xcodec2`](https://huggingface.co/HKUSTAudio/xcodec2) · 论文：`arXiv:2502.04128`
- **关键结构**：融合多语 w2v-BERT 2.0 语义特征与声学编码器，使用单层 8D FSQ `(4, 4, 4, 4, 4, 4, 4, 4)`（$4^8 = 65{,}536$，50 Hz，0.80 kbps）配合 Vocos iSTFT 解码器，免除多码本展平。预训练权重为 **CC-BY-NC-4.0**（Emilia NC 继承），商用场景请切换至 §4.7 的 Apache-2.0 **NeuCodec**。

```bash
pip install xcodec2  # 建议单独环境，锁定与仓库 README 一致的 transformers 版本
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from xcodec2.modeling_xcodec2 import XCodec2Model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = XCodec2Model.from_pretrained("HKUSTAudio/xcodec2").to(device).eval()

wav_16k = load_mono_audio(audio_path, target_sr=16000).squeeze(1).to(device)
with torch.no_grad():
    vq_code = model.encode_code(input_waveform=wav_16k)  # (B=1, 1, T_50hz)
    recon = model.decode_code(vq_code).squeeze().cpu().numpy()

print(f"[X-Codec 2.0] codes={tuple(vq_code.shape)}, 50 Hz × 16 bits = 0.80 kbps")
sf.write("out_xcodec2.wav", recon, 16000)
```

### 4.4 Qwen-TTS-Tokenizer-12Hz（12.5 Hz 16 码本因果 Code2Wav）

- **官方仓库**：[`QwenLM/Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS) · Hugging Face：`Qwen/Qwen3-TTS-Tokenizer-12Hz`
- **关键结构**：与 Qwen3-Omni 同源的 12.5 Hz、16 层 RVQ（$V=2048$，2.20 kbps）声学编解码器，摒弃高延迟滑窗 DiT，采用约 200M 参数的严格因果卷积网络 **Code2Wav**（上采样率 `[8, 5, 4, 3] × [2, 2] = 1920×`），第 1 帧即可零前瞻流式输出 24 kHz 波形。

```bash
pip install -U qwen-tts soundfile
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, qwen_rows_to_bqt
audio_path = resolve_audio()

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSTokenizer

device = "cuda:0" if torch.cuda.is_available() else "cpu"
tokenizer = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map=device)

enc = tokenizer.encode(audio_path)
for item in qwen_rows_to_bqt(enc.audio_codes):
    print(f"[Qwen-TTS-12Hz] valid codes={tuple(item.shape)}, 2.20 kbps")

wavs, sr = tokenizer.decode(enc)
sf.write("out_qwen_12hz.wav", wavs[0], sr)  # sr == 24000
```

### 4.5 FocalCodec 与 FocalCodec-Stream（单码本 BSQ，0.16～0.80 kbps）

- **官方仓库**：[`lucadellalib/focalcodec`](https://github.com/lucadellalib/focalcodec)
- **关键结构**：使用焦点调制网络（Focal Modulation）与二值球面量化（BSQ，$V=2^{13}=8192$ 或 $2^{16}=65536$），将 WavLM 表征压缩至 50 / 25 / 12.5 Hz。`FocalCodec-Stream` 通过多阶段因果蒸馏把理论算法延迟压至 **80 ms**。

```bash
pip install focalcodec
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from focalcodec import FocalCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
# 可选离线极低码率版 (12.5 Hz, 0.16 kbps) 或因果流式版 (FocalCodec-Stream)
codec = FocalCodec.from_pretrained("lucadellalib/focalcodec_50hz").to(device).eval()

wav_16k = load_mono_audio(audio_path, target_sr=16000).squeeze(1).to(device)
with torch.no_grad():
    toks = codec.sig_to_toks(wav_16k)   # (B=1, T)
    recon = codec.toks_to_sig(toks).squeeze().cpu().numpy()

print(f"[FocalCodec] codes={tuple(toks.shape)}, BSQ single stream")
sf.write("out_focalcodec.wav", recon, 16000)
```

### 4.6 MOSS-Audio-Tokenizer（12.5 Hz 无卷积纯因果 Transformer，Apache-2.0）

- **官方仓库**：[`OpenMOSS/MOSS-Audio-Tokenizer`](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer) · 论文：`arXiv:2602.10934`（OpenMOSS / 复旦大学，2026-02，覆盖 `v1` 1.6B 24 kHz 单声道）；后续 `Nano`（~20～22M）与 `v2`（2B 48 kHz 立体声）出自 **2026-04 / 2026-06 OpenMOSS 官方发布页**（非 2 月原始论文）。
- **关键结构**：采用无卷积均质严格因果 Transformer（CAT），从零在 300 万小时语音、音效与音乐上联合预训练。输出 12.5 Hz、32 层因子化 RVQ（$V=1024$/层），推理期可按需截断码本层数以在 **0.125～4.0 kbps** 间平滑切换，提供 `v1`（1.6B 24 kHz 单声道，2 月论文）以及官方后续发布的 `v2`（2B 48 kHz 立体声）与 `Nano`（~20～22M）checkpoint，全量 Apache-2.0 商用可用。

```bash
pip install "torch>=2.4" "torchaudio>=2.4" "transformers>=4.49" "accelerate" "soundfile"
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
import torchaudio
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(
    "OpenMOSS-Team/MOSS-Audio-Tokenizer", trust_remote_code=True, low_cpu_mem_usage=True
).eval().to(device)

wav, sr = torchaudio.load(audio_path)
if sr != model.sampling_rate:
    wav = torchaudio.functional.resample(wav, sr, model.sampling_rate)
n_ch = model.config.number_channels
wav = wav.repeat(n_ch, 1) if wav.shape[0] == 1 else wav[:n_ch]
wav = wav.unsqueeze(0).to(device)  # (B=1, C, T_wav)

with torch.no_grad():
    # 长音频流式场景可追加 chunk_duration=0.08
    enc = model.encode(wav, return_dict=True)
    for n_q in (8, 32):
        dec = model.decode(enc.audio_codes[:n_q], return_dict=True)
        audio_np = dec.audio.squeeze(0).transpose(0, 1).cpu().numpy()
        print(f"[MOSS-CAT n_q={n_q}] codes={tuple(enc.audio_codes[:n_q].shape)}, bitrate={12.5 * n_q * 10 / 1000:.2f} kbps")
        sf.write(f"out_moss_q{n_q}.wav", audio_np, model.sampling_rate)
```

### 4.7 NeuCodec（50 Hz 8D FSQ 无 NC 污染商用单码本，800 bps）

- **官方仓库**：[`neuphonic/neucodec`](https://github.com/neuphonic/neucodec) · 论文：`arXiv:2509.09550`（Julian et al., Neuphonic）
- **关键结构**：专为商用语音语言模型打造的洁净单码本编解码器，采用 **8 维 FSQ `(4, 4, 4, 4, 4, 4, 4, 4)`**（$4^8 = 65{,}536$，50 Hz × 16 bit = **800 bps / 0.80 kbps**），16 kHz 输入编码并输出 24 kHz 波形。FSQ 的内置坐标冗余使其在 10%～20% 信道误码下仍保持高可懂度；官方另提供 42M 轻量化 `Distill-NeuCodec`（`encRTF = 0.003`）。

```bash
pip install neucodec
```

```python
from codes.chapters.ch00.handbook_inputs import resolve_audio, load_mono_audio
audio_path = resolve_audio()

import soundfile as sf
import torch
from neucodec import NeuCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(device).eval()

# NeuCodec 编码侧接收 16 kHz (B, 1, T)，解码输出为 24 kHz 波形
wav_16k = load_mono_audio(audio_path, target_sr=16000).to(device)
with torch.no_grad():
    fsq_codes = codec.encode_code(wav_16k)  # (1, 1, T_50hz), 8D FSQ [4]*8 -> 0..65535
    recon_24k = codec.decode_code(fsq_codes).squeeze().cpu().numpy()

print(f"[NeuCodec] codes={tuple(fsq_codes.shape)}, 8D FSQ [4]*8 = 800 bps -> 24 kHz")
sf.write("out_neucodec_24k.wav", recon_24k, 24000)
```

---

## 5. 全景选型与四层开源许可字典（后置参考，资料截止：2026-12-25）

> **与正文联动**：本节是第 3 章（[§3.3.2](../../../../chapters/03_neural-codecs-tokenizers.md#sec-3-3-2) 四大解耦流派 16 款模型矩阵与 [§3.4.2](../../../../chapters/03_neural-codecs-tokenizers.md#sec-3-4-2) 超低定帧率前沿）的 **Layer-2 扩展源码与许可归档主场**；初学者可先读正文精简决策表，选型或复现时再按需查下表。

在语音与全模态开源生态中，仅看 GitHub 仓库根目录的 `LICENSE` 徽章容易遗漏商用合规风险。下表按**代码许可 / 权重许可 / 上游数据与教师谱系 / 商业生产判定**四层边界核验 7 个核心复现对象、拓展编解码器及 SSL 编码器（按需查表，不必通背）。

### 5.1 七大核心复现对象（`[B-官方文档与论文]`）

| 模型 / 仓库与主论文 | 采样率与帧率 | 量化结构（$Q \times V$）与码率 | 流式与算法延迟 | 代码 / 权重许可 | 上游谱系与商业生产判定 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Mimi**<br>[kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)<br>`arXiv:2410.00037` | 24 kHz<br>12.5 Hz | Split-RVQ：1 语义 + 7～31 声学<br>$V=2048$；默认 8-cb = **1.10 kbps** | 严格因果<br>**80 ms** 帧（25 Hz 250 帧滑窗 = **10 s**） | MIT (Py) / Apache-2.0 (Rust)<br>权重 **CC-BY-4.0** | WavLM-Large L6 蒸馏，无 NC 污染；**商用可用（须署名）** |
| **S3 Tokenizer / CosyVoice 3**<br>[FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>[xingchensong/S3Tokenizer](https://github.com/xingchensong/S3Tokenizer)<br>`2407.05407` / `2412.10117` / `2505.17589` | 16 kHz 入 /<br>24 kHz 出<br>25 Hz | 有监督语音编码器瓶颈<br>v1 VQ-4096 → v2/v3 8D FSQ ($3^8=6561$)，**0.32 kbps** | 块感知因果流匹配<br>~150 ms 首包 | 代码 Apache-2.0<br>权重 Apache-2.0 | v2 用 SenseVoice-Large，v3 用 MinMo，见 [CosyVoice 3 图 2(a)](https://arxiv.org/html/2505.17589v2) |
| **X-Codec 2.0**<br>[zhenye234/X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0)<br>Hub: [HKUSTAudio/xcodec2](https://huggingface.co/HKUSTAudio/xcodec2)<br>`arXiv:2502.04128` | 16 kHz<br>50 Hz | 单层 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$，**0.80 kbps** | 非流式离线<br>(w2v-BERT2 + Vocos) | 代码 MIT<br>权重 **CC-BY-NC-4.0** | 继承多语公开语音与 Emilia 语料 NC 约束；**仅限学术研究**，商用改选 NeuCodec |
| **Qwen-TTS-Tokenizer-12Hz**<br>[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621`, `2509.17765` | 24 kHz<br>12.5 Hz | 16 层多码本（1 语义 + 15 残差）<br>$V=2048$，**2.20 kbps** + Code2Wav | 严格因果卷积<br>80 ms 帧（~97 ms TTS） | 代码 Apache-2.0<br>权重 Apache-2.0 | 通义多语语音训练管线，端到端因果解码；**商用友好** |
| **FocalCodec / -Stream**<br>[lucadellalib/focalcodec](https://github.com/lucadellalib/focalcodec)<br>`arXiv:2502.04465`, `2509.16195` | 16 kHz<br>50 / 25 / 12.5 Hz | 单码本二值球面量化 BSQ<br>$V=2^{13}=8192$ / $2^{16}=65536$，**0.16～0.80 kbps** | 离线版 / Stream 因果版<br>**80 ms** 延迟 | 代码 Apache-2.0<br>权重 Apache-2.0 | WavLM-Large 教师（MIT）特征提取与多阶段因果蒸馏；**商用友好** |
| **MOSS-Audio-Tokenizer (CAT)**<br>[OpenMOSS/MOSS-Audio-Tokenizer](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer)<br>`arXiv:2602.10934`（v1）；v2/Nano 见 2026-04/06 官方发布页 | 24 kHz 单 (v1)<br>48 kHz 立 (v2)<br>**12.5 Hz** | 32 层因子化 RVQ ($V=1024$/层)<br>可变码率 **0.125～4.0 kbps** | 无卷积纯因果 Transformer<br>**80 ms** 帧（v1 1.6B；后续发布 v2 2B / Nano） | 代码 Apache-2.0<br>权重 Apache-2.0 | 300 万小时语音+音效+音乐从零联训；**商用友好（全能因果标杆）** |
| **NeuCodec**<br>[neuphonic/neucodec](https://github.com/neuphonic/neucodec)<br>`arXiv:2509.09550` | 16 kHz 入 /<br>24 kHz 出<br>50 Hz | 单码本 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$，**800 bps (0.80 kbps)** | 低延迟 / 含 42M `Distill-NeuCodec` | 代码 Apache-2.0<br>权重 Apache-2.0 | 无 NC 污染洁净商用语音，抗信道误码鲁棒；**商用友好** |

### 5.2 旗舰拓展编解码器、连续 VAE、评测基准与底层量化库（`[B-官方文档与论文]`）

除上述 7 个核心复现脚本外，工程选型还应掌握以下 2023–2026 关键离散编解码器、连续声学 VAE、经典对照基线与统一评测框架：

| 模型 / 仓库 | 论文与架构定位 | 代码 / 权重许可 | 关键工程与合规注意点 |
| :--- | :--- | :--- | :--- |
| **MingTok-Audio (`AudioVAE`)**<br>[inclusionAI/MingTok-Audio](https://github.com/inclusionAI/MingTok-Audio) | `arXiv:2511.05516`；~1B 纯无卷积严格因果 Transformer 连续 VAE（50 Hz） | Apache-2.0 / Apache-2.0 | 统一语义理解、生成与编辑的连续表征代表，对比 1B+ 离散 RVQ 路线 |
| **LongCat-Audio-Codec**<br>[meituan-longcat/LongCat-Audio-Codec](https://github.com/meituan-longcat/LongCat-Audio-Codec) | `arXiv:2510.15227`；16.67 Hz，0.43～0.87 kbps，解耦 1 语义 + 并行/残差声学码本 | MIT / MIT | 面向语音 LLM 设计的流式低延迟解码器（~100 ms），商用许可极简 |
| **FlowDec**<br>[facebookresearch/FlowDec](https://github.com/facebookresearch/FlowDec) | `arXiv:2503.01485`（ICLR 2025）；48 kHz 全频带非对抗离散编码 + 少步 CFM 后置滤波 | **CC-BY-NC-4.0**（代码与权重主体，非商用） | 将经典离散编解码与条件流匹配随机后置滤波衔接，高感知保真；仅限学术非商用研究 |
| **Higgs Audio v2 Tokenizer**<br>HF: `bosonai/higgs-audio-v2-tokenizer` | [boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio)；24 kHz、**25 Hz**（步长 960）统一语音+音乐+音效 RVQ | **Boson Higgs Audio 2 社区许可（≤100k AAU 免费商用，叠加 Meta Llama 3 条款）** | 非扩散高速反卷积解码；超过 100k AAU 或商用托管须向 Boson AI 取得单独授权 |
| **FACodec (NaturalSpeech 3)**<br>[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) | `arXiv:2403.03100`（Microsoft Research）；因子化 VQ 显式解耦内容、韵律、音色与声学细节 | 代码 MIT（Amphion）/ 预训练权重 **CC-BY-NC-4.0**（研究权重） | 通过监督损失与梯度反转实现四属性正交解耦，奠定解耦编码范式；商用须用洁净数据重训 |
| **LFSC (NVIDIA)**<br>[NVIDIA/NeMo](https://github.com/NVIDIA/NeMo) | `arXiv:2409.12117`；21.5 Hz、1.89 kbps FSQ + 对抗训练低帧率语音编码器 | 代码 Apache-2.0 / NeMo 官方发布权重 **CC-BY-4.0**（后续已由 12.5 Hz `NanoCodec` 接棒） | 证明低帧率 FSQ 可显著加速语音 LLM 训练与推理收敛 |
| **SoundStorm / AudioLM** | `arXiv:2305.09636` / `2209.03143`（Google）；MaskGIT 式并行非自回归 RVQ 声学 token 生成 | 闭源权重（社区有复现） | 确立“语义+声学分层”与并行掩码解码范式，为 MaskGCT 与离散扩散前身 |
| **Stable Audio Open (`Oobleck VAE`)**<br>[Stability-AI/stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) | `arXiv:2407.14358`；44.1 kHz 立体声连续音频 VAE（Oobleck） | MIT / **Stability 社区许可（<1M USD ARR）** | 通用音频与音乐连续潜空间标杆，对应离散 DAC / EnCodec；注意营收门槛 |
| **ZipCodec**<br>[lucadellalib/zipcodec](https://github.com/lucadellalib/zipcodec) | `arXiv:2609.11642`；16 kHz、**6.25 Hz**（160 ms 因果帧，0.80 kbps）标量球面量化 | Apache-2.0 / Apache-2.0 | 842M 研究型超低帧率编码器，CPU 单路可实时；安装后核对导出类名 |
| **XY-Tokenizer / FireRedTTS-2** | `arXiv:2506.23325`（12.5 Hz 8-RVQ 1.00 kbps）；`arXiv:2509.02020`（12.5 Hz 16-RVQ 2.20 kbps） | **XY-Tokenizer**：README 与 HF 模型卡明示 **Apache-2.0**（GitHub 根目录无独立 `LICENSE` 文件，建议企业留存声明快照）；**FireRedTTS-2**：**Apache-2.0** | `XY-Tokenizer` 缓解语义-声学冲突：LibriSpeech 横评 `PESQ-WB 2.41`（`SIM 0.83`，原论文自测子集 `2.49`），Seed-EN/ZH `PESQ-WB 2.14/2.24`；`FireRedTTS-2` 因果流式约 140 ms 首包 |
| **DAC**<br>[descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) | `arXiv:2306.06546`；44.1 kHz 通用音频与音乐高保真基线（9-RVQ，~8 kbps） | MIT / MIT | 默认非因果；采用 Snake 激活与因子化 $\ell_2$ 归一化码本 |
| **EnCodec**<br>[facebookresearch/encodec](https://github.com/facebookresearch/encodec) | `arXiv:2210.13438`；24 kHz 单声道（75 Hz，**因果**）/ 48 kHz 立体声（150 Hz，**非因果**） | MIT / **CC-BY-NC-4.0** | 编码器下采样步长为 **`(2, 4, 5, 8)`**（解码器逆序 `(8, 5, 4, 2)`）；权重非商用 |
| **BigCodec**<br>[Aria-K-Alethia/BigCodec](https://github.com/Aria-K-Alethia/BigCodec) | `arXiv:2409.05377`（**东京大学 & 微软研究院**）；159M 单码本（80 Hz，1.04 kbps） | MIT / MIT | [编码器](https://arxiv.org/html/2409.05377v1)含两层单向 LSTM。整机为非因果配置，判断前瞻还需检查卷积和填充 |
| **SpeechTokenizer / WavTokenizer / DualCodec / MiMo** | `SpeechTokenizer`（50 Hz 8-RVQ）；`WavTokenizer`（单码本 iSTFT）；`DualCodec`（`Amphion`）；`MiMo-Audio-Tokenizer`（1.2B 25 Hz） | Apache-2.0 / MIT（注意 `DualCodec` Emilia NC） | `MiMo-Audio-Tokenizer` 与 4× Patch 聚合（6.25 Hz）配套 |
| **Codec-SUPERB & DASB & VQ 库** | `Codec-SUPERB`（`arXiv:2402.13071`）；`DASB`（`arXiv:2406.14294`）；[`vector-quantize-pytorch`](https://github.com/lucidrains/vector-quantize-pytorch) | Apache-2.0 / MIT | 超越单一 LibriSpeech PESQ 的多任务编解码评测套件与纯 PyTorch 量化参考库 |

### 5.3 SSL 编码器全景：音乐、超大规模多语、通用音频 JEPA 与音节编码（`[B-官方文档与论文]`）

与第 2 章前端理论衔接，下表补全除语音 `HuBERT`/`WavLM`/`Whisper` 之外的四类核心 SSL 编码器谱系：

| 谱系分支 | 代表模型与核验论文 | 官方仓库 / 生态 | 核心机制与关键工程意义 |
| :--- | :--- | :--- | :--- |
| **音乐 SSL 与跨模态检索** | **MERT**（`2306.00107`）、**MuQ / MuQ-MuLan**（`2501.01108`）、**CLaMP 2**（`2410.13267`）、**CLaMP 3**（`2502.10362`） | `yizhilll/MERT`、`tencent-ailab/MuQ`、`sanderwood/clamp3` | `MERT` 融合声学 RVQ-VAE 与乐理 CQT 双教师；`MuQ` 提供中英音乐-文本对比学习；`CLaMP 3` 打通音频、MIDI、乐谱与多语文本 |
| **超大规模多语语音 SSL** | **Google USM**（`2303.01037`，2B / 12M h / 300+ 语）、**XLS-R**（`2111.09296`，128 语）、**Meta MMS**（`2305.13516`，1,000+ 语）、**Omnilingual ASR**（`2511.09690`，7B / 1,600+ 语） | `facebookresearch/omnilingual-asr`（**Apache-2.0**）、HF `facebook/mms-*` | 展现 SSL 从千小时英语扩展至千万小时级与上千语种的缩放路径；`Omnilingual ASR` 全量 Apache-2.0 商用可用 |
| **通用音频 JEPA 与事件迁移** | **Audio-JEPA**（`2507.02915`）、**WavJEPA**（`2509.23238`，原生波形潜空间预测）、**Whisper-AT**（`2307.03183`） | `LudovicTuncay/Audio-JEPA`、`labhamlet/wavjepa`、`YorickHe/Whisper-AT` | `Audio-JEPA`/`WavJEPA` 以潜空间预测规避像素级重建开销；`Whisper-AT` 证实冻结 Whisper 编码器仍保留丰富环境声事件表征 |
| **音节与发音器官解耦编码** | **Sylber**（`2410.07168`，~4～5 Hz 音节级嵌入）、**SPARC**（`2406.12998`，14 通道 50 Hz 声道运动学编码） | `Berkeley-Speech-Group/sylber`、`Berkeley-Speech-Group/Speech-Articulatory-Coding` | 将语音表征压缩至接近文本 token 速率的音节或发音动作维度，衔接第 3 章超低帧率与第 20 章临床语音 |

---

## 6. 复现对象 Pareto 锚点速览与权威榜单指针（`[B-官方文档与论文]`）

评测前先在[指标来源表](../../../../docs/source-authority.md)与 [HB-06](06_benchmarks_errata_and_licenses.md) 中核对论文和配置。本节与导语保持同一单源口径：下表 **Mimi（8 层）**主行统一锚定 [Llasa 表 1](https://arxiv.org/html/2502.04128v1) 复测（`PESQ-WB 2.25 / NB 2.80 / STOI 0.91 / UTMOS 3.56 / SIM 0.73`）；[SAC 表 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6) 的 16 kHz 重采样复测（`PESQ-WB 2.26 / NB 2.80 / STOI 0.91 / UTMOS 3.63 / SIM 0.74`，用于图 16、17）单列为跨协议参照，[Moshi](https://arxiv.org/html/2410.00037v1) 另报 ViSQOL、MOSNet 和 MUSHRA。

### 6.1 LibriSpeech `test-clean` 信号级与感知锚点（对照 `2026-12.json` Matrix 3）

| Codec 与来源主表 | 流式帧率 / 码本配置与码率 | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ground Truth（参考真值）**<br>X-Codec2 / BigCodec | 16 kHz 原始参考 | 4.64 | 1.00 | 4.09 | 1.00 |
| **MOSS-Audio-Tokenizer (32-cb)**<br>`arXiv:2602.10934` Tab. 2 | 因果 12.5 Hz · $32 \times 1024$ RVQ · **4.00 kbps** | **3.69** | **0.97** | N/A | **0.97** |
| **Qwen-TTS-Tokenizer-12Hz**<br>Qwen3-TTS Tab. 4 (`2601.15621`) | 因果 12.5 Hz · $16 \times 2048$ RVQ · **2.20 kbps** | **3.21** | **0.96** | **4.16** | **0.95** |
| **Mimi (16-cb)**<br>Qwen3-TTS Tab. 4 (`2601.15621`) | 因果 12.5 Hz · $16 \times 2048$ RVQ · **2.20 kbps** | 2.88 | 0.94 | 3.87 | 0.87 |
| **MOSS-Audio-Tokenizer (8-cb)**<br>`arXiv:2602.10934` Tab. 2 | 因果 12.5 Hz · $8 \times 1024$ RVQ · **1.00 kbps** | 2.87 | 0.94 | N/A | 0.88 |
| **X-Codec 2.0** *(NC 权重)*<br>`2502.04128` / Qwen3-TTS Tab. 4 | 非流式 50.0 Hz · 8D FSQ `[4]*8` · **0.80 kbps** | 2.43 | 0.92 | 4.13 | 0.82 |
| **XY-Tokenizer**<br>`2506.23325` / Qwen3-TTS Tab. 4 | 非流式 12.5 Hz · 8-RVQ ($V=1024$) · **1.00 kbps** | 2.41 | 0.91 | 3.98 | 0.83 |
| **Mimi（8 层）**<br>[Llasa 表 1](https://arxiv.org/html/2502.04128v1) 的 Mini 行，§3.1.2 引 Défossez 等（`2410.00037`） | 因果 12.5 Hz · $8 \times 2048$ RVQ · **1.10 kbps** | 2.25 | 0.91 | 3.56 | 0.73 |

> **NeuCodec 独立评测协议备注（`arXiv:2509.09550` Tab. 2）**：原论文在 **CMU-Arctic 子集**报告干净重建锚点——`NeuCodec`（635M，24 kHz 解码）STOI `0.90`、PESQ `2.04`、WER `2.6%`、`encRTF = 0.018`；`Distill-NeuCodec`（42M，24 kHz 解码）STOI `0.91`、PESQ `2.12`、WER `2.8%`、`encRTF = 0.003`；在 LibriSpeech `test-clean` 上重点评估 10%～20% 比特翻转噪声下的抗误码鲁棒性。因测试集不同，不与上表混排。

### 6.2 超低码率生成式解码 Pareto 双锚点（UTMOS / `Whisper-small` dWER / SIM）

`FocalCodec` 系列在极低码率下放宽样本级相位对齐，下表精简保留**离线极低码率**与**因果 80 ms 流式**两个 Pareto 锚点（完整对照见 `2026-12.json` Matrix 3 与 `Codec-SUPERB` / `DASB`）：

| Codec 锚点与来源论文 | 流式延迟与帧率 | 码率 (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FocalCodec @12.5（离线极低码率）**<br>`arXiv:2502.04465` | 离线非流式 · 12.5 Hz | **0.16** | **4.22** | 7.94 | 93.9 |
| **FocalCodec-S@50-65k（因果流式）**<br>`arXiv:2509.16195` | 因果流式 **80 ms** · 50.0 Hz | 0.80 | 3.85 | **3.68** | **97.0** |

---

## 7. 工程选型速查清单

选型时建议按业务硬约束由上至下逐条筛查，而非盲目追逐单一论文最高分：

- **需要严格全双工低延迟与端到端因果直解**：首选 **MOSS-Audio-Tokenizer**（Apache-2.0，12.5 Hz 无卷积纯因果，统一语音+音效+音乐且可变码率）、**Qwen-TTS-Tokenizer-12Hz**（Apache-2.0，2.20 kbps，97 ms TTS 首包）、**LongCat-Audio-Codec**（MIT，16.67 Hz，~100 ms）或 **Mimi**（CC-BY-4.0，80 ms 帧，1.10 kbps）。
- **需要单码本平坦词表直接接入标准文本 LLM**：商业合规优先 **NeuCodec**（Apache-2.0，8D FSQ `[4]*8`，零 NC 数据污染）、**S3 Tokenizer / CosyVoice 3**（Apache-2.0，配合因果流匹配）或 **FocalCodec**（Apache-2.0）；纯学术复现 LLaSA 体系可选 **X-Codec 2.0**（权重 CC-BY-NC-4.0）。
- **需要同时编码音乐、多声部歌声、复杂音效或走连续潜空间**：可选 **MOSS-Audio-Tokenizer v2 (48 kHz)**、**DAC (44.1 kHz)**、**FlowDec (48 kHz)**、**MingTok-Audio (50 Hz 因果连续 VAE)** 或 **Stable Audio Open Oobleck VAE (44.1 kHz 立体声)**（注意营收许可边界）。

### 延伸与关联导航

- **[第 2 章：声学前端、流式梅尔谱与语音 SSL](../../../../chapters/02_acoustic-frontends-ssl.md)**：前端 HTK 与 Slaney 标度增益差异见 [`fig09`](../../../../figures/fig09_ch02_htk_vs_slaney_mel.png)。
- **[第 3 章：神经音频编解码器、离散 Tokenizer 与流式声码器](../../../../chapters/03_neural-codecs-tokenizers.md)**：码本坍塌与 FSQ 对比见 [`fig15`](../../../../figures/fig15_ch03_codebook_collapse_vs_fsq.png)，Mimi 三档码率权衡见 [`fig16`](../../../../figures/fig16_ch03_mimi_three_bitrates.png)，因果分块声码器 OLA 重叠相加见 [`fig18`](../../../../figures/fig18_ch03_vocoder_streaming_ola.png)。

---

## 参考文献

1. Défossez A., Mazaré L., Orsini M., et al. *Moshi: a speech-text foundation model for real-time dialogue*. `arXiv:2410.00037`, 2024.
2. Du Z., Chen Q., Zhang S., et al. *CosyVoice* (`arXiv:2407.05407`); *CosyVoice 2* (`arXiv:2412.10117`); *CosyVoice 3* (`arXiv:2505.17589`).
3. Ye Z., Sun P., Lei J., et al. *Codec Does Matter: Exploring the Semantic Shortcoming of Codec for Audio Language Model* (`arXiv:2408.17175`); *Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis (X-Codec 2.0)* (`arXiv:2502.04128`).
4. Xu J., et al. (Qwen Team). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); Hu H., et al. (Qwen Team). *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
5. Della Libera L., et al. *FocalCodec* (`arXiv:2502.04465`); *FocalCodec-Stream* (`arXiv:2509.16195`); *ZipCodec* (`arXiv:2609.11642`).
6. Julian H., Beeson R., Konathala L., Ulin J., Gao J. (Neuphonic). *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates*. `arXiv:2509.09550`, 2025.
7. Gong Y., et al. (OpenMOSS Team, Fudan Univ.). *MOSS-Audio-Tokenizer: Scaling Audio Tokenizers for Future Audio Foundation Models*. `arXiv:2602.10934`, 2026.
8. Yan C., et al. (inclusionAI / Ant Group). *Ming-UniAudio: Speech LLM for Joint Understanding, Generation and Editing with Unified Representation (MingTok-Audio)*. `arXiv:2511.05516`, 2025.
9. Zhao X., et al. (Meituan LongCat Team). *LongCat-Audio-Codec: An Audio Tokenizer and Detokenizer Solution Designed for Speech Large Language Models*. `arXiv:2510.15227`, 2025.
10. Welker S., Le M., Chen R. T. Q., et al. *FlowDec: A flow-based full-band general audio codec with high perceptual quality*. `arXiv:2503.01485`, ICLR 2025.
11. Ju Z., et al. (Microsoft Research). *NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models (FACodec)*. `arXiv:2403.03100`, 2024.
12. Casanova E., et al. (NVIDIA). *Low Frame-rate Speech Codec (LFSC)*. `arXiv:2409.12117`, 2024.
13. Borsos Z., et al. (Google). *AudioLM* (`arXiv:2209.03143`); *SoundStorm: Efficient Parallel Audio Generation* (`arXiv:2305.09636`).
14. Evans Z., Pons J., et al. (Stability AI). *Stable Audio Open (Oobleck VAE)*. `arXiv:2407.14358`, 2024.
15. Défossez A., Copet J., Synnaeve G., Adi Y. *High Fidelity Neural Audio Compression (EnCodec)*. `arXiv:2210.13438`, 2022; Kumar R., et al. *DAC*. `arXiv:2306.06546`, 2023.
16. Xin D., Tan X., Takamichi S., Saruwatari H. (Univ. of Tokyo & Microsoft Research). *BigCodec: Pushing the Limits of Low-Bitrate Neural Speech Codec*. `arXiv:2409.05377`, 2024.
17. Li J., et al. *DualCodec* (`arXiv:2505.13000`); Gong Y., et al. *XY-Tokenizer* (`arXiv:2506.23325`); FireRedTeam. *FireRedTTS-2* (`arXiv:2509.02020`).
18. Wu H., et al. *Codec-SUPERB* (`arXiv:2402.13071`); Mousavi P., et al. *DASB: Discrete Audio and Speech Benchmark* (`arXiv:2406.14294`).
19. Music & Multilingual & JEPA SSL Landmarks: *MERT* (`arXiv:2306.00107`); *MuQ* (`arXiv:2501.01108`); *CLaMP 2/3* (`arXiv:2410.13267`, `2502.10362`); *Google USM* (`arXiv:2303.01037`); *XLS-R* (`arXiv:2111.09296`); *MMS* (`arXiv:2305.13516`); *Omnilingual ASR* (`arXiv:2511.09690`); *Audio-JEPA* (`arXiv:2507.02915`); *WavJEPA* (`arXiv:2509.23238`); *Whisper-AT* (`arXiv:2307.03183`); *Sylber* (`arXiv:2410.07168`); *SPARC* (`arXiv:2406.12998`).
