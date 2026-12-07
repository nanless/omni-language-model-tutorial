# 手册 01 · 神经音频编解码器与语音 Tokenizer 源码复现（HB-01）

🌐 **简体中文** ｜ [English](../research_en/01_codecs_and_tokenizers.md)

> **手册定位**：本手册对应正文第 2 章与第 3 章，提供 7 个旗舰神经音频编解码器与语音 Tokenizer 的隔离环境复现指南、四层开源许可审计、跨仓张量轴序桥接、采样率与流式分块排障清单以及 `2026-12` 核验榜单快照。
> **证据徽章**：本页架构参数、仓库路径与榜单指标均按 [`README.md`](README.md) 约定标注 **`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；所有源码仓与许可证条目均与 [`SOURCES.lock.json`](../SOURCES.lock.json) 对齐。

---

## 1. 环境隔离约定与复现前置检查

教程根目录的 `.venv` 仅锁定 6 个零 GPU 基础包，用于保障全书纯 NumPy 练习与离线 PDF 构建的秒级可复现性。复现 PyTorch、CUDA、`torchaudio` 或第三方神经音频编解码器权重时，请为不同工具栈创建独立虚拟环境，避免依赖冲突。

```bash
# 推荐：使用 uv 或 python -m venv 在仓库外创建独立复现环境
python3 -m venv ~/venvs/omni-codecs-2026
source ~/venvs/omni-codecs-2026/bin/activate
pip install --upgrade pip
pip install "torch>=2.4" "torchaudio>=2.4" "soundfile" "huggingface_hub" "transformers>=4.49"
```

在执行任何编码或解码脚本前，建议先固定一段 24 kHz 与 16 kHz 双版本测试音频，避免将音频文件加载误差误判为编解码器失真。下述辅助函数负责统一重采样、单声道折叠与幅值安全检查：

```python
import torch
import torchaudio


def load_mono_audio(path: str, target_sr: int) -> torch.Tensor:
    """加载单声道 float32 波形，返回 canonical 形状 (1, 1, T_wav) 且幅值落在 [-1, 1]。"""
    wav, sr = torchaudio.load(path)  # (C, T)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    wav = wav.to(torch.float32).clamp(-1.0, 1.0)
    return wav.unsqueeze(0)  # (B=1, C=1, T_wav)
```

---

## 2. 7 大旗舰编解码器与 Tokenizer 总览与四层许可审计

在语音与全模态开源生态中，仅看 GitHub 仓库根目录的 `LICENSE` 徽章容易遗漏商用合规风险。下表按**代码许可 / 权重许可 / 上游数据与教师模型谱系 / 依赖与商用判定**四层边界逐一核验，涵盖 7 个核心复现对象与 6 个常用对照基线（核验日期：`2026-12-07`）。

### 2.1 七大核心复现对象（`[B-官方文档与论文]`）

| 模型 / Tokenizer | 官方仓库与主论文 | 采样率 / 帧率 | 量化结构（$Q \times V$）与码率 | 流式 / 算法延迟 | 代码许可 | 权重许可 | 上游数据与教师谱系 | 商业生产判定 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mimi** | [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)<br>`arXiv:2410.00037` | 24 kHz<br>12.5 Hz | Split-RVQ：1 语义 + 7～31 声学<br>$V=2048$；默认 8-cb = **1.10 kbps** | 严格因果<br>**80 ms** 帧 | MIT (Py) /<br>Apache-2.0 (Rust) | **CC-BY-4.0** | WavLM-Large L6 蒸馏；无 NC 数据污染声明 | 商用可用（须署名） |
| **S3Tokenizer / CosyVoice 3** | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>`arXiv:2407.05407`, `2412.10117`, `2505.17589` | 16 kHz 入 /<br>24 kHz 出<br>25 Hz | 有监督 SenseVoice 瓶颈<br>8 维 FSQ ($3^8=6561$)，**0.32 kbps** | 块感知因果流匹配<br>~150 ms 首包 | Apache-2.0 | Apache-2.0 | SenseVoice-Large 语音表征与多语语料 | 商用友好 |
| **X-Codec 2.0** | [zhenye234/X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0)<br>Hub: [HKUSTAudio/xcodec2](https://github.com/HKUSTAudio/xcodec2)<br>`arXiv:2502.04128`, `2601.20185` | 16 kHz (50 Hz)<br>2026 升级版 24 kHz / 25 Hz | 单层 FSQ ($4^8=65536$)<br>~99% 码本利用率，**0.80 kbps** | 非流式离线<br>(w2v-BERT2 + Vocos) | MIT | **CC-BY-NC-4.0** | 继承多语公开语音与 Emilia 语料 NC 约束 | 仅限学术研究；商用须洁净数据重训 |
| **Qwen-TTS-Tokenizer-12Hz** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621`, `2509.17765` | 24 kHz<br>12.5 Hz | 16 层多码本（1 语义 + 15 残差）<br>$V=2048$，**2.20 kbps** + Code2Wav | 严格因果卷积<br>80 ms 帧 (~97 ms TTS) | Apache-2.0 | Apache-2.0 | 通义多语语音训练管线；端到端因果解码 | 商用友好 |
| **FocalCodec / -Stream** | [lucadellalib/focalcodec](https://github.com/lucadellalib/focalcodec)<br>`arXiv:2502.04465`, `2509.16195` | 16 kHz<br>50 / 25 / 12.5 Hz | 单码本二值球面量化 BSQ<br>$V=2^{13}=8192$，**0.16～0.80 kbps** | 离线版 / Stream 因果版<br>**80 ms** 延迟 | Apache-2.0 | Apache-2.0 | WavLM 特征提取与多阶段因果蒸馏 | 商用友好（核查上游 WavLM 依赖） |
| **ZipCodec** | [lucadellalib/zipcodec](https://github.com/lucadellalib/zipcodec)<br>`arXiv:2609.11642` | 16 kHz<br>**6.25 Hz** | 标量球面量化 + 延迟感知解码<br>**0.80 kbps**，CPU 单路可实时 | 严格因果流式<br>**160 ms** 延迟 | Apache-2.0 | Apache-2.0 | 大规模 WavLM 蒸馏；轻量许可链 | 商用友好 |
| **NeuCodec** | [neuphonic/neucodec](https://github.com/neuphonic/neucodec)<br>`arXiv:2509.09550` | 16 / 24 kHz<br>50 Hz | 单码本 FSQ ($V=65536$)<br>**0.80 kbps**，含端侧蒸馏版 | 低延迟 / 端侧友好 | Apache-2.0 | Apache-2.0 | 专为商用语音模型构建的无 NC 污染数据集 | 商用友好（零 NC 污染设计） |

### 2.2 常用对照基线与底层量化库速查（`SOURCES.lock.json` Cat 1）

| 仓库 | 角色定位 | 代码 / 权重许可 | 关键注意点 |
| :--- | :--- | :--- | :--- |
| [descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) (`DAC`) | 44.1 kHz 通用音频与音乐高保真基线（9-RVQ, ~8 kbps） | MIT / MIT | 非因果默认；使用 Snake 激活与因子化 $\ell_2$ 归一化码本 |
| [facebookresearch/encodec](https://github.com/facebookresearch/encodec) (`EnCodec`) | 24 kHz (75 Hz) / 48 kHz (150 Hz) 经典因果 RVQ 基线 | MIT / **CC-BY-NC-4.0** | 预训练权重非商用；75 Hz 展平极易撑爆长上下文 |
| [ZhangXInFD/SpeechTokenizer](https://github.com/ZhangXInFD/SpeechTokenizer) | 50 Hz 8-RVQ（HuBERT 蒸馏入 RVQ-1） | Apache-2.0 / Apache-2.0 | 串联 RVQ 在语义与声学目标间存在轻微权衡 |
| [jishengpeng/WavTokenizer](https://github.com/jishengpeng/WavTokenizer) | 24 kHz 单码本 iSTFT 声码编解码（40/75 Hz） | MIT / MIT | 核验各检查点对应语料许可 |
| [Aria-K-Alethia/BigCodec](https://github.com/Aria-K-Alethia/BigCodec) | 159M 参数大编码器单码本（80 Hz, 1.04 kbps） | MIT / MIT | 非因果 BiLSTM，验证模型容量可换取单码本音质 |
| [XiaomiMiMo/MiMo-Audio-Tokenizer](https://github.com/XiaomiMiMo/MiMo-Audio-Tokenizer) | 1.2B 纯 Transformer（25 Hz, 内部 20-RVQ / LM 用前 8 层） | Apache-2.0 / MIT | 与 MiMo-Audio-7B 的 4× Patch 聚合（6.25 Hz）配套 |
| [open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) (`DualCodec`) | 12.5 / 25 Hz 双流 SSL+波形编解码 | MIT / 视检查点而定 | 注意伴随 Emilia 数据集的 **CC-BY-NC-4.0** 继承限制 |
| [lucidrains/vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) | RVQ / FSQ / LFQ / BSQ / SimVQ / GRVQ 参考实现 | MIT / 无权重 | 教学与自研编解码器首选纯 PyTorch 模块库 |

---

## 3. 跨仓张量轴序桥接与数值契约（`N9`）

不同开源仓库对音频波形、离散码本与声学帧的张量轴序约定高度分裂。直接把一个仓库的编码输出传入另一个仓库的调度器或 LLM 嵌入层，若维度 $Q$ 与时间步 $T$ 发生静默转置，模型仍能跑通前向传播，但输出将退化为无意义噪声。

### 3.1 七大编解码器输入输出张量契约对照表

| 编解码器 / 封装接口 | 编码输入波形轴序 | 编码输出离散码轴序 | 码本数 $Q$ 与索引范围 | 解码输出波形轴序 | 帧步长（采样点数） |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Mimi (`moshi` / HF `MimiModel`)** | `(B, 1, T_wav)` | **`(B, Q, T)`** | $Q \in [1, 32]$（默认 8），`0..2047` | `(B, 1, T_wav)` | 1,920 (@24 kHz) |
| **S3Tokenizer (`CosyVoice 2/3`)** | `(B, T_mel, 128)` 或 16k 波形 | **`(B, T)`**（单流） | $Q = 1$，`0..6560` ($3^8$) | 流匹配+HiFTNet `(B, T_24k)` | 640 (@16 kHz) |
| **X-Codec 2.0 (`xcodec2`)** | `(B, T_wav)` | **`(B, 1, T)`** 或 `(B, T)` | $Q = 1$，`0..65535` ($4^8$) | `(B, 1, T_wav)` | 320 (@16 kHz) |
| **Qwen-TTS-Tokenizer-12Hz** | `(B, T_wav)` / 列表封装 | **`(B, T, Q)`**（按帧排列）或 `(T, 16)` | $Q = 16$，`0..2047` | `(B, T_wav)` @24 kHz | 1,920 (@24 kHz) |
| **FocalCodec / -Stream** | `(B, T_wav)` | **`(B, T)`**（单流 BSQ） | $Q = 1$，`0..8191` / `65535` | `(B, T_wav)` @16 kHz | 320 / 640 / 1,280 |
| **ZipCodec** | `(B, T_wav)` | **`(B, T)`** 或 `(B, Q, T)` | 标量球面紧凑流（6.25 Hz） | `(B, T_wav)` @16 kHz | 2,560 (@16 kHz) |
| **NeuCodec** | `(B, 1, T_wav)` | **`(B, 1, T)`** | $Q = 1$，`0..65535` (FSQ) | `(B, 1, T_wav)` @24 kHz | 320 (@16k) / 480 (@24k) |
| **本书零 GPU 核 (`math_foundations`)** | `(T_wav,)` | **`(T, Q)`**（延迟矩阵同轴） | 任意 $Q$ | `(T_wav,)` | 可配置 |

### 3.2 统一轴序桥接适配器（防 `(B, Q, T)` / `(B, T, Q)` 静默错位）

在跨模型组装训练或评测管线时，建议入口处立刻把所有离散码本规整为单一内部标准（例如 `(B, Q, T)`），并在进入延迟调度器或语言模型前显式校验码本维度与词表上界：

```python
import torch


def to_canonical_bqt(codes: torch.Tensor, expected_q: int, vocab_size: int) -> torch.Tensor:
    """将 (B, T)、(T, Q)、(B, T, Q) 或 (B, Q, T) 统一转换为 (B, Q, T) 并校验值域。"""
    if codes.ndim == 1:
        codes = codes.unsqueeze(0).unsqueeze(0)  # (T,) -> (1, 1, T)
    elif codes.ndim == 2:
        if expected_q == 1:
            codes = codes.unsqueeze(1)  # (B, T) -> (B, 1, T)
        elif codes.shape[1] == expected_q:
            codes = codes.transpose(0, 1).unsqueeze(0)  # (T, Q) -> (1, Q, T)
        elif codes.shape[0] == expected_q:
            codes = codes.unsqueeze(0)  # (Q, T) -> (1, Q, T)
        else:
            raise ValueError(f"无法消歧二维形状 {tuple(codes.shape)} (expected_q={expected_q})")
    elif codes.ndim == 3:
        if codes.shape[1] == expected_q:
            pass  # 已是 (B, Q, T)
        elif codes.shape[2] == expected_q:
            codes = codes.transpose(1, 2).contiguous()  # (B, T, Q) -> (B, Q, T)
        else:
            raise ValueError(f"三维形状 {tuple(codes.shape)} 不含码本轴 expected_q={expected_q}")
    else:
        raise ValueError(f"仅支持 1D～3D 离散码本张量，收到 {codes.ndim}D")

    codes = codes.to(torch.long)
    if int(codes.min()) < 0 or int(codes.max()) >= vocab_size:
        raise ValueError(f"码本索引越界：[{int(codes.min())}, {int(codes.max())}]，词表上限 {vocab_size}")
    return codes


def bqt_to_btq(codes_bqt: torch.Tensor) -> torch.Tensor:
    """转换为时间主轴 (B, T, Q)，直接对齐 MusicGen Delay 与 Qwen3 Talker 帧布局。"""
    return codes_bqt.transpose(1, 2).contiguous()
```

---

## 4. 采样率、频谱前端与流式分块常见陷阱

工程复现中超过一半的听感异常（变调、语速异常、高频刺耳、分块咔哒声或重建 WER 骤升）并非权重损坏，而是以下五类隐蔽契约错配所致：

1. **输入采样率静默错配（16 kHz vs. 24 kHz）**：把 16 kHz 音频直接送入期望 24 kHz 的 Mimi 或 Qwen-TTS-Tokenizer-12Hz 而不重采样，模型会把音频当作加速 1.5 倍的高音调信号处理，导致音素全面崩坏。反过来把 24 kHz 波形喂入期望 16 kHz 的 X-Codec 2.0 或 FocalCodec，则会使共振峰下移至 0.67 倍。
2. **输入与输出异构采样率**：S3Tokenizer（CosyVoice 2/3）与部分版本 NeuCodec 在编码侧接收 **16 kHz**（匹配 SenseVoice / Wav2Vec2 预训练前端），但在声码解码侧输出 **24 kHz** 波形。计算 PESQ/STOI 时必须把参考真值与重建音频统一重采样到指标规定采样率（宽带 PESQ-WB 强制 16 kHz）。
3. **因果流式分块长度未对齐累积步长**：Mimi（24 kHz, 12.5 Hz）单帧对应 `1920` 个采样点，ZipCodec（16 kHz, 6.25 Hz）单帧对应 `2560` 个采样点。流式分块送入长度若不是帧步长的整数倍，零填充残余会在块边界引入周期性相移与咔哒噪声。
4. **Mimi 变码本截断口径漂移**：Mimi 单个检查点可在推理期自由指定 `num_quantizers` 为 `6`（0.83 kbps）、`8`（1.10 kbps）或 `16`（2.20 kbps）。在评测脚本中须显式打印实际激活码本数与换算码率，防止把 6 码本配置拿去和 2.20 kbps 竞品直接比拼 PESQ。
5. **HTK 与 Slaney 梅尔前端混用**：当自训声码器或提取 S3Tokenizer 的 128 维 Log-Mel 时，若前端默认 `librosa`（Slaney 等面积归一化）而推理改用等峰高 HTK 滤波器，高频通道将出现超过 10 dB 的能量倾斜（详见正文第 2 章图 9）。

---

## 5. 七大编解码器隔离环境最小复现配方（`[C-隔离环境复现配方]`）

以下 7 段最小复现脚本均面向独立 GPU/CPU 隔离环境设计，遵循“加载固定采样率波形 → 编码并核验形状与有效码率 → 解码重建 → 保存对比 WAV”四步闭环。涉及 Hugging Face 权重拉取时，建议提前配置 `HF_HOME` 缓存路径。

### 5.1 Mimi（Kyutai 12.5 Hz 因果 Split-RVQ）

- **官方仓库**：[`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) · Hugging Face：`kyutai/mimi`
- **关键结构**：24 kHz 因果 SEANet `(4,5,6,8)` + 8 层因果 Transformer + 步长 2 下采样（累积 $1920\times$）→ 1 语义 VQ（WavLM-Large L6 蒸馏）+ 7～31 级并行声学 RVQ。

```bash
# 方式 A：通过 Hugging Face Transformers（零编译，推荐快速复现）
pip install "transformers>=4.49" "torch>=2.4" "torchaudio>=2.4" "soundfile"
# 方式 B：官方原生流式包（支持 streaming_forever 环形状态缓存）
pip install moshi
```

```python
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, MimiModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "kyutai/mimi"
model = MimiModel.from_pretrained(model_id).to(device).eval()
fe = AutoFeatureExtractor.from_pretrained(model_id)

# 输入严格为 24 kHz 单声道，长度截齐到 1920 样本整数倍
wav_24k = load_mono_audio("sample.wav", target_sr=24000)  # (1, 1, T)
n_frames = wav_24k.shape[-1] // 1920
wav_24k = wav_24k[:, :, : n_frames * 1920].to(device)

with torch.no_grad():
    # 对比 8 码本 (1.10 kbps) 与 16 码本 (2.20 kbps) 两档推理截断
    for n_q in (8, 16):
        enc = model.encode(wav_24k, num_quantizers=n_q)
        codes = enc.audio_codes  # (B=1, Q=n_q, T=n_frames)
        bitrate_kbps = 12.5 * n_q * 11 / 1000.0
        recon = model.decode(codes).audio_values.squeeze().cpu().numpy()
        print(f"[Mimi n_q={n_q}] codes={tuple(codes.shape)}, bitrate={bitrate_kbps:.2f} kbps")
        sf.write(f"out_mimi_q{n_q}.wav", recon, 24000)
```

### 5.2 S3Tokenizer / CosyVoice 3（25 Hz 有监督 8 维 FSQ）

- **官方仓库**：[`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice)
- **关键结构**：在 SenseVoice-Large 多语语音识别编码器内部插入 8 维有限标量量化（FSQ，$L=[3]^8 \implies V=6561$，利用率接近 100%），输出干净的 25 Hz 单流语义词元，再由块感知因果 OT-CFM + HiFTNet 解码为 24 kHz 语音。

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
pip install -r requirements.txt
# 仅提取 25 Hz S3Tokenizer v2/v3 词元时，也可在隔离环境中安装社区独立封装 s3tokenizer
```

```python
import sys
import torch
import torchaudio

# 在克隆的 CosyVoice 仓库根目录下运行
sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import CosyVoice2  # CosyVoice 3 沿用同族前端提取接口

# 16 kHz 输入特征提取 -> 25 Hz 单流离散语义词元 (B, T)
model_dir = "pretrained_models/CosyVoice2-0.5B"
cosy = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=torch.cuda.is_available())

prompt_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(0)  # (1, T_16k)
speech_token, token_len = cosy.frontend._extract_speech_token(prompt_16k)
print(f"[S3Tokenizer] codes={tuple(speech_token.shape)}, vocab<=6561, rate≈25 Hz")
# 注：S3Tokenizer 仅保留语言语义，需配合目标音色提示经流匹配模块还原 24 kHz 波形
```

### 5.3 X-Codec 2.0（50 Hz 单码本 65,536 词表 FSQ）

- **官方仓库**：[`zhenye234/X-Codec-2.0`](https://github.com/zhenye234/X-Codec-2.0) · Hub：[`HKUSTAudio/xcodec2`](https://github.com/HKUSTAudio/xcodec2)
- **关键结构**：融合多语 w2v-BERT 2.0 语义特征与声学编码器，使用单层 $4^8 = 65536$ FSQ 码本（50 Hz, 0.80 kbps）配合 Vocos iSTFT 解码器，免除多码本展平。注意其预训练权重为 **CC-BY-NC-4.0**。

```bash
pip install xcodec2  # 建议单独环境，锁定与仓库 README 一致的 transformers 版本
```

```python
import soundfile as sf
import torch
from xcodec2.modeling_xcodec2 import XCodec2Model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = XCodec2Model.from_pretrained("HKUSTAudio/xcodec2").to(device).eval()

wav_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(1).to(device)  # (B=1, T_16k)
with torch.no_grad():
    vq_code = model.encode_code(input_waveform=wav_16k)  # (B=1, 1, T_50hz)
    recon = model.decode_code(vq_code).squeeze().cpu().numpy()

print(f"[X-Codec 2.0] codes={tuple(vq_code.shape)}, 50 Hz × 16 bits = 0.80 kbps")
sf.write("out_xcodec2.wav", recon, 16000)
```

### 5.4 Qwen-TTS-Tokenizer-12Hz（12.5 Hz 16 码本因果 Code2Wav）

- **官方仓库**：[`QwenLM/Qwen3-TTS`](https://github.com/QwenLM/Qwen3-TTS) · Hugging Face：`Qwen/Qwen3-TTS-Tokenizer-12Hz`
- **关键结构**：与 Qwen3-Omni 同源的 12.5 Hz、16 层 RVQ（$V=2048$，2.20 kbps）声学编解码器，彻底摒弃高延迟滑窗 DiT，采用约 200M 参数的严格因果卷积网络 **Code2Wav**（上采样率 `[8, 5, 4, 3] × [2, 2] = 1920×`），第 1 帧即可零前瞻流式输出 24 kHz 波形。

```bash
pip install -U qwen-tts soundfile
```

```python
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSTokenizer

device = "cuda:0" if torch.cuda.is_available() else "cpu"
tokenizer = Qwen3TTSTokenizer.from_pretrained("Qwen/Qwen3-TTS-Tokenizer-12Hz", device_map=device)

enc = tokenizer.encode("sample_24k.wav")
# 官方接口返回按时间主轴排列的 16 码本张量 (T, 16) 或列表封装
codes_tq = enc.audio_codes[0] if isinstance(enc.audio_codes, list) else enc.audio_codes
codes_bqt = to_canonical_bqt(codes_tq, expected_q=16, vocab_size=2048)
print(f"[Qwen-TTS-12Hz] raw={tuple(codes_tq.shape)} -> canonical={tuple(codes_bqt.shape)}, 2.20 kbps")

wavs, sr = tokenizer.decode(enc)
sf.write("out_qwen_12hz.wav", wavs[0], sr)  # sr == 24000
```

### 5.5 FocalCodec 与 FocalCodec-Stream（单码本 BSQ，0.16～0.80 kbps）

- **官方仓库**：[`lucadellalib/focalcodec`](https://github.com/lucadellalib/focalcodec)
- **关键结构**：使用焦点调制网络（Focal Modulation）与二值球面量化（BSQ，$V=2^{13}=8192$ 或 $2^{16}=65536$），将 WavLM 表征压缩至 50 / 25 / 12.5 Hz。`FocalCodec-Stream` 通过多阶段因果蒸馏把理论算法延迟压至 **80 ms**。

```bash
pip install focalcodec
```

```python
import soundfile as sf
import torch
from focalcodec import FocalCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
# 可选离线极低码率版 (12.5 Hz, 0.16 kbps) 或因果流式版 (FocalCodec-Stream)
codec = FocalCodec.from_pretrained("lucadellalib/focalcodec_50hz").to(device).eval()

wav_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(1).to(device)  # (B=1, T_16k)
with torch.no_grad():
    toks = codec.sig_to_toks(wav_16k)   # (B=1, T)
    recon = codec.toks_to_sig(toks).squeeze().cpu().numpy()

print(f"[FocalCodec] codes={tuple(toks.shape)}, BSQ single stream")
sf.write("out_focalcodec.wav", recon, 16000)
```

### 5.6 ZipCodec（6.25 Hz 超低帧率因果流式，0.80 kbps）

- **官方仓库**：[`lucadellalib/zipcodec`](https://github.com/lucadellalib/zipcodec) · 论文：`arXiv:2609.11642`
- **关键结构**：面向极短序列语音语言模型的 2026 年因果流式突破。采用 16 kHz 输入、**6.25 Hz** 帧率（每帧 2,560 样本 = 160 ms）、标量球面量化与延迟感知流式解码器，在 0.80 kbps 下兼顾低重建词错率（dWER 2.83%）与消费级 CPU 实时单路推理能力。

```bash
git clone https://github.com/lucadellalib/zipcodec.git
cd zipcodec && pip install -e .
```

```python
import soundfile as sf
import torch
from zipcodec import ZipCodec  # 以官方仓库最新导出类名为准，安装后先核对 zipcodec/__init__.py

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = ZipCodec.from_pretrained("lucadellalib/zipcodec").to(device).eval()

# 16 kHz 输入，对齐 6.25 Hz 步长 2560 采样点
wav_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(1)
n_frames = wav_16k.shape[-1] // 2560
wav_16k = wav_16k[:, : n_frames * 2560].to(device)

with torch.no_grad():
    codes = codec.encode(wav_16k)
    recon = codec.decode(codes).squeeze().cpu().numpy()

print(f"[ZipCodec] 6.25 Hz frames={n_frames}, codes={tuple(codes.shape)}, algo_delay=160 ms")
sf.write("out_zipcodec.wav", recon, 16000)
```

### 5.7 NeuCodec（0.80 kbps 无 NC 污染商用单码本 FSQ）

- **官方仓库**：[`neuphonic/neucodec`](https://github.com/neuphonic/neucodec) · 论文：`arXiv:2509.09550`
- **关键结构**：专为需要清晰商用合规链条的语音语言模型构建。采用 50 Hz 单码本 FSQ（$V = 65536$，0.80 kbps），接收 16 kHz 语音编码并重建 24 kHz 波形，官方同时提供面向端侧部署的 `Distill-NeuCodec` 蒸馏检查点。

```bash
pip install neucodec
```

```python
import soundfile as sf
import torch
from neucodec import NeuCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(device).eval()

# 注意：NeuCodec 编码侧接收 16 kHz (B, 1, T)，解码输出为 24 kHz！
wav_16k = load_mono_audio("sample.wav", target_sr=16000).to(device)  # (1, 1, T_16k)
with torch.no_grad():
    fsq_codes = codec.encode_code(wav_16k)  # (1, 1, T_50hz)
    recon_24k = codec.decode_code(fsq_codes).squeeze().cpu().numpy()

print(f"[NeuCodec] codes={tuple(fsq_codes.shape)}, 0.80 kbps FSQ -> 24 kHz output")
sf.write("out_neucodec_24k.wav", recon_24k, 24000)
```

---

## 6. LibriSpeech `test-clean` 核验榜单快照（`2026-12`，`[B-官方文档与论文]`）

以下数值全部取自各模型一手主论文在 LibriSpeech `test-clean`（2,620 条英语朗读语音）上的公开评测表。因信号级指标（PESQ/STOI）与生成式低码率编解码器采用的非相位对齐指标（UTMOS/dWER/SIM）分属两类评测口径，下表拆分为两个同口径子表并标明来源出处。

### 6.1 信号级与感知综合口径（PESQ-WB / STOI / UTMOS / SIM）

| Codec / Tokenizer | 来源主表 | 流式与帧率 | 码本配置 | 码率 (kbps) | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth（参考真值）** | X-Codec2 / BigCodec | — | 16 kHz 原始参考 | — | 4.64 | 1.00 | 4.09 | 1.00 |
| **Qwen-TTS-Tokenizer-12Hz** | Qwen3-TTS Tab. 4 (`2601.15621`) | 因果 / 12.5 Hz | $16 \times 2048$ | 2.20 | **3.21** | **0.96** | **4.16** | **0.95** |
| **Mimi (16-cb)** | Qwen3-TTS Tab. 4 (`2601.15621`) | 因果 / 12.5 Hz | $16 \times 2048$ | 2.20 | 2.88 | 0.94 | 3.87 | 0.87 |
| **FireRedTTS-2 Tokenizer** | Qwen3-TTS Tab. 4 (`2601.15621`) | 因果 / 12.5 Hz | $16 \times 2048$ | 2.20 | 2.73 | 0.94 | 3.88 | 0.87 |
| **EnCodec-6k（基线）** | BigCodec Tab. I (`2409.05377`) | 因果 / 75.0 Hz | $8 \times 1024$ | 6.00 | 2.72 | 0.94 | N/A | 0.92 |
| **BigCodec (159M)** | BigCodec Tab. I (`2409.05377`) | 非流式 / 80.0 Hz | $1 \times 8192$ | 1.04 | 2.68 | 0.93 | N/A | 0.84 |
| **SpeechTokenizer** | Qwen3-TTS Tab. 4 (`2601.15621`) | 非流式 / 50.0 Hz | $8 \times 1024$ | 4.00 | 2.60 | 0.92 | 3.90 | 0.85 |
| **DAC-4k（基线）** | BigCodec Tab. I (`2409.05377`) | 非流式 / 50.0 Hz | $8 \times 1024$ | 4.00 | 2.59 | 0.93 | N/A | 0.91 |
| **DualCodec 12.5Hz** | DualCodec Tab. 3 (Interspeech 25) | 非流式 / 12.5 Hz | 6-RVQ | 0.93 | 2.54 | 0.92 | 4.11 | N/A |
| **X-Codec 2.0** | Qwen3-TTS Tab. 4 / `2502.04128` | 非流式 / 50.0 Hz | $1 \times 65536$ FSQ | 0.80 | 2.43 | 0.92 | 4.13 | 0.82 |
| **Mimi (8-cb 默认)** | Moshi (`2410.00037`) / BiMTokenizer | 因果 / 12.5 Hz | $8 \times 2048$ | 1.10 | 2.26 | 0.90 | 3.50 | 0.70 |
| **Mimi (6-cb 截断)** | DualCodec Tab. 3 (Interspeech 25) | 因果 / 12.5 Hz | $6 \times 2048$ | 0.83 | 1.99 | 0.89 | 3.43 | N/A |

### 6.2 超低码率生成式解码口径（UTMOS / dWER / WavLM SIM）

FocalCodec 系列与 ZipCodec 在极低码率下放宽逐样本相位对齐约束以换取更高可懂度与自然度，原论文按行业规范省略 PESQ/STOI，改报基于 `Whisper-small` 的重建差分词错率 `dWER` 与说话人相似度 `SIM`：

| Codec 变体 | 来源论文 | 流式与算法延迟 | 帧率 (Hz) | 码率 (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FocalCodec @50** | `arXiv:2502.04465` | 离线非流式 | 50.0 | 0.65 | 4.05 | **2.18** | **97.4** |
| **FocalCodec @12.5** | `arXiv:2502.04465` | 离线非流式 | 12.5 | **0.16** | **4.22** | 7.94 | 93.9 |
| **FocalCodec-S@50-65k** | `arXiv:2509.16195` | 因果流式 / **80 ms** | 50.0 | 0.80 | 3.85 | 3.68 | **97.0** |
| **ZipCodec** | `arXiv:2609.11642` | 因果流式 / **160 ms** | **6.25** | 0.80 | **3.89** | **2.83** | N/A |

---

## 7. 工程选型速查清单

选型时建议按业务硬约束由上至下逐条筛查，而非盲目追逐单一论文最高分：

- **需要严格全双工低延迟与端到端因果直解**：首选 **Qwen-TTS-Tokenizer-12Hz**（Apache-2.0，2.20 kbps，97 ms TTS 首包）或 **Mimi**（CC-BY-4.0，80 ms 帧，1.10 kbps 省词元预算）。
- **需要单码本平坦词表直接接入标准文本 LLM**：若要求商业合规，选 **NeuCodec**（Apache-2.0，无 NC 数据污染）、**S3Tokenizer / CosyVoice 3**（Apache-2.0，配合流匹配声码器）或 **FocalCodec / ZipCodec**（Apache-2.0）；纯学术复现 LLaSA 体系可选 **X-Codec 2.0**（注意权重 CC-BY-NC-4.0）。
- **需要同时编码音乐、多声部歌声与复杂环境音效**：语音蒸馏型编解码器会破坏和弦与高频泛音，应改选 **DAC (44.1 kHz)**、**APCodec (48 kHz)** 或连续统一表征方案（详见正文第 3 章与第 8 章）。

---

## 参考文献

1. Défossez A., Mazaré L., Orsini M., et al. *Moshi: a speech-text foundation model for real-time dialogue*. `arXiv:2410.00037`, 2024.
2. Du Z., Chen Q., Zhang S., et al. *CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens* (`arXiv:2407.05407`); *CosyVoice 2* (`arXiv:2412.10117`); *CosyVoice 3* (`arXiv:2505.17589`).
3. Ye Z., Sun P., Lei J., et al. *Codec Does Matter: Exploring the Semantic Shortcoming of Codec for Audio Language Model* (`arXiv:2408.17175`); *Llasa / X-Codec 2.0* (`arXiv:2502.04128`); *Improving X-Codec-2.0: 25 Hz Latent Rate and 24 kHz Sampling* (`arXiv:2601.20185`).
4. Xu J., et al. (Qwen Team). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
5. Della Libera L., et al. *FocalCodec: Low-Bitrate Speech Coding via Focal Modulation Networks* (`arXiv:2502.04465`); *FocalCodec-Stream* (`arXiv:2509.16195`); *ZipCodec* (`arXiv:2609.11642`).
6. Neuphonic Team. *NeuCodec: Lightweight Commercial-Ready FSQ Neural Speech Codec*. `arXiv:2509.09550`, 2025.
7. Kumar R., Seetharaman P., Luebs A., Kumar I., Kumar K. *High-Fidelity Audio Compression with Improved RVQGAN (DAC)*. `arXiv:2306.06546`, 2023.
8. Xin D., Tan X., Takamichi S., Saruwatari H. *BigCodec: Pushing the Limits of Low-Bitrate Neural Speech Codec*. `arXiv:2409.05377`, 2024.
9. Li J., et al. *DualCodec: Low-Frame-Rate, Semantically-Enhanced Neural Audio Codec for Speech Generation*. `arXiv:2505.13000`, Interspeech 2025.
