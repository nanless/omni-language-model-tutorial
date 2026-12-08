# 手册 01 · 神经音频编解码器与语音 Tokenizer 源码复现（HB-01）

🌐 **简体中文** ｜ [English](../research_en/01_codecs_and_tokenizers.md)

> **手册定位**：本手册对应正文第 2 章与第 3 章，提供 7 个旗舰神经音频编解码器与语音 Tokenizer 的隔离环境复现指南、四层开源许可审计、跨仓张量轴序桥接、采样率与流式分块排障清单，以及音乐、多语与通用音频 SSL 编码器谱系速查。
>
> **证据徽章与权威口径**：本页按 [`README.md`](README.md) 标注 **`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；所有源码仓与许可条款对齐 [`SOURCES.lock.json`](../SOURCES.lock.json)，完整定量榜单以 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) Matrix 3 为唯一数值来源。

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

## 2. 旗舰编解码器、连续 VAE 与 SSL 编码器四层许可审计

在语音与全模态开源生态中，仅看 GitHub 仓库根目录的 `LICENSE` 徽章容易遗漏商用合规风险。下表按**代码许可 / 权重许可 / 上游数据与教师谱系 / 商业生产判定**四层边界核验 7 个核心复现对象、2025–2026 旗舰拓展编解码器及经典 SSL 编码器（核验日期：`2026-12-08`）。

### 2.1 七大核心复现对象（`[B-官方文档与论文]`）

| 模型 / Tokenizer | 官方仓库与主论文 | 采样率 / 帧率 | 量化结构（$Q \times V$）与码率 | 流式 / 算法延迟 | 代码许可 | 权重许可 | 上游数据与教师谱系 | 商业生产判定 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mimi** | [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)<br>`arXiv:2410.00037` | 24 kHz<br>12.5 Hz | Split-RVQ：1 语义 + 7～31 声学<br>$V=2048$；默认 8-cb = **1.10 kbps** | 严格因果<br>**80 ms** 帧（25 Hz 处 250 帧滑窗 = **10 s**） | MIT (Py) /<br>Apache-2.0 (Rust) | **CC-BY-4.0** | WavLM-Large L6 蒸馏；无 NC 数据污染声明 | 商用可用（须署名） |
| **S3 Tokenizer / CosyVoice 3** | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>独立封装: [xingchensong/S3 Tokenizer](https://github.com/xingchensong/S3 Tokenizer)<br>`arXiv:2407.05407`, `2412.10117`, `2505.17589` | 16 kHz 入 /<br>24 kHz 出<br>25 Hz | 有监督 SenseVoice 瓶颈<br>v1 VQ-4096 → v2/v3 8D FSQ ($3^8=6561$)，**0.32 kbps** | 块感知因果流匹配<br>~150 ms 首包 | Apache-2.0 | Apache-2.0 | SenseVoice-Large 多语语音表征与多任务监督 | 商用友好 |
| **X-Codec 2.0** | [zhenye234/X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0)<br>Hub: [HKUSTAudio/xcodec2](https://huggingface.co/HKUSTAudio/xcodec2)<br>`arXiv:2502.04128` | 16 kHz<br>50 Hz | 单层 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$，**0.80 kbps** | 非流式离线<br>(w2v-BERT2 + Vocos) | MIT | **CC-BY-NC-4.0** | 继承多语公开语音与 Emilia 语料 NC 约束 | 仅限学术研究；商用请改选 **NeuCodec** 或洁净重训 |
| **Qwen-TTS-Tokenizer-12Hz** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621`, `2509.17765` | 24 kHz<br>12.5 Hz | 16 层多码本（1 语义 + 15 残差）<br>$V=2048$，**2.20 kbps** + Code2Wav | 严格因果卷积<br>80 ms 帧（~97 ms TTS） | Apache-2.0 | Apache-2.0 | 通义多语语音训练管线；端到端因果解码 | 商用友好 |
| **FocalCodec / -Stream** | [lucadellalib/focalcodec](https://github.com/lucadellalib/focalcodec)<br>`arXiv:2502.04465`, `2509.16195` | 16 kHz<br>50 / 25 / 12.5 Hz | 单码本二值球面量化 BSQ<br>$V=2^{13}=8192$ / $2^{16}=65536$，**0.16～0.80 kbps** | 离线版 / Stream 因果版<br>**80 ms** 延迟 | Apache-2.0 | Apache-2.0 | WavLM 特征提取与多阶段因果蒸馏 | 商用友好（核查上游 WavLM 依赖） |
| **MOSS-Audio-Tokenizer (CAT)** | [OpenMOSS/MOSS-Audio-Tokenizer](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer)<br>`arXiv:2602.10934` | 24 kHz 单声道 (v1)<br>48 kHz 立体声 (v2)<br>**12.5 Hz** | 32 层因子化 RVQ ($V=1024$/层)<br>可变码率 **0.125～4.0 kbps** | 无卷积纯因果 Transformer<br>**80 ms** 帧（1.6B/2B/Nano） | Apache-2.0 | Apache-2.0 | 300 万小时语音+音效+音乐从零联合训练 | 商用友好（全能因果标杆） |
| **NeuCodec** | [neuphonic/neucodec](https://github.com/neuphonic/neucodec)<br>`arXiv:2509.09550` | 16 kHz 入 /<br>24 kHz 出<br>50 Hz | 单码本 8D FSQ `(4,4,4,4,4,4,4,4)`<br>$4^8=65{,}536$，**800 bps (0.80 kbps)** | 低延迟 / 含 42M `Distill-NeuCodec` | Apache-2.0 | Apache-2.0 | 无 NC 污染洁净商用语音语料；抗信道误码鲁棒 | 商用友好（零 NC 污染替代 X-Codec 2.0） |

### 2.2 旗舰拓展编解码器、连续 VAE、评测基准与底层量化库（`[B-官方文档与论文]`）

除上述 7 个核心复现脚本外，工程选型还应掌握以下 2023–2026 关键离散编解码器、连续声学 VAE、经典对照基线与统一评测框架：

| 模型 / 仓库 | 论文与架构定位 | 代码 / 权重许可 | 关键工程与合规注意点 |
| :--- | :--- | :--- | :--- |
| **MingTok-Audio (`AudioVAE`)**<br>[inclusionAI/MingTok-Audio](https://github.com/inclusionAI/MingTok-Audio) | `arXiv:2511.05516`；~1B 纯无卷积严格因果 Transformer 连续 VAE（50 Hz） | Apache-2.0 / Apache-2.0 | 统一语义理解、生成与编辑的连续表征代表，对比 1B+ 离散 RVQ 路线 |
| **LongCat-Audio-Codec**<br>[meituan-longcat/LongCat-Audio-Codec](https://github.com/meituan-longcat/LongCat-Audio-Codec) | `arXiv:2510.15227`；16.67 Hz，0.43～0.87 kbps，解耦 1 语义 + 并行/残差声学码本 | MIT / MIT | 面向语音 LLM 设计的流式低延迟解码器（~100 ms），商用许可极简 |
| **FlowDec**<br>[facebookresearch/FlowDec](https://github.com/facebookresearch/FlowDec) | `arXiv:2503.01485`（ICLR 2025）；48 kHz 全频带非对抗离散编码 + 少步 CFM 后置滤波 | 核查仓库条款 | 将经典离散编解码与条件流匹配随机后置滤波衔接，高感知保真 |
| **Higgs Audio v2 Tokenizer**<br>HF: `bosonai/higgs-audio-v2-tokenizer` | [boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio)；24 kHz、**25 Hz**（步长 960）统一语音+音乐+音效 RVQ | **Boson Higgs Audio 2 社区许可** | 非扩散高速反卷积解码；商业部署须向 Boson AI 确认定制授权 |
| **FACodec (NaturalSpeech 3)**<br>[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion) | `arXiv:2403.03100`（Microsoft Research）；因子化 VQ 显式解耦内容、韵律、音色与声学细节 | MIT / 研究权重核查 | 通过监督损失与梯度反转实现四属性正交解耦，奠定解耦编码范式 |
| **LFSC (NVIDIA)**<br>[NVIDIA/NeMo](https://github.com/NVIDIA/NeMo) | `arXiv:2409.12117`；21.5 Hz、1.89 kbps FSQ + 对抗训练低帧率语音编码器 | Apache-2.0 / 视 checkpoint | 证明低帧率 FSQ 可显著加速语音 LLM 训练与推理收敛 |
| **SoundStorm / AudioLM** | `arXiv:2305.09636` / `2209.03143`（Google）；MaskGIT 式并行非自回归 RVQ 声学 token 生成 | 闭源权重（社区有复现） | 确立“语义+声学分层”与并行掩码解码范式，为 MaskGCT 与离散扩散前身 |
| **Stable Audio Open (`Oobleck VAE`)**<br>[Stability-AI/stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) | `arXiv:2407.14358`；44.1 kHz 立体声连续音频 VAE（Oobleck） | MIT / **Stability 社区许可（<1M USD ARR）** | 通用音频与音乐连续潜空间标杆，对应离散 DAC / EnCodec；注意营收门槛 |
| **ZipCodec**<br>[lucadellalib/zipcodec](https://github.com/lucadellalib/zipcodec) | `arXiv:2609.11642`；16 kHz、**6.25 Hz**（160 ms 因果帧，0.80 kbps）标量球面量化 | Apache-2.0 / Apache-2.0 | 842M 研究型超低帧率编码器，CPU 单路可实时；安装后核对导出类名 |
| **XY-Tokenizer / FireRedTTS-2** | `arXiv:2506.23325`（12.5 Hz 8-RVQ 1.00 kbps）；`arXiv:2509.02020`（12.5 Hz 16-RVQ 2.20 kbps） | 核查各仓根许可 | `XY-Tokenizer` 缓解语义-声学冲突；`FireRedTTS-2` 因果流式约 140 ms 首包 |
| **DAC**<br>[descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) | `arXiv:2306.06546`；44.1 kHz 通用音频与音乐高保真基线（9-RVQ，~8 kbps） | MIT / MIT | 默认非因果；采用 Snake 激活与因子化 $\ell_2$ 归一化码本 |
| **EnCodec**<br>[facebookresearch/encodec](https://github.com/facebookresearch/encodec) | `arXiv:2210.13438`；24 kHz 单声道（75 Hz，**因果**）/ 48 kHz 立体声（150 Hz，**非因果**） | MIT / **CC-BY-NC-4.0** | 编码器下采样步长为 **`(2, 4, 5, 8)`**（解码器逆序 `(8, 5, 4, 2)`）；权重非商用 |
| **BigCodec**<br>[Aria-K-Alethia/BigCodec](https://github.com/Aria-K-Alethia/BigCodec) | `arXiv:2409.05377`（**东京大学 & 微软研究院**）；159M 单码本（80 Hz，1.04 kbps） | MIT / MIT | **非因果** BiLSTM 结构，验证大编码器容量可换取单码本高保真 |
| **SpeechTokenizer / WavTokenizer / DualCodec / MiMo** | `SpeechTokenizer`（50 Hz 8-RVQ）；`WavTokenizer`（单码本 iSTFT）；`DualCodec`（`Amphion`）；`MiMo-Audio-Tokenizer`（1.2B 25 Hz） | Apache-2.0 / MIT（注意 `DualCodec` Emilia NC） | `MiMo-Audio-Tokenizer` 与 4× Patch 聚合（6.25 Hz）配套 |
| **Codec-SUPERB & DASB & VQ 库** | `Codec-SUPERB`（`arXiv:2402.13071`）；`DASB`（`arXiv:2406.14294`）；[`vector-quantize-pytorch`](https://github.com/lucidrains/vector-quantize-pytorch) | Apache-2.0 / MIT | 超越单一 LibriSpeech PESQ 的多任务编解码评测套件与纯 PyTorch 量化参考库 |

### 2.3 SSL 编码器全景：音乐、超大规模多语、通用音频 JEPA 与音节编码（`[B-官方文档与论文]`）

与第 2 章前端理论衔接，下表补全除语音 `HuBERT`/`WavLM`/`Whisper` 之外的三类核心 SSL 编码器谱系：

| 谱系分支 | 代表模型与核验论文 | 官方仓库 / 生态 | 核心机制与关键工程意义 |
| :--- | :--- | :--- | :--- |
| **音乐 SSL 与跨模态检索** | **MERT**（`2306.00107`）、**MuQ / MuQ-MuLan**（`2501.01108`）、**CLaMP 2**（`2410.13267`）、**CLaMP 3**（`2502.10362`） | `yizhilll/MERT`、`tencent-ailab/MuQ`、`sanderwood/clamp3` | `MERT` 融合声学 RVQ-VAE 与乐理 CQT 双教师；`MuQ` 提供中英音乐-文本对比学习；`CLaMP 3` 打通音频、MIDI、乐谱与多语文本 |
| **超大规模多语语音 SSL** | **Google USM**（`2303.01037`，2B / 12M h / 300+ 语）、**XLS-R**（`2111.09296`，128 语）、**Meta MMS**（`2305.13516`，1,000+ 语）、**Omnilingual ASR**（`2511.09690`，7B / 1,600+ 语） | `facebookresearch/omnilingual-asr`（**Apache-2.0**）、HF `facebook/mms-*` | 展现 SSL 从千小时英语扩展至千万小时级与上千语种的缩放路径；`Omnilingual ASR` 全量 Apache-2.0 商用可用 |
| **通用音频 JEPA 与事件迁移** | **Audio-JEPA**（`2507.02915`）、**WavJEPA**（`2509.23238`，原生波形潜空间预测）、**Whisper-AT**（`2307.03183`） | `LudovicTuncay/Audio-JEPA`、`labhamlet/wavjepa`、`YorickHe/Whisper-AT` | `Audio-JEPA`/`WavJEPA` 以潜空间预测规避像素级重建开销；`Whisper-AT` 证实冻结 Whisper 编码器仍保留丰富环境声事件表征 |
| **音节与发音器官解耦编码** | **Sylber**（`2410.07168`，~4～5 Hz 音节级嵌入）、**SPARC**（`2406.12998`，14 通道 50 Hz 声道运动学编码） | `Berkeley-Speech-Group/sylber`、`cheoljun95/Speech-Articulatory-Coding` | 将语音表征压缩至接近文本 token 速率的音节或发音动作维度，衔接第 3 章超低帧率与第 18 章临床语音 |

---

## 3. 跨仓张量轴序桥接与数值契约（`N9`）

不同开源仓库对音频波形、离散码本与声学帧的张量轴序约定高度分裂。直接把一个仓库的编码输出传入另一个仓库的调度器或 LLM 嵌入层，若维度 $Q$ 与时间步 $T$ 发生静默转置，模型仍能跑通前向传播，但输出将退化为无意义噪声。

### 3.1 七大编解码器输入输出张量契约对照表

| 编解码器 / 封装接口 | 编码输入波形轴序 | 编码输出离散码轴序 | 码本数 $Q$ 与索引范围 | 解码输出波形轴序 | 帧步长（采样点数） |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Mimi (`moshi` / HF `MimiModel`)** | `(B, 1, T_wav)` | **`(B, Q, T)`** | $Q \in [1, 32]$（默认 8），`0..2047` | `(B, 1, T_wav)` | 1,920 (@24 kHz) |
| **S3 Tokenizer (`CosyVoice 2/3`)** | `(B, T_mel, 128)` 或 16k 波形 | **`(B, T)`**（单流） | $Q = 1$，`0..6560` ($3^8$) | 流匹配+HiFTNet `(B, T_24k)` | 640 (@16 kHz) |
| **X-Codec 2.0 (`xcodec2`)** | `(B, T_wav)` | **`(B, 1, T)`** 或 `(B, T)` | $Q = 1$，`0..65535`（8D FSQ $4^8$） | `(B, 1, T_wav)` | 320 (@16 kHz) |
| **Qwen-TTS-Tokenizer-12Hz** | `(B, T_wav)` / 列表封装 | **`(B, T, Q)`**（按帧排列）或 `(T, 16)` | $Q = 16$，`0..2047` | `(B, T_wav)` @24 kHz | 1,920 (@24 kHz) |
| **FocalCodec / -Stream** | `(B, T_wav)` | **`(B, T)`**（单流 BSQ） | $Q = 1$，`0..8191` / `65535` | `(B, T_wav)` @16 kHz | 320 / 640 / 1,280 |
| **MOSS-Audio-Tokenizer (CAT)** | `(B, C, T_wav)` | **`(Q, B, T)`**（可切片前 $k$ 层） | $Q \le 32$，`0..1023` | `(B, C, T_wav)` @24/48 kHz | 1,920 (@24k) / 3,840 (@48k) |
| **NeuCodec** | `(B, 1, T_wav)` | **`(B, 1, T)`** | $Q = 1$，`0..65535`（8D FSQ `[4]*8`） | `(B, 1, T_wav)` @24 kHz | 320 (@16k) / 480 (@24k) |
| **本书零 GPU 核 (`math_foundations`)** | `(T_wav,)` | **`(T, Q)`**（延迟矩阵同轴） | 任意 $Q$ | `(T_wav,)` | 可配置 |

### 3.2 统一轴序桥接适配器（防 `(B, Q, T)` / `(B, T, Q)` 静默错位）

在跨模型组装训练或评测管线时，建议入口处立刻把所有离散码本规整为单一内部标准（例如 `(B, Q, T)`），并在进入延迟调度器或语言模型前显式校验码本维度与词表上界：

```python
import torch


def to_canonical_bqt(
    codes: torch.Tensor,
    expected_q: int,
    vocab_size: int,
    src_layout: str | None = None,
) -> torch.Tensor:
    """将 1D–3D 离散码本规整为 (B, Q, T) 并校验非空、轴序与词表上界（遵循附录 A 规则 N9）。"""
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
        else:
            raise ValueError(f"不支持的 src_layout={src_layout!r}（可选 T/BT/TQ/QT/BQT/BTQ）")
    elif codes.ndim == 1:
        if expected_q != 1:
            raise ValueError(f"1D 张量仅适用于单码本 expected_q=1，收到 expected_q={expected_q}")
        codes = codes.unsqueeze(0).unsqueeze(0)  # (T,) -> (1, 1, T)
    elif codes.ndim == 2:
        if expected_q == 1:
            codes = codes.unsqueeze(1)  # (B, T) -> (B, 1, T)
        elif codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"方形 2D 形状 {tuple(codes.shape)} 存在 (T, Q)/(Q, T) 歧义，请显式传入 src_layout（防附录 A N9 静默转置）"
            )
        elif codes.shape[1] == expected_q:
            codes = codes.transpose(0, 1).unsqueeze(0).contiguous()  # (T, Q) -> (1, Q, T)
        elif codes.shape[0] == expected_q:
            codes = codes.unsqueeze(0)  # (Q, T) -> (1, Q, T)
        else:
            raise ValueError(f"无法消歧二维形状 {tuple(codes.shape)} (expected_q={expected_q})")
    elif codes.ndim == 3:
        if codes.shape[-2] == expected_q and codes.shape[-1] == expected_q:
            raise ValueError(
                f"方形 3D 形状 {tuple(codes.shape)} 存在 (B, Q, T)/(B, T, Q) 歧义，请显式传入 src_layout（防附录 A N9 静默转置）"
            )
        elif codes.shape[1] == expected_q:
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
2. **输入与输出异构采样率**：S3 Tokenizer（CosyVoice 2/3）与部分版本 NeuCodec 在编码侧接收 **16 kHz**（匹配 SenseVoice / Wav2Vec2 预训练前端），但在声码解码侧输出 **24 kHz** 波形。计算 PESQ/STOI 时必须把参考真值与重建音频统一重采样到指标规定采样率（宽带 PESQ-WB 强制 16 kHz）。
3. **因果流式分块长度与滑窗时钟基准错配**：Mimi 与 MOSS-Audio-Tokenizer（24 kHz，12.5 Hz）单帧均对应 `1920` 样本；LongCat-Audio-Codec（24 kHz，16.67 Hz）单帧对应 `1440` 样本。分块长度若非步长整数倍，残余零填充会在块边界产生咔哒声。此外，Mimi 的 `encoder_transformer` 运行在 **25 Hz**（位于步长 2 下采样之前），其 `250` 帧滑窗对应 **`10.0 s`** 而非 20 s；EnCodec 的 24 kHz 编码器步长为 `(2, 4, 5, 8)`（解码器逆序），且 48 kHz 立体声版为**非因果**模式。
4. **Mimi 变码本截断口径漂移**：Mimi 单个 checkpoint 可在推理期自由指定 `num_quantizers` 为 `6`（0.83 kbps）、`8`（1.10 kbps）或 `16`（2.20 kbps）。在评测脚本中须显式打印实际激活码本数与换算码率，防止把 6 码本配置拿去和 2.20 kbps 竞品直接比拼 PESQ。
5. **HTK 与 Slaney 梅尔前端混用**：当自训声码器或提取 S3 Tokenizer 的 128 维 Log-Mel 时，若前端默认 `librosa`（Slaney 等面积归一化）而推理改用等峰高 HTK 滤波器，高频通道将出现超过 10 dB 的能量倾斜（详见正文第 2 章图 9）。

---

## 5. 七大编解码器隔离环境最小复现配方（`[C-隔离环境复现配方]`）

以下 7 段最小复现脚本均面向独立 GPU/CPU 隔离环境设计，遵循“加载固定采样率波形 → 编码并核验形状与有效码率 → 解码重建 → 保存对比 WAV”四步闭环。涉及 Hugging Face 权重拉取时，建议提前配置 `HF_HOME` 缓存路径。

### 5.1 Mimi（Kyutai 12.5 Hz 因果 Split-RVQ）

- **官方仓库**：[`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi) · Hugging Face：`kyutai/mimi`
- **关键结构**：24 kHz 因果 SEANet `(4, 5, 6, 8)` 先下采样至 **25 Hz**，经 8 层因果 Transformer（`d=512`，8 头，`250` 帧滑窗 = **`10.0 s` @ 25 Hz**，非 20 s），再过步长 2 因果卷积降至 **12.5 Hz**（累积 $1920\times$）→ 1 语义 VQ（WavLM-Large L6 蒸馏）+ 7～31 级并行声学 RVQ。

```bash
# 方式 A：通过 Hugging Face Transformers（零编译，推荐快速复现）
pip install "transformers>=4.49" "torch>=2.4" "torchaudio>=2.4" "soundfile"
# 方式 B：官方原生流式包（支持 streaming_forever 环形状态缓存）
pip install moshi
```

```python
import soundfile as sf
import torch
from transformers import MimiModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "kyutai/mimi"
model = MimiModel.from_pretrained(model_id).to(device).eval()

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

### 5.2 S3 Tokenizer / CosyVoice 3（25 Hz 有监督 8 维 FSQ）

- **官方仓库**：[`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) · 独立轻量封装：[`xingchensong/S3 Tokenizer`](https://github.com/xingchensong/S3 Tokenizer)（Apache-2.0）
- **关键结构与版本演进**：`v1` 采用 50/25 Hz 单码本 VQ（$V=4096$）；`v2` 在 SenseVoice-Large 内部插入 8D FSQ（$L=[3]^8 \implies V=6561$，25 Hz）；`v3`（CosyVoice 3）沿用 25 Hz 8D FSQ 并扩展多任务监督，由块感知因果 OT-CFM + HiFTNet 解码为 24 kHz 语音。

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
pip install -r requirements.txt
# 仅提取 25 Hz S3 Tokenizer v2/v3 token 时，也可在隔离环境中安装社区独立封装 s3tokenizer
```

```python
import sys
import torch

# 在克隆的 CosyVoice 仓库根目录下运行
sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import CosyVoice2  # CosyVoice 3 沿用同族前端提取接口

# 16 kHz 输入特征提取 -> 25 Hz 单流离散语义 token (B, T)
model_dir = "pretrained_models/CosyVoice2-0.5B"
cosy = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=torch.cuda.is_available())

prompt_16k = load_mono_audio("sample.wav", target_sr=16000).squeeze(0)  # (1, T_16k)
speech_token, token_len = cosy.frontend._extract_speech_token(prompt_16k)
print(f"[S3 Tokenizer] codes={tuple(speech_token.shape)}, vocab<=6561, rate≈25 Hz")
# 注：S3 Tokenizer 仅保留语言语义，需配合目标音色提示经流匹配模块还原 24 kHz 波形
```

### 5.3 X-Codec 2.0（50 Hz 单码本 65,536 词表 FSQ）

- **官方仓库**：[`zhenye234/X-Codec-2.0`](https://github.com/zhenye234/X-Codec-2.0) · Hub：[`HKUSTAudio/xcodec2`](https://huggingface.co/HKUSTAudio/xcodec2) · 论文：`arXiv:2502.04128`
- **关键结构**：融合多语 w2v-BERT 2.0 语义特征与声学编码器，使用单层 8D FSQ `(4, 4, 4, 4, 4, 4, 4, 4)`（$4^8 = 65{,}536$，50 Hz，0.80 kbps）配合 Vocos iSTFT 解码器，免除多码本展平。预训练权重为 **CC-BY-NC-4.0**（Emilia NC 继承），商用场景请直接切换至 §5.7 的 Apache-2.0 **NeuCodec**。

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
layout = "TQ" if codes_tq.ndim == 2 else "BTQ"
codes_bqt = to_canonical_bqt(codes_tq, expected_q=16, vocab_size=2048, src_layout=layout)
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

### 5.6 MOSS-Audio-Tokenizer（12.5 Hz 无卷积纯因果 Transformer，Apache-2.0）

- **官方仓库**：[`OpenMOSS/MOSS-Audio-Tokenizer`](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer) · 论文：`arXiv:2602.10934`（OpenMOSS / 复旦大学）
- **关键结构**：采用无卷积均质严格因果 Transformer（CAT），从零在 300 万小时语音、音效与音乐上联合预训练。输出 12.5 Hz、32 层因子化 RVQ（$V=1024$/层），推理期可按需截断码本层数以在 **0.125～4.0 kbps** 间平滑切换，提供 v1（1.6B 24 kHz 单声道）、v2（2B 48 kHz 立体声）与 Nano（~20～22M）checkpoint，全量 Apache-2.0 商用可用。

```bash
pip install "torch>=2.4" "torchaudio>=2.4" "transformers>=4.49" "accelerate" "soundfile"
```

```python
import soundfile as sf
import torch
import torchaudio
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
model = AutoModel.from_pretrained(
    model_id, trust_remote_code=True, low_cpu_mem_usage=True
).eval().to(device)

wav, sr = torchaudio.load("sample.wav")
if sr != model.sampling_rate:
    wav = torchaudio.functional.resample(wav, sr, model.sampling_rate)
n_ch = model.config.number_channels
wav = wav.repeat(n_ch, 1) if wav.shape[0] == 1 else wav[:n_ch]
wav = wav.unsqueeze(0).to(device)  # (B=1, C, T_wav)

with torch.no_grad():
    # 长音频流式场景可追加 chunk_duration=0.08
    enc = model.encode(wav, return_dict=True)
    # 对比全量 32-RVQ (4.0 kbps) 与截断前 8-RVQ (1.0 kbps) 重建
    for n_q in (8, 32):
        dec = model.decode(enc.audio_codes[:n_q], return_dict=True)
        audio_np = dec.audio.squeeze(0).transpose(0, 1).cpu().numpy()
        print(f"[MOSS-CAT n_q={n_q}] codes={tuple(enc.audio_codes[:n_q].shape)}, bitrate={12.5 * n_q * 10 / 1000:.2f} kbps")
        sf.write(f"out_moss_q{n_q}.wav", audio_np, model.sampling_rate)
```

### 5.7 NeuCodec（50 Hz 8D FSQ 无 NC 污染商用单码本，800 bps）

- **官方仓库**：[`neuphonic/neucodec`](https://github.com/neuphonic/neucodec) · 论文：`arXiv:2509.09550`（Julian et al., Neuphonic）
- **关键结构**：专为商用语音语言模型打造的洁净单码本编解码器，采用 **8 维 FSQ `(4, 4, 4, 4, 4, 4, 4, 4)`**（$4^8 = 65{,}536$，50 Hz × 16 bit = **800 bps / 0.80 kbps**），16 kHz 输入编码并输出 24 kHz 波形。FSQ 的内置坐标冗余使其在 10%～20% 信道误码下仍保持高可懂度；官方另提供 42M 轻量化 `Distill-NeuCodec`（`encRTF = 0.003`）。

```bash
pip install neucodec
```

```python
import soundfile as sf
import torch
from neucodec import NeuCodec

device = "cuda" if torch.cuda.is_available() else "cpu"
codec = NeuCodec.from_pretrained("neuphonic/neucodec").to(device).eval()

# NeuCodec 编码侧接收 16 kHz (B, 1, T)，解码输出为 24 kHz 波形
wav_16k = load_mono_audio("sample.wav", target_sr=16000).to(device)  # (1, 1, T_16k)
with torch.no_grad():
    fsq_codes = codec.encode_code(wav_16k)  # (1, 1, T_50hz), 8D FSQ [4]*8 -> 0..65535
    recon_24k = codec.decode_code(fsq_codes).squeeze().cpu().numpy()

print(f"[NeuCodec] codes={tuple(fsq_codes.shape)}, 8D FSQ [4]*8 = 800 bps -> 24 kHz")
sf.write("out_neucodec_24k.wav", recon_24k, 24000)
```

---

## 6. 复现对象 Pareto 锚点速览与权威榜单指针（`[B-官方文档与论文]`）

为杜绝多处手维护榜单产生漂移，完整的多模型编解码器评测矩阵以 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)（**Matrix 3**）及 [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md)（`HB-06`）为唯一权威来源。本节仅保留与 §5 复现配方一一对应的核心 Pareto 锚点，按评测协议拆分且将 `FocalCodec` 精简为 2 个 Pareto 锚点。

### 6.1 LibriSpeech `test-clean` 信号级与感知锚点（对应 `2026-12.json` Matrix 3）

| Codec / Tokenizer | 来源主表 | 流式与帧率 | 码本配置 | 码率 (kbps) | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth（参考真值）** | X-Codec2 / BigCodec | — | 16 kHz 原始参考 | — | 4.64 | 1.00 | 4.09 | 1.00 |
| **MOSS-Audio-Tokenizer v2 (32-cb)** | `arXiv:2602.10934` | 因果 / 12.5 Hz | $32 \times 1024$ RVQ | 4.00 | **~3.75** | **~0.97** | N/A | **~0.97** |
| **Qwen-TTS-Tokenizer-12Hz** | Qwen3-TTS Tab. 4 (`2601.15621`) | 因果 / 12.5 Hz | $16 \times 2048$ RVQ | 2.20 | **3.21** | **0.96** | **4.16** | **0.95** |
| **Mimi (16-cb)** | Qwen3-TTS Tab. 4 (`2601.15621`) | 因果 / 12.5 Hz | $16 \times 2048$ RVQ | 2.20 | 2.88 | 0.94 | 3.87 | 0.87 |
| **MOSS-Audio-Tokenizer (8-cb)** | `arXiv:2602.10934` | 因果 / 12.5 Hz | $8 \times 1024$ RVQ | 1.00 | ~2.87 | ~0.94 | N/A | ~0.88 |
| **X-Codec 2.0** *(NC 权重)* | `2502.04128` / Qwen3-TTS Tab. 4 | 非流式 / 50.0 Hz | 8D FSQ `[4]*8` | 0.80 | 2.44 | 0.92 | 4.13 | 0.82 |
| **Mimi (8-cb 默认)** | Moshi (`2410.00037`) | 因果 / 12.5 Hz | $8 \times 2048$ RVQ | 1.10 | 2.26 | 0.90 | 3.50 | 0.70 |

> **NeuCodec 独立评测协议备注（`arXiv:2509.09550` Tab. 2）**：原论文在 **CMU-Arctic 子集**报告干净重建锚点——`NeuCodec`（635M，24 kHz 解码）STOI `0.90`、PESQ `2.04`、WER `2.6%`、`encRTF = 0.018`；`Distill-NeuCodec`（42M，24 kHz 解码）STOI `0.91`、PESQ `2.12`、WER `2.8%`、`encRTF = 0.003`；在 LibriSpeech `test-clean` 上重点评估 10%～20% 比特翻转噪声下的抗误码鲁棒性。因测试集不同，不与上表混排。

### 6.2 超低码率生成式解码 Pareto 双锚点（UTMOS / `Whisper-small` dWER / SIM）

`FocalCodec` 系列在极低码率下放宽样本级相位对齐，下表精简保留**离线极低码率**与**因果 80 ms 流式**两个 Pareto 锚点（完整对照见 `2026-12.json` Matrix 3 与 `Codec-SUPERB` / `DASB`）：

| Codec 锚点 | 来源论文 | 流式与算法延迟 | 帧率 (Hz) | 码率 (kbps) | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FocalCodec @12.5（离线极低码率）** | `arXiv:2502.04465` | 离线非流式 | 12.5 | **0.16** | **4.22** | 7.94 | 93.9 |
| **FocalCodec-S@50-65k（因果流式）** | `arXiv:2509.16195` | 因果流式 / **80 ms** | 50.0 | 0.80 | 3.85 | **3.68** | **97.0** |

---

## 7. 工程选型速查清单

选型时建议按业务硬约束由上至下逐条筛查，而非盲目追逐单一论文最高分：

- **需要严格全双工低延迟与端到端因果直解**：首选 **MOSS-Audio-Tokenizer**（Apache-2.0，12.5 Hz 无卷积纯因果，统一语音+音效+音乐且可变码率）、**Qwen-TTS-Tokenizer-12Hz**（Apache-2.0，2.20 kbps，97 ms TTS 首包）、**LongCat-Audio-Codec**（MIT，16.67 Hz，~100 ms）或 **Mimi**（CC-BY-4.0，80 ms 帧，1.10 kbps）。
- **需要单码本平坦词表直接接入标准文本 LLM**：商业合规优先 **NeuCodec**（Apache-2.0，8D FSQ `[4]*8`，零 NC 数据污染）、**S3 Tokenizer / CosyVoice 3**（Apache-2.0，配合因果流匹配）或 **FocalCodec**（Apache-2.0）；纯学术复现 LLaSA 体系可选 **X-Codec 2.0**（权重 CC-BY-NC-4.0）。
- **需要同时编码音乐、多声部歌声、复杂音效或走连续潜空间**：可选 **MOSS-Audio-Tokenizer v2 (48 kHz)**、**DAC (44.1 kHz)**、**FlowDec (48 kHz)**、**MingTok-Audio (50 Hz 因果连续 VAE)** 或 **Stable Audio Open Oobleck VAE (44.1 kHz 立体声)**（注意营收许可边界）。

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
