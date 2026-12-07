# 手册 02 · ASR、TTS 与全模态开源模型推理源码剖析（HB-02）

🌐 **简体中文** ｜ [English](../research_en/02_asr_tts_and_omni_models.md)

> **手册定位**：本手册对应正文第 5～8 章，覆盖本地源码核验的四套流式 ASR 系统（`qwen3-asr-streaming`、`FunASR`、`X-ASR`、`sherpa-asr-mic`），以及六大上游旗舰模型——`Qwen3-Omni`、`CosyVoice 3`、`F5-TTS`、`Audio Flamingo 3`、`Step-Audio-R1` 与 `Meta SAM Audio`——的架构契约、四层许可审计、隔离环境推理配方与 `2026-12` 核验榜单快照。
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；所有上游仓库 URL 与许可证均与 [`SOURCES.lock.json`](../SOURCES.lock.json) 对齐。

---

## 1. 隔离环境约定与硬件显存基线

仓库根目录的 `.venv` 仅锁定 6 个零 GPU 依赖，用于保障纯 NumPy 教学核与离线构建稳定。复现本手册的 PyTorch/CUDA、Apple MLX 或 `sherpa-onnx` 推理配方时，请按后端类型拆建独立虚拟环境。

```bash
# 环境 A：NVIDIA GPU (PyTorch / Transformers / Qwen3 / CosyVoice / F5-TTS / SAM Audio)
python3 -m venv ~/venvs/omni-infer-cuda
source ~/venvs/omni-infer-cuda/bin/activate
pip install --upgrade pip
pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=4.51" "soundfile" "accelerate"

# 环境 B：Apple Silicon 端侧流式 ASR (MLX + sherpa-onnx，零 CUDA 依赖)
python3 -m venv ~/venvs/omni-asr-edge
source ~/venvs/omni-asr-edge/bin/activate
pip install "mlx-qwen3-asr" "sherpa-onnx" "sounddevice" "fastapi" "uvicorn" "websockets"
```

下表给出各代表模型的最小推荐显存与精度配置，便于在拉取权重前核对硬件预算：

| 模型 / 运行时 | 参数规模 | 推荐精度与后端 | 最小显存 / 内存预算 | 典型交互定位 |
| :--- | :---: | :--- | :---: | :--- |
| **sherpa-onnx Zipformer** | ~70M～160M | FP32 / INT8（CPU 或 CoreML） | < 1 GiB RAM | 零 GPU 笔记本实时听写与端侧语音输入 |
| **Qwen3-ASR-0.6B (MLX)** | 0.6B | BF16 / 4-bit MLX | ~1.2 GiB 统一内存 | Apple Silicon 本地低延迟 WebSocket ASR |
| **F5-TTS / CosyVoice 3** | 0.3B～1.5B | FP16 / BF16（CUDA） | 6～12 GiB VRAM | 零样本克隆与块感知流式发声 |
| **Audio Flamingo 3 (7B)** | 7B Dense | BF16（CUDA） | 18～24 GiB VRAM | 长音频理解、多轮问答与音频描述 |
| **Meta SAM Audio (Base/Large)** | 1B / 3B DiT | BF16（CUDA, 48 kHz） | 16～32 GiB VRAM | 文本/视觉/时间跨度三模态指令分离 |
| **Qwen3-Omni-30B-A3B** | 30.5B（3.3B 激活） | BF16 / FP8 MoE（CUDA） | 2×40 GiB 或单卡 80 GiB | 端到端音视频理解与 234 ms 首包全模态输出 |
| **Step-Audio-R1 (33B)** | ~33B | BF16 / INT8（CUDA） | 2×48 GiB 或单卡 80 GiB | 声学锚定长思维链推理（MGRD） |

---

## 2. 上游旗舰与本地参考仓库四层许可审计（`[B-官方文档与论文]`）

部署语音与全模态模型前，须同步核对**代码许可、权重许可、上游数据或教师依赖、商用准入判定**四层边界。尤其需要留意多款热门开源模型存在“代码 MIT/Apache-2.0、权重非商用 NC 或门控”的分裂条款（核验日期：`2026-12-07`）。

| 模型 / 仓库 | 官方源码与主论文 | 任务主责章节 | 代码许可 | 权重许可 | 关键依赖与商用准入提示 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Qwen3-Omni** | [QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)<br>`arXiv:2509.17765` | 第 4 / 7 章 | Apache-2.0 | Apache-2.0 | Instruct / Thinking / Captioner 均可商用 |
| **Qwen3-ASR** | [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)<br>`arXiv:2601.21337` | 第 5 章 | Apache-2.0 | Apache-2.0 | 含 0.6B / 1.7B 及强制对齐器，商用友好 |
| **Qwen3-TTS** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)<br>`arXiv:2601.15621` | 第 6 章 | Apache-2.0 | Apache-2.0 | 双轨 12.5 Hz 流式与 Code2Wav，商用友好 |
| **FunASR / SenseVoice** | [modelscope/FunASR](https://github.com/modelscope/FunASR)<br>[FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) | 第 5 章 | MIT | FunASR Model License | 允许商用，须遵循模型协议署名条款 |
| **X-ASR (`icefall/k2`)** | [k2-fsa/icefall](https://github.com/k2-fsa/icefall)<br>Hub: `GilgameshWind/X-ASR-zh-en` | 第 5 章 | Apache-2.0 | Apache-2.0 | 统一流式/离线 Zipformer，直出 `sherpa-onnx` |
| **sherpa-onnx** | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | 第 5 / 12 章 | Apache-2.0 | 视具体导出 ONNX 模型而定 | 运行时商用友好，须逐一复核所加载模型许可 |
| **CosyVoice 3** | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)<br>`arXiv:2505.17589` | 第 6 章 | Apache-2.0 | Apache-2.0 | 25 Hz FSQ + 块感知因果流匹配，商用友好 |
| **F5-TTS** | [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS)<br>`arXiv:2410.06885` | 第 6 章 | MIT | **CC-BY-NC-4.0** | 继承 Emilia 数据集非商用约束，商用须重训 |
| **Audio Flamingo 3** | [NVIDIA/audio-flamingo](https://github.com/NVIDIA/audio-flamingo)<br>`arXiv:2507.08128` | 第 7 章 | MIT | **NVIDIA OneWay NC** | 权重仅限非商用研究，不可直接上架商业服务 |
| **Step-Audio-R1** | [stepfun-ai/Step-Audio-R1](https://github.com/stepfun-ai/Step-Audio-R1)<br>`arXiv:2511.15848` | 第 7 章 | Apache-2.0 | Apache-2.0 | 基于 Qwen2.5-32B 与 Qwen2 音频塔，商用友好 |
| **Meta SAM Audio** | [facebookresearch/sam-audio](https://github.com/facebookresearch/sam-audio)<br>`arXiv:2512.18099` | 第 8 章 | **SAM License** | **SAM License（HF 门控）** | 须在 HF 申请授权并遵守自定义 AUP 条款 |

---

## 3. 四套本地流式 ASR 仓库逐行源码剖析（`[A-一手源码核验]`）

语音识别工程从端侧纯 CPU Transducer 到 Apple Silicon 编码器-LLM 跨越了完整架构谱系。以下四套本地核验仓库分别代表一条典型路线，适合作为第 5 章的源码对照实验。

### 3.1 四套仓库架构与流式稳定机制总览

| 本地仓库 | 范式与核心源码文件 | 流式分块、端点与防闪烁机制 | 典型延迟与精度特点 |
| :--- | :--- | :--- | :--- |
| **`qwen3-asr-streaming`** | Encoder-LLM WebSocket 服务<br>`server_mlx.py`（872 行）<br>`server_transformers.py`（527 行） | `MLXStreamingSession` 显式提供 `native`、`windowed`、`accumulated` 三种流式模式；前置 `FireRedStreamVad` 跳静音防幻觉，结束时用 `FireRedVad` 对 `all_audio` 复核 | 0.6B 在 Apple Silicon MLX 约占 1.2 GiB，原生流式 ~100 ms；Transformers 版采用 4 s 窗 / 2 s 步滑窗 |
| **`funasr-repo`** | 模块化统一语音框架（55 类模型）<br>`funasr/models/llm_asr/model.py`<br>`funasr/models/llm_asr/adaptor.py`（154 行） | `@tables.register` 解耦编码器、适配器和 LLM；`adaptor.py` 完整实现 `Linear`、`QFormer`、`Transformer` 三种经典跨模态投影器，可选挂接辅助 `CTC` 头 | 同仓并存 `LLMASR`、非自回归流式 `Paraformer`、`SenseVoice` 与 `FSMN-VAD`，适合横评 |
| **`X-ASR-fork`** | 离线-流式统一 Zipformer Transducer<br>`X-ASR-zh-en/zipformer/`<br>`deployment/x-asr-live-demo/` | 约 100 万小时中英多块联合训练，单模型切换 `160 / 480 / 960 / 1920 ms` 与离线解码；自带标点大小写，实测耦合 `FireRedVAD` 端点切句 | 160M 参数贪婪解码：LS-clean `3.49% → 2.56%`，WenetSpeech-meeting `10.47% → 7.06%` |
| **`sherpa-asr-mic`** | 零 GPU 极简麦克风流式客户端<br>`stream_asr.py`（263 行） | 100 ms `sounddevice` 线程队列 → `OnlineRecognizer.from_transducer`（`modified_beam_search`, `max_active_paths=8`）；三规则端点 + 4 帧多数票/LCP 稳定器 + 中文叠词白名单清洗 | 仅 263 行自包含教学代码，可直接在笔记本 CPU/CoreML 稳定运行 |

### 3.2 `qwen3-asr-streaming`：Encoder-LLM 的三种流式折中与双阶段 VAD

直接将自回归 LLM-ASR 改造为流式服务时，常遇到两个矛盾：逐块短前瞻容易在中文边界拼接错字，而反复全量重译又可能改写已上屏前缀。核验 `server_mlx.py` 中的 `MLXStreamingSession` 可见三种清晰取舍：

1. **`native` 模式**：调用 `self.session.init_streaming(...)` 与 `mlx-qwen3-asr` 原生 `feed_audio()`，首字延迟最低（约 100 ms），但在连续短中文片段的块边界易产生拼接伪影。
2. **`windowed` 模式（默认）**：按 `chunk_size_sec = 4.0` 切分非重叠固定窗，独立调用 `self.session.transcribe(window)` 并直接拼接增量 `delta_text`，彻底消除前缀回改，但跨窗语义割裂，因此保留 `self.all_audio` 在会话结束 `finish()` 时做一次完整高精度重译。
3. **`accumulated` 模式**：每累计 `chunk_size_sec` 新音频便对全部 `self.all_audio` 重新转写，并通过最长公共前缀 `lcp_len` 仅推进已锁定的 `confirmed_text`，兼顾连贯性与增量推送，但随着音频拉长计算量呈线性增长。

为防止静音段诱发 LLM 幻觉，`feed_chunk()` 实时调用 `FireRedStreamVad.detect_chunk(chunk_int16)`，默认阈值为 `speech_threshold=0.5`、`min_speech_frame=8` 与 `min_silence_frame=20`，在非语音区间直接跳过窗口推理。跨平台无 MLX 环境则对应 `server_transformers.py` 中的 `TransformersASREngine` 与 `SlidingWindowSession`（默认 `4.0 s` 窗、`2.0 s` 步进），自动探测 CUDA BF16、Apple MPS 或 CPU。

### 3.3 `funasr-repo`：`LLMASR` 与三种经典跨模态投影器源码契约

在 `funasr/models/llm_asr/model.py` 中，`LLMASR` 构造器将音频编码器（可冻结 `requires_grad=False`）、跨模态适配器、可选辅助 `CTC` 头（默认 `ctc_weight=0.5`）与 Hugging Face `AutoModelForCausalLM` 彻底解耦。`funasr/models/llm_asr/adaptor.py` 仅用 154 行即清晰呈现了业界三大主流投影器的张量形状变换：

- **`Linear`（帧拼接 MLP）**：丢弃尾余 `seq_len % k` 帧后执行 `x.view(B, T // k, dim * k)`，经两层线性映射与 ReLU 投至 `llm_dim`。结构最简，严格保留帧序对齐。
- **`QFormer`（`EncoderProjectorQFormer`）**：通过 `F.unfold` 按每窗 `0.333333 s`（相对 30 s 基准换算）切分特征，用 2 层 `Blip2QFormerModel` 和 `query_len=64` 个可学习查询向量做窗口交叉注意力，再经 `Linear + LayerNorm` 输出。词元压缩率高，但时间定位不如步长拼接尖锐。
- **`Transformer`（补零步长拼接 + 自注意力）**：用 `F.pad` 补齐尾帧避免信息丢失，经 `linear1 → ReLU → linear2` 降采样后，计算 `olens = (ilens - 1) // k + 1` 与填充掩码 `make_pad_mask`，再过 2 层 8 头 `EncoderLayer` 增强跨帧上下文融合。

### 3.4 `X-ASR-fork`：统一多块 Zipformer 的延迟-精度实测曲线

`X-ASR-zh-en` 约 160M 参数，基于 `icefall/k2` Zipformer Transducer 训练约 100 万小时中英语音（Apache-2.0），其最大工程价值在于**单检查点同时覆盖多种流式前瞻窗口与离线模式**，且内置标点与大小写输出。直接核验其仓库评测表（贪婪搜索；英文 WER %，中文 CER %，越低越好）：

| 解码模式 | 流式分块前瞻 | LS-clean (WER) | LS-other (WER) | GigaSpeech (WER) | WenetSpeech-net (CER) | WenetSpeech-meeting (CER) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Streaming** | **160 ms** | 3.49 | 8.75 | 10.32 | 8.72 | 10.47 |
| **Streaming** | **480 ms** | 2.99 | 7.36 | 9.70 | 7.46 | 9.11 |
| **Streaming** | **960 ms** | 2.87 | 6.77 | 9.59 | 6.97 | 8.40 |
| **Streaming** | **1920 ms** | 2.75 | 6.33 | 9.43 | 6.58 | 7.88 |
| **Offline** | 全句双向 | **2.56** | **5.56** | **9.17** | **5.83** | **7.06** |

对比可见：前瞻从 `160 ms` 放宽至 `480 ms` 即可收回近一半流式精度损失（例如 WenetSpeech-meeting 由 `10.47%` 降至 `9.11%`），而继续放宽至 `1920 ms` 的边际收益递减。其本地演示 `X-ASR-zh-en/deployment/x-asr-live-demo` 采用“麦克风 → FireRedVAD 端点检测 → X-ASR 流式解码 → 句末提交”闭环，体现了 VAD 与流式 Transducer 分工的典型生产范式。

### 3.5 `sherpa-asr-mic`：263 行纯 CPU 流式端点与部分结果稳定器剖析

对于初次实现本地麦克风听写的工程师，`sherpa-asr-mic/stream_asr.py` 展示了无须 GPU 即可实现流畅交互的四个关键细节（均可直接对应第 5 章图 28 与图 105）：

1. **非阻塞音频采集**：`sounddevice.InputStream` 在独立回调线程按 `CHUNK_DURATION = 0.1 s`（1,600 样本 @ 16 kHz）写入 `queue.Queue()`，主循环逐块调用 `stream.accept_waveform()` 并消耗完 `recognizer.is_ready(stream)`，避免推理抖动阻塞声卡驱动。
2. **三规则流式端点检测**：`OnlineRecognizer.from_transducer` 开启 `enable_endpoint_detection=True`，配置 `rule1_min_trailing_silence=1.8`（未识别出有效词时的静音超时）、`rule2_min_trailing_silence=0.45`（已出词后的快速停顿切句）与 `rule3_min_utterance_length=12.0`（强制切分超长独白）。
3. **4 帧历史部分结果防闪烁（`pick_stable_result`）**：维护 `deque(maxlen=4)` 暂存近期 partial 文本；优先返回出现频次 `>= 2` 的最长候选，若无重复则退回最近两帧的 `longest_common_prefix`，大幅降低终端字幕来回回退的视觉抖动。
4. **中文口吃清洗与叠词白名单（`sanitize_transcript`）**：折叠流式解码偶发的相邻重复汉字（`0x4E00..0x9FFF`），同时显式保留 `SAFE_REDUPLICATION_CHARS`（如“妈、爸、慢、刚、看、点、哈”等常见自然叠词），防止把“慢慢看”误删成“慢看”。

---

## 4. 六大上游旗舰模型隔离环境复现配方（`[C-隔离环境复现配方]`）

以下最小推理脚本均面向独立隔离环境编写，聚焦真实 API 入口、关键超参与易错陷阱，不重复粘贴冗长样板。

### 4.1 `Qwen3-Omni` 与 `Qwen3-ASR`（MoE 全模态与 AuT 语音识别）

- **官方仓库**：[`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni)（`arXiv:2509.17765`）、[`QwenLM/Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR)（`arXiv:2601.21337`）
- **核心契约**：`Qwen3-Omni-30B-A3B` 采用 12.5 Hz AuT 音频编码器 + 30B-A3B MoE Thinker + 3B-A0.3B MoE Talker + 因果 Code2Wav（冷启首包 234 ms）；输入视频含音轨时须传 `use_audio_in_video=True`，否则仅走视觉通路。

```bash
pip install -U "transformers>=4.51" "qwen-omni-utils" "qwen-asr" "accelerate" "soundfile"
```

```python
import soundfile as sf
import torch
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

model_id = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
processor = Qwen3OmniMoeProcessor.from_pretrained(model_id)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)

conversation = [
    {"role": "user", "content": [
        {"type": "audio", "audio": "sample_16k.wav"},
        {"type": "text", "text": "请总结说话人的核心观点与情绪变化。"},
    ]}
]
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True).to(model.device)

text_ids, audio_wav = model.generate(**inputs, return_audio=True, speaker="Chelsie")
print(processor.batch_decode(text_ids, skip_special_tokens=True)[0])
sf.write("qwen3_omni_reply.wav", audio_wav.reshape(-1).detach().cpu().numpy(), 24000)
```

> 仅需轻量化多语 ASR 时，可直接通过 `qwen_asr.Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="auto")` 调用 `model.transcribe(audio=wav_16k, language=None)`，免去加载 Talker 与视觉分支的显存开销。

### 4.2 `CosyVoice 3`（25 Hz FSQ + 块感知因果流匹配零样本 TTS）

- **官方仓库**：[`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice)（`arXiv:2505.17589`，Apache-2.0）
- **核心契约**：支持 3 秒参考音零样本克隆、跨语种合成、指令式情绪/方言控制及行内拼音多音字覆写；输入参考音建议 16 kHz 单声道洁净人声，输出为 24 kHz 波形。

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice && pip install -r requirements.txt
```

```python
import sys
import torchaudio

sys.path.append("third_party/Matcha-TTS")
from cosyvoice.cli.cosyvoice import AutoModel

cosy = AutoModel(model_dir="pretrained_models/Fun-CosyVoice3-0.5B")
# 零样本克隆：在 prompt_text 前附带 <|endofprompt|> 分隔系统提示与参考转写
prompt = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
target = "收到财务报表后，请[háng][zhǎng]在下午三点前确认最终预算。"

for idx, out in enumerate(cosy.inference_zero_shot(target, prompt, "prompt_16k.wav", stream=False)):
    torchaudio.save(f"cosyvoice3_out_{idx}.wav", out["tts_speech"], cosy.sample_rate)
```

### 4.3 `F5-TTS`（非自回归 OT-CFM DiT + Sway Sampling）

- **官方仓库**：[`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS)（`arXiv:2410.06885`；代码 MIT，**预训练权重 CC-BY-NC-4.0**）
- **核心契约**：无需外部音素时长对齐器，用 ConvNeXt V2 补齐字符填充序列并在梅尔潜空间执行 OT-CFM；推理推荐 `nfe_step=16～32`、`cfg_strength=2.0`、`sway_sampling_coef=-1.0`，避免把 `cfg_strength` 拉高至 5 以上引发高频金属过冲。

```bash
pip install f5-tts
# 命令行一键复现（默认下载 F5TTS_v1_Base，仅限非商用评测）
f5-tts_infer-cli \
  --model F5TTS_v1_Base \
  --ref_audio prompt_16k.wav \
  --ref_text "参考音频对应的准确文字转写。" \
  --gen_text "流匹配通过直线速度场把声学采样步数从上百步压缩至十几步。" \
  --nfe_step 16 --cfg_strength 2.0 --sway_sampling_coef -1.0 \
  --output_dir ./f5_out
```

### 4.4 `Audio Flamingo 3`（统一 AF-Whisper 编码器与长音频推理）

- **官方仓库**：[`NVIDIA/audio-flamingo`](https://github.com/NVIDIA/audio-flamingo)（`arXiv:2507.08128`），代码 MIT，**权重遵循 NVIDIA OneWay Noncommercial License**。
- **核心契约**：以统一 `AF-Whisper` 声学塔替代传统双塔拼接，单次输入可覆及语音、音乐与复杂声景，并提供 `AF3` 基础版及 `+Think` 思维链微调检查点。

```bash
git clone https://github.com/NVIDIA/audio-flamingo.git
cd audio-flamingo && pip install -e .
# 按官方推理入口传入音频与问题（检查点路径以仓库最新 HF 名称为准）
python llava/cli/infer_audio.py \
  --model-base nvidia/audio-flamingo-3 \
  --media sample_scene.wav \
  --text "这段录音中先后出现了哪两种环境声？背景音乐是大调还是小调？"
```

### 4.5 `Step-Audio-R1`（33B 声学锚定思维链推理，MGRD）

- **官方仓库**：[`stepfun-ai/Step-Audio-R1`](https://github.com/stepfun-ai/Step-Audio-R1)（`arXiv:2511.15848`，Apache-2.0）
- **核心契约**：冻结 Qwen2-Audio 编码器（25 Hz → 2× 降采样至 12.5 Hz）接 Qwen2.5-32B 主干，经模态锚定推理蒸馏（MGRD）克服倒置缩放异常；官方推荐使用 OpenAI 兼容 vLLM 推理服务承载音频输入与 `<think>...</think>` 长链输出。

```bash
# 隔离环境按 Step-Audio-R1 官方仓库说明启动 vLLM 服务（需 >= 80 GiB 显存）
git clone https://github.com/stepfun-ai/Step-Audio-R1.git
cd Step-Audio-R1
# 启动后通过标准多模态 Chat Completions 接口携带 base64 音频发起声学推理
python -c '
import base64, requests
audio_b64 = base64.b64encode(open("sample.wav", "rb").read()).decode()
payload = {
    "model": "Step-Audio-R1",
    "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
        {"type": "text", "text": "判断说话人是否在说反话，并给出具体的音高与停顿依据。"}
    ]}],
    "max_tokens": 1024, "temperature": 0.6
}
print(requests.post("http://localhost:8000/v1/chat/completions", json=payload, timeout=120).json()["choices"][0]["message"]["content"])
'
```

### 4.6 `Meta SAM Audio`（48 kHz DAC-VAE 双轨流匹配与三模态指令分离）

- **官方仓库**：[`facebookresearch/sam-audio`](https://github.com/facebookresearch/sam-audio)（`arXiv:2512.18099`，**SAM License，HF 门控需先登录并提交授权**）
- **核心契约**：48 kHz 音频经冻结 DAC-VAE 压至 25 Hz 连续潜态（128 维），DiT 同时预测目标轨与残余轨 `[z_tgt || z_res]`（256 维），以 16 步二阶 Midpoint ODE + CFG 采样并用 `SAM-Audio-Judge` / CLAP 对 $k=8$ 个候选重排。支持文本、视频物体掩码（PE-AV）与时间跨度锚点三种提示。

```bash
# 须先在 Hugging Face 同意 facebook/sam-audio-large 门控条款并执行 huggingface-cli login
pip install git+https://github.com/facebookresearch/sam-audio.git soundfile
```

```python
import soundfile as sf
import torch
from sam_audio import SAMAudio, SAMAudioProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SAMAudio.from_pretrained("facebook/sam-audio-large").to(device).eval()
processor = SAMAudioProcessor.from_pretrained("facebook/sam-audio-large")

# 文本指令分离（可额外传入 anchors=[[("+", 1.2, 4.5)]] 锚定目标时间跨度）
batch = processor(audios=["mixture_48k.wav"], descriptions=["a dog barking in the background"]).to(device)
with torch.inference_mode():
    result = model.separate(batch, predict_spans=False, reranking_candidates=8)

sr = processor.audio_sampling_rate  # 48000 Hz
sf.write("sam_target_48k.wav", result.target[0].cpu().numpy(), sr)
sf.write("sam_residual_48k.wav", result.residual[0].cpu().numpy(), sr)
```

---

## 5. `2026-12` 核验定量榜单快照（`[B-官方文档与论文]`）

为严格遵守单一事实归属与同口径对比原则，下表仅收录已核验一手论文与官方榜单的日期戳锚点；缺失统一口径评测的单元格显式标为 `N/A`。

### 5.1 Open ASR Leaderboard（英文 8 数据集宏平均 WER % 与 RTFx）

| 模型 | 参数量 | 架构路线 | Open ASR 宏平均 WER (%) $\downarrow$ | RTFx $\uparrow$ | 核验来源 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Qwen3-ASR-1.7B** | 1.7B | AuT + Qwen3 LLM | **5.59** | N/A | `arXiv:2601.21337` |
| **NVIDIA Canary-Qwen-2.5B** | 2.5B | FastConformer + Qwen | **5.63** | 418.28 | Open ASR Leaderboard |
| **IBM Granite-Speech-3.3-8B** | 8B | Conformer + Granite | 5.85 | 31 | Open ASR Leaderboard |
| **NVIDIA Parakeet-TDT-0.6B v2** | 0.6B | FastConformer + TDT | 6.05 | **3,386.02** | Open ASR Leaderboard |
| **Microsoft Phi-4-Multimodal** | 5.6B | Conformer + MoLoRA | 6.14 | N/A | `arXiv:2503.01743` |
| **OpenAI Whisper-large-v3** | 1.55B | Transformer AED | 7.44 | 145.51 | Open ASR Leaderboard |
| **OpenAI Whisper-large-v3-turbo** | 809M | 32 编 / 4 解 AED | 7.83 | 200 | Open ASR Leaderboard |

### 5.2 Seed-TTS-Eval 零样本声音克隆快照（中英词错率与 SIM-o）

| 模型 | 开源 | 架构范式 | `test-en` WER (%) $\downarrow$ | `test-zh` CER (%) $\downarrow$ | `test-zh` SIM-o $\uparrow$ | 核验来源 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Human（真人参考）** | — | 真实人声 | 2.14 | 1.26 | 0.755 | Seed-TTS-Eval |
| **Qwen3-TTS-12Hz-1.7B** | 是 | 12.5 Hz 双轨多码本 | **1.24** | 0.77 | N/A | `arXiv:2601.15621` Tab. 5 |
| **CosyVoice 3** | 是 | LLM + 块感知流匹配 | 1.45 | **0.71** | 0.781 *(1.5B 表)* | `2601.15621` / VoxCPM 表 |
| **MiniMax-Speech** | 否 | 商业自回归 | 1.65 | 0.83 | 0.783 | `2601.15621` / VoxCPM 表 |
| **F5-TTS** | 是 *(NC)* | 非自回归 OT-CFM DiT | 1.83 | 1.56 | 0.741 | `2601.15621` / ModelScope |
| **VoxCPM2 (48 kHz)** | 是 | 无 Tokenizer 连续 DiT-AR | 1.84 | 0.97 | **0.795** | OpenBMB VoxCPM2 仓库 |
| **IndexTTS 2** | 是 *(定制)* | GPT + Conformer | 2.23 | 1.03 | 0.765 | IndexTTS / ModelScope |

### 5.3 通用音频理解与多步声学推理快照（MMAU / MMAR / Step-Audio-R1 同套件）

| 模型 | 开源 | MMAU (%) $\uparrow$ | MMAR (%) $\uparrow$ | Step-R1 同套件五项均值 (%) $\uparrow$ | 核验来源 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Gemini 3.1 Pro Preview** | 否 | 81.1 | **83.7** | N/A | Qwen3.5-Omni Tab. 5 |
| **Qwen3.5-Omni-Plus** | 否 | **82.2** | 80.0 | N/A | Qwen3.5-Omni Tab. 5 |
| **Gemini 3 Pro** | 否 | 78.9 | N/A | **85.1** *(BBA 92.1)* | `arXiv:2511.15848` Tab. 1 |
| **Step-Audio-R1** | 是 | 77.7 | N/A | **83.6** *(BBA 98.7)* | `arXiv:2511.15848` Tab. 1 |
| **Qwen3-Omni-30B-Thinking** | 是 | 77.6 | 66.4 | N/A | `arXiv:2509.17765` |
| **Audio Flamingo 3 (+Think)** | 是 *(NC)* | 74.26 | 60.1 | N/A | `arXiv:2507.08128` |
| **Step-Audio 2（无推理基线）** | 是 | 78.0 | N/A | 68.3 *(BBA 59.1)* | `arXiv:2511.15848` Tab. 1 |

---

## 6. 推理复现高频排障清单

1. **流式 ASR 长静音吐出“字幕由……提供”类幻觉**：AED 与 Encoder-LLM 缺少空白符锚点，须像 `qwen3-asr-streaming` 一样在推理入口串接低延迟流式 VAD（如 `FireRedStreamVad` 或 `Silero VAD`），并对音频能量接近零的块跳过解码。
2. **TTS 朗读出 Markdown 星号、代码块或读错中文多音字**：不可把书面文本直接送入声学模型；在 LLM 解码端加 `forbidden_tokens` 掩码屏蔽格式符，在 TTS 前端执行非标准词展平（TN），并对高频错读多音字启用行内拼音覆写。
3. **流匹配 TTS / SAM Audio 音色尖锐发飘或出现金属削波**：优先检查 CFG 引导强度 `w_cfg` 是否大于 `3.0`、以及积分步数是否低于 `8` 步（未蒸馏模型）；将 `w_cfg` 回落至 `1.5～2.5` 并检查输入参考音是否存在背景混响或 16 kHz / 48 kHz 重采样错配。
4. **音频推理模型开启长 `<think>` 后准确率反降**：若底层模型未经声学锚定蒸馏，长链推理易退化为脱离声学的纯文本脑补；可将思考预算限制在 64～128 词元以内，或切换至经 MGRD 训练的推理检查点（如 `Step-Audio-R1`）。

---

## 参考文献

1. Xu J., et al. (Qwen Team). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *Qwen3-ASR Technical Report* (`arXiv:2601.21337`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
2. Du Z., et al. *CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training*. `arXiv:2505.17589`, 2025.
3. Chen Y., et al. *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching*. `arXiv:2410.06885`, 2024.
4. Goel A., et al. (NVIDIA). *Audio Flamingo 3: Advancing Audio Intelligence with Fully Open Large Audio Language Models*. `arXiv:2507.08128`, 2025.
5. StepFun Audio Team. *Step-Audio-R1 Technical Report*. `arXiv:2511.15848`, 2025.
6. Meta AI. *SAM Audio: Segment Anything in Audio*. `arXiv:2512.18099`, 2025.
7. Xu K., et al. *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration*. `arXiv:2501.14350`, 2025.
8. Abouelenin A., et al. *Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs*. `arXiv:2503.01743`, 2025.
