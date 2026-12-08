# 手册 02 · ASR、TTS 与全模态开源模型推理源码剖析（HB-02）

🌐 **简体中文** ｜ [English](../research_en/02_asr_tts_and_omni_models.md)

> **手册定位**：本手册对应正文第 5～8 章，覆盖本地源码核验的四套流式 ASR 设计模式（`qwen3-asr-streaming`、`FunASR`、`X-ASR`、`sherpa-asr-mic`），以及 2025–2026 旗舰 ASR/说话人分离、TTS、全模态/音频理解与 V2A/音乐生成模型的架构契约、四层许可审计与可运行隔离环境推理配方。
>
> **证据徽章与权威口径**：本页按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；上游仓库许可与 [`SOURCES.lock.json`](../SOURCES.lock.json) 对齐，完整定量榜单统一归口 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 与 [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md)（`HB-06`）。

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
| **sherpa-onnx Zipformer / Pocket TTS** | ~70M～160M | FP32 / INT8（CPU 或 CoreML） | < 1 GiB RAM | 零 GPU 笔记本实时听写与端侧超快流式发声 |
| **Granite 5.0 TurboCTC / Qwen3-ASR** | 470M～1.7B | BF16 / FP16 / 4-bit MLX | 1.2～4 GiB | 超高吞吐非自回归 CTC 或多语本地 WebSocket ASR |
| **F5-TTS / CosyVoice 3 / MMAudio / ACE-Step 1.5** | 0.3B～2B | FP16 / BF16（CUDA） | 6～16 GiB VRAM | 零样本克隆、流式发声、V2A 拟音与整曲音乐生成 |
| **Audio Flamingo 3 / AF-Next / MiDashengLM** | 7B～9B Dense | BF16（CUDA） | 18～24 GiB VRAM | 长音频理解（AF-Next 达 30 分钟）、多轮问答与描述 |
| **Meta SAM Audio (Base/Large)** | 1B / 3B DiT | BF16（CUDA, 48 kHz） | 16～32 GiB VRAM | 文本/视觉/时间跨度三模态指令分离 |
| **Qwen3-Omni-30B-A3B** | **30.5B Thinker**（3.3B 激活）<br>**~35.3B 完整 Instruct 套件** | BF16 / FP8 MoE（CUDA） | 2×48/80 GiB（BF16）<br>或单卡 80 GiB（FP8） | 完整含 Talker/AuT/ViT/Code2Wav 权重约 70+ GiB BF16，234 ms 首包 |
| **Step-Audio-R1 (33B)** | ~33B | BF16 / INT8（CUDA） | 2×48 GiB 或单卡 80 GiB | 声学锚定长思维链推理（MGRD） |

---

## 2. 2026 旗舰开源模型四层许可与架构谱系（`[B-官方文档与论文]`）

部署语音与全模态模型前，须同步核对**代码许可、权重许可、上游数据或教师依赖、商用准入判定**四层边界（核验日期：`2026-12-08`）。以下按三大任务线分组，涵盖 2025–2026 全部核心前沿模型并修正多处行业高频许可与版本误区。

### 2.1 开源 ASR 2026 Pareto 前沿与说话人分离（第 5 章）

| 模型 / 仓库 | 官方源码与核验论文 | 代码许可 | 权重许可 | 关键架构、指标与商用准入提示 |
| :--- | :--- | :--- | :--- | :--- |
| **IBM Granite Speech 5.0 TurboCTC** | HF: `ibm-granite/granite-speech-5.0-470m-turboctc`<br>`arXiv:2609.20104` | Apache-2.0 | **Apache-2.0**（标准版） | 470M 金字塔下采样编码器 CTC，**~5.00% Open ASR WER @ 12,600+ RTFx (H200)**；另设 `-nc` 非商用变体须区分 |
| **Cohere Transcribe 2 / 2 Nano** | HF: `CohereLabs/cohere-transcribe-2.0` (2B / 450M) | Apache-2.0 | **Apache-2.0** | FastConformer + 轻量解码器，14 语种，**4.39%～4.97% EN WER**，支持 Verbatim / Clean 切换 |
| **Voxtral Realtime** | [mistralai/mistral-common](https://github.com/mistralai/mistral-common) + `vLLM`<br>`arXiv:2602.11298`（Speech `2507.13264`） | Apache-2.0 | **Apache-2.0**（Speech/Realtime） | 3.4B LM + 970M 因果编码器 DSM，`/v1/realtime` <500 ms；注意同族 `Voxtral-4B-TTS`（`2603.25551`）权重为 **CC-BY-NC-4.0** |
| **Moonshine v2** | [moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine)<br>`arXiv:2602.12241`（v1 `2410.15608`） | MIT | **MIT**（英文与全部流式） | 遍历流式编码器解耦首字延迟与句长，端侧极速；旧版非流式多语权重用 Moonshine Community NC |
| **FireRedASR2S** | [FireRedTeam/FireRedASR](https://github.com/FireRedTeam/FireRedASR)<br>`arXiv:2603.10420`（v1 `2501.14350`） | Apache-2.0 | Apache-2.0 | 统一 `FireRedASR2`（2.89% 四集中文 CER / 11.55% 19 方言）+ `FireRedVAD` + `FireRedLID` + `FireRedPunc` |
| **Qwen3-ASR / FunASR / X-ASR / sherpa-onnx** | [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)（`2601.21337`）<br>[modelscope/FunASR](https://github.com/modelscope/FunASR) · [k2-fsa/icefall](https://github.com/k2-fsa/icefall) | Apache-2.0 / MIT | Apache-2.0 / FunASR Model Lic | `Qwen3-ASR` 含 0.6B/1.7B 与强制对齐器；`X-ASR` 外部 Hub checkpoint `GilgameshWind/X-ASR-zh-en` 直出 `sherpa-onnx` |
| **VibeVoice-ASR** | [microsoft/VibeVoice](https://github.com/microsoft/VibeVoice)<br>`arXiv:2601.18184` | MIT | MIT | 7.5 Hz 连续 token 单遍完成小时级长音频说话人归因 ASR + 联合分离，避免分块拼接误差 |
| **Streaming Sortformer v2 / v2.1** | [NVIDIA/NeMo](https://github.com/NVIDIA/NeMo)<br>`arXiv:2507.18446`（基于 Granary `2505.13404` 生态） | Apache-2.0 | **v2: CC-BY-4.0**<br>**v2.1: NVIDIA Open Model Lic** | **重要纠偏**：v2 与 v2.1 均**允许商用**（仅离线 v1 `2409.06656` 为 CC-BY-NC-4.0）；流式分离 >200× RTFx |
| **pyannote.audio & DiariZen & EEND** | [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio)（`1911.01255`）<br>[BUTSpeechFIT/DiariZen](https://github.com/BUTSpeechFIT/DiariZen)（`2409.09408`） | MIT / Apache-2.0 | **pyannote 3.1: MIT**<br>**community-1: CC-BY-4.0** | **重要纠偏**：`pyannote 3.1` 与 `community-1` 仅 HF 门控而非 NC，均**可商用**；`DiariZen` 融合 WavLM 与 EEND（`1909.05952`） |

### 2.2 全模态与音频理解/推理 LM 谱系（第 4、7、9 章）

| 模型 / 仓库 | 官方源码与核验论文 | 代码许可 | 权重许可 | 关键架构、指标与商用准入提示 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3-Omni / Qwen3.5-Omni / Qwen3.8-Omni-Flash** | [QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni)（`2509.17765`）<br>`2604.15804`（3.5）· `2609.25611`（3.8） | Apache-2.0 | Qwen3-Omni: Apache-2.0<br>3.5/3.8: API + 配套插件 | `Qwen3-Omni` 含 Instruct/Thinking/Captioner（总套件 ~35.3B）；`3.5-Omni`（3:1 GDN MoE + ARIA，MMAU 82.2%）；`3.8-Omni-Flash` 支持 1M 上下文与 Daily-Omni 85.10%，配套 `Qwen-MM-Plugins` 与 `Qwen-Live-Harness` |
| **Audio Flamingo 3 & Audio Flamingo Next (AF-Next)** | [NVIDIA/audio-flamingo](https://github.com/NVIDIA/audio-flamingo)<br>AF3 `2507.08128` · **AF-Next `2604.10905`** | MIT | **NVIDIA OneWay NC** | `AF-Next` 扩展至 **30 分钟**原生长音频与时间戳锚定音频 CoT：MMAU **75.76%**、MMAR **63.0%**、MMAU-Pro **58.7%**；权重仅限非商用 |
| **Step-Audio-R1 / R1.1 / R1.5 & StepAudio 3** | [stepfun-ai/Step-Audio-R1](https://github.com/stepfun-ai/Step-Audio-R1)（`2511.15848`）<br>R1.5 `2604.25719` · StepAudio 3 `2609.14005`/`12945`/`16034` | Apache-2.0 | R1: Apache-2.0<br>R1.5: 闭源权重；3 系核查各卡 | **版本分离**：`R1.1` 为双脑流式架构；**`R1.5`（`2604.25719`）**通过音频 RLHF 破解可验证奖励陷阱。**`StepAudio 3`** 涵盖 `Realtime`（边说边想，FDB 98.9）、`Gen`（统一 RVQ 合成）与 `Music`（`ABC-CoT`） |
| **Fun-Audio-Chat (8B / 30B-A3B / Duplex)** | [FunAudioLLM/Fun-Audio-Chat](https://github.com/FunAudioLLM/Fun-Audio-Chat)<br>`arXiv:2512.20156` | Apache-2.0 | **Apache-2.0** | 双分辨率语音表征 + Core-Cocktail；8B 获 VoiceBench 83.21%，30B-A3B 获 MMAU 77.9% / MMAU-Pro 59.9%，全量商用友好 |
| **MiDashengLM 三部曲 (Base 7B / Gen / Spatial)** | [xiaomi-research/dasheng-lm](https://github.com/xiaomi-research/dasheng-lm)（`2508.03983`）<br>Gen `2608.11804` · Spatial `2610.11156` | Apache-2.0 | **Apache-2.0**（全三部曲） | 开源 Dasheng 音频塔 + 通用音频描述，4× 更快 TTFT；`-Gen` 做自回归流匹配音频生成；`-Spatial` 支持双耳方位距离运动推理 |
| **LFM2 / LFM2.5 / LFM3-Audio** | [Liquid4All/liquid-audio](https://github.com/Liquid4All/liquid-audio)<br>`arXiv:2511.23404` | LFM Open Lic v1.0 | **LFM Open Lic v1.0（10M USD 营收上限）** | 端侧门控短卷积 + GQA 交错 S2S（1.5B～2B + 74M `LiquidCodec`）；年营收 **$\le$ 10M USD** 免费商用，超额须商业授权 |
| **Gemma 4（音频能力子集边界）** | [google-deepmind/gemma](https://github.com/google-deepmind/gemma)<br>`arXiv:2607.02770` | Apache-2.0 | **Apache-2.0** | **关键边界**：仅 **`E2B`、`E4B` 与 `12B Unified`（无编码器原生块）**支持原生音频输入；`26B-A4B` 与 `31B` 仅限图文视频，无音频能力 |

### 2.3 TTS、语音转换、V2A 拟音与音乐生成旗舰（第 6、8 章）

| 模型 / 仓库 | 官方源码与核验论文 | 代码许可 | 权重许可 | 关键架构、指标与商用准入提示 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3-TTS / CosyVoice 3** | [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)（`2601.15621`）<br>[FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice)（`2505.17589`） | Apache-2.0 | **Apache-2.0** | `Qwen3-TTS-12Hz` 97 ms 首包；`CosyVoice 3` 25 Hz FSQ + 因果流匹配（注意 0.5B 与 1.5B 评测口径分离） |
| **Higgs Audio v2 / v3** | [boson-ai/higgs-audio](https://github.com/boson-ai/higgs-audio) | 自定义许可 | **Boson 社区/NC + Llama 3 条款** | v2（5.8B DualFFN）情感胜率 75.7%；v3（4B，25 fps，100+ 语种）支持行内情感/音效控制与 SGLang-Omni 低延迟部署 |
| **Kyutai Pocket TTS (CALM)** | [kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts)<br>`arXiv:2509.06926` | MIT | MIT（核查克隆权重 HF 门控 CC-BY-4.0） | ~100M 连续音频语言模型，纯笔记本 CPU 即可超实时合成且支持零样本声音提示 |
| **Supertonic-3** | [supertone-oss-archive/supertonic](https://github.com/supertone-oss-archive/supertonic)<br>`arXiv:2503.23108` | MIT | **BigScience Open RAIL-M** | 66M～99M 无 G2P 流匹配 ONNX 端侧 TTS，支持 31+ 语种与纯 CPU 零样本克隆，注意 RAIL-M 用途限制 |
| **Fish Audio S2 & Drama 3** | [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech)<br>S2 `2603.08823` · Drama 3 `2610.18010` | Apache-2.0 | **Fish 社区许可（<500k USD 营收上限）** | S2-Pro 规模化表现力合成，Drama 3 专攻多角色戏剧化对话合成 |
| **Vevo & Vevo2 / F5-TTS** | [open-mmlab/Amphion](https://github.com/open-mmlab/Amphion)（`2502.07243` / `2508.16332`）<br>[SWivid/F5-TTS](https://github.com/SWivid/F5-TTS)（`2410.06885`） | MIT | **CC-BY-NC-4.0**（Emilia 继承） | `Vevo` 自监督解耦统一零样本 VC/TTS，`Vevo2` 拓展至歌声合成；`F5-TTS` 为经典 OT-CFM DiT 基线；商用须洁净数据重训 |
| **MMAudio / ThinkSound / Kling-Foley** | [hkchengrex/MMAudio](https://github.com/hkchengrex/MMAudio)（`2412.15322`）<br>[QwenAudio/ThinkSound](https://github.com/QwenAudio/ThinkSound)（`2506.21448`）<br>Kling-Foley `2506.19774` | MIT / Apache-2.0 / 闭源 | **NC / Stability VAE 陷阱** / 开放评测集 | `MMAudio` 多模态联合训练流匹配 V2A；`ThinkSound` 引入 CoT 拟音推理（注意 Stability VAE 商业约束）；`Kling-Foley` 提供 MM-DiT 任意时长拟音与 `Kling-Audio-Eval` |
| **YuE2 / ACE-Step 1.5 / DiffRhythm 2 / Stable Audio Open Small** | [YuE](https://github.com/multimodal-art-projection/YuE)（`2609.33757`）· [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5)（`2602.00744`）<br>[DiffRhythm2](https://github.com/ASLP-lab/DiffRhythm2)（`2510.22950`）· [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools)（`2505.08175`） | Apache-2.0 / **MIT** | **ACE-Step 1.5: MIT**；YuE2 企业 NC；Stable Audio <1M USD ARR | `YuE2` 跃升为带符号乐谱规划的 AR-NAR MoT；`ACE-Step 1.5` 混合规划 LM + DiT；`DiffRhythm 2` 5 Hz VAE + 半自回归块流匹配；`Stable Audio Open Small`（341M）面向手机 CPU <8 s 生成 |
| **Meta SAM Audio** | [facebookresearch/sam-audio](https://github.com/facebookresearch/sam-audio)<br>`arXiv:2512.18099` | **SAM License** | **SAM License（HF 门控）** | 48 kHz DAC-VAE 双轨流匹配与文本/视觉/时间跨度三模态指令分离 |

---

## 3. 四套本地流式 ASR 架构模式速查（`[A-一手源码核验]`）

为把篇幅留给全任务推理配方，本节将四套本地源码核验流式 ASR 仓库（含 2026 流式不确定等待策略 `X2Streaming-ASR` `arXiv:2609.08672` 对照）浓缩为结构总表与四条可复用工程设计模式（详见第 5 章图 28 与图 105）：

| 本地仓库 | 范式与核心源码文件 | 流式分块、端点与防闪烁机制 | 实测延迟与精度特征 |
| :--- | :--- | :--- | :--- |
| **`qwen3-asr-streaming`** | Encoder-LLM WebSocket 服务<br>`server_mlx.py`（872 行）/ `server_transformers.py`（527 行） | `MLXStreamingSession` 显式拆分 `native`（低延迟 ~100 ms）、`windowed`（4 s 非重叠窗 + 结束全量重译，零回改）与 `accumulated`（LCP 锁定）三档；前置 `FireRedStreamVad` 跳静音防幻觉 | 0.6B 在 Apple Silicon MLX 约 1.2 GiB；Transformers 后端默认 4 s 窗 / 2 s 步滑窗 |
| **`funasr-repo`** | 模块化统一框架（55 类模型）<br>`funasr/models/llm_asr/model.py` & `adaptor.py`（154 行） | `@tables.register` 解耦编码器、投影器与 LLM，可选辅助 `CTC` 头（默认 `0.5`）；154 行实现 `Linear` 帧拼接、`QFormer`（0.333 s 窗 + 64 查询）与补零 `Transformer` 投影 | 同仓并存 `LLMASR`、流式 `Paraformer`、`SenseVoice` 与 `FSMN-VAD` |
| **`X-ASR-fork`** | 统一多块 Zipformer Transducer<br>`X-ASR-zh-en/zipformer/` & `x-asr-live-demo/` | 单 checkpoint 切换 `160 / 480 / 960 / 1920 ms` 前瞻与离线模式，内置标点大小写，前端耦合 `FireRedVAD` 切句 | 160M 贪婪解码（160 ms → 480 ms → 离线）：LS-clean `3.49% → 2.99% → 2.56%`，WS-meeting `10.47% → 9.11% → 7.06%` |
| **`sherpa-asr-mic`** | 263 行零 GPU 麦克风流式客户端<br>`stream_asr.py` | 100 ms `sounddevice` 线程队列 → `OnlineRecognizer.from_transducer`（`max_active_paths=8`）；三规则端点（`1.8 s / 0.45 s / 12.0 s`）+ 4 帧多数票/LCP 稳定器 + 中文叠词白名单清洗 | 纯 CPU/CoreML 稳定运行，极简端侧流式参考实现 |

**四条可复用流式 ASR 设计模式**：

1. **双阶段 VAD 防幻觉**：Encoder-LLM 无空白符锚点，入口须串接流式 VAD（如 `FireRedStreamVad` / `Silero VAD`）跳过静音块，句末对整段 `all_audio` 做一次高精度复核。
2. **前瞻甜点区定律**：多块 Zipformer 前瞻从 `160 ms` 放宽至 `480 ms` 即可收回近一半流式精度损失，继续拉长至 `1920 ms` 边际收益递减；或采用 `X2Streaming-ASR`（`2609.08672`）按不确定度自适应等待发射。
3. **跨模态投影器选型**：`Linear` 帧拼接最简且时间戳最尖锐；补零 `Transformer` 兼顾局部上下文；`QFormer` token 压缩率最高但时间对齐更平滑。
4. **局部字幕防闪烁与叠词保护**：在 UI 展示层保留 4 帧滑动多数票与最长公共前缀锁定，并在清洗相邻重复汉字时加入自然叠词白名单（如“慢慢看”），避免破坏语义。

---

## 4. 八大核心任务旗舰隔离环境复现配方（`[C-隔离环境复现配方]`）

以下可运行脚本覆盖 **ASR → 全模态 → 零样本/CPU TTS → 长音频理解 → 音频推理 → 指令分离 → V2A 拟音 → 音乐生成** 完整链路，聚焦已核验 API 入口、关键超参与常见错误修正。

### 4.1 `IBM Granite Speech 5.0 TurboCTC`（2026 超高吞吐 Apache-2.0 ASR）

- **官方仓库与论文**：HF [`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)（`arXiv:2609.20104`，Apache-2.0）
- **核心契约**：470M 编码器金字塔下采样 + 贪婪 CTC 解码，16 kHz 输入原生输出多语标点大小写文本，在 H200 上实现 **12,600+ RTFx** 吞吐与 **~5.00%** Open ASR WER。

```bash
pip install "transformers>=4.57" "torch>=2.5" "torchaudio>=2.5" "soundfile" "accelerate"
```

```python
import soundfile as sf
import torch
import torchaudio
from transformers import AutoModelForCTC, AutoProcessor

model_id = "ibm-granite/granite-speech-5.0-470m-turboctc"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForCTC.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

wav, sr = torchaudio.load("sample_16k.wav")
target_sr = processor.feature_extractor.sampling_rate  # 16000 Hz
if sr != target_sr:
    wav = torchaudio.functional.resample(wav, sr, target_sr)
wav_mono = wav.mean(dim=0).numpy()

inputs = processor(
    [wav_mono], sampling_rate=target_sr, return_tensors="pt", padding=True
).to(model.device, dtype=model.dtype)

with torch.no_grad():
    pred_ids = model.generate(**inputs)
print(processor.batch_decode(pred_ids, skip_special_tokens=True)[0])
```

### 4.2 `Qwen3-Omni`（修正 `use_audio_in_video` 传递与提示词切片）

- **官方仓库**：[`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni)（`arXiv:2509.17765`，Apache-2.0）、[`QwenLM/Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR)（`arXiv:2601.21337`）
- **核心契约**：`30.5B`（3.3B 激活）仅指 MoE Thinker，完整 Instruct 套件含 Talker（3B-A0.3B）、AuT（~0.6B）、ViT、5L MTP 与 Code2Wav 共 **~35.3B 参数**（约 70+ GiB BF16）。官方接口要求将 `use_audio_in_video` **同步传入 `process_mm_info`、`processor` 与 `model.generate` 三处**，且解码前须切掉输入提示 token。另有专用低幻觉音频描述 checkpoint `Qwen3-Omni-30B-A3B-Captioner`。

```bash
pip install -U "transformers>=4.57" "qwen-omni-utils" "qwen-asr" "accelerate" "soundfile"
```

```python
import soundfile as sf
import torch
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

model_id = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
processor = Qwen3OmniMoeProcessor.from_pretrained(model_id)
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

use_audio_in_video = True
conversation = [
    {"role": "user", "content": [
        {"type": "audio", "audio": "sample_16k.wav"},
        {"type": "text", "text": "请总结说话人的核心观点与情绪变化。"},
    ]}
]
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
inputs = processor(
    text=text,
    audio=audios,
    images=images,
    videos=videos,
    return_tensors="pt",
    padding=True,
    use_audio_in_video=use_audio_in_video,
).to(model.device).to(model.dtype)

with torch.no_grad():
    text_ids, audio_wav = model.generate(
        **inputs,
        return_audio=True,
        speaker="Chelsie",
        use_audio_in_video=use_audio_in_video,
    )

# 切掉输入提示 token（若开启 thinker_return_dict_in_generate=True 则取 text_ids.sequences）
seq = text_ids.sequences if hasattr(text_ids, "sequences") else text_ids
gen_ids = seq[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(gen_ids, skip_special_tokens=True)[0])
sf.write("qwen3_omni_reply.wav", audio_wav.reshape(-1).detach().float().cpu().numpy(), 24000)
```

> 仅需轻量化多语 ASR 时，可直接通过 `qwen_asr.Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="auto")` 调用 `model.transcribe(audio=wav_16k, language=None)`。

### 4.3 `CosyVoice 3`、`Kyutai Pocket TTS` 与 `F5-TTS`（GPU 克隆与 CPU 端侧发声）

- **`CosyVoice 3`（Apache-2.0，25 Hz FSQ + 块感知因果流匹配）**：[`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice)（`arXiv:2505.17589`）。开源 checkpoint 为 `Fun-CosyVoice3-0.5B`，另有 `1.5B` 评测表口径，对比指标时切忌将两套评测口径混排（详见 §5）。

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
prompt = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
target = "收到财务报表后，请[háng][zhǎng]在下午三点前确认最终预算。"

for idx, out in enumerate(cosy.inference_zero_shot(target, prompt, "prompt_16k.wav", stream=False)):
    torchaudio.save(f"cosyvoice3_out_{idx}.wav", out["tts_speech"], cosy.sample_rate)
```

- **`Kyutai Pocket TTS`（CALM 连续音频 LM，~100M 纯 CPU 超实时）**：[`kyutai-labs/pocket-tts`](https://github.com/kyutai-labs/pocket-tts)（`arXiv:2509.06926`，MIT 代码；克隆权重核查 HF 门控 CC-BY-4.0 条款）。

```bash
pip install pocket_tts soundfile
```

```python
import soundfile as sf
from pocket_tts import TTSModel

tts_model = TTSModel.load_model()
# 可传入内置音色名（如 "alba"）或本地参考 WAV 路径进行零样本克隆
voice_state = tts_model.get_state_for_audio_prompt("alba")
audio_tensor = tts_model.generate_audio(
    voice_state, "Pocket TTS runs continuous audio generation faster than real time on a laptop CPU."
)
sf.write("pocket_tts_cpu.wav", audio_tensor.squeeze().detach().cpu().numpy(), tts_model.sample_rate)
```

- **`F5-TTS`（非自回归 OT-CFM DiT，MIT 代码 / CC-BY-NC-4.0 权重）**：[`SWivid/F5-TTS`](https://github.com/SWivid/F5-TTS)（`arXiv:2410.06885`），推荐 `nfe_step=16～32`、`cfg_strength=2.0`、`sway_sampling_coef=-1.0`：

```bash
pip install f5-tts
f5-tts_infer-cli \
  --model F5TTS_v1_Base \
  --ref_audio prompt_16k.wav \
  --ref_text "参考音频对应的准确文字转写。" \
  --gen_text "流匹配通过直线速度场把声学采样步数从上百步压缩至十几步。" \
  --nfe_step 16 --cfg_strength 2.0 --sway_sampling_coef -1.0 \
  --output_dir ./f5_out
```

### 4.4 `Audio Flamingo Next (AF-Next)` 与 `Audio Flamingo 3`（原生 HF `transformers`）

- **官方仓库与论文**：[`NVIDIA/audio-flamingo`](https://github.com/NVIDIA/audio-flamingo) · **AF-Next `arXiv:2604.10905`** / AF3 `arXiv:2507.08128`（代码 MIT，**权重遵循 NVIDIA OneWay Noncommercial License**）
- **核心契约**：`AF-Next` 将原生音频理解上限由 10 分钟推至 **30 分钟**，并引入时间戳锚定音频思维链（`nvidia/audio-flamingo-next-hf`、`-think-hf`、`-captioner-hf`），在 MMAU 达 **75.76%**、MMAR **63.0%**、MMAU-Pro **58.7%**。优先使用免克隆仓库的原生 Hugging Face `transformers` 接口：

```bash
pip install -U "transformers>=4.57" "accelerate" "soundfile"
```

```python
import torch
from transformers import AutoModelForSeq2SeqLM, AutoProcessor
# 若复现上一代 Audio Flamingo 3，改用 AudioFlamingo3ForConditionalGeneration + "nvidia/audio-flamingo-3-hf"

model_id = "nvidia/audio-flamingo-next-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

conversation = [
    {"role": "user", "content": [
        {"type": "audio", "path": "sample_scene_16k.wav"},
        {"type": "text", "text": "这段录音中先后出现了哪两种环境声？请给出时间范围并判断背景音乐调性。"},
    ]}
]
batch = processor.apply_chat_template(
    conversation, tokenize=True, add_generation_prompt=True, return_dict=True
).to(model.device)
if "input_features" in batch:
    batch["input_features"] = batch["input_features"].to(model.dtype)

with torch.no_grad():
    out_ids = model.generate(**batch, max_new_tokens=512)
reply = processor.batch_decode(out_ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0]
print(reply)
```

> 如需运行旧版 LLaVA 仓库脚本，须补齐必需参数 `--conv-mode auto`：`python llava/cli/infer_audio.py --model-base nvidia/audio-flamingo-3 --conv-mode auto --media sample_scene.wav --text "..."`。

### 4.5 `MiDashengLM-7B`（Apache-2.0 通用音频理解）与 `Step-Audio-R1`（33B MGRD 推理）

- **`MiDashengLM-7B`（Apache-2.0，全公开可复现数据）**：[`xiaomi-research/dasheng-lm`](https://github.com/xiaomi-research/dasheng-lm)，主论文 `arXiv:2508.03983`，同族另含 `-Gen`（`2608.11804`）与 `-Spatial`（`2610.11156`）。融合 Dasheng 通用音频编码器与 Qwen2.5，显著提升 TTFT 与吞吐：

```python
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

model_id = "mispeech/midashenglm-7b-1021-bf16"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
).to(device).eval()
tokenizer = AutoTokenizer.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

messages = [
    {"role": "user", "content": [
        {"type": "text", "text": "请详细描述这段音频中的语音、乐器与环境声事件。"},
        {"type": "audio", "path": "sample_scene.wav"},
    ]}
]
with torch.no_grad():
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, add_special_tokens=True, return_dict=True
    ).to(device=model.device, dtype=model.dtype)
    gen = model.generate(**inputs, max_new_tokens=256)
    print(tokenizer.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

- **`Step-Audio-R1`（Apache-2.0，33B MGRD）**：[`stepfun-ai/Step-Audio-R1`](https://github.com/stepfun-ai/Step-Audio-R1)（`arXiv:2511.15848`）。注意区分后续演进——**`Step-Audio-R1.1`** 为双脑实时流式架构，**`Step-Audio-R1.5`（`arXiv:2604.25719`）**以音频 RLHF 克服 RLVR 僵硬语调陷阱，**`StepAudio 3`**（`2609.14005` / `12945` / `16034`）覆盖 Realtime / Gen / Music。本地部署 `Step-Audio-R1` 推荐通过 OpenAI 兼容 vLLM 端点发送 base64 WAV：

```bash
# 按 Step-Audio-R1 仓库说明启动 vLLM 服务后（>= 80 GiB VRAM），发起多模态声学推理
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

> 同类开源全双工语音对话推荐关注 Apache-2.0 的 **`Fun-Audio-Chat`**（`arXiv:2512.20156`），详见 [`FunAudioLLM/Fun-Audio-Chat`](https://github.com/FunAudioLLM/Fun-Audio-Chat)，24 GiB VRAM 即可运行 `examples/infer_s2s.py` 或 Web 服务。

### 4.6 `Meta SAM Audio`（48 kHz 指令分离）、`MMAudio`（V2A 拟音）与 `ACE-Step 1.5`（MIT 整曲生成）

- **`Meta SAM Audio`（SAM License，HF 门控）**：[`facebookresearch/sam-audio`](https://github.com/facebookresearch/sam-audio)（`arXiv:2512.18099`），48 kHz DAC-VAE 双轨流匹配 + 16 步 Midpoint ODE 与 $k=8$ 候选重排：

```bash
pip install git+https://github.com/facebookresearch/sam-audio.git soundfile
```

```python
import soundfile as sf
import torch
from sam_audio import SAMAudio, SAMAudioProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SAMAudio.from_pretrained("facebook/sam-audio-large").to(device).eval()
processor = SAMAudioProcessor.from_pretrained("facebook/sam-audio-large")

batch = processor(audios=["mixture_48k.wav"], descriptions=["a dog barking in the background"]).to(device)
with torch.inference_mode():
    result = model.separate(batch, predict_spans=False, reranking_candidates=8)

sr = processor.audio_sampling_rate  # 48000 Hz
sf.write("sam_target_48k.wav", result.target[0].cpu().numpy(), sr)
sf.write("sam_residual_48k.wav", result.residual[0].cpu().numpy(), sr)
```

- **`MMAudio`（多模态流匹配视频配音，MIT 代码 / CC-BY-NC-4.0 权重）**：[`hkchengrex/MMAudio`](https://github.com/hkchengrex/MMAudio)（`arXiv:2412.15322`，依赖系统 `ffmpeg`）：

```bash
git clone https://github.com/hkchengrex/MMAudio.git && cd MMAudio
pip install -e .
python demo.py --duration=8 --video=sample_clip.mp4 --prompt="heavy rain hitting a metal roof with distant thunder"
```

- **`ACE-Step 1.5`（混合规划 LM + DiT 整曲音乐生成，全量 MIT）**：[`ace-step/ACE-Step-1.5`](https://github.com/ace-step/ACE-Step-1.5)（`arXiv:2602.00744`）：

```bash
git clone https://github.com/ace-step/ACE-Step-1.5.git && cd ACE-Step-1.5
uv sync
# 交互向导生成配置，或通过 TOML 配置 / REST API 批量出曲
python cli.py --configure --config song_config.toml
python cli.py --config song_config.toml
```

---

## 5. 权威定量榜单指针与 `2026-12` 评测口径防漂移指引（`[B-官方文档与论文]`）

为遵守全书单一权威口径原则并杜绝手册与榜单快照静默漂移，本手册**不再重复维护**完整的 Open ASR、Seed-TTS-Eval、MMAU/MMAR 与音频生成定量大表。请直接查阅：

- **机器可读唯一数值源**：[`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)，完整覆盖 Matrix 1～7，包含 Open ASR、Seed-TTS/EmergentTTS、Codecs、音频理解推理、全双工、全模态长音频及 V2A/音乐/分离榜单；
- **人类可读全量总账**：[`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md)（`HB-06` §1A/§1B 语料与基准单行全表、§2 榜单快照、§3 四层许可审计）。

在读取上述权威榜单并与本手册复现脚本对照时，须严格锁定以下四项 2026 评测口径分界：

1. **Open ASR 2026 双协议与 Pareto 跃迁**：传统 8 数据集英文宏平均（LibriSpeech 等已趋饱和）与 2026 修订含噪声 **URGENT24** 套件不可混比；`IBM Granite Speech 5.0 TurboCTC`（`2609.20104`，~5.00% WER @ 12,600+ RTFx）与 `Cohere Transcribe 2`（4.39%～4.97% WER）已重塑 2026 开源 ASR 精度-吞吐 Pareto 前沿。
2. **CosyVoice 3 评测口径严格分离**：`Qwen3-TTS`（`2601.15621`）Tab. 5 报告 `CosyVoice 3` RL 版 `1.45% EN / 0.71% ZH`，而 `VoxCPM` 仓库 1.5B 同套件口径报 `2.22% EN / 1.12% ZH / SIM-o 0.781`；两套文本归一化器与 checkpoint（0.5B vs 1.5B）不可拼在同一行比较。
3. **MMAU 版本与 2026 推理新基线**：MMAU 原始 `test-mini` 与修订 `v05.15.25` 在同一 checkpoint 上可相差 5～6 个百分点；同时对照 `Audio Flamingo Next`（MMAU 75.76% / MMAR 63.0% / MMAU-Pro 58.7%）、`Fun-Audio-Chat-30B-A3B`（MMAU 77.9% / MMAU-Pro 59.9%）、`MiDashengLM-7B`、`Qwen3.5/3.8-Omni` 与 `StepAudio 3` 时须锁定对应子表口径。
4. **音视频与音乐生成代理指标红线**：V2A 拟音（`MMAudio`、`ThinkSound`、`Kling-Foley`）与整曲生成（`YuE2`、`ACE-Step 1.5`、`DiffRhythm 2`）评测中，`FAD`、`CLAP` 分数与 `DeSync` 同步误差均不能替代真人盲听与端到端音画偏移核验。

---

## 6. 推理复现高频排障清单

1. **流式 ASR 长静音吐出“字幕由……提供”类幻觉**：AED 与 Encoder-LLM 缺少空白符锚点，须像 `qwen3-asr-streaming` 一样在推理入口串接低延迟流式 VAD（如 `FireRedStreamVad` 或 `Silero VAD`），并对音频能量接近零的块跳过解码。
2. **TTS 朗读出 Markdown 星号、代码块或读错中文多音字**：不可把书面文本直接送入声学模型；在 LLM 解码端加 `forbidden_tokens` 掩码屏蔽格式符，在 TTS 前端执行非标准词展平（TN），并对高频错读多音字启用行内拼音覆写。
3. **流匹配 TTS / SAM Audio 音色尖锐发飘或出现金属削波**：优先检查 CFG 引导强度 `w_cfg` 是否大于 `3.0`、以及积分步数是否低于 `8` 步（未蒸馏模型）；将 `w_cfg` 回落至 `1.5～2.5` 并检查输入参考音是否存在背景混响或 16 kHz / 48 kHz 重采样错配。
4. **音频推理模型开启长 `<think>` 后准确率反降**：若底层模型未经声学锚定蒸馏，长链推理易退化为脱离声学的纯文本脑补；可将思考预算限制在 64～128 token 以内，或切换至经 MGRD 训练的推理 checkpoint（如 `Step-Audio-R1`）。

---

## 参考文献

1. Xu J., et al. (Qwen Team). *Qwen3-Omni* (`arXiv:2509.17765`); Shi X., et al. (Qwen Team). *Qwen3-ASR* (`arXiv:2601.21337`); Hu H., et al. (Qwen Team). *Qwen3-TTS* (`arXiv:2601.15621`); Qwen Team. *Qwen3.5-Omni* (`arXiv:2604.15804`); *Qwen3.8-Omni* (`arXiv:2609.25611`).
2. IBM Research. *Granite Speech 5.0 TurboCTC* (`arXiv:2609.20104`); Mistral AI. *Voxtral* (`arXiv:2507.13264`); *Voxtral Realtime* (`arXiv:2602.11298`); *Voxtral TTS* (`arXiv:2603.25551`).
3. Moonshine AI. *Moonshine v1* (`arXiv:2410.15608`); *Moonshine v2* (`arXiv:2602.12241`); FireRedTeam. *FireRedASR* (`arXiv:2501.14350`); *FireRedASR2S* (`arXiv:2603.10420`); Lin Z., et al. *X2Streaming-ASR* (`arXiv:2609.08672`).
4. Koluguri N. R., et al. (NVIDIA). *Granary* (`arXiv:2505.13404`); Medennikov I., Park T., et al. *Streaming Sortformer* (`arXiv:2507.18446`); Park T., et al. *Sortformer* (`arXiv:2409.06656`).
5. Fujita Y., et al. *EEND* (`arXiv:1909.05952`); Bredin H., et al. *pyannote.audio* (`arXiv:1911.01255`); Han J., Landini F., et al. *DiariZen* (`arXiv:2409.09408`); Microsoft. *VibeVoice-ASR* (`arXiv:2601.18184`).
6. Goel A., et al. (NVIDIA). *Audio Flamingo 3* (`arXiv:2507.08128`); Ghosh S., et al. (NVIDIA). *Audio Flamingo Next* (`arXiv:2604.10905`).
7. StepFun Audio Team. *Step-Audio-R1* (`arXiv:2511.15848`); *Step-Audio-R1.5* (`arXiv:2604.25719`); *StepAudio 3 Realtime* (`arXiv:2609.14005`), *Gen* (`arXiv:2609.12945`), *Music* (`arXiv:2609.16034`).
8. Tongyi Fun Team. *Fun-Audio-Chat* (`arXiv:2512.20156`); Xiaomi Research. *MiDashengLM* (`arXiv:2508.03983`), *-Gen* (`arXiv:2608.11804`), *-Spatial* (`arXiv:2610.11156`); Liquid AI. *LFM2* (`arXiv:2511.23404`); Google DeepMind. *Gemma 4* (`arXiv:2607.02770`).
9. Du Z., et al. *CosyVoice 3* (`arXiv:2505.17589`); Chen Y., et al. *F5-TTS* (`arXiv:2410.06885`); Kyutai. *CALM / Pocket TTS* (`arXiv:2509.06926`); Supertone. *SupertonicTTS* (`arXiv:2503.23108`); Fish Audio. *Fish Audio S2* (`arXiv:2603.08823`), *Drama 3* (`arXiv:2610.18010`); Zhang X., et al. *Vevo* (`arXiv:2502.07243`), *Vevo2* (`arXiv:2508.16332`).
10. Meta AI. *SAM Audio* (`arXiv:2512.18099`); Cheng H. K., et al. *MMAudio* (`arXiv:2412.15322`); QwenAudio. *ThinkSound* (`arXiv:2506.21448`); Kuaishou. *Kling-Foley* (`arXiv:2506.19774`); M-A-P. *YuE2* (`arXiv:2609.33757`); ACE-Step. *ACE-Step 1.5* (`arXiv:2602.00744`); ASLP-lab. *DiffRhythm 2* (`arXiv:2510.22950`); Stability AI. *Stable Audio Open Small* (`arXiv:2505.08175`).
