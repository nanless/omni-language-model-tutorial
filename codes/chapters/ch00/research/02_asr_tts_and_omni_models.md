# 手册 02 · ASR、TTS 与全模态开源模型推理源码剖析（HB-02）

🌐 **简体中文** ｜ [English](../research_en/02_asr_tts_and_omni_models.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：学完 v3.0 正文 `Ch04–09`（连续前端、SSL、流式与旗舰 ASR、同传与说话人）、`Ch12–14`（全模态 Thinker 主干）以及 `Ch17` / `Ch35–36`（可插拔输出、现代声学生成与分离），想在本地笔记本或单卡 GPU 上实际跑通主流开源推理模型时看这篇。
> - **看完能解决什么**：先在普通笔记本 CPU 上跑出第一个超实时语音合成脚本，掌握流式字幕防闪烁、跨模态投影器维度与 Thinker–Talker 的关键调用契约，并一键速查 v3.0 旗舰 Thinker 与旗舰 ASR 的源码/配置实坑对照卡。
> - **10 分钟最小跑通路径**：只装 §1 的“环境 B（纯 CPU）”，运行 20 行 `hello_pocket_tts.py` 测出本地 `RTF < 1.0` 的实时发声结果。
> - **什么情况可以先跳过**：如果你当前只关注模型微调或生产级 Serving 部署，可跳过 §4 的扩展配方，直接转去 `HB-03` 或 `HB-04`。

> **手册定位与 v3.0 章号映射**（信息截止日期：2026-12-25）：本手册在 v3.0 九册精装体系中横跨 **Vol.1 [第 4～9 章](../../../../chapters/05_neural-bridge-continuous-encoders.md)**（连续编码器、SSL、流式与旗舰 ASR、对齐同传与说话人）、**Vol.2 [第 10～15 章](../../../../chapters/18_omni-backbone-multicodebook-tmrope.md)**（通用音频理解、全模态主干与旗舰 Thinker 剖析、声学推理）、**Vol.3 [第 17 章](../../../../chapters/06_discrete-quantization-neural-codecs-part1.md)**（可插拔输出接口）及 **Vol.6 [第 35～36 章](../../../../chapters/56_elective-ar-hybrid-codec-tts.md)**（现代声学生成数学 SSOT、音乐音效与指令分离）。全篇按**“20 行纯 CPU Hello-World → 流式 ASR / 投影器 / Thinker–Talker 源码逐行解剖 → 关键参数红线表 → 硬件阶梯任务配方与 v3.0 旗舰 Thinker / ASR 源码对照卡”**四步展开。
>
> **证据徽章与权威口径**：本页按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`** 与 **`[C-隔离环境复现配方]`**；全部旗舰模型四层许可谱系、实时 API 价目与定量榜单统一归口交互式 [全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-sota)（由 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../SOURCES.lock.json) 自动渲染）及 [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md#sec-0-1)（`HB-06`）。
>
> **实战手册反向章节索引（v3.0）**：流式与旗舰 ASR 架构见 [第 6～7 章](../../../../chapters/11_flagship-asr-architectures.md)、工程对齐与同传见 [第 8 章](../../../../chapters/12_forced-alignment-hotwords-post-asr.md)、说话人与唇读见 [第 9 章](../../../../chapters/14_speaker-verification-diarization-mtasr.md)；旗舰 Thinker 剖析与配置标本见 [第 12～14 章](../../../../chapters/22_omni-thinker-flagships-continuous-zero-forget.md)；可插拔语音输出与现代声学生成数学总纲见 [第 17 章](../../../../chapters/06_discrete-quantization-neural-codecs-part1.md) 与 [第 35 章](../../../../chapters/56_elective-ar-hybrid-codec-tts.md)。

---

<a name="sec-1"></a>

## 1. 20 行可运行 Hello-World 与环境基线 `[Tier 0 CPU 可跑]`

初学者第一次接触开源语音推理，不必先申请双卡 80 GiB 机器。用仅约 100M 参数的 **`Kyutai Pocket TTS`**（连续音频语言模型 CALM，`arXiv:2509.06926`），在任意普通笔记本 CPU 上即可超过实时速度合成自然语音，并直观量测实时因子 `RTF`。

先按硬件后端在仓库外创建隔离虚拟环境（不要安装进根目录的零 GPU 主 `.venv`）。请按手头设备**二选一复制下方对应代码块**，不要把两套环境合并执行：

- **普通笔记本 / 纯 CPU / Apple Silicon（跑本节 Hello-World 与 `sherpa-onnx` 只需装这一套）**：

```bash
# 环境 B（Tier 0 纯 CPU / Apple Silicon 端侧推理，零 CUDA 依赖）
uv venv ~/venvs/omni-asr-edge --python 3.11
source ~/venvs/omni-asr-edge/bin/activate
uv pip install "pocket_tts" "soundfile" "sherpa-onnx" "sounddevice" "fastapi" "uvicorn" "websockets"
```

- **NVIDIA GPU 工作站 / 云实例（用于 §4.2 `Granite 5.0` 等 `transformers>=5.16.0` 新栈推理）**：

```bash
# 环境 A（Tier 1/2 NVIDIA GPU：Granite 5.0 等 transformers>=5.16.0 新栈）
uv venv ~/venvs/omni-infer-cuda --python 3.11
source ~/venvs/omni-infer-cuda/bin/activate
uv pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=5.16.0" "soundfile" "accelerate"
```

> **虚拟环境隔离提醒**：按 [`HB-00`](README.md) 与 [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1-2) §1.2 原则，上述环境 A 仅用于 `Granite 5.0` 等 `transformers>=5.16.0` 新栈；`CosyVoice 3`、`F5-TTS` 与 `SAM Audio` 各自锁定较旧或独立依赖版本，须分别建立隔离 venv，避免混装在同一环境。

激活环境 B 后，将下方 20 行脚本保存为 `hello_pocket_tts.py` 并执行（可替换为本地 16 kHz WAV 路径体验零样本克隆）：

```python
import time
import soundfile as sf
from pocket_tts import TTSModel

t0 = time.perf_counter()
tts_model = TTSModel.load_model()  # ~100M CALM，默认自动在 CPU 运行
voice_state = tts_model.get_state_for_audio_prompt("alba")  # 亦可传入本地参考 WAV 路径

text = "Pocket TTS generates continuous audio faster than real time on a laptop CPU."
t_gen0 = time.perf_counter()
audio = tts_model.generate_audio(voice_state, text)
gen_s = time.perf_counter() - t_gen0

wav_np = audio.squeeze().detach().cpu().numpy()
sr = tts_model.sample_rate
dur_s = len(wav_np) / sr
sf.write("pocket_tts_cpu.wav", wav_np, sr)
print(
    f"[Pocket TTS CPU] shape={tuple(audio.shape)} | sr={sr} Hz | "
    f"dur={dur_s:.2f}s | gen={gen_s:.2f}s | RTF={gen_s / dur_s:.3f} (load={t_gen0 - t0:.1f}s)"
)
```

预期终端输出格式如下（`RTF < 1.0` 代表合成耗时短于音频本身时长，满足实时流式播放条件）：

```text
[Pocket TTS CPU] shape=(1, 108480) | sr=24000 Hz | dur=4.52s | gen=0.81s | RTF=0.179 (load=2.4s)
```

确认笔记本环境跑通后，可按硬件显存预算决定下一步拉取哪一档模型：

| 硬件档位与模型 | 参数规模 | 推荐精度与后端 | 最小显存 / 内存预算 | 典型交互定位 |
| :--- | :---: | :--- | :---: | :--- |
| **Tier 0 · sherpa-onnx Zipformer / Pocket TTS** | ~70M～160M | FP32 / INT8（CPU 或 CoreML） | < 1 GiB RAM | 零 GPU 笔记本实时听写与端侧超快流式发声 |
| **Tier 1 · Granite 5.0 TurboCTC / Qwen3-ASR** | 470M～1.7B | BF16 / FP16 / 4-bit MLX | 1.2～4 GiB | 超高吞吐非自回归 CTC 或多语本地 WebSocket ASR |
| **Tier 1 · F5-TTS / CosyVoice 3 / MMAudio / ACE-Step 1.5** | 0.3B～2B | FP16 / BF16（CUDA） | 6～16 GiB VRAM | 零样本克隆、流式发声、V2A 拟音与整曲音乐生成 |
| **Tier 1 · Audio Flamingo 3 / AF-Next / MiDashengLM** | 7B～9B Dense | BF16（CUDA） | 18～24 GiB VRAM | 长音频理解（AF-Next 达 30 分钟）、多轮问答与描述 |
| **Tier 1 · Meta SAM Audio (Base/Large)** | 1B / 3B DiT | BF16（CUDA, 48 kHz） | 16～32 GiB VRAM | 文本/视觉/时间跨度三模态指令分离 |
| **Tier 2 · Qwen3-Omni-30B-A3B** | **30.5B Thinker**（3.3B 激活）<br>**~35.3B 完整 Instruct 套件** | BF16 / FP8 MoE（CUDA） | 2×48/80 GiB（BF16）<br>或单卡 80 GiB（FP8） | 完整含 Talker/AuT/ViT/Code2Wav 权重约 70+ GiB BF16，234 ms 首包 |
| **Tier 2 · Step-Audio-R1 (33B)** | ~33B | BF16 / INT8（CUDA） | 2×48 GiB 或单卡 80 GiB | 声学锚定长思维链推理（MGRD） |

---

<a name="sec-2"></a>

## 2. 核心源码逐行解剖：流式 ASR、投影器与 Thinker–Talker（`[A-一手源码核验]`）

黑盒 API 调用只能让你跑出结果，读懂关键源码才能定位线上故障。本节逐行解剖三处本地一手核验源码：流式 ASR 去闪烁稳定器、三类音频-LLM 跨模态投影器，以及全模态 Thinker–Talker 与 `CosyVoice 3` 的关键契约。

<a name="sec-2-1"></a>

### 2.1 流式 ASR 防闪烁稳定器与 VAD 静音门控（`qwen3-asr-streaming` 与 `sherpa-asr-mic`）

流式语音识别在说话过程中常把刚输出的字反复改来改去，静音段还容易吐出幻觉字幕。下面这个教学适配器先用 VAD 跳过静音，只把连续 4 次解码都一致的最长公共前缀锁定为已提交字幕，并分开保存“已消费原文”和经[叠词清洗后的展示文本](../../ch05/core/ctc_rnnt_beam.py)两份状态；一旦新假设改写了已锁定前缀，就清空投票窗口并保留既有提交结果，切到下一句时重新实例化即可。

> **运行路径提醒**：下方代码会导入本仓库的 `codes.chapters.ch05...` 模块，运行前请在**仓库根目录**执行，或先设置 `export PYTHONPATH=.`（否则 Python 会报 `ModuleNotFoundError: No module named 'codes'`）。

```python
# 源码解剖：qwen3-asr-streaming (server_mlx.py) + sherpa-asr-mic (stream_asr.py)
# 对应 Layer-1 纯 NumPy 核：ch05/core/ctc_rnnt_beam.py (LCP 去闪烁与前缀稳定器)
from collections import deque
from codes.chapters.ch05.core.ctc_rnnt_beam import sanitize_cjk_reduplication


class StreamingCaptionStabilizer:
    def __init__(self, vote_window: int = 4) -> None:
        self.history: deque[str] = deque(maxlen=vote_window)
        self.raw_prefix = ""
        self.committed = ""

    def step(self, chunk_pcm, vad, recognizer) -> tuple[str, str]:
        # 1) 双阶段 VAD 防幻觉：Encoder-LLM 缺少 CTC blank 锚点，静音块必须直接跳过
        if not vad.is_speech(chunk_pcm):
            return self.committed, ""

        partial = recognizer.decode_chunk(chunk_pcm)
        if not partial.startswith(self.raw_prefix):
            self.history.clear()
            return self.committed, ""
        self.history.append(partial)
        if len(self.history) == self.history.maxlen:
            prefix = self._longest_common_prefix(list(self.history))
            if prefix.startswith(self.raw_prefix) and len(prefix) > len(self.raw_prefix):
                self.raw_prefix = prefix
                self.committed = sanitize_cjk_reduplication(prefix)
        return self.committed, partial[len(self.raw_prefix):]

    @staticmethod
    def _longest_common_prefix(texts: list[str]) -> str:
        prefix = texts[0]
        for s in texts[1:]:
            while prefix and not s.startswith(prefix):
                prefix = prefix[:-1]
        return prefix
```

> **前缀粘滞死锁边界**：上述教学版稳定器只接受严格以 `self.raw_prefix` 开头的增量假设；一旦滑窗 Encoder-LLM 在后续分块中回改了已提交前缀内的任意字符，`if not partial.startswith(self.raw_prefix):` 分支就会清空 `history` 并在该句余下时间内持续返回空临时串，形成粘滞死锁。生产流式字幕通常改用模糊后缀重锚定，或采用有界延迟提交来打破死锁。

<a name="sec-2-2"></a>

### 2.2 三类音频-LLM 跨模态投影器维度对比（`funasr/models/llm_asr/adaptor.py`）

核验 `funasr-repo/funasr/models/llm_asr/adaptor.py`（154 行）可见，短短百余行代码通过 `@tables.register` 实现了三套主流音频到 LLM 空间的降帧投影器（对应 v3.0 [第 4 章](../../../../chapters/05_neural-bridge-continuous-encoders.md)与 [`ch02/core/ssl_kmeans_projector.py`](../../ch02/core/ssl_kmeans_projector.py)）：

```python
# 源码解剖：funasr/models/llm_asr/adaptor.py (154 行核心张量形状流转)
# 假设音频编码器输出 x: (B, T=500, D_a=1024) @ 50 Hz (对应 10 秒音频)，目标 LLM 维度 D_llm=3584

# 1) Linear 帧拼接投影（k=5 帧拼接 -> 10 Hz）：时间戳最尖锐，实现最简单
def forward_linear_projector(x, linear1, linear2, k: int = 5):
    b, t, d = x.shape
    t_trim = (t // k) * k                                # 截齐到 k 的整数倍
    x_cat = x[:, :t_trim].reshape(b, t_trim // k, k * d) # (B, 100, 5120)
    return linear2(torch.relu(linear1(x_cat)))           # (B, 100, 3584) -> 10 tok/s

# 2) 补零 Transformer 投影：在拼接后再走 2 层自注意力，兼顾局部语境平滑
def forward_transformer_projector(x, linear_proj, blocks, k: int = 5):
    h = forward_linear_projector(x, *linear_proj, k=k)   # (B, 100, 3584)
    for blk in blocks:
        h = blk(h)                                       # 跨帧融合辅音与共协同发音边界
    return h

# 3) Window Q-Former 滑窗查询投影（0.333 s 窗 + Q_n=1 查询 → ~3 Hz，arXiv:2310.13289）：压缩率最高，时间对齐偏平滑
def forward_qformer_projector(x, queries, cross_attn, win_frames: int = 17):
    # 把 50 Hz 序列切为 0.333 s 局部窗（17 帧），每窗用 Q_n=1（或 <=4）个可学习 query 抽取摘要，确保输出帧 < T
    b, t, d = x.shape
    n_win = t // win_frames
    x_win = x[:, : n_win * win_frames].reshape(b * n_win, win_frames, d)
    q = queries[:, :1, :].expand(b * n_win, -1, -1)      # (B*n_win, Q_n=1, D_q)
    return cross_attn(q, x_win, x_win).reshape(b, n_win, q.shape[-1])
```

四套本地源码核验流式 ASR 仓库（含 2026 流式不确定等待策略 `X2Streaming-ASR` `arXiv:2609.08672` 对照）的架构特征汇总如下（详见 v3.0 [第 6～8 章](../../../../chapters/12_forced-alignment-hotwords-post-asr.md)配套图 [`fig28`](../../../../figures/fig28_ch05_post_asr_stabilizer.png) 与 [`fig105`](../../../../figures/fig105_concept_rnnt_lattice_stabilizer.png)）：

| 本地仓库 | 范式与核心源码文件 | 流式分块、端点与防闪烁机制 | 实测延迟与精度特征 |
| :--- | :--- | :--- | :--- |
| **`qwen3-asr-streaming`** | Encoder-LLM WebSocket 服务<br>`server_mlx.py`（872 行）/ `server_transformers.py`（527 行） | `MLXStreamingSession` 拆分 `native`（~100 ms）、`windowed`（4 s 非重叠窗 + 结束全量重译，零回改）与 `accumulated`（LCP 锁定）；前置 `FireRedStreamVad` 跳静音 | 0.6B 在 Apple Silicon MLX 约 1.2 GiB；Transformers 后端默认 4 s 窗 / 2 s 步滑窗 |
| **`funasr-repo`** | 模块化统一框架（55 类模型）<br>`funasr/models/llm_asr/model.py` & `adaptor.py`（154 行） | `@tables.register` 解耦编码器、投影器与 LLM，可选辅助 `CTC` 头（默认 `0.5`）；154 行实现 `Linear`、`QFormer` 与补零 `Transformer` 投影 | 同仓并存 `LLMASR`、流式 `Paraformer`、`SenseVoice` 与 `FSMN-VAD` |
| **`X-ASR-fork`** | 统一多块 Zipformer Transducer<br>`X-ASR-zh-en/zipformer/` & `x-asr-live-demo/` | 单 checkpoint 切换 `160 / 480 / 960 / 1920 ms` 前瞻与离线模式，内置标点大小写，前端耦合 `FireRedVAD` 切句 | 160M 贪婪解码（160 ms → 480 ms → 离线）：LS-clean `3.49% → 2.99% → 2.56%`，WS-meeting `10.47% → 9.11% → 7.06%` |
| **`sherpa-asr-mic`** | 263 行零 GPU 麦克风流式客户端<br>`stream_asr.py` | 100 ms `sounddevice` 线程队列 → `OnlineRecognizer.from_transducer`（`max_active_paths=8`）；三规则端点（`1.8 s / 0.45 s / 12.0 s`）+ 4 帧多数票/LCP + 叠词白名单 | 纯 CPU/CoreML 稳定运行，极简端侧流式参考实现 |

**四条可复用流式 ASR 设计模式**：

1. **双阶段 VAD 防幻觉**：Encoder-LLM 无空白符锚点，入口须串接流式 VAD（如 `FireRedStreamVad` / `Silero VAD`）跳过静音块，句末对整段 `all_audio` 做一次高精度复核。
2. **前瞻甜点区定律**：多块 Zipformer 前瞻从 `160 ms` 放宽至 `480 ms` 即可收回近一半流式精度损失，继续拉长至 `1920 ms` 边际收益递减；或采用 `X2Streaming-ASR`（`2609.08672`）按不确定度自适应等待发射。
3. **跨模态投影器选型**：`Linear` 帧拼接最简且时间戳最尖锐；补零 `Transformer` 兼顾局部上下文；`QFormer` token 压缩率最高但时间对齐更平滑。
4. **局部字幕防闪烁与叠词保护**：在 UI 展示层保留 4 帧滑动多数票与最长公共前缀锁定，并在清洗相邻重复汉字时加入自然叠词白名单（如“慢慢看”），避免破坏语义。

<a name="sec-2-3"></a>

### 2.3 `Qwen3-Omni` Thinker–Talker 三处契约与 `CosyVoice 3` 声学前端

在 [`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni) 中，完整 Instruct 套件由 **30.5B Thinker**（3.3B 激活 MoE）与 **Talker（3B-A0.3B）+ AuT（~0.6B）+ ViT + 5L MTP + Code2Wav** 组成（总计约 **35.3B 参数**）。其推理调用链存在一处极易出错的三级耦合：

```text
1. process_mm_info(conv, use_audio_in_video=True)
     ─► 决定是否从视频容器抽离同步音轨
2. processor(..., use_audio_in_video=True)
     ─► 按抽离后的音频长度展开 <|AUDIO|> 占位符
3. model.generate(..., use_audio_in_video=True)
     ─► 控制内部 3D TMRoPE 音视频时间轴交错对齐
   └─ 返回 (text_ids, audio_wav)
        ─► 须切片 text_ids[:, inputs["input_ids"].shape[1]:] 去掉提示词
```

加载无 Talker 的 `Qwen3-Omni-30B-A3B-Thinking` 权重，或调用 `generate(..., return_audio=False)` 时，返回的 `audio_wav` 为 `None`，落盘前必须先判空；若仅对 `Instruct` 权重执行纯文本推理，可在加载后调用 `model.disable_talker()` 卸载发声支路，节省约 `10 GiB` 显存。

在 [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice)（`CosyVoice 3`）中，文本侧先用 `<|endofprompt|>` 将系统风格提示与参考音转写切开，再允许在目标文本中直接插入行内拼音标签（如 `[háng][zhǎng]`）绕过常规多音字预测，随后由 LLM 生成 25 Hz 8D FSQ 语义 token，交由块感知因果 OT-CFM + HiFTNet 渲染为 24 kHz 波形。

![HB-02 四大核心开源仓源码函数级数据流对照](../../../../figures/svg/svg_arch_hb02_thinker_talker_asr_source_flow.svg)

上图将本节剖析的四套代表仓压缩到同一函数级视图：`qwen3-asr-streaming` 用前置 VAD 跳静音接 4 帧 LCP 稳定器锁字；`funasr` 经 `CIF` 与 `adaptor.py` 三类投影器将声学帧压入 LLM；`Qwen3-Omni` 通过三处同步 `use_audio_in_video` 开关串联抽轨、占位展开与 TMRoPE 对齐；`CosyVoice 3` 以 `<|endofprompt|>` 切分参考转写并经 25 Hz 8D FSQ 驱动流匹配发声。

> **失效红线**：四条源码链中只要漏接入口 VAD 门控、漏传三处同步 `use_audio_in_video` 之一，或省略 `<|endofprompt|>` 分隔符，分别会触发静音复读幻觉、占位 token 长度错配报错与系统提示词被直接朗读。

---

<a name="sec-3"></a>

## 3. 关键参数红线表与高频排障清单

把下面 8 个推理开关的原理和后果摸清，可以避开 90% 的无声、乱码、金属破音与幻觉故障：

| 参数 / 开关 | 为什么要设它 | 设错会触发什么故障 |
| :--- | :--- | :--- |
| **`use_audio_in_video`（`Qwen3-Omni` 三处同步）** | 协调视频音轨抽取、<code>&lt;&#124;AUDIO&#124;&gt;</code> 占位展开与 3D TMRoPE 时钟对齐 | 漏传其中任意一处会触发占位 token 数量不匹配报错，或模型静默丢弃视频伴音 |
| **`sway_sampling_coef = -1.0`（`F5-TTS`）** | 把流匹配时间步向 $t \to 0$ 加密采样，优先稳住早期声学骨架 | 改为 `0.0`（均匀步长）或 `+1.0` 在 `nfe_step=16` 下清晰度明显下滑、辅音粘连 |
| **`cfg_strength`（`1.5～2.5`，`F5-TTS` 等流匹配 TTS）** | 平衡条件引导贴合度与潜空间分布稳定性（注：`SAM Audio` 推理不启用 CFG） | 大于 `3.0` 会触发引导过冲，输出出现明显金属削波与音色发飘 |
| **`nfe_step`（`16～32`，未蒸馏流匹配）** | 保证常微分方程数值积分误差可控 | 低于 `8` 步（未做少步蒸馏时）导致频谱发糊、高频细节丢失 |
| **`reranking_candidates = 8`（`SAM Audio`）** | 多候选采样后用打分器挑出目标声源最纯净的一路 | 改为 `1` 可近似线性省去重排耗时，但复杂多声源场景串音残留显著上升 |
| **<code>&lt;&#124;endofprompt&#124;&gt;</code> 与 `[háng][zhǎng]`（`CosyVoice 3`）** | 界定指令区与参考音频转写区，并在行内强制覆写多音字读音 | 漏写 <code>&lt;&#124;endofprompt&#124;&gt;</code> 会把系统提示词直接朗读出来；不标多音字易将“行长”误读 |
| **音频推理 `<think>` 长度上限（`64～128` tok）** | 防止未经声学锚定蒸馏的模型陷入纯文本脑补 | 盲目放开长思维链会稀释声学注意力，导致准确率不升反降（倒置扩展） |
| **流式前瞻窗 `160 ms` vs `480 ms`（`X-ASR`）** | 480 ms 处于流式识别延迟与精度的甜点拐点 | 过度压低至 160 ms 以下会令会议与混响场景 WER 抬升超过 1 个百分点 |

**推理复现高频排障四要点**：

1. **流式 ASR 长静音吐出“字幕由……提供”类幻觉**：AED 与 Encoder-LLM 缺少空白符锚点，须像 `qwen3-asr-streaming` 一样在推理入口串接低延迟流式 VAD（如 `FireRedStreamVad` 或 `Silero VAD`），并对音频能量接近零的块跳过解码。
2. **TTS 朗读出 Markdown 星号、代码块或读错中文多音字**：不可把书面文本直接送入声学模型；在 LLM 解码端加 `forbidden_tokens` 掩码屏蔽格式符，在 TTS 前端执行非标准词展平（TN），并对高频错读多音字启用行内拼音覆写。
3. **流匹配 TTS 音色尖锐发飘或出现金属削波**：优先检查 CFG 引导强度 `w_cfg` 是否大于 `3.0` 以及积分步数是否低于 `8` 步（`SAM Audio` 默认无 CFG，优先核查 `reranking_candidates` 与采样率）；将 TTS 的 `w_cfg` 回落至 `1.5～2.5`，并核查输入参考音是否存在背景混响或 16 kHz / 48 kHz 重采样错配。
4. **音频推理模型开启长 `<think>` 后准确率反降**：若底层模型未经声学锚定蒸馏，长链推理易退化为脱离声学的纯文本脑补；可将思考预算限制在 64～128 token 以内，或切换至经 MGRD 训练的推理 checkpoint（如 `Step-Audio-R1`）。

<a name="sec-3-1"></a>

### 3.1 端到端同声传译（S2ST）双旗舰源码架构对照：SeamlessStreaming 与 Hibiki

![端到端同声传译（S2ST）双旗舰架构对照：SeamlessStreaming vs. Hibiki](../../../../figures/svg/svg_arch_hb02_s2st_seamless_hibiki.svg)

实时语音到语音同声传译存在两条迥异的源码控制流：`SeamlessStreaming` 在多语种编码器后端接入 `EMMA` 动态读写策略，逐帧判定何时发出 `WRITE` 信号输出目标语单元，并通过韵律/声纹保持支路维持原说话人跨语种音色；`Hibiki` 则复用 `Moshi` 12.5 Hz 双流主干，以目标语“内心独白”文本流先导驱动同步译语声学码本生成，免除了独立外部翻译器与 TTS 级联拼接。

> **失效红线**：面对主宾倒装显著的语对（如英译中、德译英），若将 `EMMA` 写入阈值或 `Hibiki` 独白延迟步数压得过低，模型会在动词未听完时抢先误译且无法回撤；此外须注意 `Seamless` 官方预训练权重遵循 `CC-BY-NC-4.0`，商用须走独立授权或改用合规基座。

---

<a name="sec-4"></a>

## 4. 按硬件阶梯编排的八大任务隔离复现配方（`[C-隔离环境复现配方]`）

本节按 **Tier 0 纯 CPU → Tier 1 单卡 16–24 GiB GPU → Tier 2 多卡 80 GiB GPU** 由轻到重排列全部核心任务脚本。仓库自带的 [`codes/chapters/ch00/audio/ch00_pcm_16bit.wav`](../audio/ch00_pcm_16bit.wav)（16 kHz）可直接用于接口冒烟测试，真实听写与音色克隆请替换为清晰人声 WAV。

<a name="sec-4-1"></a>

### 4.1 `[Tier 0 CPU]` `Kyutai Pocket TTS` 与 `sherpa-onnx` 零 GPU 闭环

- **`Kyutai Pocket TTS`（CALM 连续音频 LM，~100M 纯 CPU 超实时）**：[`kyutai-labs/pocket-tts`](https://github.com/kyutai-labs/pocket-tts)（`arXiv:2509.06926`，**代码 MIT、权重门控 `CC-BY-4.0`**，需 HF 同意条目并保留署名，允许商用，见 `HB-06` `L13`），完整运行脚本见 §1 Hello-World。
- **`sherpa-onnx` 零 GPU 麦克风流式听写**：安装 `sherpa-onnx` 与 `sounddevice` 后，直接调用 `OnlineRecognizer.from_transducer`（`max_active_paths=8`）配 `X-ASR` 或 Zipformer ONNX 权重，即可在普通笔记本 CPU 上实现亚 200 ms 离线流式字幕。

<a name="sec-4-2"></a>

### 4.2 `[Tier 1 单卡 GPU]` `IBM Granite Speech 5.0 TurboCTC`（Apache-2.0 超高吞吐 ASR）

- **官方仓库与论文**：HF [`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)（`arXiv:2609.20104`，Apache-2.0，要求 `transformers>=5.16.0`）
- **核心契约**：470M 编码器金字塔下采样 + 贪婪 CTC 解码，16 kHz 输入原生输出多语标点大小写文本，在 H200 上实现 **21,435× RTFx** 吞吐与论文 7-Set **5.72%**（2026 9-Set **7.41%**）WER。

```python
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

> **接口差异说明**：上例中的 `AutoModelForCTC.generate()` 是 `Granite 5.0 TurboCTC` 在 `transformers>=5.16.0` 下的专属封装；若替换为 `Wav2Vec2ForCTC` 等标准 Hugging Face CTC 模型，仍须手动取 `model(**inputs).logits.argmax(-1)` 并执行 CTC 空白符与重复帧折叠。

<a name="sec-4-3"></a>

### 4.3 `[Tier 1 单卡 GPU]` `CosyVoice 3` 与 `F5-TTS`（零样本克隆与流匹配发声）

- **`CosyVoice 3`（Apache-2.0，25 Hz FSQ + 块感知因果流匹配）**：[`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice)（`arXiv:2505.17589`）。开源 checkpoint 为 `Fun-CosyVoice3-0.5B`，另有 `1.5B` 评测表口径，对比指标时注意将两套评测口径分开（详见 §6）。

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

![对话式与多维解耦 TTS 四家族源码架构对照](../../../../figures/svg/svg_arch_hb02_dialogue_tts_csm_dia_indextts.svg)

单句克隆之外，多轮自然对话与可控表达力演进出四条代表性源码结构：`Sesame CSM` 采用 12.5 Hz 主干配深度解码器双层自回归建模多轮对话韵律；`Dia` 借 `[S1]`/`[S2]` 角色标记与行内笑叹标签在单流中一次性生成双人交互；`IndexTTS 2` 将显式时长控制与音色、情感条件彻底解耦，便于配音卡点；`MegaTTS 3` 与 `Fish S2-Pro` 分别探索稀疏潜扩散和流式多码本自回归以兼顾音色保真与长句稳定性。

> **失效红线**：双人对话合成若未在上下文里持续锚定角色声纹提示，超过三轮后极易出现 `[S1]`/`[S2]` 音色漂移互换；商业产品立项前必须核查许可边界——例如 `Fish S2-Pro` 为研究许可（零免费商用额度，见 [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L10`），不可直接上架生产。

<a name="sec-4-4"></a>

### 4.4 `[Tier 1 单卡 GPU]` `MiDashengLM-7B` 与 `Audio Flamingo Next (AF-Next)`（长音频理解）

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

- **`Audio Flamingo Next (AF-Next)` 与 `Audio Flamingo 3`（原生 HF `transformers`）**：[`NVIDIA/audio-flamingo`](https://github.com/NVIDIA/audio-flamingo) · **AF-Next `arXiv:2604.10905`** / AF3 `arXiv:2507.08128`（代码 MIT，**权重遵循 NVIDIA OneWay Noncommercial License**）。`AF-Next` 将原生音频理解上限由 10 分钟推至 **30 分钟**，并引入时间戳锚定音频思维链（`nvidia/audio-flamingo-next-hf`、`-think-hf`、`-captioner-hf`），在 MMAU 达 **75.76%**、MMAR **63.0%**、MMAU-Pro **58.7%**：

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

<a name="sec-4-5"></a>

### 4.5 `[Tier 1 单卡 GPU]` `Meta SAM Audio`、`MMAudio` 与 `ACE-Step 1.5`（分离、V2A 与音乐）

- **`Meta SAM Audio`（SAM License，HF 门控）**：[`facebookresearch/sam-audio`](https://github.com/facebookresearch/sam-audio)（`arXiv:2512.18099`），48 kHz DAC-VAE 双轨流匹配 + 16 步 Midpoint ODE 与 $k=8$ 候选重排：

```bash
pip install git+https://github.com/facebookresearch/sam-audio.git soundfile
```

```python
import soundfile as sf
import torch
from sam_audio import SAMAudio, SAMAudioProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model = SAMAudio.from_pretrained("facebook/sam-audio-large").to(device=device, dtype=dtype).eval()
processor = SAMAudioProcessor.from_pretrained("facebook/sam-audio-large")

batch = processor(audios=["mixture_48k.wav"], descriptions=["a dog barking in the background"]).to(device)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
    result = model.separate(batch, predict_spans=False, reranking_candidates=8)

sr = processor.audio_sampling_rate  # 48000 Hz
def to_sf_layout(x: torch.Tensor):
    arr = x.detach().float().cpu().numpy()
    return arr.T if arr.ndim == 2 else arr  # 若返回 (C, T) 须转置为 (T, C) 再传给 sf.write

sf.write("sam_target_48k.wav", to_sf_layout(result.target[0]), sr)
sf.write("sam_residual_48k.wav", to_sf_layout(result.residual[0]), sr)
```

> **显存与跨度门控说明**：3B 版 `sam-audio-large` 若按默认 FP32 加载，仅权重即占约 `12 GiB` 显存，叠加激活与 8 路候选重排极易 OOM，因此 CUDA 路径须转为 `bfloat16` 并配合 `autocast`。此外，对稀疏事件设置 `predict_spans=False` 且未传入显式 `anchors=[["+", t0, t1]]` 时，模型容易在目标静默段泄漏背景残差，此时应开启跨度预测或显式提供时间锚点。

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
python cli.py --configure --config song_config.toml
python cli.py --config song_config.toml
```

![视频配音（V2A）与多提示指令分离三强拓扑对照](../../../../figures/svg/svg_arch_hb02_v2a_mmaudio_thinksound_samaudio.svg)

视频配音与通用声音分离同样按条件注入方式分化为三套拓扑：`MMAudio` 将 25 Hz 视频帧偏置同步注入多模态 OT-CFM 速度场，在 H100 上不到 2 秒即可合成对齐画面的立体声拟音；`ThinkSound` 先由多模态语言模型产出结构化事件剧本 CoT，再指导 DiT 渲染复杂多事件长音景；`Meta SAM Audio` 则在 48 kHz DAC-VAE 的 464 维双轨潜空间并行预测目标声源与残差，经 16 步 Midpoint ODE 与能量守恒投影输出分离结果。

> **失效红线**：在 `SAM Audio` 中关闭 `predict_spans` 且未提供显式时间锚点时，稀疏突发声源的静默区间容易泄漏背景残差；同时 `MMAudio` 与 `ThinkSound` 预训练权重均存在非商用许可传染（见 [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L06`/`L19`），商用前须独立合规审计。

<a name="sec-4-6"></a>

### 4.6 `[Tier 2 多卡 80 GiB]` `Qwen3-Omni-30B-A3B` 与 `Step-Audio-R1`（33B）

- **`Qwen3-Omni`（Apache-2.0，Thinker–Talker 全模态套件）**：[`QwenLM/Qwen3-Omni`](https://github.com/QwenLM/Qwen3-Omni)（`arXiv:2509.17765`）、[`QwenLM/Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR)（`arXiv:2601.21337`）。另有专用低幻觉音频描述 checkpoint `Qwen3-Omni-30B-A3B-Captioner`。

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

use_audio_in_video = True  # 须同步传入下方三处调用！
conversation = [
    {"role": "user", "content": [
        {"type": "audio", "audio": "sample_16k.wav"},
        {"type": "text", "text": "请总结说话人的核心观点与情绪变化。"},
    ]}
]
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
inputs = processor(
    text=text, audio=audios, images=images, videos=videos,
    return_tensors="pt", padding=True, use_audio_in_video=use_audio_in_video,
).to(model.device).to(model.dtype)

with torch.no_grad():
    text_ids, audio_wav = model.generate(
        **inputs, return_audio=True, speaker="Chelsie", use_audio_in_video=use_audio_in_video,
    )

# 若仅做纯文本推理，可调用 model.disable_talker() 节省约 10 GiB 显存
# 切掉输入提示 token（若开启 thinker_return_dict_in_generate=True 则取 text_ids.sequences）
seq = text_ids.sequences if hasattr(text_ids, "sequences") else text_ids
gen_ids = seq[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(gen_ids, skip_special_tokens=True)[0])
if audio_wav is not None:  # Thinking 权重或 return_audio=False 时为 None
    sf.write("qwen3_omni_reply.wav", audio_wav.reshape(-1).detach().float().cpu().numpy(), 24000)
```

> 仅需单卡多语 ASR 时，可直接调用 `qwen_asr.Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="auto")` 并执行 `model.transcribe(audio=wav_16k, language=None)`。

- **`Step-Audio-R1`（Apache-2.0，33B MGRD 推理）**：[`stepfun-ai/Step-Audio-R1`](https://github.com/stepfun-ai/Step-Audio-R1)（`arXiv:2511.15848`）。注意区分后续演进——**`Step-Audio-R1.1`** 为双脑实时流式架构，**`Step-Audio-R1.5`（`arXiv:2604.25719`）**为纯文本输出（`AQTA`）Rubric RLHF 模型（口语韵律 RLHF 归属 `StepAudio 2.5` `2605.23463`），**`StepAudio 3`**（`2609.14005` / `12945` / `16034`）覆盖 Realtime / Gen / Music。本地部署推荐通过 OpenAI 兼容 vLLM 端点发送 base64 WAV：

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

> 同类开源全双工语音对话推荐关注 Apache-2.0 的 **`Fun-Audio-Chat`**（`arXiv:2512.20156`），详见 [`FunAudioLLM/Fun-Audio-Chat`](https://github.com/FunAudioLLM/Fun-Audio-Chat)，单卡 24 GiB VRAM 即可运行 `examples/infer_s2s.py` 或 Web 服务。

<a name="sec-4-7"></a>

### 4.7 `[Tier 0/1 端侧与模块化]` `Gemma 3n/4`、`Phi-4-Multimodal` 与 `Voxtral` 源码架构对照

![端侧与模块化全模态主干三路线对照：Gemma 3n/4 vs. Phi-4-Multimodal vs. Voxtral](../../../../figures/svg/svg_arch_hb02_edge_omni_gemma3n_phi4_voxtral.svg)

在单卡 8～16 GiB 显存乃至手机端侧预算下，三套轻量全模态主干采用了不同的参数复用策略：`Gemma 3n / Gemma 4` 借助 `MatFormer` 嵌套子网实现推理期按内存预算动态缩容，无需为多档硬件重复训练独立权重；`Phi-4-Multimodal`（5.6B）冻结语言基座并为语音与视觉各挂独立 LoRA 适配器，从结构上杜绝跨模态训练引发的文本能力遗忘；`Voxtral` 则以低延迟音频编码器直连紧凑语言主干，在开源 `vLLM` 生态中实现端云一体的流式音频理解。

> **失效红线**：部署 `Gemma 4` 时须核对音频能力子集（仅 `E2B`、`E4B` 与 `12B Unified` 包含原生音频分支），避免误拉纯图文权重报错；选型 `Voxtral` 须严分模态许可——识别类权重为 Apache-2.0，而 `Voxtral-4B-TTS` 为非商用 `CC-BY-NC-4.0`（见 [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L02`/`L03`）。

<a name="sec-4-8"></a>

### 4.8 `[v3.0 旗舰 Thinker 对照卡]` 六大全模态主干源码与 HF Config 排雷（`Ch12–14`）

v3.0 [第 12～14 章](../../../../chapters/22_omni-thinker-flagships-continuous-zero-forget.md)系统剖析了六代主流 Thinker 主干如何通过前端压帧、离散折叠或同帧相加把长音频塞进大语言模型窗口。部署或二次开发前，先用下面这条跨框架帧率压缩账本核对音频输入序列长度：

$$
f_{\mathrm{llm}} = \frac{f_{\mathrm{enc}}}{g}, \qquad L_{\mathrm{audio}} = \left\lceil D \cdot f_{\mathrm{llm}} \right\rceil \tag{H2-1}
$$

式中，$f_{\mathrm{llm}}$ 为送入语言主干的等效音频帧率（单位 `Hz`），$f_{\mathrm{enc}}$ 为声学编码器或 Tokenizer 的原始输出帧率，$g$ 为卷积步长、池化因子或 Patch 聚块倍数，$D$ 为单段音频时长（单位 `s`），$L_{\mathrm{audio}}$ 为占用的主干上下文槽位数。例如 `MiMo-Audio-7B` 在 $f_{\mathrm{enc}} = 25\;\mathrm{Hz}$ 下以 $g = 4$ 帧（乘 `8` 码本即 `32:1` 离散折叠）压至 $f_{\mathrm{llm}} = 6.25\;\mathrm{Hz}$，而 `Qwen3.5-Omni` 通过 4 层步长为 2（`16×`）二维卷积直接将 `AuT` 输出降至 `6.25 Hz`。下表汇总六大旗舰 Thinker 的源码/配置对照卡与高频排雷点（实存标本位于 [`assets/configs/specimens/`](../../../../assets/configs/specimens/CONFIGS_MANIFEST.json)）：

| 旗舰 Thinker 家族 | 论文 / 锁表与标本 | 声学前端与等效帧率 | 主干结构与上下文边界 | 源码加载实坑与许可红线 |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen3.5-Omni` / `Qwen3.8-Omni-Flash`** | `2604.15804` / `2609.25611`；对照开源 `#01` | `40M h` `16×` 4L Conv2D `AuT`（`6.25 Hz`）；`3.8-Flash` 并行增设多通道 **`Spatial AuT`** | `3.5`: `3:1` GDN 混合 MoE（`256K` 窗，>`10 h` 音频）；`3.8-Flash`: `1M` 窗 + `48 kHz` `Code2Wav`（`RTF 0.1538`） | `ARIA` 自适应交错对齐属 Talker 输出侧而非 Thinker 输入；`3.8-Flash` 现为闭源 API，开源对照基线见 `#01`（`12.5 Hz`，`position_id_per_seconds=13`） |
| **`Step-Audio 2` / `Step-Audio-R1.5`** | `2507.16632` / `2604.25719`；`C2-07` / 标本 `#13` | 冻结 25 Hz 128-mel（`32L, d=1280`）经 `adapter_stride=2` 压至 `12.5 Hz` | Qwen2.5-7B 扩 `+6.6K` 音频词表（`vocab=158,720`，`n_codebook_size=4096`）+ 原生搜索；`R1.5` 走 `AQTA` Rubric RLHF | `#13` 依赖 `auto_map` 必传 `trust_remote_code=True`，原版 `tokenizer_config.json` 达 `1,175.25 KiB`；`v2-mini` Apache-2.0，`R1.5` 权重闭源 |
| **`MiMo-Audio-7B`** | `2512.23808`；`C2-09` / 标本 `#15` | `25 Hz × 8-RVQ`（1.2B Tokenizer）→ 6L Patch Encoder `group_size=4`（`32:1` → **`6.25 Hz`**） | `MiMo-7B`（`36L, d=4096, 32Q/8KV`）+ `delay_pattern=0-1-2-3-4-5-6-7` + `empty_loss_weight=0.01` | **高危双坑**：`model_type="qwen2"` 无 `auto_map`，用 `AutoModelForCausalLM` 会静默丢 Patch 与 RVQ 头；`max_pos=8,192` 远小于 Tokenizer 标称 `131,072`（MIT） |
| **`Kimi-Audio-7B`** | `2504.18425`；`C2-05` / 标本 `#14` | 连续 Whisper-v3 `4×`（`input_dim=5120`）与离散 GLM-4-Voice `12.5 Hz / 16,384` VQ **同帧相加** | 共享 Qwen2.5-7B `L0–L21` 后分叉 Text（`152,064`）与 Audio（`16,896`，总词表 `168,448`）并行双头 | **顶层缺失 `model_type`**（解析为 `null`），不传 `trust_remote_code=True` 调用 `AutoConfig` 必抛 `ValueError`；纯音频无视觉（MIT / Apache-2.0 衍生） |
| **`LongCat-Flash-Omni`** | `2511.00279`；`C2-16` | 高效音视感知编码器接入稀疏路由 | **`560B / 27B`** `LongCat-Flash ScMoE`（含零计算专家）+ 六阶段渐进多模态课程（OmniBench `61.38%` / Video-MME `78.2%`） | BF16 权重 `>1.1 TiB`，即使 Q4 仍须 `8×80 GiB` 专家并行（EP）集群部署，无法单卡运行（MIT） |
| **`Audio Flamingo 3` / `AF-Next`** | `2507.08128` / `2604.10905`；`C2-10` / 标本 `#10` | 32L AF-Whisper（`128-mel, 50 Hz`）→ `stride=2` 池化（`25 Hz`）+ GELU MLP | 28L Qwen2（`d=3584, vocab=151,672`, `audio_token_id=151669`）+ 按需 `<think>` LoRA；`AF-Next` 扩至 `30 min` | `#10` 默认 **`use_cache=false`** 且 `float32`，推理不覆写降速 `5–10×`；HF `cardData` 仅写 `other`，权重实为 **NVIDIA OneWay NC** |

<a name="sec-4-9"></a>

### 4.9 `[v3.0 旗舰 ASR 对照卡]` 四大开源转写主干源码与配置核查（`Ch06–08`）

面向 v3.0 [第 6～8 章](../../../../chapters/11_flagship-asr-architectures.md)的离线高精度、极速批处理、超长上下文与全球长尾四大工业转写需求，下表补全四套最新旗舰 ASR 仓的源码架构、同口径基准、加载契约与许可边界（其中 `Granite 5.0` 完整推理脚本见 §4.2，`Qwen3-ASR` 与 `SenseVoiceSmall` 实存配置标本分别对应 `#16` 与 `#09`）：

| 旗舰 ASR 模型 | 论文与锁表编号 | 架构路线与输入契约 | 严格口径指标与吞吐（H200） | 源码加载要点与许可边界 |
| :--- | :--- | :--- | :--- | :--- |
| **`Cohere Transcribe 2.0`** | `2612.19230` · `C3-32` (`CohereLabs/cohere-transcribe-2.0`) | `[非流式]` FastConformer 编码器 → 轻量 Transformer AED + 原生词时间戳对齐头（`2.0B` 主力 + `450M` Nano，14 语） | Revised 9-Set **`4.97%`** WER（7 公开集 **`4.39%`**，URGENT24 `6.77%`）；`8,718×` / Nano `20,472×` | 不支持原生严格因果流式，适合高准确率离线多语批转写与词级时间戳导出（**Apache-2.0**） |
| **`IBM Granite-Speech-5.0-470M-TurboCTC`** | `2609.20104` · `C3-31` (`ibm-granite/granite-speech-5.0-470m-turboctc`) | NAR `16L` 金字塔 Conformer + 单遍并行 CTC（`16,384` 含标点大小写 BPE，`7` 语） | Paper 7-Set `5.72%`（7 语版 `5.51%`，9-Set EN-v1 `7.41%`）；H200 **`21,435×`**（H100 b128 `13,715×`） | 强依赖 `transformers>=5.16.0` 的 `AutoModelForCTC.generate()`（见 §4.2）；默认双向注意力，流式须改造成分块滑窗（**Apache-2.0**） |
| **`NVIDIA Nemotron-3.5-Transcribe-30B-A4B`** | `C3-67` (`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`) | `[非流式]` 长上下文音频编码器 → `30B / 4B` 激活稀疏 MoE 主干，支持**单次 1 小时上下文**（40 语 ASR + 31 语 AST + 日志） | Revised 9-Set `6.13%`（7 公开集 `5.51%`）；H200 `473×` | 30B 总参显存门槛高且非流式，适合长会议全局跨句一致性转写；须专门审阅 **OpenMDW-1.1** 协议（见 [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-3-3) `L12`） |
| **`Meta Omnilingual ASR`** | `2511.09690` · `C3-30` (`facebookresearch/omnilingual-asr`) | 基于 `fairseq2`（`C4-15`）的自监督多语编码器 → **`300M–7B` CTC 与 LLM-ASR 双系解码头** | 覆盖全球 **`1,600+`** 语言，支持低资源声调语言与少样本上下文语言适配 | 面向全球长尾与低资源语言覆盖标杆；单语高并发中英商业吞吐应优先选 `Granite 5.0` 或 `Parakeet-TDT`（**Apache-2.0**） |

---

<a name="sec-5"></a>

## 5. 全景模型谱系、权威榜单与四层许可入口（单源看板）

> **单一事实源直达**：ASR、TTS、音频理解、全模态与音视频生成全量旗舰模型的架构谱系、四层开源许可（含 `Kyutai Pocket TTS` 代码 MIT / 权重门控 `CC-BY-4.0` 与 `L01`–`L29` 陷阱）以及 Matrix 1–7 同口径定量榜单，已统一归口至交互式 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-sota)**（由 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../SOURCES.lock.json) 自动渲染）及 **[HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3)**。对拍榜单时须锁定 Open ASR 经典 8 集与 2026 9 集、CosyVoice 3 0.5B/1.5B 与 MMAU `v05.15.25` 同协议口径，且代理分（FAD/CLAP/DeSync）不替代真人盲听。

### 延伸与关联导航（v3.0 章号校准）

- **[第 4～5 章：连续音频编码器与自监督表征](../../../../chapters/05_neural-bridge-continuous-encoders.md)** 与 **[第 6～9 章：流式与旗舰 ASR、工程对齐、同传与说话人](../../../../chapters/11_flagship-asr-architectures.md)**：流式前端投影与后 ASR 防闪烁稳定器详见 [`fig28`](../../../../figures/fig28_ch05_post_asr_stabilizer.png) 与 [`fig105`](../../../../figures/fig105_concept_rnnt_lattice_stabilizer.png)。
- **[第 12～14 章：全模态主干底层机制与旗舰 Thinker 剖析](../../../../chapters/22_omni-thinker-flagships-continuous-zero-forget.md)** 与 **[第 10～11 / 15 章：音频理解、副语言与声学推理](../../../../chapters/26_acoustic-reasoning-tools-long-memory.md)**：倒置扩展与 MGRD 见 [`fig111`](../../../../figures/fig111_concept_inverted_scaling_mgrd.png)，多声部计数盲区见 [`fig161`](../../../../figures/fig161_ch07_event_counting_polyphonic_blindspot.png)。
- **[第 17 章：可插拔语音输出接口与编解码基础](../../../../chapters/06_discrete-quantization-neural-codecs-part1.md)**、**[第 35 章：现代声学生成唯一数学 SSOT](../../../../chapters/56_elective-ar-hybrid-codec-tts.md)** 与 **[第 36 章：音乐、音效、音画同步与开放指令分离](../../../../chapters/59_elective-broadband-sfx-longform-music.md)**：掩码 OT-CFM 与 Sway-CFG 采样路径见 [`fig147`](../../../../figures/fig147_concept_masked_otcfm_sway_cfg.png)，块扩散 KV 掩码见 [`fig167`](../../../../figures/fig167_concept_block_diffusion_kv_masks.png)。

---

## 参考文献

1. Xu J., et al. (Qwen Team). *Qwen3-Omni* (`arXiv:2509.17765`); Shi X., et al. (Qwen Team). *Qwen3-ASR* (`arXiv:2601.21337`); Hu H., et al. (Qwen Team). *Qwen3-TTS* (`arXiv:2601.15621`); Qwen Team. *Qwen3.5-Omni* (`arXiv:2604.15804`); *Qwen3.8-Omni* (`arXiv:2609.25611`).
2. IBM Research. *Granite Speech 5.0 TurboCTC* (`arXiv:2609.20104`); Cohere Labs. *Cohere Transcribe 2.0* (`arXiv:2612.19230`); Meta AI. *Omnilingual ASR* (`arXiv:2511.09690`); Mistral AI. *Voxtral* (`arXiv:2507.13264`); *Voxtral Realtime* (`arXiv:2602.11298`); *Voxtral TTS* (`arXiv:2603.25551`).
3. Moonshine AI. *Moonshine v1* (`arXiv:2410.15608`); *Moonshine v2* (`arXiv:2602.12241`); FireRedTeam. *FireRedASR* (`arXiv:2501.14350`); *FireRedASR2S* (`arXiv:2603.10420`); Lin Z., et al. *X2Streaming-ASR* (`arXiv:2609.08672`).
4. Koluguri N. R., et al. (NVIDIA). *Granary* (`arXiv:2505.13404`); Medennikov I., Park T., et al. *Streaming Sortformer* (`arXiv:2507.18446`); Park T., et al. *Sortformer* (`arXiv:2409.06656`).
5. Fujita Y., et al. *EEND* (`arXiv:1909.05952`); Bredin H., et al. *pyannote.audio* (`arXiv:1911.01255`); Han J., Landini F., et al. *DiariZen* (`arXiv:2409.09408`); Microsoft. *VibeVoice-ASR* (`arXiv:2601.18184`).
6. Goel A., et al. (NVIDIA). *Audio Flamingo 3* (`arXiv:2507.08128`); Ghosh S., et al. (NVIDIA). *Audio Flamingo Next* (`arXiv:2604.10905`).
7. StepFun Audio Team. *Step-Audio 2* (`arXiv:2507.16632`); *Step-Audio-R1* (`arXiv:2511.15848`); *Step-Audio-R1.5* (`arXiv:2604.25719`); *StepAudio 3 Realtime* (`arXiv:2609.14005`), *Gen* (`arXiv:2609.12945`), *Music* (`arXiv:2609.16034`).
8. Tongyi Fun Team. *Fun-Audio-Chat* (`arXiv:2512.20156`); Xiaomi MiMo Team. *MiMo-Audio* (`arXiv:2512.23808`); Moonshot AI. *Kimi-Audio* (`arXiv:2504.18425`); Meituan LongCat Team. *LongCat-Flash-Omni* (`arXiv:2511.00279`); Xiaomi Research. *MiDashengLM* (`arXiv:2508.03983`), *-Gen* (`arXiv:2608.11804`), *-Spatial* (`arXiv:2610.11156`); Liquid AI. *LFM2* (`arXiv:2511.23404`); Google DeepMind. *Gemma 4* (`arXiv:2607.02770`).
9. Du Z., et al. *CosyVoice 3* (`arXiv:2505.17589`); Chen Y., et al. *F5-TTS* (`arXiv:2410.06885`); Kyutai. *CALM / Pocket TTS* (`arXiv:2509.06926`); Supertone. *SupertonicTTS* (`arXiv:2503.23108`); Fish Audio. *Fish Audio S2* (`arXiv:2603.08823`), *Drama 3* (`arXiv:2610.18010`); Zhang X., et al. *Vevo* (`arXiv:2502.07243`), *Vevo2* (`arXiv:2508.16332`).
10. Meta AI. *SAM Audio* (`arXiv:2512.18099`); Cheng H. K., et al. *MMAudio* (`arXiv:2412.15322`); QwenAudio. *ThinkSound* (`arXiv:2506.21448`); Kuaishou. *Kling-Foley* (`arXiv:2506.19774`); M-A-P. *YuE2* (`arXiv:2609.33757`); ACE-Step. *ACE-Step 1.5* (`arXiv:2602.00744`); ASLP-lab. *DiffRhythm 2* (`arXiv:2510.22950`); Stability AI. *Stable Audio Open Small* (`arXiv:2505.08175`).
