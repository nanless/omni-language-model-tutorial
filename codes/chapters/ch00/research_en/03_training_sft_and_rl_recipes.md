# Handbook 03: Pre-Training, Multimodal SFT & Audio RL Recipes (HB-03)

🌐 [简体中文](../research/03_training_sft_and_rl_recipes.md) ｜ **English**

> **Handbook Scope (Information cutoff: 2026-12-25)**: Companion to [Chapter 11](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md) (audio data engineering and multimodal pre-training), [Chapter 12](../../../../chapters_en/12_multimodal-sft-and-preference.md) (multimodal SFT and offline preference), [Chapter 13](../../../../chapters_en/13_audio-reinforcement-learning.md) (online audio RL and full-duplex alignment), and [Appendix C](../../../../chapters_en/23_appendix-advanced-math.md) `§23.1`. Structured in four progressive steps—**20-line Hello-World & flag red lines → core `ms-swift` source anatomy → production SFT, `verl-omni` RL & data-engineering recipes → postponed reference catalog & troubleshooting matrix**—so beginners validate the full pipeline on three clips before scaling to multi-GPU MoE and RL.
>
> **Evidence Badges**: Tagged per [`README.md`](README.md) with **`[A-Source Verified]`**, **`[B-Official Docs & Paper]`**, and **`[C-Isolated GPU Recipe]`**; all upstream repository URLs and four-layer licenses align with [`SOURCES.lock.json`](../SOURCES.lock.json). For an end-to-end bilingual LoRA capstone, see [Handbook 07: Workshop 2](07_capstone_voice_agent_and_omni_sft.md).

---

## 1. 20-Line Runnable Hello-World, Environment Isolation & Flag Red Lines `[Tier 1 Single GPU]`

Many beginners launch multi-GPU fine-tuning straight onto 20,000 clips, only to discover hours later that `<audio>` placeholders never expanded, paths broke, or memory overflowed. Start with a **10-minute single-GPU overfit sanity check** on three bundled repo WAVs: once 30 steps drive `train_loss` below `0.1`, you have verified audio resampling, feature projection, token alignment, and backpropagation end to end.

### 1.1 20-Line 3-Clip Overfit Sanity Check (Hello-World)

Activate **Env A** from §1.2 and run the 20-line script below from the repository root to generate `tiny_sft_3.jsonl`, verify durations and expected 12.5 Hz AuT token counts, and prepare your single-GPU smoke run:

```python
import json, pathlib, soundfile as sf

# 1) Reuse three bundled deterministic repo WAVs (zero extra dataset download required)
samples = [
    ("codes/chapters/ch00/audio/ch00_pcm_16bit.wav", "Three-vowel harmonic formant test sentence sampled cleanly at sixteen bits."),
    ("codes/chapters/ch03/audio/ch03_ref_clean.wav", "Four-vowel and fricative clean reference speech waveform."),
    ("codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav", "Four-stage residual vector quantization reconstructed speech sample."),
]

out_path = pathlib.Path("tiny_sft_3.jsonl")
with out_path.open("w", encoding="utf-8") as f:
    for rel, transcript in samples:
        wav_path = str(pathlib.Path(rel).resolve())
        info = sf.info(wav_path)
        est_tokens = int(round(info.duration * 12.5))  # Qwen3-ASR / AuT 12.5 Hz frame estimate
        rec = {
            "messages": [
                {"role": "user", "content": "<audio>Transcribe this audio accurately."},
                {"role": "assistant", "content": transcript},
            ],
            "audios": [wav_path],
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[Sanity] {pathlib.Path(rel).name:<24s} | {info.duration:.2f}s @ {info.samplerate}Hz -> ~{est_tokens} audio tokens")
```

After verifying three valid paths and `25–32` estimated audio tokens, launch a 30-step overfit smoke run on a single 16–24 GiB GPU (in 2–5 minutes, `train_loss` drops rapidly from `~2.5` to `< 0.1`):

```bash
CUDA_VISIBLE_DEVICES=0 swift sft \
    --model Qwen/Qwen3-ASR-1.7B --dataset tiny_sft_3.jsonl \
    --tuner_type lora --torch_dtype bfloat16 --lora_rank 8 --lora_alpha 32 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
    --learning_rate 2e-4 --max_steps 30 --logging_steps 5 --output_dir output/sanity_3clips
```

> **Zero-GPU Reader Alternative `[Tier 0 CPU]`**: On a CPU-only laptop, run the self-contained `audio_temporal_rlvr_reward` fixture at the bottom of §3.2, or run `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments` to verify exact DPO, GRPO, GSPO, and DiffRO gradients without a GPU.

### 1.2 Isolated GPU Training Environments & Hardware VRAM Baselines (`[C-Isolated GPU Recipe]`)

The root `.venv` locks six zero-GPU packages so all 338 pure-NumPy exercises and offline PDF builds stay deterministic. Audio checkpoints impose conflicting `transformers` versions: modern `Qwen3-ASR`, `Qwen2.5-Omni`, and `Qwen3-Omni` need `transformers>=4.50`, whereas legacy `Qwen2-Audio-7B` pins `transformers==4.48.*`. Split environments by model family with `uv`:

```bash
# Env A (Modern Flagship): Qwen3-ASR / Qwen2.5-Omni / Qwen3-Omni / Gemma 4 / Voxtral (transformers>=4.50)
uv venv ~/venvs/omni-train-swift --python 3.11
source ~/venvs/omni-train-swift/bin/activate
uv pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=4.50" "deepspeed>=0.15"
uv pip install "qwen-omni-utils>=0.0.9" "soundfile" "decord" "trl" "math_verify"
uv pip install "git+https://github.com/modelscope/ms-swift.git"

# Env A-Legacy (Version Isolation): Legacy Qwen2-Audio-7B scripts only (strict transformers==4.48.*)
uv venv ~/venvs/omni-train-qwen2audio --python 3.10
source ~/venvs/omni-train-qwen2audio/bin/activate
uv pip install "torch>=2.5" "torchaudio>=2.5" "transformers==4.48.*" "soundfile" "deepspeed>=0.15"
uv pip install "git+https://github.com/modelscope/ms-swift.git"

# Env B: verl + verl-omni distributed multi-GPU RL (FSDP/Megatron + vllm-omni rollout)
uv venv ~/venvs/omni-rl-verl --python 3.11
source ~/venvs/omni-rl-verl/bin/activate
uv pip install "ray[default]" "vllm" "vllm-omni" "verl" "soundfile" "librosa"
git clone https://github.com/verl-project/verl-omni.git ~/src/verl-omni
uv pip install -e ~/src/verl-omni --no-deps
```

The table below summarizes measured GPU counts and per-GPU VRAM baselines so you can verify cluster capacity before launching jobs:

| Training Job & Model | Framework & Parallelism | Precision & Key Flags | Measured GPUs × VRAM | Primary Memory Bottleneck |
| :--- | :--- | :--- | :---: | :--- |
| **Qwen3-ASR-1.7B Single-GPU LoRA (Flagship)** | `ms-swift` single-GPU `swift sft` (Env A) | BF16, 12.5 Hz AuT, `r=8`, `transformers>=4.50` | 1×16–24 GiB | Variable-length Mel features and long multilingual sequences |
| **Qwen2.5-Omni-7B Thinker Single-GPU LoRA** | `ms-swift` single-GPU `swift sft` (Env A) | BF16, `ENABLE_AUDIO_OUTPUT=0`, frozen towers, `r=8` | 1×24–48 GiB | Thinker-only 7B weights plus audio/vision activations |
| **Qwen2-Audio-7B Single-GPU LoRA (Legacy)** | `ms-swift` (**isolated Env A-Legacy**) | BF16, frozen audio tower, `transformers==4.48.*` | 1×24–48 GiB | Variable-length Mel activations and `max_length=2048` |
| **Qwen2.5-Omni-7B 4-Modal SFT** | `ms-swift` + DeepSpeed ZeRO-2 | BF16, LoRA `all-linear`, `ENABLE_AUDIO_OUTPUT=1` | 4×35 GiB | Mixed AV batch activations and resident Talker |
| **Qwen3-Omni-30B-A3B Transformers SFT** | `ms-swift` + FlashAttention packing | BF16, LoRA, `--packing true` | 2×48 GiB | Full 30.5B MoE resident weights and expert activations |
| **Qwen3-Omni-30B-A3B ZeRO-3 SFT** | `ms-swift` + DeepSpeed ZeRO-3 | BF16, `ENABLE_AUDIO_OUTPUT=0`, `grouped_mm` | 2×60 GiB | ZeRO-3 cross-rank parameter gather and batch size 8 |
| **Qwen3-Omni-30B-A3B Megatron MoE** | `ms-swift` `megatron sft` (`EP=2`) | BF16, `ENABLE_AUDIO_OUTPUT=0`, SP + full recompute | 2×50 GiB | Expert-parallel All-to-All traffic and packed sequence length |
| **Qwen2.5-Omni-7B Multimodal GRPO/DAPO** | `ms-swift` `swift rlhf` + ZeRO-2 | BF16, LoRA, `G=8`, `max_length=8192` | 4×50 GiB | 8-way long completion activations and policy ratio buffers |
| **GSPO / SAPO Sequence-Level Full RL** | `ms-swift` / `verl-omni` + vLLM | BF16, colocated vLLM, `sleep_level=1`, `G=16` | 8×80 GiB | 16-way 8k CoT rollouts and KV-cache footprint |

### 1.3 Critical Flag Red-Line Table: Why Set It & Failure Modes

Before copying any 30-line production CLI below, understand these eight switches that separate stable convergence from silent deadlocks or catastrophic forgetting:

| Flag / Switch | Why Set It | What Breaks When Misconfigured |
| :--- | :--- | :--- |
| **`ENABLE_AUDIO_OUTPUT=0`** | Skips loading Talker and Token2Wav before graph build so only Thinker enters training | Omitting under DeepSpeed ZeRO-3 shards Talker without ever running its forward pass, causing rank deadlocks and save failures (see §2.4) |
| **`--freeze_vit true --freeze_aligner true`** | Protects pretrained visual and audio-alignment towers during small-sample cold starts | On a small cold-start dataset, unfreezing all layers may degrade general perception. For new dialects or acoustic domains, try `freeze_aligner=false` with text replay. |
| **Text replay ratio $\rho_{\mathrm{txt}} \approx 0.5$** | Mixes 30%–50% pure-text instruction replay into audio SFT batches (see [`fig166`](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png) and [Chapter 12](../../../../chapters_en/12_multimodal-sft-and-preference.md)) | Audio-only fine-tuning triggers "speech tax" forgetting, degrading reasoning, coding, and multi-turn instruction following |
| **`--lora_rank 8 --lora_alpha 32`** | Preserves the canonical $\alpha / r = 4$ scaling ratio for capacity and stability | Inflating `alpha` amplifies the effective learning rate into loss oscillation; setting `alpha` too low slows domain acoustic adaptation |
| **`--num_generations 8` (`G`)** | Samples $G$ online candidates per prompt to estimate group baseline mean and std | Small $G$ (e.g., `2`) injects noisy advantage estimates; excessive $G$ multiplies long-completion activations into OOM |
| **`--beta 0.0` / `use_kl_in_reward=False`** | Modern GRPO/GSPO/DAPO relies on ratio clipping and frees reference-model VRAM | Heavy KL penalties constrain acoustic CoT exploration while keeping an extra full reference model resident in VRAM |
| **`--moe_aux_loss_coeff 1e-3`** | Forces sparse MoE routers to spread audio tokens across experts evenly | Disabling load balancing collapses audio tokens onto hot experts, triggering per-GPU memory spikes and divergence |
| **`VIDEO_MAX_PIXELS` / `FPS_MAX_FRAMES`** | Enforces hard caps on high-resolution long video clips in four-modal batches | Uncapped outlier videos spike attention activation memory mid-run and crash jobs with sporadic OOMs |

---

## 2. Core Upstream Source Anatomy & Training Recipes for `modelscope/ms-swift` (`[A-Source Verified]`)

Every file path, class name, environment variable, and CLI flag below is verified line by line against upstream [`modelscope/ms-swift`](https://github.com/modelscope/ms-swift) (Apache-2.0; line numbers match our local audited snapshot). Audio and omni families register uniformly under `swift/model/models/` and `swift/template/templates/` for `swift sft`, `megatron sft`, and `swift rlhf` (the full 8-family registry is postponed to §5.1 as a lookup table).

### 2.1 Reward Routing & Group Advantage Anatomy in `grpo_algorithm.py` (`[A-Source Verified]`)

Alongside `swift/model/models/qwen.py` (dissected in §2.4), the most important upstream file for audio RL is `swift/rl_core/grpo_algorithm.py`. It dispatches each batch of online `GRPOSample` completions to synchronous rule verifiers, async coroutines, or neural reward models, builds the `[N, n_funcs]` matrix, and computes group-relative advantages (matching Layer-1 [`ch10/core/grpo_dpo_diffro_toy.py`](../../ch10/core/grpo_dpo_diffro_toy.py)):

```python
# Source anatomy: ms-swift/swift/rl_core/grpo_algorithm.py (compute_rewards_per_func & group advantage)
# Layer-1 pure-NumPy twin: ch10/core/grpo_dpo_diffro_toy.py
def grpo_advantage_anatomy(samples, reward_funcs, reward_weights, group_size: int):
    # 1) Assemble reward matrix: N = B * G candidate completions, each func returns length-N vector
    n_samples = len(samples)
    rewards_per_func = torch.zeros((n_samples, len(reward_funcs)))  # [N, n_funcs]
    for col, fn in enumerate(reward_funcs):
        rewards_per_func[:, col] = torch.tensor(fn(samples))        # supports rules, async, or RM plugins

    # 2) Weighted sum per completion, reshaped into prompt groups [B, G]
    total_rewards = (rewards_per_func * reward_weights).sum(dim=-1).view(-1, group_size)

    # 3) Group-normalized advantage: the exact mathematical origin of "zero-variance collapse"!
    #    When all G completions pass or fail together, std == 0 -> advantages == 0 -> policy gradient vanishes
    mean_r = total_rewards.mean(dim=1, keepdim=True)                # [B, 1]
    std_r = total_rewards.std(dim=1, keepdim=True)                  # [B, 1]
    advantages = (total_rewards - mean_r) / (std_r + 1e-4)          # Dr. GRPO removes division by std_r
    return advantages.view(-1)                                      # [N]
```

Reading those 15 lines immediately reveals why §2.6 introduces **DAPO** (dynamically filtering `std == 0` all-pass/all-fail groups) and **Dr. GRPO** (removing the `std_r` denominator bias).

### 2.2 Modern Single-GPU Audio / Omni LoRA Fine-Tuning Recipes (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

After passing the 3-clip sanity check in §1.1, launch full single-GPU fine-tuning in **Env A (`transformers>=4.50`)** on Apache-2.0 checkpoints. Use **`Qwen3-ASR-1.7B`** (1×16–24 GiB) for domain ASR and hotword adaptation, or **`Qwen2.5-Omni-7B` Thinker** with `ENABLE_AUDIO_OUTPUT=0` (1×24–48 GiB) for multimodal audio instruction tuning:

```bash
# Option 1: Qwen3-ASR-1.7B single-GPU domain ASR LoRA (1 * 16-24 GiB)
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model Qwen/Qwen3-ASR-1.7B \
    --dataset 'speech_asr/speech_asr_aishell1_trainsets:validation#20000' \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --tuner_type lora --torch_dtype bfloat16 \
    --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --num_train_epochs 1 --per_device_train_batch_size 2 --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 --warmup_ratio 0.05 --max_length 2048 \
    --output_dir output/qwen3_asr_lora

# Option 2: Qwen2.5-Omni-7B Thinker single-GPU audio/omni LoRA (1 * 24-48 GiB)
# Mix 5,000 pure-text replay examples (rho_txt ~ 0.33) to prevent speech-tax forgetting
# Freeze vision tower and aligner to focus adaptation on multimodal instruction following
# Check arguments: --model, --dataset × 2 inputs, --freeze_vit, --freeze_aligner, --output_dir
CUDA_VISIBLE_DEVICES=0 \
ENABLE_AUDIO_OUTPUT=0 \
swift sft \
    --model Qwen/Qwen2.5-Omni-7B \
    --dataset 'speech_asr/speech_asr_aishell1_trainsets:validation#10000' \
              'AI-ModelScope/alpaca-gpt4-data-zh#5000' \
    --tuner_type lora --torch_dtype bfloat16 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
    --learning_rate 1e-4 --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true --max_length 2048 \
    --output_dir output/qwen25_omni_thinker_1gpu_lora
```

> **Legacy `Qwen2-Audio-7B-Instruct` Compatibility Note**: To reproduce `examples/train/multimodal/audio.sh`, activate **Env A-Legacy (`transformers==4.48.*`)**, set `--model Qwen/Qwen2-Audio-7B-Instruct`, and drop `ENABLE_AUDIO_OUTPUT=0` so it never clashes with the `transformers>=4.50` primary environment.

Custom audio SFT datasets follow JSONL format with `<audio>` placeholders inside message strings and ordered absolute file paths in the sibling `audios` array. To adapt to a new acoustic domain while preserving general text reasoning, set `freeze_aligner` to `false` and retain 30%–50% pure-text instruction replay samples:

```json
{"messages": [{"role": "user", "content": "<audio>Transcribe this utterance and classify the speaker's emotion."}, {"role": "assistant", "content": "Transcript: The flight has been delayed by two more hours.\nEmotion: angry"}], "audios": ["/data/wavs/clip_001.wav"]}
```

### 2.3 Four-Modal Omni DeepSpeed ZeRO-2 Joint SFT Recipe (`[A-Source Verified]`)

When a single batch mixes text, image, audio, and video samples, video frame counts and resolution caps dominate peak activation memory. The verified 4×35 GiB script `examples/train/multimodal/omni/sft.sh` caps `VIDEO_MAX_PIXELS`, `FPS_MAX_FRAMES`, and `MAX_PIXELS` via environment variables and trains all four modalities under `--deepspeed zero2`:

```bash
# Source path: ms-swift/examples/train/multimodal/omni/sft.sh (4 * 35 GiB)
nproc_per_node=4

# [1] Vision/video memory caps & distributed env (switching to ZeRO-3 requires ENABLE_AUDIO_OUTPUT=0; see §2.4)
# [2] Balanced four-modal mix: text + OCR images + ASR audio + video chat
# [3] LoRA hyperparameters and vision/aligner freeze policy
# [4] Effective global batch size = 1 * 4 * (16 / 4) = 16
# [5] Evaluation, checkpoint retention, and ZeRO-2 scheduling
# Check arguments: --dataset, --gradient_accumulation_steps, --deepspeed zero2, --output_dir
CUDA_VISIBLE_DEVICES=0,1,2,3 \
ENABLE_AUDIO_OUTPUT=1 \
NPROC_PER_NODE=$nproc_per_node \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=12 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen2.5-Omni-7B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#2000' \
              'AI-ModelScope/LaTeX_OCR:human_handwrite#2000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#2000' \
              'swift/VideoChatGPT:all#2000' \
    --load_from_cache_file true --split_dataset_ratio 0.01 \
    --tuner_type lora --torch_dtype bfloat16 \
    --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true \
    --num_train_epochs 1 --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps $(expr 16 / $nproc_per_node) \
    --learning_rate 1e-4 --warmup_ratio 0.05 --max_length 2048 \
    --eval_steps 50 --save_steps 50 --save_total_limit 2 --logging_steps 5 \
    --dataloader_num_workers 4 --deepspeed zero2 \
    --output_dir output/qwen25_omni_4mod
```

Two companion scripts in the same repository are directly reusable: `examples/train/packing/qwen2_5_omni.sh` enables sequence packing to eliminate padding waste on short multimodal clips, and `examples/export/quantize/omni/gptq.sh` exports GPTQ-quantized Thinker backbones post-SFT without degrading the acoustic front-end or vocoder.

### 2.4 Line-by-Line Mechanics of the DeepSpeed ZeRO-3 `ENABLE_AUDIO_OUTPUT=0` Trap (`[A-Source Verified]`)

Both `examples/train/multimodal/omni/sft.sh` (line 5) and `docs/source/Instruction/Command-line-parameters.md` (line 890) warn that **training Qwen2.5-Omni or Qwen3-Omni under DeepSpeed ZeRO-3 requires `ENABLE_AUDIO_OUTPUT=0` (or `False`)**. Omitting this flag causes deadlocks, gradient-sync timeouts, or `AssertionError` crashes on multi-GPU runs.

Tracing `swift/model/models/qwen.py` and `swift/model/utils.py` exposes the exact failure chain:

1. **Talker instantiated at config load (`qwen.py` L1654–L1660 and L1861–L1867)**: Both `Qwen2_5OmniLoader.get_config()` and `Qwen3OmniLoader.get_config()` read `get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)`. If unset, the checkpoint's default `enable_audio_output = True` persists, causing `from_pretrained()` to instantiate `model.thinker`, `model.talker`, and `model.token2wav` inside the module tree.
2. **Forward pass hijacked to Thinker (`qwen.py` L1667, L1876 and `use_submodel_func`)**: Immediately after loading, both loaders invoke `use_submodel_func(base_model, 'thinker')` from `swift/model/utils.py`, redirecting top-level `forward`, `generate`, `get_input_embeddings`, and `gradient_checkpointing_enable` straight to `base_model.thinker`. Consequently, SFT steps traverse only `thinker` and its towers, leaving `talker` and `token2wav` completely untouched.
3. **Silent tolerance under ZeRO-2 vs. sharding hook deadlock under ZeRO-3**: Under **DeepSpeed ZeRO-2**, parameters are not sharded across ranks, so unused `talker` weights merely waste static VRAM without blocking gradient reduction. Under **DeepSpeed ZeRO-3**, initialization installs parameter-sharding and forward/backward `all-gather` lifecycle hooks on every registered submodule. Because `talker` is sharded yet permanently bypassed by `use_submodel_func`, parameter gather counts, mixed-precision checkpoint saves, and cross-rank barriers desynchronize and deadlock while wasting sharded VRAM.

```python
# Verified snippet: ms-swift/swift/model/models/qwen.py (L1861-L1881, Qwen3OmniLoader)
def get_config(self, model_dir: str):
    self._check_qwen_omni_utils()
    config = super().get_config(model_dir)
    enable_audio_output = get_env_args('ENABLE_AUDIO_OUTPUT', bool, None)
    if enable_audio_output is not None:
        config.enable_audio_output = enable_audio_output
    return config

def get_model(self, model_dir: str, config, processor, model_kwargs):
    ...
    model = super().get_model(model_dir, config, processor, model_kwargs)
    _compat_qwen3_omni_mixed_data(model.thinker, processor)
    base_model = model.model if 'AWQ' in model.__class__.__name__ else model
    use_submodel_func(base_model, 'thinker')  # Top-level forward routes exclusively to thinker
    patch_get_input_embeddings(base_model.thinker.visual, 'patch_embed')
    patch_get_input_embeddings(base_model.thinker.audio_tower, 'conv_out')
    return model
```

**Workarounds & Weight Re-Assembly**:

- **Training Thinker with ZeRO-3 or Megatron-Core**: Always prepend `ENABLE_AUDIO_OUTPUT=0` so `from_pretrained()` skips loading `talker` and `token2wav` entirely. At inference time, restore speech generation by attaching the trained LoRA adapter to the full base checkpoint containing Talker, or overwrite the Thinker shard inside the full directory with merged weights.
- **When end-to-end Talker fine-tuning is genuinely required**: Never enable ZeRO-3 along the `use_submodel_func(base_model, 'thinker')` path. Use a decoupled two-stage curriculum—train Thinker first, freeze it, then align Talker speech tokens with a dedicated script (see `Gander`'s Stage 1 / Stage 2 split in Handbook 04).

### 2.5 Three Parallelism Recipes for Qwen3-Omni-30B-A3B MoE (`[A-Source Verified]`)

For sparse MoE omni models like `Qwen3-Omni-30B-A3B-Instruct` (30.5B Thinker / ~35.3B full bundle, 3.3B active parameters), `ms-swift` offers a three-tier escalation ladder from Transformers to Megatron-Core, plus Ascend NPU scripts under `examples/ascend/train/qwen3_omni/`:

- **Tier 1 (Transformers + Packing, 2×48 GiB)**: `examples/models/qwen3_omni/transformers.sh` sets `--packing true --attn_impl flash_attn --gradient_checkpointing true` for rapid small-scale instruction checks.
- **Tier 2 (Transformers + ZeRO-3 + Grouped MM, 2×60 GiB)**: `examples/models/qwen3_omni/zero3.sh` adds `--experts_impl grouped_mm --padding_free true --deepspeed zero3`, fusing sparse expert GEMMs into one grouped kernel (always pass `ENABLE_AUDIO_OUTPUT=0` in production launches).
- **Tier 3 (Megatron-Core Expert Parallelism `EP=2`, 2×50 GiB)**: `examples/megatron/multimodal/omni/moe.sh` delivers the highest long-sequence throughput:

```bash
# Source path: ms-swift/examples/megatron/multimodal/omni/moe.sh (2 * 50 GiB)
# [1] Allocator fragmentation guard, skip Talker, and cap vision tokens
# [2] Multimodal datasets and LoRA freeze policy
# [3] Four core Megatron MoE speed & load-balancing flags
# [4] Full-layer activation recompute & fused cross-entropy to cap logit VRAM spikes
# Check arguments: --dataset, --expert_model_parallel_size 2, --recompute_method, --output_dir
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
ENABLE_AUDIO_OUTPUT=0 \
NPROC_PER_NODE=2 \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=12 \
CUDA_VISIBLE_DEVICES=0,1 \
megatron sft \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --save_safetensors true --merge_lora false \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#10000' \
              'AI-ModelScope/LaTeX_OCR:human_handwrite#5000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#5000' \
    --load_from_cache_file true --split_dataset_ratio 0.01 \
    --tuner_type lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --freeze_llm false --freeze_vit true --freeze_aligner true \
    --sequence_parallel true --packing true \
    --expert_model_parallel_size 2 \
    --moe_permute_fusion true \
    --moe_grouped_gemm true \
    --moe_shared_expert_overlap true \
    --moe_aux_loss_coeff 1e-3 \
    --micro_batch_size 1 --global_batch_size 4 \
    --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 \
    --finetune true --cross_entropy_loss_fusion true \
    --lr 1e-4 --lr_warmup_fraction 0.05 --min_lr 1e-5 --num_train_epochs 1 \
    --eval_steps 100 --save_steps 100 --max_length 4096 \
    --dataloader_num_workers 8 --dataset_num_proc 8 \
    --output_dir megatron_output/Qwen3-Omni-30B-A3B-Instruct
```

Four switches govern MoE stability and speed: `--moe_permute_fusion true` and `--moe_grouped_gemm true` fuse routing with grouped GEMMs, while `--moe_shared_expert_overlap true` hides cross-GPU traffic behind compute. Add `--moe_aux_loss_coeff 1e-3` to prevent audio-token expert collapse, and enable `--cross_entropy_loss_fusion true` to avoid large-vocabulary logit memory spikes.

When scaling this recipe across nodes, satisfy Megatron-Core's `WORLD_SIZE == DP * PP * TP` and `EP` divisibility constraints strictly. Note also that `--sequence_parallel true` requires `TP > 1` (it is a no-op or rejected at `TP=1`), and audio or AV sequences longer than 8k tokens require `--context_parallel_size` to stay within activation VRAM limits.

### 2.6 Omni GRPO, GSPO, DAPO/SAPO/CISPO & 2026 Post-RLVR Recipes (`[A-Source Verified]` / `[B-Official Docs & Paper]`)

Auditing `swift/rl_core/grpo_algorithm.py`, `swift/rlhf_trainers/grpo_trainer.py`, `swift/megatron/trainers/grpo_trainer.py`, and `swift/ray/megatron/grpo_trainer.py` confirms online RL scaling from single-node HF to Megatron and Ray clusters, covering **GRPO**, **GSPO**, **DAPO**, **Dr. GRPO**, **SAPO**, **CISPO**, **RLOO**, and **REINFORCE++**.

#### Recipe A: Qwen2.5-Omni-7B Multimodal GRPO (4×50 GiB, ZeRO-2)

```bash
# Source path: ms-swift/examples/train/grpo/qwen2_5_omni/grpo.sh (4 * 50 GiB)
# [1] External reward plugins and weights (accuracy 1.0 + format check 0.5)
# [2] LoRA adapter and conservative RL learning rate (~1/10 of SFT LR)
# [3] Group rollout sampling: G=8 completions per prompt at temperature 1.0
# Check arguments: --reward_funcs, --external_plugins, --num_generations 8, --output_dir
MAX_PIXELS=1003520 NPROC_PER_NODE=4 ENABLE_AUDIO_OUTPUT=1 CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift rlhf \
    --rlhf_type grpo --model Qwen/Qwen2.5-Omni-7B \
    --reward_funcs external_r1v_acc format --reward_weights 1 0.5 \
    --external_plugins examples/train/grpo/plugin/plugin.py \
    --dataset lmms-lab/multimodal-open-r1-8k-verified#1000 --load_from_cache_file true \
    --tuner_type lora --lora_rank 8 --lora_alpha 32 --target_modules all-linear \
    --torch_dtype bfloat16 --learning_rate 1e-5 --num_train_epochs 1 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 2 --gradient_accumulation_steps 1 \
    --max_length 8192 --max_completion_length 2048 \
    --num_generations 8 --temperature 1.0 --top_p 0.99 --top_k 50 \
    --system 'examples/train/grpo/prompt.txt' \
    --deepspeed zero2 --log_completions true --output_dir output/qwen25_omni_grpo
```

> **Batch Divisibility & Talker VRAM Traps**: In GRPO, `NPROC_PER_NODE * per_device_train_batch_size` must be divisible by `--num_generations 8`—here `4 * 2 = 8` processes just one unique prompt per step, so lowering `NPROC_PER_NODE` to `1` or `2` without raising per-device batch size or gradient accumulation crashes training. Also, leaving `ENABLE_AUDIO_OUTPUT=1` during text-output GRPO wastes ~4–6 GiB of Talker VRAM per GPU under ZeRO-2; set it to `0` unless scoring spoken Talker waveforms.

#### Recipe B: GRPO Family Evolution & Policy Switch Map (`[A-Source Verified]` / `[B-Official Docs & Paper]`)

Seeing six RL acronyms in a row can intimidate beginners, yet every variant patches **one specific piece** of standard GRPO in response to **three concrete audio/MoE failure symptoms**:

1. **Symptom 1 (MoE routing jitter explodes token-level IS ratio products)**: Subtle expert switches compound across long completions → use **GSPO** (sequence geometric-mean ratio) or **SAPO** (smooth soft gating); see [`fig151`](../../../../figures_en/fig151_concept_grpo_vs_gspo_moe_routing.png) and [`fig158`](../../../../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png).
2. **Symptom 2 (All-pass/all-fail groups have $\sigma_r = 0$ plus long-reply bias)**: Constant group rewards zero out policy gradients and inflate verbose replies → use **DAPO** (dynamic group filtering + Clip-Higher + `token-mean` loss); see [`fig56`](../../../../figures_en/fig56_ch11_grpo_zero_variance_collapse.png) and [`fig158`](../../../../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png).
3. **Symptom 3 (Length/std divisor biases dilute hard items; hard clips kill rare tokens)**: Denominator scaling skews difficulty weights → use **Dr. GRPO** (removes length and std biases) or **CISPO** (clips IS weights directly); see [`fig158`](../../../../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png) and preference baselines in [`fig157`](../../../../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png).

The table below maps each variant to its exact flags across `ms-swift`, `verl`, and `TRL` (taxonomy in [`fig123`](../../../../figures_en/fig123_concept_audio_rl_taxonomy.png); full derivations live in [Chapter 13](../../../../chapters_en/13_audio-reinforcement-learning.md) `§13.2` and [Appendix C](../../../../chapters_en/23_appendix-advanced-math.md) `§23.1`):

| Algorithm & Reference | Core Algorithmic Fix | Key Flags (`ms-swift` / `verl` / `TRL`) | Best Audio / Omni Use Case |
| :--- | :--- | :--- | :--- |
| **GSPO**<br>`arXiv:2507.18071` | Sequence-level geometric-mean IS ratio $s_j(\theta)$ + tight asymmetric clip | `--importance_sampling_level sequence --epsilon 3e-4 --epsilon_high 4e-4 --beta 0.0 --steps_per_generation 32` | 30B+ MoE long-CoT RL where token-level ratios explode |
| **DAPO**<br>`arXiv:2503.14476` | **Clip-Higher** + **Dynamic Sampling** (drops all-pass/all-fail groups) + **Token-Level Loss** + overlong shaping | `verl`: `algorithm.filter_groups.enable=True`, `clip_ratio_high=0.28`, `loss_agg_mode=token-mean` | Cures GRPO zero-variance collapse and long AV completion bias |
| **Dr. GRPO**<br>`arXiv:2503.20783` | Removes length-normalization and group-std division biases from R1-Zero GRPO | `TRL` `GRPOConfig(loss_type="dr_grpo", scale_rewards=False)` | Mixed short perception and long reasoning audio batches |
| **SAPO**<br>`arXiv:2511.20347` | Replaces hard clipping with temperature-controlled smooth soft gating | `ms-swift` `--loss_type sapo` (paired with colocated vLLM `sleep_level=1`) | Smooth, low-variance policy updates on sparse MoE backbones |
| **CISPO**<br>`arXiv:2506.13585` | Clips IS weights directly instead of objective ratios so rare reflection tokens keep gradients | Custom or `verl` IS-weight clip hook preserving low-probability tokens | Multi-step acoustic reasoning and complex tool-call recovery |

> **Why Is GSPO's Clip 500× Tighter Than PPO/DAPO?** GSPO clips the length-normalized sequence geometric mean $s_j(\theta) = \exp(\frac{1}{|y_j|}\sum_t \log r_{j,t})$, so a `3e-4` per-token mean log-ratio shift already equals an $\approx 1.35\times$ sequence-level probability shift across a 1,000-token CoT. Reusing PPO's `0.2` threshold effectively disables clipping and collapses sparse MoE updates.

#### Recipe C: Continuous Flow-Matching RL, Few-Step Distillation & 2026 Post-RLVR Shift (`[B-Official Docs & Paper]`)

Beyond discrete autoregressive tokens, three 2025–2026 post-training tracks reshape audio alignment (full theory in Chapters 12–13 `§13.2–13.3`):

- **Audio-Native Continuous Flow-Matching & Diffusion RL (`FlowTTS-GRPO` `arXiv:2606.23190`, Interspeech 2026 / `DiffusionNFT` `arXiv:2509.16117`, ICLR 2026 Oral)**: `FlowTTS-GRPO` rewrites deterministic flow-matching ODEs as marginally equivalent reverse SDEs with Gaussian exploration noise so exact step log-likelihoods drive external non-differentiable WER / `SIM-o` group advantages; `DiffusionNFT` skips reverse-SDE noise altogether and performs implicit positive-pull / negative-push fine-tuning directly on the forward velocity-matching objective, preserving crisp high-frequency fricatives and few-step distillation compatibility.
- **Cross-Modal Visual Pioneers & Early Speech Precursor (`Flow-GRPO` `arXiv:2505.05470` / `DanceGRPO` `arXiv:2505.07818` / `F5R-TTS` `arXiv:2504.02407`)**: `Flow-GRPO` and `DanceGRPO` pioneered the ODE→SDE policy-gradient bridge in image/video generation while `F5R-TTS` explored early RL alignment on Rectified Flow TTS; production audio stacks should favor the audio-native routes above with acoustic guardrails.
- **Few-Step Distillation + Metric RL (`DMOSpeech` `arXiv:2410.11097` / `DMOSpeech 2` `arXiv:2507.14988`)**: Combines `DMD2` distribution-matching distillation with Direct Metric Optimization and GRPO duration control, surpassing multi-step diffusion TTS teachers in 2–4 steps.
- **Post-RLVR Critique & Rubric Generative-RM Audio RLHF**: `Omni-R1` (`arXiv:2505.09439`) showed text-only GRPO yields large audio benchmark gains, exposing text-shortcut hacking. **`Step-Audio-R1.5`** (`arXiv:2604.25719`, 32B closed weights; distinct from dual-brain `Step-Audio-R1.1`) diagnoses the **"Verifiable Reward Trap"** where pure RLVR flattens prosody and empathy, pivoting to **Rubric Generative-RM Audio RLHF** (`77.97` 8-bench avg, `Big Bench Audio 98.30`, `MMSU 79.03`, `MMAU 77.90`, `Audio MC 41.15`). Companion **`StepAudio 2.5`** (`arXiv:2605.23463`) pairs task-tailored RLHF with verifiable ASR MTP, while **`Qwen3.5-Omni`** (`arXiv:2604.15804`) adds **ARIA** adaptive-rate interleaved alignment for streaming speech generation.

---

## 3. Distributed Multimodal RL: `verl` & `verl-omni` Recipes (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

At 30B+ MoE scale or multi-node AV rollout lengths, generation often consumes over 70% of wall-clock time. ByteDance's `verl-project/verl` (formerly `volcengine/verl`, Apache-2.0) and its official omni extension `verl-project/verl-omni` (Apache-2.0) decouple FSDP/Megatron training from asynchronous `vllm-omni` rollouts via HybridFlow.

### 3.1 Driving Qwen3-Omni Thinker GRPO/GSPO with `verl-omni` (`[C-Isolated GPU Recipe]`)

Always export `VERL_USE_EXTERNAL_MODULES=verl_omni` before launch so the multimodal data collator and `vllm_omni` rollout backend register properly. The repo ships preset `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh`; a minimal annotated launch looks like this:

```bash
export VERL_USE_EXTERNAL_MODULES=verl_omni

# [1] Audio-visual multimodal Parquet train and validation shards
# [2] FSDP-sharded actor paired with 2-GPU TP=2 async vllm_omni rollouts
# [3] Policy estimator without KL reward penalty (frees reference VRAM & aids exploration)
# Check arguments: data.train_files, data.val_files, algorithm.adv_estimator, trainer.default_local_dir
python3 -m verl_omni.trainer.main_omni \
  --config-name=omni_trainer \
  data.train_files="$HOME/data/avqa_r1/train.parquet" \
  data.val_files="$HOME/data/avqa_r1/test.parquet" \
  actor_rollout_ref.model.path="Qwen/Qwen3-Omni-30B-A3B-Instruct" \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.rollout.name=vllm_omni \
  actor_rollout_ref.rollout.tensor_parallel_size=2 \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  reward.reward_manager.source=register \
  reward.reward_manager.name=naive \
  trainer.total_training_steps=100 \
  trainer.default_local_dir="./checkpoints/qwen3_omni_rlvr"
```

### 3.2 Hybrid RLVR + Generative Rubric RLHF Reward Plugins (`[B-Official Docs & Paper]`)

As [Chapter 13](../../../../chapters_en/13_audio-reinforcement-learning.md) shows (building on [Chapter 7](../../../../chapters_en/07_audio-understanding-reasoning.md) acoustic reasoning baselines), relying solely on coarse rule-based rewards can lead to inverted scaling (`Step-Audio-R1` `arXiv:2511.15848`) and the Verifiable Reward Trap (`Step-Audio-R1.5` `arXiv:2604.25719`). Visual summaries of the audio-RL taxonomy, preference duration bias, RL gating, and DuplexPO/MGRD critical windows appear in [`fig123`](../../../../figures_en/fig123_concept_audio_rl_taxonomy.png), [`fig124`](../../../../figures_en/fig124_concept_duplexpo_mgrd_windows.png), [`fig157`](../../../../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png), and [`fig158`](../../../../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png). Combine verifiable rules, generative rubric judges, and differentiable acoustic rewards (`DiffRO`) in `ms-swift` `--external_plugins` or `verl-omni` `reward_manager`:

| Task Family | Primary Verifiable Accuracy Reward $R_{\mathrm{acc}}$ | Auxiliary Format / Rubric Generative Judge | Anti-Hacking Safeguards |
| :--- | :--- | :--- | :--- |
| **ASR / Code-Switched Transcription** | $\max(0, 1 - \mathrm{WER}(y, y^*))$ or $\mathbb{I}[\mathrm{WER} < \tau]$ | Script-consistency penalty + `StepAudio 2.5` verifiable MTP check | Freeze one text normalizer so punctuation noise never injects fake gradients |
| **Sound Event Detection (SED)** | Temporal IoU $\mathrm{tIoU}([t_s, t_e], [t_s^*, t_e^*])$ | Event-set F1 + strict JSON timestamp schema check | Millisecond boundaries cannot be guessed from text priors, forcing acoustic grounding |
| **Audio Reasoning & Open Dialogue** | Exact MCQ match + **Rubric Generative RM** (prosody/empathy/coherence) | `<think>...</think><answer>...</answer>` + length penalty | Balances analytical correctness with natural speech, avoiding robotic answers |
| **Zero-Shot Expressive TTS** | Frozen ASR WER + WavLM `SIM-o` + UTMOS / SER | Non-verbal vocalization `NV-CER` & duration outlier penalty | Use differentiable `DiffRO` for discrete tokens; pair continuous flow models with audio-native `FlowTTS-GRPO`, `DiffusionNFT`, or `DMOSpeech 2` |
| **Full-Duplex Turn Control (DuplexPO)** | Factorized conversational reward `FCDR` over dynamic critical windows | Decouple "when to speak/yield" from "what to say" reward axes | Prevents degenerate always-silent policies or aggressive interruptive policies |

The plugin skeleton below runs in pure Python with zero GPU (including a `__main__` self-test):

```python
# Minimal temporal grounding + format RLVR plugin skeleton (ms-swift / verl-omni compatible, CPU-runnable)
import re


def compute_tiou(pred_span: tuple[float, float], gold_span: tuple[float, float]) -> float:
    ps, pe = pred_span
    gs, ge = gold_span
    if pe <= ps or ge <= gs:
        return 0.0  # Reject inverted spans like [2.8, 1.2] instead of silently flipping them to score 1.0
    inter = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return inter / union if union > 1e-6 else 0.0


def audio_temporal_rlvr_reward(completion: str, gold_span: tuple[float, float]) -> float:
    fmt_ok = bool(re.fullmatch(r"\s*<think>.*?</think>\s*<answer>.*?</answer>\s*", completion, re.S))
    ans_match = re.search(r"<answer>\s*\[(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\]\s*</answer>", completion)
    tiou = compute_tiou((float(ans_match.group(1)), float(ans_match.group(2))), gold_span) if ans_match else 0.0
    # Demo gates on character length; production multilingual plugins should gate on tokenizer token count (chars penalize English ~3x earlier per token than Chinese)
    think_match = re.search(r"<think>(.*?)</think>", completion, re.S)
    len_pen = 0.1 if (think_match and len(think_match.group(1)) > 1600) else 0.0
    return 1.0 * tiou + 0.2 * float(fmt_ok) - len_pen


if __name__ == "__main__":
    gold = (1.20, 2.80)
    good = "<think>Sharp high-frequency bark burst begins near 1.2s.</think><answer>[1.25, 2.75]</answer>"
    bad_long = "<think>" + "guess " * 320 + "</think><answer>[0.0, 4.0]</answer>"
    print(f"good={audio_temporal_rlvr_reward(good, gold):.3f} | bad_long={audio_temporal_rlvr_reward(bad_long, gold):.3f}")
```

---

## 4. Large-Scale Audio Data Engineering: `Emilia-Pipe`, `Lhotse` & `varlen` Packing (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Speech LM scaling laws (`arXiv:2404.00685`, Cuervo & Marxer) show textless SLMs scale up to three orders of magnitude slower than text LLMs, motivating text-LLM initialization (`TWIST` `2305.13009`, `AudioPaLM` `2306.12925`). See [Chapter 11](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md) for scaling-law bit penalties ([`fig155`](../../../../figures_en/fig155_ch09_scaling_laws_bit_penalty.png)), LSH dedup and synthetic collapse ([`fig156`](../../../../figures_en/fig156_ch09_lsh_scurve_synthetic_collapse.png)), the Emilia curation funnel ([`fig54`](../../../../figures_en/fig54_ch11_emilia_data_funnel.png)), and the five-stage training roadmap ([`fig122`](../../../../figures_en/fig122_concept_five_stage_training.png)); this section gives runnable CLI and loader recipes.

### 4.1 `Emilia-Pipe` CLI Recipe & Commercial-Clean `Emilia-YODAS` Isolation (`[C-Isolated GPU Recipe]`)

Amphion's `Emilia-Pipe` (`arXiv:2407.05361`, `open-mmlab/Amphion/tree/main/preprocessors/Emilia`, 24 kHz cleaning) and long-dialogue `Emilia2` (`arXiv:2611.13614`, 229k h, dropping `<24 kHz` sources and standardizing on **44.1 kHz mono float32**) define wild-audio curation. Enforce the license boundary strictly: original `Emilia` (101k h) and `Emilia2` are **CC-BY-NC-4.0**, whereas isolated **`Emilia-YODAS` (`arXiv:2501.15907`, 114k+ h) is CC-BY-4.0**:

```bash
# Recipe 1: Run Emilia-Pipe on owned licensed or CC0/CC-BY raw audio (MIT toolchain)
git clone https://github.com/open-mmlab/Amphion.git ~/src/Amphion
cd ~/src/Amphion/preprocessors/Emilia
# Key config.json gates: sample_rate=24000, min_dur=3.0, max_dur=30.0, dnsmos_ovrl>=3.0
python main.py \
  --config_path config.json \
  --batch_size 16 \
  --compute_type float16 \
  --whisper_arch medium \
  --threads 8

# Recipe 2: Load ONLY CC-BY-4.0 Emilia-YODAS for commercial runs (exclude NC Emilia split)
python3 -c '
from datasets import load_dataset
ds = load_dataset(
    "amphion/Emilia-Dataset",
    data_files={"train": "Emilia-YODAS/EN/*.tar"},  # Strictly pin CC-BY-4.0 subfolder
    streaming=True,
)
print(next(iter(ds["train"])).keys())
'
```

### 4.2 `Lhotse` Dynamic Duration Bucketing, `WebDataset` Shards & `varlen` Packing (`[C-Isolated GPU Recipe]`)

First work through a **3-clip hand calculation** showing why fixed `batch_size` right-padding wastes compute. Suppose one 12.5 Hz batch holds clips of `3.2 s`, `4.0 s`, and `28.8 s` (`40`, `50`, and `360` audio tokens; `450` valid tokens total):

| Assembly Strategy | GPU Tensor Shape & Total Tokens | Wasted Pad Fraction | Cross-Sample Attention Isolation |
| :--- | :--- | :---: | :--- |
| **Classic Right-Padding** | Padded to max length `360`: shape `(3, 360)` = `1,080` tokens | **58.3%** (`630 / 1080` wasted) | 2D `attention_mask` hides trailing pads |
| **FlashAttention `varlen` Packing** | Concatenated 1D stream `(450,)` + `cu_seqlens = [0, 40, 90, 450]` | **0.0%** (zero waste) | Kernel enforces block-diagonal causal masks from `cu_seqlens` |

Production audio and omni data loaders combine three cooperating layers:

- **Sequential sharded storage (`WebDataset` / `Lhotse Shar`)**: Packs millions of short clips, transcripts, and speaker metadata into contiguous 256 MiB–1 GiB `.tar` shards streamed sequentially from object storage or local NVMe, eliminating random seek overhead.
- **Duration-aware dynamic bucketing (`Lhotse` `DynamicCutSampler`)**: Groups similar durations and bounds each batch by total seconds (`max_duration`, e.g., 180–300 s) instead of fixed `batch_size`, driving padding below 5% with stateful resumable distributed sharding.
- **Padding-free sequence packing (FlashAttention-2 `varlen` / `cu_seqlens`)**: During Stage 2 long-context multimodal pre-training (8k–32k tokens), concatenates independent audio+text samples end-to-end under block-diagonal causal masks (see [`fig148`](../../../../figures_en/fig148_concept_packing_block_diag_mask.png)) with zero cross-sample leakage or pad compute.

```python
# Isolated minimal recipe: Lhotse Shar + DynamicCutSampler + FlashAttention varlen boundaries
from lhotse import CutSet
from lhotse.dataset.sampling import DynamicCutSampler
import numpy as np


def build_lhotse_varlen_batch(shar_dir: str, max_duration: float = 180.0, token_hz: float = 12.5):
    cuts = CutSet.from_shar(in_dir=shar_dir, shuffle_shards=True)
    sampler = DynamicCutSampler(
        cuts,
        max_duration=max_duration,
        shuffle=True,
        drop_last=True,
    )
    first_batch = next(iter(sampler))
    # Pack variable-length audio streams into 1D unpadded layout with cu_seqlens for FlashAttention varlen
    seq_lens = [max(1, int(round(c.duration * token_hz))) for c in first_batch]
    cu_seqlens = np.zeros(len(seq_lens) + 1, dtype=np.int32)
    cu_seqlens[1:] = np.cumsum(seq_lens)
    max_seqlen = int(max(seq_lens))
    return len(first_batch), cu_seqlens, max_seqlen
```

> **Mandatory Per-Segment Position Reset**: Alongside `cu_seqlens`, packed FlashAttention-2 batches must reset `position_ids` (and 3D TMRoPE timestamps) back to `0` at every `cu_seqlens[k]` boundary; otherwise RoPE phases leak across unrelated packed audio clips.

---

## 5. Postponed Reference Catalog: `ms-swift` Registry, Nine Training Frameworks & Troubleshooting Matrix

Use these three lookup tables on demand to verify model type keys, compare license boundaries across nine training frameworks, and diagnose multi-GPU training failures.

### 5.1 Active Audio & Omni Model Family Registry in `ms-swift` (`[A-Source Verified]` / `[B-Official Docs & Paper]`)

Auditing `swift/model/models/` alongside 2025–2026 upstream ecosystems gives the active model matrix below, while collapsing legacy 2023–2024 checkpoints into a single compatibility row:

| No. | Model Type Key | Source File / Ecosystem | Loader / Template Summary | Supported Modalities & Checkpoints | Key Dependencies & License Notes |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `qwen3_5_omni` | `modelscope/ms-swift` & `vllm-omni` | 3:1 Gated DeltaNet hybrid MoE + **ARIA** alignment | 4-modal 256K long-context (`Qwen3.5-Omni`, `arXiv:2604.15804`) | **Plus/Flash/Light are closed APIs**; compatible open variants require `transformers>=4.50` and current `qwen-omni-utils` |
| 2 | `qwen3_omni_moe` | `swift/model/models/qwen.py` | `Qwen3OmniLoader` / `Qwen3OmniTemplate` | 4-modal MoE (30B-A3B Thinker / ~35.3B full bundle, Apache-2.0) | Requires `qwen-omni-utils>=0.0.9`; set `ENABLE_AUDIO_OUTPUT=0` under ZeRO-3 |
| 3 | `qwen3_asr` | `swift/model/models/qwen.py` | `Qwen3ASR` loader & template | Multilingual ASR & timestamps (0.6B / 1.7B, Apache-2.0) | 12.5 Hz AuT encoder; native `transformers>=4.50` single-GPU flagship |
| 4 | `qwen2_5_omni` | `swift/model/models/qwen.py` | `Qwen2_5OmniLoader` / `Qwen2_5OmniTemplate` | Text + image + audio + video (3B / 7B) | Requires `qwen-omni-utils` and `decord`; 7B is Apache-2.0, 3B weights are NC |
| 5 | `minicpmo` | `swift/model/models/minicpm.py` | MiniCPM-o series loader & template | On-device AV full-duplex (MiniCPM-o 2.6 / 4.5) | Distinguish half-duplex dialogue templates from 1 Hz unit-sliced templates |
| 6 | `step_audio` / `step_audio2_mini` | `swift/model/models/stepfun.py` | Step-Audio & Step-Audio 2 mini loaders | 8B native S2S dialogue and tool calling (Apache-2.0) | Lightweight native S2S baseline; note `Step-Audio-R1.5` (32B) weights are closed |
| 7 | `gemma4` / `voxtral` | Upstream `ms-swift` / `trl` + `mistral-common` | Native audio encoder + causal streaming adapters | `Gemma 4` (`2607.02770`); `Voxtral-Mini-4B-Realtime` (`2602.11298`) | **Only Gemma 4 `E2B/E4B/12B Unified` support native audio** (26B/31B lack audio); both Apache-2.0 |
| 8 | `qwen2_audio` | `swift/model/models/qwen.py` | `Qwen2AudioLoader` | Audio + text (Qwen2-Audio-7B-Instruct) | **Version isolation**: run strictly in Env A-Legacy (`transformers==4.48.*`) |
| — | *Legacy 2023–2024* | `qwen.py` / `llama.py` / `mllm.py` / `internlm.py` | `qwen_audio`, `llama3_1_omni`, `megrez_omni`, `xcomposer2_5_ol_audio` | Early fixed-30 s audio or tri-modal checkpoints | Retained for backward compatibility; `llama3_1_omni` carries NC/Llama terms; start new jobs on rows 2–7 |

### 5.2 Nine Open-Source Speech & Omni Training Frameworks Comparison (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Beyond `ms-swift` and `verl-omni`, open-source training spans full-stack speech suites (`ESPnet`, `WeNet`, `NeMo`), lightweight fine-tuning and codec stacks (`SLAM-LLM`, `Amphion`, `LLaMA-Factory`, `Unsloth`), and general post-training engines (**`TRL`**, **`OpenRLHF`**). Nine major frameworks are audited below against `SOURCES.lock.json` Cat 4 (16 locked repositories; edition dated `2026-12-25`):

| Framework & Official Repo | Core Scope & Representative Models | Data & Distributed Features | License & Commercial Compliance Alerts | Recommended Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **[huggingface/trl](https://github.com/huggingface/trl)** | Official HF post-training library (`SFTTrainer`, `DPOTrainer`, `GRPOTrainer` with multimodal audio processors) | Built-in `Dr. GRPO` / `DAPO` losses, PEFT LoRA, DeepSpeed, and vLLM rollout acceleration | Code Apache-2.0; inherits target model and dataset licenses | Fast audio SFT/DPO/GRPO prototyping with custom Python reward hooks |
| **[OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)** | Ray + vLLM + DeepSpeed distributed RLHF engine (including `OpenRLHF-M` multimodal pipelines) | Disaggregated or colocated Actor/Critic/RM/vLLM placement, Ring Attention, GRPO/RLOO/REINFORCE++ | Code Apache-2.0, commercial-friendly | 30B+ multi-node audio RLHF with generative rubric reward models |
| **[espnet/espnet](https://github.com/espnet/espnet)** | Academic all-in-one speech suite (ASR, TTS, ST, SE, Codec, **ESPnet-SpeechLM**) | Kaldi-style multi-stage recipes integrated with `Lhotse` and VERSA eval | Code Apache-2.0; corpus and checkpoint licenses vary widely per recipe | Reproducing speech papers, training codecs, and standardized academic baselines |
| **[X-LANCE/SLAM-LLM](https://github.com/X-LANCE/SLAM-LLM)** | Lightweight `Audio Encoder + Projector + LLM` research toolkit (SLAM-ASR / SLAM-Omni) | Modular PyTorch recipes for rapid Whisper/WavLM and projector swaps | Core MIT; **some third-party dataset sub-recipes carry GPL-3.0 notices** | Teaching labs and fast cross-modal projector ablations |
| **[open-mmlab/Amphion](https://github.com/open-mmlab/Amphion)** | Speech/music generation & data preprocessing stack (`DualCodec`, `MaskGCT`, `Vevo`, `Emilia-Pipe`) | Built-in wild-audio cleaning engine plus neural codecs and vocoders | Code MIT; **original Emilia & Emilia2 are CC-BY-NC-4.0; only `Emilia-YODAS` is CC-BY-4.0** | Custom codec R&D, singing conversion, and cleaning proprietary commercial audio |
| **[wenet-e2e/wenet](https://github.com/wenet-e2e/wenet)** | Industrial unified streaming/offline ASR (U2/U2++ DCT Conformer, OSUM multitask speech) | Native WebDataset sharded streaming + production ONNX/C++ export | Code Apache-2.0, commercial-friendly | Enterprise low-latency streaming ASR and custom Chinese/dialect speech models |
| **[NVIDIA/NeMo](https://github.com/NVIDIA/NeMo)** | Enterprise speech & multimodal suite (Parakeet-TDT, Canary, Streaming Sortformer) | Deep integration with `Lhotse` Shar, Megatron-Core, and FP8 training | Code Apache-2.0; **Parakeet v2/v3, Canary v2, Canary-Qwen-2.5B & Streaming Sortformer v2 are CC-BY-4.0 (v2.1 NVIDIA Open Model License, commercial OK); only offline Sortformer v1 & Canary v1 are NC** | Industrial ASR/diarization training feeding directly into TensorRT-LLM / Triton serving |
| **[hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)** | Low-barrier YAML-driven fine-tuning (Qwen2-Audio, Qwen2.5-Omni, MiniCPM-o) | Supports LoRA/QLoRA, DPO, PPO, DeepSpeed, and FSDP | Code Apache-2.0; inherits target model and dataset licenses | Teams standardized on YAML pipelines focusing on half-duplex multimodal SFT/DPO |
| **[unslothai/unsloth](https://github.com/unslothai/unsloth)** | Single-GPU memory-optimized LoRA/QLoRA/GRPO (Whisper, Orpheus/CSM TTS, Gemma 3n/4) | Custom Triton kernels delivering up to 2× speedup and 70% VRAM reduction | **Split license**: core `unsloth/*` is Apache-2.0, while **Studio UI & CLI are AGPL-3.0** | Single-GPU fine-tuning of discrete-token TTS and compact multimodal models; keep Studio UI out of proprietary stacks |

```python
# Minimal TRL Dr. GRPO + DAPO Clip-Higher snippet (Env A: pip install "trl[vllm]" peft)
from trl import GRPOConfig, GRPOTrainer

grpo_args = GRPOConfig(
    output_dir="output/audio_dr_grpo",
    loss_type="dr_grpo",        # Dr. GRPO (2503.20783) removes length & std biases
    scale_rewards=False,
    epsilon=0.2,
    epsilon_high=0.28,          # DAPO Clip-Higher (2503.14476) aids rare acoustic tokens
    num_generations=8,
    max_completion_length=1024,
    beta=0.0,
    bf16=True,
    use_vllm=True,
)
# trainer = GRPOTrainer(model=model, processing_class=processor,
#                       reward_funcs=[audio_temporal_rlvr_reward], args=grpo_args, train_dataset=ds)
```

```bash
# Minimal OpenRLHF Ray + vLLM distributed audio RLHF/GRPO launch (dedicated OpenRLHF env)
ray job submit --address="http://127.0.0.1:8265" -- \
  python3 -m openrlhf.cli.train_ppo_ray \
  --pretrain Qwen/Qwen2.5-Omni-7B \
  --advantage_estimator group_norm \
  --n_samples_per_prompt 8 --colocate_all_models --vllm_enable_sleep \
  --zero_stage 2 --bf16 --save_path ./checkpoints/openrlhf_audio_grpo
```

### 5.3 Anti-Forgetting Config Diffs & Multi-GPU Troubleshooting Matrix (`[C-Isolated GPU Recipe]`)

Theoretical analyses of the five anti-forgetting mechanisms (MoLoRA, SALMONN Activation Tuning, DiVA/DeSTA2.5 self-distillation, text replay, and Thinker–Talker decoupling) live in [Chapter 11](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md) `§11.5`, [Chapter 12](../../../../chapters_en/12_multimodal-sft-and-preference.md) `§12.1–12.2`, and [`fig166`](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png). The two tables below provide ready-to-apply CLI diffs and a multi-GPU diagnostic matrix:

| Engineering Goal | Mechanism & Reference | Direct Config Diff (`ms-swift` / `TRL` / `OpenRLHF`) |
| :--- | :--- | :--- |
| **Zero-forgetting lightweight adaptation** | MoLoRA (`2503.01743` / `2411.00774`) | `--tuner_type lora --freeze_llm true --freeze_vit true --freeze_aligner false` (or attach a dedicated `adapter_name="audio"`) |
| **Protect math & code during SFT/CPT** | Text replay (`2404.00685` / `2305.13009`) | Mix 30%–50% pure-text instruction shards in `--dataset` and enable `--packing true` to eliminate short-clip padding |
| **Recover reasoning after short-task SFT** | Activation Tuning (`2310.13289`) | Lower inference LoRA scaling `lora_alpha / lora_rank` to 0.5× to sample long replies, then fine-tune ~12 low-LR steps |
| **Shield semantics from speech gradients** | Thinker–Talker split (`Qwen3/3.5-Omni`) | Always prepend `ENABLE_AUDIO_OUTPUT=0` when training Thinker; align Talker in Stage 2 (`ARIA` or `Gander` 8:50 split) |
| **Escape the Verifiable Reward Trap** | Rubric Audio RLHF (`2604.25719` / `2605.23463`) | Combine rule accuracy with an external generative rubric RM (prosody/emotion/naturalness) in `--reward_funcs` |

| Symptom | Most Likely Root Cause | Diagnostic Action | Recommended Engineering Fix |
| :--- | :--- | :--- | :--- |
| **ZeRO-3 hangs at launch or fails during save** | `ENABLE_AUDIO_OUTPUT=0` omitted on Qwen-Omni; Talker sharded without forward pass | Check logs for `talker` instantiation and `use_submodel_func` routing | Prepend `ENABLE_AUDIO_OUTPUT=0`; alternatively fall back to ZeRO-2 or switch to Megatron `EP` |
| **Model import throws `transformers` attr errors** | `Qwen2-Audio` (`4.48.*`) mixed into a `Qwen3-ASR`/`Qwen3-Omni` (`>=4.50`) venv | Run `python -c "import transformers; print(transformers.__version__)"` | Split Env A (`>=4.50`) and Env A-Legacy (`4.48.*`) via `uv venv` per §1.2 |
| **Sporadic OOMs with sharp step-to-step VRAM spikes** | Uncapped long audio/high-FPS video clips or missing dynamic bucketing/packing | Log max audio seconds and vision tokens per batch | Cap `FPS_MAX_FRAMES` and `VIDEO_MAX_PIXELS`; enable `DynamicCutSampler` or `--packing true` |
| **MoE audio SFT or RL loss diverges suddenly** | Audio tokens collapse onto a few experts, or token-level IS ratio variance explodes | Monitor per-layer expert load entropy and `max_ratio` | Enable `--moe_aux_loss_coeff 1e-3`; switch RL to **GSPO**, **SAPO** (`2511.20347`), or **CISPO** (`2506.13585`) |
| **GRPO rewards plateau and gradients vanish** | All $G$ completions pass or fail together, yielding $\sigma_r = 0$ (zero-variance collapse) | Track `zero_std_ratio` per step | Enable **DAPO** (`2503.14476`) dynamic sampling and Clip-Higher, or add continuous partial rewards (`tIoU`, `1 - WER`) |
| **Longer audio CoT hurts accuracy or sounds robotic** | Inverted scaling (`2511.15848`) or Verifiable Reward Trap (`2604.25719`) | Audit `<think>` acoustic grounding and listen to prosodic fluency | Add **MGRD** grounded data plus length penalties, and incorporate Rubric Generative-RM Audio RLHF |
| **Fine-tuned model works well, fails commercial review** | Mix pulled in original `Emilia`, `Emilia2`, `WenetSpeech`, or `AudioSkills-XL` NC data | Audit dataset manifest against `SOURCES.lock.json` four-layer matrix | Use Apache-2.0/MIT/CC-BY bases, clean owned audio via `Emilia-Pipe`, or strictly isolate `Emilia-YODAS` (CC-BY-4.0) |
| **ASR or voice instruction accuracy drops after LoRA merge** | Changed audio encoder downsampling stride, missing `pad_token_id` patch, or low text replay | Evaluate text and audio benchmarks side by side before and after merge | Pin processor packages (e.g., `qwen-omni-utils>=0.0.9`) and restore 30%–50% pure-text replay |

---

## Further Navigation

- Speech scaling laws, curation funnels, MinHash deduplication, and 4-modal pre-training: see [Chapter 11: Audio Data Engineering & Multimodal Pre-Training](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md).
- Alignment math, post-RLVR Audio RLHF, and derivations: see [Chapter 12: Multimodal SFT & Offline Preference Optimization](../../../../chapters_en/12_multimodal-sft-and-preference.md), [Chapter 13: Online Audio Reinforcement Learning](../../../../chapters_en/13_audio-reinforcement-learning.md), and [Appendix C](../../../../chapters_en/23_appendix-advanced-math.md) `§23.1` (figures [`fig123`](../../../../figures_en/fig123_concept_audio_rl_taxonomy.png), [`fig124`](../../../../figures_en/fig124_concept_duplexpo_mgrd_windows.png), [`fig157`](../../../../figures_en/fig157_ch10_dpo_duration_bias_simpo_kto.png), [`fig158`](../../../../figures_en/fig158_ch10_rl_gate_dapo_sapo_cispo.png), and [`fig166`](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png)).
- End-to-end bilingual Omni LoRA fine-tuning, evaluation, and quantized serving: see [Handbook 07: Workshop 2](07_capstone_voice_agent_and_omni_sft.md).
- Zero-GPU reproduction of GRPO, GSPO, and DiffRO gradients: see [Handbook 05](05_exercises_audio_and_labs.md) exercises `E12-01`–`E12-10` and `E13-01`–`E13-08` and Lab 5.
- Upstream training framework and license ledger: see [`SOURCES.lock.json`](../SOURCES.lock.json) and [Handbook 06](06_benchmarks_errata_and_licenses.md).
