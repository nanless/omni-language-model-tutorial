# 40 套 v3 独立纯 NumPy 教学内核与 6 套极速习题包（`codes/kernels/`）

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../../README.md)** · **[23 套兼容物理包](../chapters/README.md)** · **[6 站 Omni-Mini](../omni_mini/README.md)** · **[18 套微玩具](../toys/README.md)** · **[38 册独立题解](../../exercises/README.md)**

本目录承接全书 v3.0 新增的 **40 套模块化纯 NumPy 教学内核（`g01`–`g40`）**与 **6 套分卷极速扩展题包（`vol1..6_v3_exercises.py`，共 164 道新题）**，与 [`codes/chapters/`](../chapters/README.md) 既有 23 套零修改向后兼容物理包完全隔离，用于按章节主题细粒度演示和验证核心算法机制。

## 隔离边界与工程约束

1. **零修改既有物理包**：本目录与 [`codes/chapters/`](../chapters/README.md) 下 23 套物理包（58 个 `core/*.py` 模块）严格隔离，不改写既有章包或覆盖既有回归基线。
2. **纯 NumPy 离线秒级运行**：沿用仓库根 `pyproject.toml` 核心依赖边界（Python `>=3.10` + `numpy>=1.26`），零 GPU、无外部网络、全确定性随机种子运行。
3. **非循环双重验证契约**：所有 164 道扩展题与 40 套内核均由独立数学真值与解析不变式守卫，严禁用被测代码输出反写测试期望：
    - [`scripts/exercise_numeric_checks_v3.py`](../../scripts/exercise_numeric_checks_v3.py)：覆盖全部 164 道 `V3-EXX-YY` 习题，共 **926 项独立数值校验**；
    - [`scripts/exercise_transfer_checks_v3.py`](../../scripts/exercise_transfer_checks_v3.py)：覆盖全部 **40 组核（`G01`–`G40`）、155 个多参数迁移探针**，防范硬编码常量捷径。

## 40 套 v3 独立教学内核分卷清单（`g01`–`g40`）

### 卷一 · 感知、前端、SSL、ASR 与多说话人（`G01`–`G17`，17 套）

| 编号 | 模块文件 | 对应章节 | 核心算法与可证伪诊断 |
|---|---|---|---|
| `G01` | [`g01_stft_cola_ola.py`](g01_stft_cola_ola.py) | `Ch02` | STFT/ISTFT 与周期窗 vs 对称平方 Hann 窗 COLA 诊断 |
| `G02` | [`g02_mel_filterbank_diag.py`](g02_mel_filterbank_diag.py) | `Ch02` | 128-Mel HTK vs Slaney 滤波器组死带与等面积倾角诊断 |
| `G03` | [`g03_sro_clock_drift.py`](g03_sro_clock_drift.py) | `Ch02` | 双晶振采样率偏移（SRO）漂移与线性 ASRC 补偿 |
| `G04` | [`g04_pitch_yin_cmndf.py`](g04_pitch_yin_cmndf.py) | `Ch02` | YIN 基频 $f_0$ 估计与 CMNDF 谷值搜索 |
| `G05` | [`g05_cepstrum_lpc_mfcc.py`](g05_cepstrum_lpc_mfcc.py) | `Ch02` | 实倒谱、Levinson-Durbin LPC 与正交 DCT-II MFCC |
| `G06` | [`g06_spectral_wiener_se.py`](g06_spectral_wiener_se.py) | `Ch03` | 谱减、Wiener 滤波与过减音乐噪声诊断 |
| `G07` | [`g07_vad_schmitt_fsm.py`](g07_vad_schmitt_fsm.py) | `Ch03` | 四态施密特触发器滞回 VAD 状态机 |
| `G08` | [`g08_cache_aware_chunk_attn.py`](g08_cache_aware_chunk_attn.py) | `Ch04` | Cache-Aware FastConformer 分块因果掩码与双环形缓存递推 |
| `G09` | [`g09_ctc_forward_backward.py`](g09_ctc_forward_backward.py) | `Ch06` | CTC 折叠算子、对数域前向后向、后验概率与解析梯度 |
| `G10` | [`g10_ctc_prefix_beam.py`](g10_ctc_prefix_beam.py) | `Ch06` | CTC 前缀束搜索（`p_blank`, `p_non_blank` 追踪）与可选外部 LM |
| `G11` | [`g11_shallow_fusion_ilme.py`](g11_shallow_fusion_ilme.py) | `Ch06` | 外部语言模型浅融合与内部语言模型估计（ILME） |
| `G12` | [`g12_pruned_rnnt_tdt.py`](g12_pruned_rnnt_tdt.py) | `Ch06` | RNN-T 格点流守恒、剪枝带（`S=5`）与 TDT 跳步解码 |
| `G13` | [`g13_whisper_seek_window.py`](g13_whisper_seek_window.py) | `Ch07` | Whisper 30 s 滑窗、Seek 状态机与三门控温度回退 |
| `G14` | [`g14_tcpgen_trie_bias.py`](g14_tcpgen_trie_bias.py) | `Ch08` | TCPGen 前缀树指针网络与 `<OOB>` 逃逸门概率守恒 |
| `G15` | [`g15_ctc_viterbi_forced_align.py`](g15_ctc_viterbi_forced_align.py) | `Ch08` | 普通 DTW 对比空白约束 CTC Viterbi 词级强制对齐 |
| `G16` | [`g16_speaker_aam_asnorm_eer.py`](g16_speaker_aam_asnorm_eer.py) | `Ch09` | 声纹验证：AAM-Softmax（ArcFace）、AS-Norm 与 EER / `minDCF` 扫描 |
| `G17` | [`g17_powerset_diar_cpwer_der.py`](g17_powerset_diar_cpwer_der.py) | `Ch09` | Powerset 说话人分离解码、`cpWER`/`tcpWER` 与 DER 分解 |

### 卷二 · 全模态 Thinker 主干、声学推理与可解释性（`G18`–`G23`，6 套）

| 编号 | 模块文件 | 对应章节 | 核心算法与可证伪诊断 |
|---|---|---|---|
| `G18` | [`g18_bbpe_vocab_offset.py`](g18_bbpe_vocab_offset.py) | `Ch12` | 字节级 BPE（BBPE）多模态词表偏移与域掩码 Softmax |
| `G19` | [`g19_tmrope_3d_interleaved.py`](g19_tmrope_3d_interleaved.py) | `Ch12` | 物理墙钟波长锚定的交错 3D TMRoPE |
| `G20` | [`g20_moe_modality_balance.py`](g20_moe_modality_balance.py) | `Ch12` | 稀疏 MoE 模态路由与分模态负载均衡损失 |
| `G21` | [`g21_gated_deltanet_wy.py`](g21_gated_deltanet_wy.py) | `Ch12` | Gated DeltaNet 定向擦写递推与精确 WY 分块并行形式 |
| `G22` | [`g22_rope_decay_reinject.py`](g22_rope_decay_reinject.py) | `Ch15` | 对称 RoPE 长思维链衰减、重注入与 12.5→100 Hz Audio-Zoom |
| `G23` | [`g23_audiosae_sarsteer_svd.py`](g23_audiosae_sarsteer_svd.py) | `Ch16` | AudioSAE 稀疏编码器（L1 / Top-K / JumpReLU）与 SARSteer SVD 正交投影 |

### 卷三 · 流式输出、全双工交互、Voice Agent 与 Serving（`G24`–`G32`，9 套）

| 编号 | 模块文件 | 对应章节 | 核心算法与可证伪诊断 |
|---|---|---|---|
| `G24` | [`g24_vq_ste_ema_fsq.py`](g24_vq_ste_ema_fsq.py) | `Ch17` | VQ-STE、EMA 死码复活、多级 RVQ 与 FSQ 混合基数双射 |
| `G25` | [`g25_griffin_lim_phase.py`](g25_griffin_lim_phase.py) | `Ch17` | Griffin-Lim 与 Fast Griffin-Lim 声学相位重建 |
| `G26` | [`g26_pbfdaf_aec_dtd.py`](g26_pbfdaf_aec_dtd.py) | `Ch18` | WebRTC AEC3 分块频域自适应滤波（PBFDAF）与双讲检测 |
| `G27` | [`g27_vap_turn_projection.py`](g27_vap_turn_projection.py) | `Ch18` | Voice Activity Projection（VAP）256 态未来活动与换轮边际化 |
| `G28` | [`g28_moshi_dual_stream_step.py`](g28_moshi_dual_stream_step.py) | `Ch19` | Moshi 80 ms 17 流正交嵌入相加与 $\Delta_a$ 延迟步进 |
| `G29` | [`g29_xgrammar_fsm_mask.py`](g29_xgrammar_fsm_mask.py) | `Ch21` | xgrammar 离线 CI / 在线 CD 双集合 FSM 受限解码掩码 |
| `G30` | [`g30_flash_online_softmax.py`](g30_flash_online_softmax.py) | `Ch22` | FlashAttention 安全在线 Softmax 分块递推 |
| `G31` | [`g31_paged_prefix_async_prefill.py`](g31_paged_prefix_async_prefill.py) | `Ch22` | 内容哈希前缀缓存、PagedAttention 页表池与异步分块 Prefill |
| `G32` | [`g32_speculative_exact_sample.py`](g32_speculative_exact_sample.py) | `Ch22` | 投机解码 / 多 Token 预测（MTP）精确分布对齐采样 |

### 卷四～卷六 · 训练、RL、安全、评测与选修专题（`G33`–`G40`，8 套）

| 编号 | 模块文件 | 对应卷章 | 核心算法与可证伪诊断 |
|---|---|---|---|
| `G33` | [`g33_varlen_packing_tmrope_reset.py`](g33_varlen_packing_tmrope_reset.py) | `Vol.4 · Ch23` | 多模态 Varlen 打包 `cu_seqlens` 块掩码与 3D TMRoPE 位置重置 |
| `G34` | [`g34_lora_molora_routing.py`](g34_lora_molora_routing.py) | `Vol.4 · Ch24` | LoRA / MoLoRA 模态路由、`labels=-100` 梯度隔离与离线偏好损失 |
| `G35` | [`g35_six_rlvr_kl_k3.py`](g35_six_rlvr_kl_k3.py) | `Vol.4 · Ch25` | 六大无 Critic RLVR 优化器（GRPO/DAPO/Dr.GRPO/GSPO/CISPO/SAPO）与 KL $k_3$ 方向 |
| `G36` | [`g36_mgrd_duplexpo_counterfactual.py`](g36_mgrd_duplexpo_counterfactual.py) | `Vol.4 · Ch26` | MGRD 反事实遮音双门控、ATAR 与 DuplexPO 关键窗掩码 |
| `G37` | [`g37_min_tdcf_mcadams_watermark.py`](g37_min_tdcf_mcadams_watermark.py) | `Vol.4 · Ch28` | ASVspoof 5 `minDCF`/`min-tDCF`、$C_{\mathrm{llr}}$、潜空间水印 BER 与 McAdams 极点弯曲 |
| `G38` | [`g38_sisdr_stoi_lufs_blind.py`](g38_sisdr_stoi_lufs_blind.py) | `Vol.5 · Ch31` | 尺度不变 SI-SDR、短时 STOI、ITU-R BS.1770 门控 LUFS 与 AR-01 遮音门禁 |
| `G39` | [`g39_otcfm_bimodal_euler_heun.py`](g39_otcfm_bimodal_euler_heun.py) | `Vol.6 · Ch35` | 1D 双峰 `+8/-8` OT-CFM 解析速度场、Euler vs Heun ODE、Sway Sampling 与双条件 CFG |
| `G40` | [`g40_gcc_phat_mvdr_foa.py`](g40_gcc_phat_mvdr_foa.py) | `Vol.6 · Ch37` | GCC-PHAT 滞后符号约定（`k_lag`）、2 麦半波长 MVDR 与 FOA $\mathrm{SO}(3)$ 旋转 |

## 6 套 v3 极速扩展习题包（164 题）与非循环核验

[`exercises/`](exercises/) 按卷组织 6 套与既有物理包隔离的纯 NumPy 习题模块，共 164 道 `V3-EXX-YY` 扩展题（与 `codes/chapters/` 下 256 道现役映射题合计 420 道全书活跃 CLI 题）：

| 扩展题包 | 覆盖章节 | 题数 | CLI 入口命令 |
|---|---|---:|---|
| [`exercises/vol1_v3_exercises.py`](exercises/vol1_v3_exercises.py) | `Vol.1`（`Ch02`–`Ch09`） | 41 | `.venv/bin/python -m codes.kernels.exercises.vol1_v3_exercises --list` |
| [`exercises/vol2_v3_exercises.py`](exercises/vol2_v3_exercises.py) | `Vol.2`（`Ch10`–`Ch16`） | 38 | `.venv/bin/python -m codes.kernels.exercises.vol2_v3_exercises --list` |
| [`exercises/vol3_v3_exercises.py`](exercises/vol3_v3_exercises.py) | `Vol.3`（`Ch17`–`Ch22`） | 14 | `.venv/bin/python -m codes.kernels.exercises.vol3_v3_exercises --list` |
| [`exercises/vol4_v3_exercises.py`](exercises/vol4_v3_exercises.py) | `Vol.4`（`Ch23`–`Ch28`） | 25 | `.venv/bin/python -m codes.kernels.exercises.vol4_v3_exercises --list` |
| [`exercises/vol5_v3_exercises.py`](exercises/vol5_v3_exercises.py) | `Vol.5`（`Ch29`–`Ch34`） | 42 | `.venv/bin/python -m codes.kernels.exercises.vol5_v3_exercises --list` |
| [`exercises/vol6_v3_exercises.py`](exercises/vol6_v3_exercises.py) | `Vol.6`（`Ch35`、`Ch37`） | 4 | `.venv/bin/python -m codes.kernels.exercises.vol6_v3_exercises --list` |

```bash
# 运行全部 164 题非循环数值校验（926 项断言）与 40 核多参数迁移探针（155 项探针）
.venv/bin/python scripts/exercise_numeric_checks_v3.py --check
.venv/bin/python scripts/exercise_transfer_checks_v3.py --check

# 运行 40 套内核与 v3 习题单元测试套件
.venv/bin/python -m unittest tests/test_kernels_g01_g08.py tests/test_kernels_g09_g16.py tests/test_kernels_g17_g24.py tests/test_kernels_g25_g32.py tests/test_kernels_g33_g40.py tests/test_v3_exercises.py -v
```
