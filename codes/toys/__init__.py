"""12 Karpathy-style single-file (<=120 lines) audible-collapse micro-toys.

Each toy runs standalone with only Python stdlib + NumPy, loads real bundled
voice/scene WAV masters (with automatic standalone fallback), exports shared-gain
-18 dBFS A/B WAV clips with 15 ms edge fades, prints ASCII diagnostics, and
optionally hooks existing chapter student TODO stubs via ``--student``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOYS_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ToySpec:
    id: str
    slug: str
    filename: str
    module: str
    chapter: str
    exercise_id: str
    stub_file: str
    todo_fn: str
    title_zh: str
    title_en: str
    collapse_zh: str
    collapse_en: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "slug": self.slug,
            "filename": self.filename,
            "module": self.module,
            "chapter": self.chapter,
            "exercise_id": self.exercise_id,
            "stub_file": self.stub_file,
            "todo_fn": self.todo_fn,
            "title_zh": self.title_zh,
            "title_en": self.title_en,
            "collapse_zh": self.collapse_zh,
            "collapse_en": self.collapse_en,
        }


TOY_REGISTRY: tuple[ToySpec, ...] = (
    ToySpec(
        id="01",
        slug="toy01",
        filename="toy01_aliasing_stft.py",
        module="codes.toys.toy01_aliasing_stft",
        chapter="ch00",
        exercise_id="E00-04",
        stub_file="codes/chapters/ch00/student/stubs.py",
        todo_fn="todo_e00_04_wola_envelope",
        title_zh="混叠怪音 + STFT 4ms vs 128ms 测不准拖尾",
        title_en="Aliasing Ghost Tones & STFT 4ms vs 128ms Uncertainty Smear",
        collapse_zh="4x 无抗混叠镜像折返 + 128ms 长窗瞬态拖尾",
        collapse_en="4x un-filtered mirror foldback + 128ms window smear",
    ),
    ToySpec(
        id="02",
        slug="toy02",
        filename="toy02_rvq_metal.py",
        module="codes.toys.toy02_rvq_metal",
        chapter="ch03",
        exercise_id="E03-08",
        stub_file="codes/chapters/ch03/student/stubs.py",
        todo_fn="todo_e03_08_rvq_loop",
        title_zh="RVQ Q=1 金属电音 vs Q=4 清晰 + 160ms 硬切喀哒声",
        title_en="RVQ Q=1 Metallic Buzz vs Q=4 Clean & 160ms Hard-Cut Clicks",
        collapse_zh="单码本量化金属噪 + 160ms 块边界阶跃喀哒声",
        collapse_en="Single-codebook metallic distortion + 160ms block clicks",
    ),
    ToySpec(
        id="03",
        slug="toy03",
        filename="toy03_tonal_collapse.py",
        module="codes.toys.toy03_tonal_collapse",
        chapter="ch03",
        exercise_id="E03-03",
        stub_file="codes/chapters/ch03/student/stubs.py",
        todo_fn="todo_e03_03_vq_ste_step",
        title_zh="语义粗量化压平普通话四声 f0",
        title_en="Coarse Semantic VQ Flattening Mandarin Four-Tone f0",
        collapse_zh="1 级粗量化彻底压平四声基频轮廓",
        collapse_en="1-level coarse quantization collapses Mandarin tones to monotone",
    ),
    ToySpec(
        id="04",
        slug="toy04",
        filename="toy04_ctc_collapse.py",
        module="codes.toys.toy04_ctc_collapse",
        chapter="ch04",
        exercise_id="E04-02",
        stub_file="codes/chapters/ch05/student/stubs.py",
        todo_fn="todo_e05_02_ctc_prefix_marginal",
        title_zh="CTC 贪心塌缩 vs 前向 DP 边际和 + 静音复读幻觉",
        title_en="CTC Greedy Collapse vs Forward DP Marginal & Silence Loop Hallucination",
        collapse_zh="高概率 blank 分裂致漏字 + 静音区循环鬼畜复读",
        collapse_en="Blank-split greedy omission + silence loop hallucination",
    ),
    ToySpec(
        id="05",
        slug="toy05",
        filename="toy05_cfg_overshoot.py",
        module="codes.toys.toy05_cfg_overshoot",
        chapter="ch05/ch08",
        exercise_id="E08-05",
        stub_file="codes/chapters/ch08/student/stubs.py",
        todo_fn="todo_e08_05_dual_cfg",
        title_zh="OT-CFM 流匹配 CFG w=1 发闷 vs w=3 甜点 vs w=8 过冲削波（对接第 8 章双条件 CFG 桩）",
        title_en="OT-CFM CFG w=1 Muffled vs w=3 Sweet-Spot vs w=8 Overshoot Clipping (Ch 08 Dual-CFG Stub)",
        collapse_zh="w=1 对比度发糊、w=8 引导过冲导致刺耳饱和削波",
        collapse_en="w=1 muffled prior & w=8 CFG overshoot saturation distortion",
    ),
    ToySpec(
        id="06",
        slug="toy06",
        filename="toy06_delay_desync.py",
        module="codes.toys.toy06_delay_desync",
        chapter="ch06",
        exercise_id="E06-02",
        stub_file="codes/chapters/ch04/student/stubs.py",
        todo_fn="todo_e04_02_delay_grid_and_causality",
        title_zh="多流 Delay Pattern 错位重影 vs 正确阶梯延迟",
        title_en="Multi-Stream Delay Pattern Ghost Desync vs Causal Staircase",
        collapse_zh="4 条码本流未补偿错位达 240ms 产生撕裂重影",
        collapse_en="Uncompensated 4-stream delay offset causes 240ms ghosting",
    ),
    ToySpec(
        id="07",
        slug="toy07",
        filename="toy07_duplex_collision.py",
        module="codes.toys.toy07_duplex_collision",
        chapter="ch09",
        exercise_id="E09-06",
        stub_file="codes/chapters/ch11/student/stubs.py",
        todo_fn="todo_e11_06_overlap_discrimination",
        title_zh="双声道全双工：回馈词误停 + 回声自打断 vs AEC 干净抢话",
        title_en="Stereo Full-Duplex: Backchannel Cut & Echo Self-Interrupt vs Clean AEC",
        collapse_zh="朴素 VAD 遇回馈词误停且无 AEC 引发回声自打断",
        collapse_en="Naive VAD false-stops on backchannels & self-interrupts on echo",
    ),
    ToySpec(
        id="08",
        slug="toy08",
        filename="toy08_data_collapse.py",
        module="codes.toys.toy08_data_collapse",
        chapter="ch11",
        exercise_id="E11-06",
        stub_file="codes/chapters/ch09/student/stubs.py",
        todo_fn="todo_e09_06_collapse_evolution",
        title_zh="8 代递归合成数据模型塌缩 vs 50% 真人兜底",
        title_en="8-Gen Recursive Synthetic Model Collapse vs 50% Real-Data Anchor",
        collapse_zh="纯合成自喂 8 代后谱方差暴跌成单调闷罐嗡鸣",
        collapse_en="8 generations of pure synthetic self-feeding collapses spectral variance",
    ),
    ToySpec(
        id="09",
        slug="toy09",
        filename="toy09_grpo_chanting.py",
        module="codes.toys.toy09_grpo_chanting",
        chapter="ch13",
        exercise_id="E13-01",
        stub_file="codes/chapters/ch10/student/stubs.py",
        todo_fn="todo_e10_11_grpo_group_advantage",
        title_zh="GRPO 唯 WER 刷分机械念经 vs 韵律+KL 护栏",
        title_en="GRPO WER-Only Reward Hacking (Chanting) vs Prosody+KL Guard",
        collapse_zh="唯 WER 奖励把策略推向等速无停顿机械念经",
        collapse_en="WER-only GRPO rewards monotone metronomic chanting",
    ),
    ToySpec(
        id="10",
        slug="toy10",
        filename="toy10_int4_vocoder_buzz.py",
        module="codes.toys.toy10_int4_vocoder_buzz",
        chapter="ch14",
        exercise_id="E14-07",
        stub_file="codes/chapters/ch13/student/stubs.py",
        todo_fn="todo_e13_07_hetero_quant_sqnr",
        title_zh="声码器末层激进 INT4 高频金属蜂鸣 vs 混合精度保擦音",
        title_en="Aggressive INT4 Last-Layer Vocoder Buzz vs Mixed-Precision Fricatives",
        collapse_zh="全局峰值 INT4 压碎轻声高频擦音引发金属蜂鸣",
        collapse_en="Global-peak INT4 crushes quiet >2.8 kHz fricatives into buzz",
    ),
    ToySpec(
        id="11",
        slug="toy11",
        filename="toy11_spatial_comb_se.py",
        module="codes.toys.toy11_spatial_comb_se",
        chapter="ch18",
        exercise_id="E18-12",
        stub_file="codes/chapters/ch15/student/stubs.py",
        todo_fn="todo_e15_12_comb_filter_metrics",
        title_zh="过度降噪空洞失真 + 2ms 双麦梳状滤波金属腔",
        title_en="Over-Suppression Hollow SE & 2ms Dual-Mic Comb-Filter Barrel",
        collapse_zh="过度谱减产生水下音乐噪声 + 2ms 延迟陷波金属腔",
        collapse_en="Over-subtraction musical noise + 2ms comb notches",
    ),
    ToySpec(
        id="12",
        slug="toy12",
        filename="toy12_watermark_wash.py",
        module="codes.toys.toy12_watermark_wash",
        chapter="ch16",
        exercise_id="E16-02",
        stub_file="codes/chapters/ch17/student/stubs.py",
        todo_fn="todo_e17_02_compute_snr_db",
        title_zh="扩频波形水印过 RVQ 洗白 vs 潜空间存活 + 120ms 音画失步",
        title_en="Spread-Spectrum WM RVQ Washout vs Latent WM & 120ms AV Desync",
        collapse_zh="高频扩频水印过低码率 RVQ 彻底归零 + 120ms 双响错位",
        collapse_en="HF spread-spectrum WM wiped by RVQ + 120ms AV lip-sync drift",
    ),
)


def resolve_toy(token: str) -> ToySpec | None:
    raw = token.strip().lower()
    if raw.endswith(".py"):
        raw = raw[:-3]
    if raw.isdigit():
        raw = f"{int(raw):02d}"
    for spec in TOY_REGISTRY:
        if raw in (spec.id, spec.slug, spec.filename[:-3], f"toy{int(spec.id)}"):
            return spec
    return None
