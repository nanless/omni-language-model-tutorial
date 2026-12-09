"""Chapter 2 Conv1D/Conv2D stride, receptive field, and lookahead analyzer (zero GPU).

Pedagogical Map (Ch 02 §2.2, ``chapters/02_acoustic-frontends-ssl.md``):
- §2.2.1 (Eq. 2-12..2-18): Cumulative stride, receptive field, exact causal / centered /
  valid input spans ``[n_min(t), n_max(t)]``, right-side algorithmic lookahead, separable
  Conv2D (time x freq) analysis, and Mel-to-waveform RF conversion.
- §2.2.2: Exact architectural profiles for wav2vec 2.0 / HuBERT / WavLM, Whisper Encoder,
  SenseVoice LFR, Qwen3-Omni AuT, and Voxtral Realtime.

Epistemic Layer:
- ``[Exact Algorithm]`` across all stride, receptive-field, and lookahead recursions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from codes.chapters.ch00.core.math_foundations import conv1d_receptive_field

PaddingMode = Literal["causal", "centered", "valid"]


@dataclass(frozen=True)
class Conv1DChainAnalysis:
    """Exact stride, receptive field, and padding offset summary for a 1D conv stack."""

    mode: PaddingMode
    cum_stride: int
    receptive_field: int
    left_pad_effective: int
    right_lookahead: int
    layer_rfs: tuple[int, ...]
    layer_strides: tuple[int, ...]

    def input_interval(self, out_index: int) -> tuple[int, int]:
        """Return exact [n_min, n_max] input index span influencing output frame out_index."""
        n_min = self.cum_stride * out_index - self.left_pad_effective
        n_max = n_min + self.receptive_field - 1
        return n_min, n_max


def analyze_conv1d_chain(
    layers: list[tuple[int, int, int]],
    mode: PaddingMode = "valid",
) -> Conv1DChainAnalysis:
    """[Exact Algorithm] Exact Conv1D stride, RF & padding-span analyzer (Ch 02 §2.2.1, Eq. 2-12..2-15).

    Cross-checks cumulative stride and receptive field against ch00 ``conv1d_receptive_field``.
    """
    if mode not in ("causal", "centered", "valid"):
        raise ValueError("mode must be 'causal', 'centered', or 'valid'")
    expected_stride, expected_rf = conv1d_receptive_field(layers)

    rf = 1
    cum_stride = 1
    left_pad_eff = 0
    layer_rfs: list[int] = []
    layer_strides: list[int] = []

    for k, s, d in layers:
        span = (k - 1) * d
        # Why causal places the entire span on the left: ensures output t depends strictly
        # on inputs <= S_L * t so right_lookahead == 0 (Eq. 2-15).
        if mode == "causal":
            p_left = span
        elif mode == "centered":
            p_left = span // 2
        else:
            p_left = 0
        rf = rf + span * cum_stride
        left_pad_eff = left_pad_eff + p_left * cum_stride
        cum_stride *= s
        layer_rfs.append(rf)
        layer_strides.append(cum_stride)

    assert cum_stride == expected_stride and rf == expected_rf
    right_lookahead = max(0, (rf - 1) - left_pad_eff)
    return Conv1DChainAnalysis(
        mode=mode,
        cum_stride=cum_stride,
        receptive_field=rf,
        left_pad_effective=left_pad_eff,
        right_lookahead=right_lookahead,
        layer_rfs=tuple(layer_rfs),
        layer_strides=tuple(layer_strides),
    )


def analyze_conv2d_chain(
    layers_2d: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]],
    mode: PaddingMode = "centered",
) -> tuple[Conv1DChainAnalysis, Conv1DChainAnalysis]:
    """[Exact Algorithm] Separable (time, freq) Conv2D RF analyzer (Ch 02 §2.2.1, Eq. 2-16)."""
    t_layers = [(k[0], s[0], d[0]) for k, s, d in layers_2d]
    f_layers = [(k[1], s[1], d[1]) for k, s, d in layers_2d]
    return analyze_conv1d_chain(t_layers, mode=mode), analyze_conv1d_chain(f_layers, mode=mode)


def mel_rf_to_waveform_samples(rf_mel_frames: int, stft_win_samples: int = 400, stft_hop_samples: int = 160) -> int:
    """[Exact Algorithm] Convert Mel-frame receptive field to raw waveform samples (Ch 02 §2.2.1, Eq. 2-17)."""
    if rf_mel_frames < 1:
        raise ValueError("rf_mel_frames must be >= 1")
    # First Mel frame spans N_win samples; each additional Mel frame advances by H samples.
    return stft_win_samples + (rf_mel_frames - 1) * stft_hop_samples


@dataclass(frozen=True)
class FrontendProfile:
    """Unified rate, receptive-field, and algorithmic lookahead summary for an audio encoder."""

    name: str
    input_domain: Literal["waveform", "mel_100hz"]
    sample_rate: int
    frame_rate_hz: float
    frame_hop_ms: float
    rf_frames_or_samples: int
    rf_waveform_samples: int
    rf_waveform_ms: float
    conv_lookahead_ms: float
    attention_lookahead_ms: float | None  # None = full utterance bidirectional
    streaming_causal: bool
    notes: str


def build_standard_frontend_profiles() -> dict[str, FrontendProfile]:
    """[Exact Algorithm] Reference encoder rate, RF, and lookahead profiles (Ch 02 §2.2.1–2.2.2, Eq. 2-12..2-18)."""
    fs = 16000
    stft_win = 400  # 25 ms
    stft_hop = 160  # 10 ms (100 Hz)
    profiles: dict[str, FrontendProfile] = {}

    # 1. wav2vec 2.0 / HuBERT / WavLM: 7-layer valid Conv1D directly on 16 kHz PCM
    w2v_layers = [(10, 5, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (3, 2, 1), (2, 2, 1), (2, 2, 1)]
    w2v = analyze_conv1d_chain(w2v_layers, mode="valid")
    # Valid conv spans [S*t, S*t + R - 1], needing (R - S) extra overlap beyond the nominal hop S
    w2v_overlap_ms = (w2v.receptive_field - w2v.cum_stride) / fs * 1000.0
    profiles["wav2vec2"] = FrontendProfile(
        name="wav2vec 2.0 / HuBERT / WavLM",
        input_domain="waveform",
        sample_rate=fs,
        frame_rate_hz=fs / w2v.cum_stride,
        frame_hop_ms=w2v.cum_stride / fs * 1000.0,
        rf_frames_or_samples=w2v.receptive_field,
        rf_waveform_samples=w2v.receptive_field,
        rf_waveform_ms=w2v.receptive_field / fs * 1000.0,
        conv_lookahead_ms=w2v_overlap_ms,
        attention_lookahead_ms=None,
        streaming_causal=False,
        notes="7-layer raw-PCM CNN (S=320 / 20 ms, RF=400 / 25 ms) + bidirectional Transformer",
    )

    # 2. Whisper Encoder: 100 Hz Mel -> 2x centered Conv1D [(3,1,1), (3,2,1)] -> 50 Hz + 30 s chunk
    wh_layers = [(3, 1, 1), (3, 2, 1)]
    wh = analyze_conv1d_chain(wh_layers, mode="centered")
    wh_wav_rf = mel_rf_to_waveform_samples(wh.receptive_field, stft_win, stft_hop)
    profiles["whisper"] = FrontendProfile(
        name="Whisper Encoder (v1-v3/turbo)",
        input_domain="mel_100hz",
        sample_rate=fs,
        frame_rate_hz=100.0 / wh.cum_stride,
        frame_hop_ms=wh.cum_stride * 10.0,
        rf_frames_or_samples=wh.receptive_field,
        rf_waveform_samples=wh_wav_rf,
        rf_waveform_ms=wh_wav_rf / fs * 1000.0,
        conv_lookahead_ms=wh.right_lookahead * 10.0,
        attention_lookahead_ms=30000.0,
        streaming_causal=False,
        notes="2x Conv1D on 100 Hz Mel (RF=5 frames = 65 ms) + 30 s padded bidirectional Transformer",
    )

    # 3. SenseVoice LFR: 100 Hz Fbank -> stack lfr_m=7, stride lfr_n=6 -> 16.67 Hz
    sv = analyze_conv1d_chain([(7, 6, 1)], mode="centered")
    sv_wav_rf = mel_rf_to_waveform_samples(sv.receptive_field, stft_win, stft_hop)
    profiles["sensevoice_lfr"] = FrontendProfile(
        name="SenseVoice LFR (m=7, n=6)",
        input_domain="mel_100hz",
        sample_rate=fs,
        frame_rate_hz=100.0 / sv.cum_stride,
        frame_hop_ms=sv.cum_stride * 10.0,
        rf_frames_or_samples=sv.receptive_field,
        rf_waveform_samples=sv_wav_rf,
        rf_waveform_ms=sv_wav_rf / fs * 1000.0,
        conv_lookahead_ms=sv.right_lookahead * 10.0,
        attention_lookahead_ms=None,
        streaming_causal=False,
        notes="LFR stacks 7 Fbank frames (560D) with stride 6 (60 ms hop, 85 ms RF) + SAN-M",
    )

    # 4. Qwen3-Omni AuT: 100 Hz 128-bin Mel -> 3x Conv2D (k=3, s=2) -> 12.5 Hz (8x downsampling)
    aut_layers_2d = [((3, 3), (2, 2), (1, 1))] * 3
    aut_t, _ = analyze_conv2d_chain(aut_layers_2d, mode="centered")
    aut_wav_rf = mel_rf_to_waveform_samples(aut_t.receptive_field, stft_win, stft_hop)
    profiles["qwen3_omni_aut"] = FrontendProfile(
        name="Qwen3-Omni AuT (3x Conv2D 8x)",
        input_domain="mel_100hz",
        sample_rate=fs,
        frame_rate_hz=100.0 / aut_t.cum_stride,
        frame_hop_ms=aut_t.cum_stride * 10.0,
        rf_frames_or_samples=aut_t.receptive_field,
        rf_waveform_samples=aut_wav_rf,
        rf_waveform_ms=aut_wav_rf / fs * 1000.0,
        conv_lookahead_ms=aut_t.right_lookahead * 10.0,
        attention_lookahead_ms=1000.0,
        streaming_causal=False,
        notes="3x Conv2D 8x subsampling (12.5 Hz, 80 ms hop, 15 Mel frames = 165 ms RF) + dynamic window",
    )

    # 5. Voxtral Realtime (arXiv:2602.11298): 2-layer causal conv stem [(3,1,1),(3,2,1)] -> 50 Hz
    #    (R_mel=5 frames -> R_wav=1040 samples = 65.0 ms) + 32L 15.0 s causal sliding attention
    #    + exit 4x frame-stacking MLP (1280*4 -> 3072) -> 12.5 Hz (80 ms hop)
    vox_stem_layers = [(3, 1, 1), (3, 2, 1)]
    vox = analyze_conv1d_chain(vox_stem_layers, mode="causal")
    vox_stack_factor = 4
    vox_total_stride = vox.cum_stride * vox_stack_factor
    vox_wav_rf = mel_rf_to_waveform_samples(vox.receptive_field, stft_win, stft_hop)
    profiles["voxtral_realtime"] = FrontendProfile(
        name="Voxtral Realtime (Causal 50Hz Stem + 32L 15s Attn + 4x Frame-Stack MLP)",
        input_domain="mel_100hz",
        sample_rate=fs,
        frame_rate_hz=100.0 / vox_total_stride,
        frame_hop_ms=vox_total_stride * 10.0,
        rf_frames_or_samples=vox.receptive_field,
        rf_waveform_samples=vox_wav_rf,
        rf_waveform_ms=vox_wav_rf / fs * 1000.0,
        conv_lookahead_ms=vox.right_lookahead * 10.0,
        attention_lookahead_ms=0.0,
        streaming_causal=True,
        notes="2L causal stem (50 Hz, 5 Mel frames = 1040 smp / 65.0 ms RF) + 32L 15s causal attn + 4x frame-stack MLP (12.5 Hz, 0 ms lookahead)",
    )

    return profiles
