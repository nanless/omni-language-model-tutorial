"""Chapter 6 pure-NumPy core (Part 1): AR TTS alignment/stability, zero-shot
prompt budgeting, streaming TTFA, multi-speaker dialogue prosody, VoiceCraft
rearrangement, segmentation-free CTC-GOP (GOP-SF), and TTS reward interfaces.

Textbook Anchors:
- Ch 06 §6.1.3, Eq. (6-1)–(6-3): Zero-shot prompt concat vs. global speaker prefix [Exact Algorithm]
- Ch 06 §6.1.3, Eq. (6-4)–(6-6): Step Shannon entropy, cursor velocity & rep-aware sampling [Exact Algorithm]
- Ch 06 §6.1.3, Eq. (6-7)–(6-8): Streaming TTS additive TTFA waterfall & steady RTF [Exact Algorithm]
- Ch 06 §6.4.1, Eq. (6-19): Factorized attribute orthogonality probe (FACodec/NS3) [Exact Algorithm]
- Ch 06 §6.4.2, Eq. (6-20): Multi-speaker podcast turn overlap & f0 entrainment [Mechanistic Toy]
- Ch 06 §6.4.3, Eq. (6-21): VoiceCraft bidirectional token rearrangement [Exact Algorithm]
- Ch 06 §6.4.4, Eq. (6-22)–(6-24): CTC forward-backward, GOP_FA & GOP-SF [Exact Algorithm]
- Ch 06 §6.5.3 (E06-18): Multi-objective TTS reward signal bundle [Stylized Model]

Zero GPU required; every routine uses explicit shapes and finite numerical guards.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from codes.chapters.ch00.core.math_foundations import stable_softmax


# ---------------------------------------------------------------------------
# 1. AR TTS Step Entropy, Repetition-Loop / Skip Detection & Rep-Aware Sampling
# ---------------------------------------------------------------------------

def step_shannon_entropy(probs: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """[Exact Algorithm] Compute per-step Shannon entropy H_t = -sum_k p_{t,k} ln p_{t,k} (nats).

    Textbook anchor: Ch 06 §6.1.3, Eq. (6-4) (E06-01).

    Args:
        probs: Probability array of shape (T, V) with rows summing to 1.
        eps: Numerical guard for zero probabilities.

    Returns:
        1D float64 array of shape (T,) in [0, ln V].
    """
    p = np.asarray(probs, dtype=np.float64)  # (T, V) step distributions
    if p.ndim != 2 or p.shape[0] < 1 or p.shape[1] < 2:
        raise ValueError("probs must have shape (T, V) with T >= 1, V >= 2")
    if not np.all(np.isfinite(p)) or np.any(p < -1e-12):
        raise ValueError("probs must be finite and non-negative")
    p = np.maximum(p, 0.0)
    row_sums = np.sum(p, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError("each row of probs must sum to 1")
    # Replace <= eps entries with 1.0 inside log so 0 * log(0) evaluates cleanly to 0 without NaN
    p_safe = np.where(p > eps, p, 1.0)
    return -np.sum(np.where(p > eps, p * np.log(p_safe), 0.0), axis=1)  # (T,)


def ar_tts_entropy_and_loop_detector(
    probs: np.ndarray,
    token_ids: Sequence[int],
    *,
    low_entropy_ratio: float = 0.20,
    high_entropy_ratio: float = 0.78,
    ngram_n: int = 2,
    ngram_window: int = 10,
    ngram_repeat_thresh: int = 2,
    low_entropy_run: int = 3,
) -> dict:
    """[Exact Algorithm] Detect AR TTS repetition loops (entropy collapse + n-gram loop) and
    alignment-skip instabilities (entropy spikes).

    Textbook anchor: Ch 06 §6.1.3, Eq. (6-4) (E06-01).
    Returns exact per-step entropies, normalized ratios H_t / ln(V), detected
    loop/spike step indices, and summary diagnostic flags.
    """
    p = np.asarray(probs, dtype=np.float64)
    toks = np.asarray(token_ids, dtype=int)
    if p.ndim != 2 or toks.ndim != 1 or p.shape[0] != toks.shape[0]:
        raise ValueError("probs must be (T, V) and token_ids must have length T")
    if ngram_n < 1 or ngram_window < ngram_n:
        raise ValueError("require 1 <= ngram_n <= ngram_window")

    t_len, vocab = p.shape
    max_h = math.log(vocab)
    entropies = step_shannon_entropy(p)
    norm_h = entropies / max_h

    spike_steps = [int(t) for t in range(t_len) if norm_h[t] >= high_entropy_ratio]

    # Track consecutive low-entropy lock-in and sliding-window n-gram repeats
    low_run_steps: list[int] = []
    streak = 0
    for t in range(t_len):
        if norm_h[t] <= low_entropy_ratio:
            streak += 1
            if streak >= low_entropy_run:
                low_run_steps.append(int(t))
        else:
            streak = 0

    ngram_loop_steps: list[int] = []
    for t in range(ngram_n - 1, t_len):
        cur_ng = tuple(int(x) for x in toks[t - ngram_n + 1 : t + 1])
        win_start = max(0, t - ngram_window + 1)
        count = 0
        for s in range(win_start, t - ngram_n + 2):
            cand = tuple(int(x) for x in toks[s : s + ngram_n])
            if cand == cur_ng:
                count += 1
        if count >= ngram_repeat_thresh:
            ngram_loop_steps.append(int(t))

    combined_loop = sorted(set(ngram_loop_steps) & set(low_run_steps))
    if not combined_loop:
        combined_loop = ngram_loop_steps

    return {
        "entropies_nats": entropies,
        "normalized_entropy": norm_h,
        "max_entropy_nats": max_h,
        "mean_entropy_nats": float(np.mean(entropies)),
        "entropy_spike_steps": spike_steps,
        "low_entropy_collapse_steps": low_run_steps,
        "ngram_repeat_steps": ngram_loop_steps,
        "loop_detected": bool(len(ngram_loop_steps) > 0),
        "spike_detected": bool(len(spike_steps) > 0),
        "high_confidence_loop_steps": combined_loop,
    }


def repetition_aware_sampling_logits(
    logits: np.ndarray,
    recent_tokens: Sequence[int],
    *,
    penalty_strength: float = 1.5,
    max_consecutive_same: int = 2,
    temperature: float = 1.0,
) -> dict:
    """[Exact Algorithm] VALL-E 2 inspired repetition-aware logit dampening & hard cap.

    Textbook anchor: Ch 06 §6.1.3, Eq. (6-6) (E06-01).
    1. Subtracts `penalty_strength * count(k)` for tokens appearing in `recent_tokens`.
    2. If the tail of `recent_tokens` already contains `max_consecutive_same`
       identical copies of token `k_last`, masks `k_last` to -inf (unless V == 1).
    """
    z = np.asarray(logits, dtype=np.float64).copy()  # (V,) raw next-token logits
    if z.ndim != 1 or z.size < 2:
        raise ValueError("logits must be a 1D array with V >= 2")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite")
    if penalty_strength < 0.0 or max_consecutive_same < 1:
        raise ValueError("penalty_strength >= 0 and max_consecutive_same >= 1 required")

    probs_before = stable_softmax(z, temperature=temperature)
    h_before = float(step_shannon_entropy(probs_before[None, :])[0])

    counts: dict[int, int] = {}
    for tok in recent_tokens:
        t_int = int(tok)
        if not (0 <= t_int < z.size):
            raise ValueError(f"recent token {t_int} out of bounds [0, {z.size})")
        counts[t_int] = counts.get(t_int, 0) + 1

    z_adj = z.copy()
    for tok, cnt in counts.items():
        z_adj[tok] -= penalty_strength * cnt

    hard_masked_token: int | None = None
    if len(recent_tokens) >= max_consecutive_same:
        tail = [int(x) for x in recent_tokens[-max_consecutive_same:]]
        if len(set(tail)) == 1:
            hard_masked_token = tail[0]
            z_adj[hard_masked_token] = -np.inf

    # Stable softmax with possible -inf entries (subtract max BEFORE dividing by temperature)
    finite_mask = np.isfinite(z_adj)
    if not np.any(finite_mask):
        raise ValueError("all logits masked to -inf")
    m_raw = float(np.max(z_adj[finite_mask]))
    with np.errstate(over="ignore", under="ignore"):
        shifted = np.where(
            finite_mask,
            (np.where(finite_mask, z_adj, m_raw) - m_raw) / temperature,
            -np.inf,
        )
        exps = np.where(finite_mask, np.exp(shifted), 0.0)
    probs_after = exps / float(np.sum(exps))
    h_after = float(step_shannon_entropy(probs_after[None, :])[0])

    return {
        "adjusted_logits": z_adj,
        "probs_before": probs_before,
        "probs_after": probs_after,
        "entropy_before_nats": h_before,
        "entropy_after_nats": h_after,
        "hard_masked_token": hard_masked_token,
    }


def attention_monotonicity_and_skip_probe(
    attn_weights: np.ndarray,
    *,
    skip_jump_thresh: float = 2.0,
    coverage_thresh: float = 0.25,
    stall_vel_thresh: float = 0.15,
    stall_min_run: int = 3,
    backtrack_eps: float = 0.25,
    diag_sigma: float = 0.18,
) -> dict:
    """[Exact Algorithm] Analyze text-to-speech alignment matrix A of shape (T_audio, L_text).

    Textbook anchor: Ch 06 §6.1.3, Eq. (6-5) (E06-02).
    Computes expected text cursor mu_t, velocity delta_mu_t, monotonic step
    ratio, skipped text indices, stall runs, and Gaussian diagonal focus score.
    """
    a = np.asarray(attn_weights, dtype=np.float64)  # (T_audio, L_text) cross-attention map
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError("attn_weights must have shape (T_audio >= 2, L_text >= 2)")
    if np.any(a < -1e-12) or not np.all(np.isfinite(a)):
        raise ValueError("attn_weights must be finite and non-negative")
    a = np.maximum(a, 0.0)
    row_sums = np.sum(a, axis=1, keepdims=True)
    if np.any(row_sums <= 1e-12):
        raise ValueError("each attention row must have positive mass")
    a = a / row_sums

    t_len, l_txt = a.shape
    text_idx = np.arange(l_txt, dtype=np.float64)
    cursor = a @ text_idx  # (T_audio,)
    vel = np.diff(cursor)  # (T_audio - 1,)

    monotonic_ratio = float(np.mean(vel >= -backtrack_eps))
    backtrack_steps = [int(t + 1) for t in range(vel.size) if vel[t] < -backtrack_eps]
    jump_steps = [int(t + 1) for t in range(vel.size) if vel[t] > skip_jump_thresh]

    col_max = np.max(a, axis=0)
    skipped_text_indices = [int(i) for i in range(l_txt) if col_max[i] < coverage_thresh]

    # Detect stutter/stall runs before end of text
    stall_steps: list[int] = []
    streak = 0
    for t in range(vel.size):
        if abs(vel[t]) <= stall_vel_thresh and cursor[t + 1] < (l_txt - 1.2):
            streak += 1
            if streak >= stall_min_run:
                stall_steps.append(int(t + 1))
        else:
            streak = 0

    # Diagonal focus score in (0, 1]
    t_norm = np.linspace(0.0, 1.0, t_len)[:, None]
    i_norm = np.linspace(0.0, 1.0, l_txt)[None, :]
    guide = np.exp(-0.5 * ((t_norm - i_norm) / diag_sigma) ** 2)
    diag_focus = float(np.mean(np.sum(a * guide, axis=1)))

    return {
        "cursor_positions": cursor,
        "cursor_velocity": vel,
        "monotonic_ratio": monotonic_ratio,
        "backtrack_steps": backtrack_steps,
        "jump_steps": jump_steps,
        "skipped_text_indices": skipped_text_indices,
        "stall_steps": stall_steps,
        "column_coverage": col_max,
        "diagonal_focus_score": diag_focus,
    }


# ---------------------------------------------------------------------------
# 2. Zero-Shot Speaker-Prompt Concatenation & Streaming TTFA Calculators
# ---------------------------------------------------------------------------

def zero_shot_prompt_concat_budget(
    prompt_text_tokens: int,
    target_text_tokens: int,
    prompt_audio_s: float,
    target_audio_s: float,
    *,
    codec_hz: float = 12.5,
    n_codebooks: int = 16,
    global_spk_prefix_tokens: int = 32,
) -> dict:
    """[Exact Algorithm] Compare in-context acoustic prompt continuation vs. global speaker prefix.

    Textbook anchor: Ch 06 §6.1.3, Eq. (6-1)–(6-3) (E06-03).
    Models VALL-E / CosyVoice / Qwen3-TTS prompt concatenation `[txt_p || txt_y,
    aud_p || aud_y]` against transcript-free fixed speaker prefix (e.g., Spark-TTS
    32 global tokens or MiniMax learnable speaker encoder).
    """
    if prompt_text_tokens < 0 or target_text_tokens < 1:
        raise ValueError("require prompt_text_tokens >= 0 and target_text_tokens >= 1")
    if prompt_audio_s < 0.0 or target_audio_s <= 0.0 or codec_hz <= 0.0 or n_codebooks < 1:
        raise ValueError("invalid audio duration, codec_hz, or n_codebooks")

    prompt_frames = int(round(prompt_audio_s * codec_hz))
    target_frames = int(round(target_audio_s * codec_hz))

    # Temporal backbone steps (parallel/depth-head multi-codebook architectures)
    concat_prefill_steps = prompt_text_tokens + target_text_tokens + prompt_frames
    concat_total_steps = concat_prefill_steps + target_frames
    concat_prompt_ratio = (prompt_text_tokens + prompt_frames) / concat_total_steps

    # Total discrete codec tokens across all codebooks
    prompt_codec_tokens = prompt_frames * n_codebooks
    target_codec_tokens = target_frames * n_codebooks

    # Transcript-free global speaker prefix alternative
    global_prefill_steps = global_spk_prefix_tokens + target_text_tokens
    global_total_steps = global_prefill_steps + target_frames
    step_savings_ratio = 1.0 - (global_total_steps / concat_total_steps)
    quad_attn_savings = 1.0 - (global_total_steps / concat_total_steps) ** 2

    return {
        "prompt_audio_frames": prompt_frames,
        "target_audio_frames": target_frames,
        "prompt_codec_tokens": prompt_codec_tokens,
        "target_codec_tokens": target_codec_tokens,
        "concat_prefill_steps": concat_prefill_steps,
        "concat_total_steps": concat_total_steps,
        "concat_prompt_ratio": float(concat_prompt_ratio),
        "global_prefill_steps": global_prefill_steps,
        "global_total_steps": global_total_steps,
        "step_savings_ratio": float(step_savings_ratio),
        "quadratic_attn_savings": float(quad_attn_savings),
    }


def streaming_tts_ttfa_ms(
    *,
    codec_hz: float,
    first_chunk_frames: int,
    lookahead_frames: int = 0,
    text_wait_tokens: int = 1,
    text_stream_tps: float = 40.0,
    lm_ms_per_frame: float = 12.0,
    acoustic_decode_ms: float = 15.0,
    ola_ms: float = 0.0,
    offline_utterance_s: float | None = None,
) -> dict:
    """[Exact Algorithm] Additive Time-to-First-Audio (TTFA) latency budget for streaming vs offline TTS.

    Textbook anchor: Ch 06 §6.1.3, Eq. (6-7)–(6-8) (E06-04).
    Distinguishes:
      - text_wait_ms: waiting for initial LLM text chunk (or full sentence if offline)
      - lm_gen_ms: autoregressive LM steps needed to emit `first_chunk_frames + lookahead_frames`
      - acoustic_decode_ms: causal ConvNet or chunked flow-matching + vocoder compute
      - ola_ms: overlap-add crossfade buffer delay
    """
    if codec_hz <= 0.0 or first_chunk_frames < 1 or lookahead_frames < 0:
        raise ValueError("invalid codec_hz, first_chunk_frames, or lookahead_frames")
    if text_wait_tokens < 0 or text_stream_tps <= 0.0 or lm_ms_per_frame < 0.0:
        raise ValueError("invalid text streaming or LM timing parameters")

    text_wait_ms = (text_wait_tokens / text_stream_tps) * 1000.0
    required_frames = first_chunk_frames + lookahead_frames
    lm_gen_ms = required_frames * lm_ms_per_frame
    ttfa_ms = text_wait_ms + lm_gen_ms + acoustic_decode_ms + ola_ms
    first_packet_audio_ms = (first_chunk_frames / codec_hz) * 1000.0

    # Steady-state RTF normalized by emitted chunk audio duration (AGENTS red line 3)
    steady_chunk_compute_ms = first_chunk_frames * lm_ms_per_frame + acoustic_decode_ms
    steady_rtf = steady_chunk_compute_ms / first_packet_audio_ms

    result = {
        "text_wait_ms": float(text_wait_ms),
        "lm_gen_ms": float(lm_gen_ms),
        "acoustic_decode_ms": float(acoustic_decode_ms),
        "ola_ms": float(ola_ms),
        "ttfa_ms": float(ttfa_ms),
        "first_packet_audio_ms": float(first_packet_audio_ms),
        "required_frames": int(required_frames),
        "steady_rtf": float(steady_rtf),
    }
    if offline_utterance_s is not None:
        result["offline_utterance_ms"] = float(offline_utterance_s * 1000.0)
    return result


# ---------------------------------------------------------------------------
# 3. NaturalSpeech 3 Attribute Orthogonality, Podcast Dialogue & VoiceCraft
# ---------------------------------------------------------------------------

def factorized_attribute_orthogonality(
    content_emb: np.ndarray,
    prosody_emb: np.ndarray,
    timbre_emb: np.ndarray,
    ridge: float = 1e-4,
) -> dict:
    """[Exact Algorithm] Measure subspace disentanglement across (content, prosody, timbre) embeddings.

    Textbook anchor: Ch 06 §6.4.1, Eq. (6-19) (E06-14).
    Computes normalized cross-correlation Frobenius norms and ridge-regularized
    linear predictability R^2 between pairs; near-zero values indicate orthogonal
    FACodec-style factorization. Input shapes: (N, D_c), (N, D_p), (N, D_t).
    """
    names = ("content", "prosody", "timbre")
    mats = [np.asarray(m, dtype=np.float64) for m in (content_emb, prosody_emb, timbre_emb)]
    n = mats[0].shape[0]
    if any(m.ndim != 2 or m.shape[0] != n or m.shape[0] < 4 for m in mats):
        raise ValueError("all embeddings must be 2D with identical sample count N >= 4")

    standardized = []
    for m in mats:
        centered = m - np.mean(m, axis=0, keepdims=True)
        std = np.std(centered, axis=0, keepdims=True)
        standardized.append(centered / np.maximum(std, 1e-9))

    pairs = {}
    for i in range(3):
        for j in range(i + 1, 3):
            za, zb = standardized[i], standardized[j]
            corr = (za.T @ zb) / n
            frob_norm = float(np.linalg.norm(corr, ord="fro") / math.sqrt(za.shape[1] * zb.shape[1]))
            max_abs = float(np.max(np.abs(corr)))
            # Linear ridge probe: predict zb from za
            gram = za.T @ za + ridge * n * np.eye(za.shape[1])
            w_hat = np.linalg.solve(gram, za.T @ zb)
            pred = za @ w_hat
            ss_res = float(np.sum((zb - pred) ** 2))
            ss_tot = float(np.sum(zb ** 2)) + 1e-12
            r2 = max(0.0, 1.0 - ss_res / ss_tot)
            pairs[f"{names[i]}_vs_{names[j]}"] = {
                "norm_cross_frob": frob_norm,
                "max_abs_corr": max_abs,
                "linear_r2": float(r2),
            }

    mean_frob = float(np.mean([v["norm_cross_frob"] for v in pairs.values()]))
    mean_r2 = float(np.mean([v["linear_r2"] for v in pairs.values()]))
    return {
        "pairs": pairs,
        "mean_cross_frob": mean_frob,
        "mean_linear_r2": mean_r2,
    }


def podcast_dialogue_turn_scheduler(
    turns: Sequence[dict],
    *,
    base_rate_wps: float = 2.8,
    default_gap_ms: float = 220.0,
    backchannel_overlap_ms: float = 180.0,
    interruption_overlap_ms: float = 260.0,
    f0_entrainment_alpha: float = 0.25,
) -> dict:
    """[Mechanistic Toy] Schedule multi-speaker podcast turns with overlaps (negative FTO) and
    cross-turn f0 prosodic entrainment (Sesame CSM / Dia / FireRedTTS-2 model).

    Textbook anchor: Ch 06 §6.4.2, Eq. (6-20) (E06-15).
    Each turn dict supports:
      speaker_id (str), n_words (int), role ('main'|'backchannel'|'interruption'),
      base_f0_hz (float), rate_scale (float, optional), fto_override_ms (float, optional).
    """
    if not turns:
        raise ValueError("turns must be non-empty")
    if not (0.0 <= f0_entrainment_alpha <= 1.0) or base_rate_wps <= 0.0:
        raise ValueError("invalid entrainment alpha or base_rate_wps")

    scheduled: list[dict] = []
    ftos: list[float] = []
    total_overlap_ms = 0.0
    prev_end_ms = 0.0
    prev_f0_hz: float | None = None
    prev_speaker: str | None = None

    for idx, turn in enumerate(turns):
        spk = str(turn["speaker_id"])
        n_words = int(turn["n_words"])
        role = str(turn.get("role", "main"))
        base_f0 = float(turn["base_f0_hz"])
        rate_scale = float(turn.get("rate_scale", 1.0))
        if n_words < 1 or base_f0 <= 0.0 or rate_scale <= 0.0:
            raise ValueError("n_words, base_f0_hz, and rate_scale must be positive")

        dur_ms = (n_words / (base_rate_wps * rate_scale)) * 1000.0
        if idx == 0:
            start_ms = 0.0
            fto_ms = 0.0
            eff_f0 = base_f0
        else:
            if "fto_override_ms" in turn and turn["fto_override_ms"] is not None:
                fto_ms = float(turn["fto_override_ms"])
            elif role == "backchannel":
                fto_ms = -abs(backchannel_overlap_ms)
            elif role == "interruption":
                fto_ms = -abs(interruption_overlap_ms)
            else:
                fto_ms = default_gap_ms

            start_ms = max(0.0, prev_end_ms + fto_ms)
            ftos.append(fto_ms)
            if start_ms < prev_end_ms:
                total_overlap_ms += min(prev_end_ms, start_ms + dur_ms) - start_ms

            # Cross-speaker prosodic entrainment toward preceding interlocutor's f0
            if prev_f0_hz is not None and spk != prev_speaker:
                eff_f0 = (1.0 - f0_entrainment_alpha) * base_f0 + f0_entrainment_alpha * prev_f0_hz
            else:
                eff_f0 = base_f0

        end_ms = start_ms + dur_ms
        scheduled.append(
            {
                "turn_index": idx,
                "speaker_id": spk,
                "role": role,
                "start_ms": round(start_ms, 2),
                "end_ms": round(end_ms, 2),
                "duration_ms": round(dur_ms, 2),
                "fto_ms": round(fto_ms, 2),
                "base_f0_hz": round(base_f0, 2),
                "effective_f0_hz": round(eff_f0, 2),
                "f0_shift_hz": round(eff_f0 - base_f0, 2),
            }
        )
        # Backchannels do not seize the floor clock if the main turn continues beyond them
        if role != "backchannel" or end_ms > prev_end_ms:
            prev_end_ms = max(prev_end_ms, end_ms)
            prev_f0_hz = eff_f0
            prev_speaker = spk

    total_duration_ms = max(item["end_ms"] for item in scheduled)
    overlap_ratio = total_overlap_ms / max(total_duration_ms, 1e-9)
    return {
        "schedule": scheduled,
        "total_duration_ms": float(total_duration_ms),
        "total_overlap_ms": float(total_overlap_ms),
        "overlap_ratio": float(overlap_ratio),
        "mean_fto_ms": float(np.mean(ftos)) if ftos else 0.0,
        "n_overlaps": int(sum(1 for f in ftos if f < 0.0)),
    }


def voicecraft_token_rearrangement(
    tokens: np.ndarray,
    edit_start: int,
    edit_end: int,
    *,
    mask_token: int = -1,
    end_token: int = -2,
    replacement_tokens: np.ndarray | None = None,
) -> dict:
    """[Exact Algorithm] VoiceCraft (arXiv:2403.16973) bidirectional token rearrangement for causal AR editing.

    Textbook anchor: Ch 06 §6.4.3, Eq. (6-21) (E06-16).
    Moves masked edit span [edit_start, edit_end) to the sequence tail:
      rearranged = [left, MASK, right, MASK, edit_span, END]
    so a strictly causal decoder attends to BOTH left and right unedited contexts.
    """
    arr = np.asarray(tokens, dtype=int)  # (T,) or (T, Q) discrete acoustic codec grid
    if arr.ndim not in (1, 2) or arr.shape[0] < 2:
        raise ValueError("tokens must be 1D (T,) or 2D (T, Q) with T >= 2")
    t_len = arr.shape[0]
    if not (0 <= edit_start < edit_end <= t_len):
        raise ValueError("require 0 <= edit_start < edit_end <= T")

    def _sentinel(val: int) -> np.ndarray:
        if arr.ndim == 1:
            return np.array([val], dtype=int)
        return np.full((1, arr.shape[1]), val, dtype=int)

    left = arr[:edit_start]
    span = arr[edit_start:edit_end]
    right = arr[edit_end:]

    rearranged = np.concatenate(
        [left, _sentinel(mask_token), right, _sentinel(mask_token), span, _sentinel(end_token)],
        axis=0,
    )
    prefix_len = left.shape[0] + 1 + right.shape[0] + 1
    # Every token in the generated tail sits at index >= prefix_len, strictly after left & right
    left_visible_all = True if left.shape[0] == 0 else (left.shape[0] - 1 < prefix_len)
    right_start = left.shape[0] + 1
    right_end = right_start + right.shape[0]
    right_visible_all = True if right.shape[0] == 0 else (right_end - 1 < prefix_len)

    new_span = span if replacement_tokens is None else np.asarray(replacement_tokens, dtype=int)
    if arr.ndim == 2 and new_span.ndim == 1:
        raise ValueError("replacement_tokens ndim must match tokens ndim")
    reconstructed = np.concatenate([left, new_span, right], axis=0)

    unedited_left_exact = bool(np.array_equal(reconstructed[:edit_start], left))
    unedited_right_exact = bool(
        np.array_equal(reconstructed[edit_start + new_span.shape[0] :], right)
    )

    return {
        "rearranged": rearranged,
        "prefix_len": int(prefix_len),
        "left_len": int(left.shape[0]),
        "right_len": int(right.shape[0]),
        "orig_span_len": int(span.shape[0]),
        "reconstructed": reconstructed,
        "bidirectional_context_visible": bool(left_visible_all and right_visible_all),
        "unedited_preserved_exact": bool(unedited_left_exact and unedited_right_exact),
    }


# ---------------------------------------------------------------------------
# 4. Segmentation-Free CTC-GOP (GOP-SF, arXiv:2507.16838) vs. Forced-Align GOP
# ---------------------------------------------------------------------------

def _logsumexp_list(vals: Sequence[float], neg_inf: float = -1e30) -> float:
    m = max(vals)
    if m <= neg_inf / 2.0:
        return neg_inf
    return m + math.log(sum(math.exp(v - m) for v in vals if v > neg_inf / 2.0))


def ctc_forward_backward_log(
    log_probs: np.ndarray,
    targets: Sequence[int],
    *,
    blank: int = 0,
) -> dict:
    """[Exact Algorithm] Log-space CTC forward (alpha), backward (beta), total log-likelihood,
    and per-frame state occupation posteriors gamma_t(s).

    Textbook anchor: Ch 06 §6.4.4, Eq. (6-23) (E06-17).
    Verifies sum_s gamma_t(s) == 1 at every frame t = 0..T-1.
    Raises ValueError if no legal path exists, since posteriors are then undefined.
    """
    lp = np.asarray(log_probs, dtype=np.float64)  # (T, V) framewise phoneme log-probs
    if lp.ndim != 2 or lp.shape[0] < 1 or lp.shape[1] < 2:
        raise ValueError("log_probs must have shape (T >= 1, V >= 2)")
    if not np.all(np.isfinite(lp)):
        raise ValueError("log_probs must be finite")
    t_len, vocab = lp.shape
    if not (0 <= blank < vocab):
        raise ValueError("blank index out of range")

    ext = [blank]
    for tok in targets:
        ti = int(tok)
        if not (0 <= ti < vocab) or ti == blank:
            raise ValueError("target tokens must be valid non-blank vocabulary indices")
        ext.extend([ti, blank])
    s_len = len(ext)
    neg_inf = -1e30

    alpha = np.full((t_len, s_len), neg_inf, dtype=np.float64)  # (T, 2U+1) forward log-masses
    alpha[0, 0] = lp[0, ext[0]]
    if s_len > 1:
        alpha[0, 1] = lp[0, ext[1]]

    for t in range(1, t_len):
        for s in range(s_len):
            cands = [alpha[t - 1, s]]
            if s >= 1:
                cands.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                cands.append(alpha[t - 1, s - 2])
            prev = _logsumexp_list(cands, neg_inf)
            if prev > neg_inf / 2.0:
                alpha[t, s] = prev + lp[t, ext[s]]

    end_vals = [alpha[t_len - 1, s_len - 1]]
    if s_len >= 2:
        end_vals.append(alpha[t_len - 1, s_len - 2])
    total_log_prob = _logsumexp_list(end_vals, neg_inf)
    if total_log_prob <= neg_inf / 2.0:
        raise ValueError("target has no legal CTC alignment with representable log probability")

    # Backward beta_t(s): (T, 2U+1) log prob of remaining frames t+1..T-1 starting from state s at t
    beta = np.full((t_len, s_len), neg_inf, dtype=np.float64)  # (T, 2U+1)
    beta[t_len - 1, s_len - 1] = 0.0
    if s_len >= 2:
        beta[t_len - 1, s_len - 2] = 0.0

    for t in range(t_len - 2, -1, -1):
        for s in range(s_len):
            cands = []
            if beta[t + 1, s] > neg_inf / 2.0:
                cands.append(beta[t + 1, s] + lp[t + 1, ext[s]])
            if s + 1 < s_len and beta[t + 1, s + 1] > neg_inf / 2.0:
                cands.append(beta[t + 1, s + 1] + lp[t + 1, ext[s + 1]])
            if (
                s + 2 < s_len
                and ext[s + 2] != blank
                and ext[s + 2] != ext[s]
                and beta[t + 1, s + 2] > neg_inf / 2.0
            ):
                cands.append(beta[t + 1, s + 2] + lp[t + 1, ext[s + 2]])
            if cands:
                beta[t, s] = _logsumexp_list(cands, neg_inf)

    log_gamma = np.where(
        (alpha > neg_inf / 2.0) & (beta > neg_inf / 2.0),
        alpha + beta - total_log_prob,
        neg_inf,
    )
    gamma = np.where(log_gamma > neg_inf / 2.0, np.exp(np.clip(log_gamma, -700.0, 0.0)), 0.0)
    frame_sum_err = float(np.max(np.abs(np.sum(gamma, axis=1) - 1.0)))

    return {
        "ext_labels": ext,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "log_prob": float(total_log_prob),
        "max_frame_posterior_err": frame_sum_err,
    }


def classical_forced_alignment_gop(
    log_probs: np.ndarray,
    alignments: Sequence[tuple[int, int, int]],
    *,
    exclude_blank: bool = True,
    blank: int = 0,
) -> list[dict]:
    """[Exact Algorithm] Classical forced-alignment Goodness of Pronunciation (GOP_FA).

    Textbook anchor: Ch 06 §6.4.4, Eq. (6-22) (E06-17).
    For each aligned phoneme span (phoneme_id, t_start, t_end):
      GOP_FA = (1 / (t_end - t_start)) * sum_{t=t_start}^{t_end-1}
               [ log P(p | x_t) - max_{q in V} log P(q | x_t) ] <= 0.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError("log_probs must be 2D (T, V)")
    t_len, vocab = lp.shape
    if exclude_blank:
        non_blank = [k for k in range(vocab) if k != blank]
        denom_max = np.max(lp[:, non_blank], axis=1)
        best_phon = [non_blank[int(i)] for i in np.argmax(lp[:, non_blank], axis=1)]
    else:
        denom_max = np.max(lp, axis=1)
        best_phon = [int(i) for i in np.argmax(lp, axis=1)]

    results: list[dict] = []
    for p_id, t_start, t_end in alignments:
        if not (0 <= t_start < t_end <= t_len):
            raise ValueError(f"invalid alignment span [{t_start}, {t_end}) for T={t_len}")
        if not (0 <= p_id < vocab):
            raise ValueError(f"phoneme id {p_id} out of bounds")
        diffs = lp[t_start:t_end, p_id] - denom_max[t_start:t_end]
        results.append(
            {
                "phoneme": int(p_id),
                "t_start": int(t_start),
                "t_end": int(t_end),
                "gop_fa": float(np.mean(diffs)),
                "frame_best_phonemes": best_phon[t_start:t_end],
            }
        )
    return results


def ctc_gop_segmentation_free(
    log_probs: np.ndarray,
    canonical_seq: Sequence[int],
    *,
    blank: int = 0,
    include_deletion: bool = False,
) -> dict:
    """[Exact Algorithm] Segmentation-Free CTC Goodness of Pronunciation (GOP-SF, Cao et al., arXiv:2507.16838).

    Textbook anchor: Ch 06 §6.4.4, Eq. (6-23)–(6-24) (E06-17).
    For each position u in canonical_seq = (y_0, ..., y_{U-1}):
      - Evaluates exact CTC marginal log P_CTC(y | X) over ALL valid paths.
      - Substitutes slot u with every non-blank phoneme q in V (and optionally
        deletes slot u) without relying on any hard forced-alignment boundaries.
      - Computes:
          GOP_SF(u)     = log P_CTC(y | X) - log sum_q P_CTC(y_{u<-q} | X) <= 0
          GOP_SF_max(u) = log P_CTC(y | X) - max_q log P_CTC(y_{u<-q} | X) <= 0
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError("log_probs must be 2D (T, V)")
    vocab = lp.shape[1]
    non_blank = [k for k in range(vocab) if k != blank]
    seq = [int(y) for y in canonical_seq]
    if not seq:
        raise ValueError("canonical_seq must be non-empty")

    canon_res = ctc_forward_backward_log(lp, seq, blank=blank)
    canon_ll = canon_res["log_prob"]
    # Finite log emissions: each adjacent repeated label needs a separating blank.
    def reachable(labels: list[int]) -> bool:
        return len(labels) + sum(a == b for a, b in zip(labels, labels[1:])) <= lp.shape[0]

    per_phoneme: list[dict] = []
    for u, p_canon in enumerate(seq):
        alt_lls: dict[int, float] = {}
        n_alternatives = 0
        for q in non_blank:
            if q == p_canon:
                alt_lls[q] = canon_ll
            else:
                mod_seq = list(seq)
                mod_seq[u] = q
                if reachable(mod_seq):
                    n_alternatives += 1
                    alt_lls[q] = ctc_forward_backward_log(lp, mod_seq, blank=blank)["log_prob"]

        cand_vals = list(alt_lls.values())
        del_ll: float | None = None
        if include_deletion:
            # Deleting the sole label leaves the empty transcript, reached by the all-blank path.
            del_seq = seq[:u] + seq[u + 1 :]
            if reachable(del_seq):
                del_ll = ctc_forward_backward_log(lp, del_seq, blank=blank)["log_prob"]
                cand_vals.append(del_ll)

        log_marginal = _logsumexp_list(cand_vals)
        best_q = max(alt_lls.items(), key=lambda kv: kv[1])[0]
        is_deleted = bool(del_ll is not None and del_ll > alt_lls[best_q])
        max_ll = max(cand_vals)
        gop_sf = min(0.0, canon_ll - log_marginal)
        gop_sf_max = min(0.0, canon_ll - max_ll)
        posterior_prob = math.exp(max(gop_sf, -700.0))

        per_phoneme.append(
            {
                "position": u,
                "canonical_phoneme": p_canon,
                "reachable_substitutions": n_alternatives,
                "has_competition": bool(n_alternatives or del_ll is not None),
                "comparison_status": ("substitutions" if n_alternatives else
                                      "deletion_only" if del_ll is not None else "no_alternative"),
                "best_phoneme": int(best_q),
                "gop_sf": float(gop_sf),
                "gop_sf_max": float(gop_sf_max),
                "posterior_prob": float(posterior_prob),
                "is_deleted": is_deleted,
                "is_mispronounced": bool(best_q != p_canon or is_deleted),
                "deletion_log_prob": None if del_ll is None else float(del_ll),
            }
        )

    return {
        "canonical_log_prob": float(canon_ll),
        "max_frame_posterior_err": float(canon_res["max_frame_posterior_err"]),
        "per_phoneme": per_phoneme,
        "mean_gop_sf": float(np.mean([item["gop_sf"] for item in per_phoneme])),
    }


# ---------------------------------------------------------------------------
# 5. TTS Multi-Objective Reward Signal Interface (ZERO RL derivations -> Ch 10)
# ---------------------------------------------------------------------------

def tts_reward_signal_bundle(
    *,
    asr_wer: float,
    sim_o: float,
    duration_ratio: float,
    loop_count: int = 0,
    weights: tuple[float, float, float, float] = (0.45, 0.30, 0.15, 0.10),
) -> dict:
    """[Stylized Model] Compute scalar TTS evaluation / reward signal bundle fed to post-training
    optimizers (RL math & DiffRO/GRPO derivations live exclusively in Ch 10 §10.4).

    Textbook anchor: Ch 06 §6.5.3 (E06-18).
    Components normalized to [0, 1] before weighted aggregation:
      r_intel = clip(1 - asr_wer, 0, 1)
      r_sim   = clip(sim_o, 0, 1)
      r_dur   = exp(-2.0 * |ln(duration_ratio)|)
      r_stab  = exp(-0.75 * loop_count)
    """
    if asr_wer < 0.0 or duration_ratio <= 0.0 or loop_count < 0:
        raise ValueError("require asr_wer >= 0, duration_ratio > 0, loop_count >= 0")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (4,) or np.any(w < 0.0) or not math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-6):
        raise ValueError("weights must be 4 non-negative floats summing to 1.0")

    r_intel = float(np.clip(1.0 - asr_wer, 0.0, 1.0))
    r_sim = float(np.clip(sim_o, 0.0, 1.0))
    r_dur = math.exp(-2.0 * abs(math.log(duration_ratio)))
    r_stab = math.exp(-0.75 * loop_count)
    comps = np.array([r_intel, r_sim, r_dur, r_stab], dtype=np.float64)
    composite = float(w @ comps)
    min_comp = float(np.min(comps))

    return {
        "r_intelligibility": r_intel,
        "r_speaker_sim": r_sim,
        "r_duration": r_dur,
        "r_stability": r_stab,
        "composite_reward": composite,
        "min_component": min_comp,
        "reward_hacking_gap": float(composite - min_comp),
    }
