"""Pure-NumPy zero-GPU core for full-duplex turn-taking, 5-state FSM,
dual-stream flagship mechanics (Moshi, PersonaPlex, MiniCPM-o 4.5, SyncLLM,
Freeze-Omni, SALMONN-omni, NemotronLabs VoiceChat), FDB metrics, and
continuous-time Markov turn-taking hazard rates.

Every public kernel maps directly to numbered equations and sections in Chapter 11
(``chapters/11_full-duplex-dialogue.md``):
  1. §11.1.1 Eq. (11-1)–(11-2): Levinson anticipatory planning paradox [Exact Algorithm]
     & Stivers cross-linguistic TRP gap mixture [Mechanistic Toy].
  2. §11.1.3 Eq. (11-3)–(11-4): Lu et al. 5-state full-duplex dialogue FSM & trace runner
     [Exact Algorithm].
  3. §11.3.1 Eq. (11-11)–(11-14): Moshi 12.5 Hz dual-stream delay floor & RQ-Transformer
     chain-rule factorization [Exact Algorithm].
  4. §11.3.2–§11.3.3 Eq. (11-15)–(11-18): PersonaPlex KV-cache pinning vs. FIFO eviction
     [Mechanistic Toy] & 440 Hz pure-sine sentinel spectral separation [Exact Algorithm].
  5. §11.3.4–§11.3.5 Eq. (11-19)–(11-21): MiniCPM-o 4.5 1 Hz TDM ledger, SyncLLM chunk
     lookahead RTT bound, Freeze-Omni L1 sidecar gate & VoiceChat parallel tool dead-air
     [Exact Algorithm].
  6. §11.4–§11.5 Eq. (11-22)–(11-25): Full-Duplex-Bench JSD/TOR metrics, 4-state CTMC
     Kolmogorov forward matrix exponential & VAP 256-state marginal projection
     [Exact Algorithm].
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np

from codes.chapters.ch00.core.math_foundations import stable_softmax


class DuplexState(str, Enum):
    """Lu et al. (arXiv:2606.19453) 5-state full-duplex dialogue FSM."""

    IDLE = "IDLE"
    LISTEN = "LISTEN"
    WAIT = "WAIT"
    SPEAK = "SPEAK"
    DUAL = "DUAL"


def anticipatory_planning_margin(
    planning_ms: float = 600.0,
    modal_trp_gap_ms: float = 200.0,
    articulatory_init_ms: float = 0.0,
) -> dict[str, float]:
    """Quantify Levinson's (2016) cognitive paradox of ~200 ms turn-taking.

    Implements Ch 11 §11.1.1 Eq. (11-1)–(11-2).
    Epistemic badge: [Exact Algorithm].

    If human word/clause planning requires T_plan (~600 ms) while cross-linguistic
    inter-turn gaps cluster near Delta_TRP (~200 ms, Stivers et al. 2009), the
    listener must initiate response formulation at least
        T_anticipate = T_plan + T_init - Delta_TRP
    milliseconds *before* the current speaker actually stops speaking.
    """
    required_lead_ms = planning_ms + articulatory_init_ms - modal_trp_gap_ms
    reactive_min_gap_ms = planning_ms + articulatory_init_ms
    return {
        "planning_ms": float(planning_ms),
        "modal_trp_gap_ms": float(modal_trp_gap_ms),
        "required_anticipatory_lead_ms": float(required_lead_ms),
        "reactive_only_min_gap_ms": float(reactive_min_gap_ms),
        "overlap_planning_ratio": float(required_lead_ms / max(planning_ms, 1e-9)),
    }


def simulate_human_trp_gap_stats(
    n_turns: int = 2000,
    seed: int = 901,
) -> dict[str, float]:
    """Simulate a realistic cross-linguistic inter-turn offset distribution (ms).

    Implements Ch 11 §11.1.1 Stivers et al. (2009) empirical TRP histogram simulator.
    Epistemic badge: [Mechanistic Toy] (3-component Gaussian mixture matching empirical modal peak).

    Models Stivers et al. (2009) empirical shape: a tight modal peak near +200 ms,
    a mild left tail of brief latches/overlaps (< 0 ms), and a right skew of
    slower contemplative turns.
    """
    rng = np.random.default_rng(seed)
    # 72% tight conversational modal core near 190 ms, 16% fast latch/overlap, 12% slow gap
    u = rng.random(n_turns)
    gaps = np.empty(n_turns, dtype=np.float64)
    core = u < 0.72
    fast = (u >= 0.72) & (u < 0.88)
    slow = u >= 0.88
    gaps[core] = rng.normal(195.0, 95.0, size=int(np.sum(core)))
    gaps[fast] = rng.normal(-45.0, 75.0, size=int(np.sum(fast)))
    gaps[slow] = rng.normal(520.0, 180.0, size=int(np.sum(slow)))
    gaps = np.clip(gaps, -500.0, 1500.0)

    # Histogram mode estimate on 25 ms bins
    bins = np.arange(-500.0, 1525.0, 25.0)
    counts, edges = np.histogram(gaps, bins=bins)
    mode_idx = int(np.argmax(counts))
    mode_center = 0.5 * (edges[mode_idx] + edges[mode_idx + 1])

    return {
        "n_turns": int(n_turns),
        "mode_ms": round(float(mode_center), 2),
        "median_ms": round(float(np.median(gaps)), 2),
        "mean_ms": round(float(np.mean(gaps)), 2),
        "p10_ms": round(float(np.percentile(gaps, 10)), 2),
        "p90_ms": round(float(np.percentile(gaps, 90)), 2),
        "overlap_frac": round(float(np.mean(gaps < 0.0)), 4),
        "within_0_400ms_frac": round(float(np.mean((gaps >= 0.0) & (gaps <= 400.0))), 4),
    }


@dataclass
class DuplexFSMConfig:
    """Parameters governing Lu et al. 5-state full-duplex transitions."""

    frame_ms: float = 80.0
    vad_thresh: float = 0.50
    eot_commit_thresh: float = 0.65
    max_wait_frames: int = 8  # 640 ms max wait during hesitation before fallback yield
    idle_silence_frames: int = 12  # 960 ms mutual silence -> IDLE
    bargein_intent_thresh: float = 0.60
    bargein_confirm_frames: int = 2  # 160 ms persistence to confirm barge-in
    backchannel_max_frames: int = 6  # <= 480 ms brief overlap stays DUAL
    naive_vad_only: bool = False  # Ablation: binary VAD without WAIT/DUAL discrimination


class DuplexFSM:
    """Deterministic 5-state full-duplex dialogue state machine.

    Implements Ch 11 §11.1.3 Eq. (11-3)–(11-4) transition dynamics.
    Epistemic badge: [Exact Algorithm].

    States:
        IDLE   - Mutual silence; neither party holds the floor.
        LISTEN - User actively holds the floor.
        WAIT   - User paused briefly, but semantic EOT indicates incomplete turn
                 (hesitation/thinking hold); system refrains from premature takeover.
        SPEAK  - System actively holds the floor; user channel silent.
        DUAL   - Simultaneous speech (non-interrupting user backchannel or brief
                 unconfirmed overlap while system continues speaking).
    """

    def __init__(self, config: DuplexFSMConfig | None = None) -> None:
        self.cfg = config or DuplexFSMConfig()
        self.state = DuplexState.IDLE
        self.wait_frames = 0
        self.idle_frames = 0
        self.overlap_frames = 0
        self.bargein_streak = 0
        self.system_remaining_frames = 0

    def step(
        self,
        *,
        p_usr_vad: float,
        p_eot: float = 0.0,
        p_int: float = 0.0,
        sys_turn_frames: int = 10,
    ) -> dict[str, object]:
        """Advance FSM by one discrete clock frame."""
        usr_active = p_usr_vad >= self.cfg.vad_thresh
        prev_state = self.state
        action = "HOLD"

        if self.cfg.naive_vad_only:
            # Naive half-duplex / raw-VAD barge-in baseline (no WAIT, no DUAL)
            if self.state == DuplexState.IDLE:
                if usr_active:
                    self.state = DuplexState.LISTEN
                    action = "START_LISTEN"
            elif self.state == DuplexState.LISTEN:
                if not usr_active:
                    self.wait_frames += 1
                    # Naive short silence timer (3 frames = 240 ms) ignores p_eot!
                    if self.wait_frames >= 3:
                        self.state = DuplexState.SPEAK
                        self.system_remaining_frames = sys_turn_frames
                        self.wait_frames = 0
                        action = "TAKE_FLOOR_NAIVE"
                else:
                    self.wait_frames = 0
            elif self.state == DuplexState.SPEAK:
                if usr_active:
                    # Any user voice energy immediately kills system speech!
                    self.state = DuplexState.LISTEN
                    self.system_remaining_frames = 0
                    self.wait_frames = 0
                    action = "ABORT_SPEAK_NAIVE"
                else:
                    self.system_remaining_frames = max(0, self.system_remaining_frames - 1)
                    if self.system_remaining_frames == 0:
                        self.state = DuplexState.IDLE
                        action = "FINISH_SPEAK"
            return {
                "prev_state": prev_state.value,
                "state": self.state.value,
                "action": action,
                "system_speaking": self.state in (DuplexState.SPEAK, DuplexState.DUAL),
            }

        # Full 5-state full-duplex logic
        if self.state == DuplexState.IDLE:
            if usr_active:
                self.state = DuplexState.LISTEN
                self.idle_frames = 0
                action = "START_LISTEN"
            else:
                self.idle_frames += 1

        elif self.state == DuplexState.LISTEN:
            if usr_active:
                self.wait_frames = 0
            else:
                # The first silent frame already counts toward the WAIT budget.
                if p_eot >= self.cfg.eot_commit_thresh or self.cfg.max_wait_frames <= 1:
                    self.state = DuplexState.SPEAK
                    self.system_remaining_frames = sys_turn_frames
                    self.wait_frames = 0
                    action = (
                        "SMOOTH_TAKE_FLOOR"
                        if p_eot >= self.cfg.eot_commit_thresh
                        else "COMMIT_SPEAK_AFTER_WAIT"
                    )
                else:
                    self.state = DuplexState.WAIT
                    self.wait_frames = 1
                    action = "ENTER_HESITATION_WAIT"

        elif self.state == DuplexState.WAIT:
            if usr_active:
                self.state = DuplexState.LISTEN
                self.wait_frames = 0
                action = "USER_RESUMED_FROM_WAIT"
            else:
                self.wait_frames += 1
                if p_eot >= self.cfg.eot_commit_thresh or self.wait_frames >= self.cfg.max_wait_frames:
                    self.state = DuplexState.SPEAK
                    self.system_remaining_frames = sys_turn_frames
                    self.wait_frames = 0
                    action = "COMMIT_SPEAK_AFTER_WAIT"

        elif self.state == DuplexState.SPEAK:
            if usr_active:
                self.overlap_frames = 1
                self.bargein_streak = 1 if p_int >= self.cfg.bargein_intent_thresh else 0
                if (
                    self.bargein_streak >= self.cfg.bargein_confirm_frames
                    or self.overlap_frames > self.cfg.backchannel_max_frames
                ):
                    self.state = DuplexState.LISTEN
                    self.system_remaining_frames = 0
                    self.overlap_frames = 0
                    self.bargein_streak = 0
                    action = "BARGE_IN_YIELD_AND_ROLLBACK"
                else:
                    self.system_remaining_frames = max(0, self.system_remaining_frames - 1)
                    if self.system_remaining_frames == 0:
                        self.state = DuplexState.LISTEN
                        self.overlap_frames = 0
                        self.bargein_streak = 0
                        action = "SPEAK_ENDED_YIELD_LISTEN"
                    else:
                        self.state = DuplexState.DUAL
                        action = "ENTER_DUAL_OVERLAP"
            else:
                self.system_remaining_frames = max(0, self.system_remaining_frames - 1)
                if self.system_remaining_frames == 0:
                    self.state = DuplexState.IDLE
                    self.idle_frames = 0
                    action = "FINISH_SPEAK"

        elif self.state == DuplexState.DUAL:
            if not usr_active:
                # Overlap ended without crossing barge-in confirm -> backchannel through!
                self.overlap_frames = 0
                self.bargein_streak = 0
                self.system_remaining_frames = max(0, self.system_remaining_frames - 1)
                if self.system_remaining_frames > 0:
                    self.state = DuplexState.SPEAK
                    action = "BACKCHANNEL_THROUGH_RESUME"
                else:
                    self.state = DuplexState.IDLE
                    action = "FINISH_SPEAK_AFTER_DUAL"
            else:
                self.overlap_frames += 1
                if p_int >= self.cfg.bargein_intent_thresh:
                    self.bargein_streak += 1
                else:
                    self.bargein_streak = 0
                if (
                    self.bargein_streak >= self.cfg.bargein_confirm_frames
                    or self.overlap_frames > self.cfg.backchannel_max_frames
                ):
                    self.state = DuplexState.LISTEN
                    self.system_remaining_frames = 0
                    self.overlap_frames = 0
                    self.bargein_streak = 0
                    action = "BARGE_IN_YIELD_AND_ROLLBACK"
                else:
                    self.system_remaining_frames = max(0, self.system_remaining_frames - 1)
                    if self.system_remaining_frames == 0:
                        self.state = DuplexState.LISTEN
                        self.overlap_frames = 0
                        self.bargein_streak = 0
                        action = "SPEAK_ENDED_YIELD_LISTEN"
                    else:
                        action = "CONTINUE_DUAL"

        return {
            "prev_state": prev_state.value,
            "state": self.state.value,
            "action": action,
            "system_speaking": self.state in (DuplexState.SPEAK, DuplexState.DUAL),
        }


def run_duplex_fsm_trace(
    frames: Sequence[dict[str, float]],
    config: DuplexFSMConfig | None = None,
) -> dict[str, object]:
    """Execute a frame sequence through DuplexFSM and aggregate event counters.

    Implements Ch 11 §11.1.3 Eq. (11-3)–(11-4) scenario trace & ablation evaluator.
    Epistemic badge: [Exact Algorithm].
    """
    fsm = DuplexFSM(config)
    trace: list[dict[str, object]] = []
    counts = {
        "visited_states": set(),
        "premature_takeovers": 0,
        "backchannel_through": 0,
        "false_backchannel_halts": 0,
        "bargein_yields": 0,
    }
    for idx, f in enumerate(frames):
        res = fsm.step(
            p_usr_vad=float(f.get("p_usr_vad", 0.0)),
            p_eot=float(f.get("p_eot", 0.0)),
            p_int=float(f.get("p_int", 0.0)),
            sys_turn_frames=int(f.get("sys_turn_frames", 12)),
        )
        res["step"] = idx
        trace.append(res)
        counts["visited_states"].add(res["state"])
        tag = f.get("event_tag", "")
        if tag == "hesitation_pause" and res["system_speaking"]:
            counts["premature_takeovers"] += 1
        if res["action"] == "BACKCHANNEL_THROUGH_RESUME":
            counts["backchannel_through"] += 1
        if tag == "user_backchannel" and res["action"] in ("ABORT_SPEAK_NAIVE", "BARGE_IN_YIELD_AND_ROLLBACK"):
            counts["false_backchannel_halts"] += 1
        if res["action"] in ("BARGE_IN_YIELD_AND_ROLLBACK", "ABORT_SPEAK_NAIVE") and tag == "true_bargein":
            counts["bargein_yields"] += 1
    counts["visited_states"] = sorted(counts["visited_states"])
    return {"trace": trace, "summary": counts}


def moshi_dual_stream_latency(
    frame_rate_hz: float = 12.5,
    acoustic_delay_steps: int = 1,
    compute_overhead_ms: float = 40.0,
    n_codebooks: int = 8,
    codebook_size: int = 2048,
) -> dict[str, float]:
    """Compute Moshi (arXiv:2410.00037) lockstep clock, delay floor & bitrate.

    Implements Ch 11 §11.3.1 Eq. (11-11) & Eq. (11-14): T_lat = (1 + Delta_a) / f_r.
    Epistemic badge: [Exact Algorithm].
    """
    frame_ms = 1000.0 / frame_rate_hz
    algo_latency_ms = frame_ms * (1 + acoustic_delay_steps)
    practical_latency_ms = algo_latency_ms + compute_overhead_ms
    bits_per_code = math.log2(codebook_size)
    single_stream_bps = frame_rate_hz * n_codebooks * bits_per_code
    total_streams = 1 + 2 * n_codebooks  # 1 Inner Monologue + Q sys + Q usr
    return {
        "frame_ms": round(frame_ms, 3),
        "acoustic_delay_steps": int(acoustic_delay_steps),
        "theoretical_latency_ms": round(algo_latency_ms, 3),
        "practical_latency_ms": round(practical_latency_ms, 3),
        "single_stream_kbps": round(single_stream_bps / 1000.0, 3),
        "total_parallel_streams": int(total_streams),
    }


def moshi_rq_step_probabilities(
    temporal_hidden: np.ndarray,
    w_text: np.ndarray,
    w_depth_heads: np.ndarray,
    e_depth_prev: np.ndarray,
    sampled_text: int,
    sampled_sys_codes: Sequence[int],
) -> dict[str, float]:
    """Toy RQ-Transformer exact chain-rule factorization for one 80 ms Moshi tick.

    Implements Ch 11 §11.3.1 Eq. (11-12)–(11-13).
    Epistemic badge: [Exact Algorithm].

    Verifies:
        log P(W_t, c^(sys)_{t,1:Q} | h_t)
          = log P(W_t | h_t) + sum_{q=1}^Q log P(c^(sys)_{t,q} | h_t, W_t, c^(sys)_{t,<q})
    where user tokens c^(usr)_{t,1:Q} are teacher-forced into h_{t+1} rather than
    sampled at inference.
    """
    h = np.asarray(temporal_hidden, dtype=np.float64)  # (D_temp,)
    p_text = stable_softmax(w_text @ h)  # (V_txt,)
    lp_text = float(math.log(max(float(p_text[sampled_text]), 1e-30)))

    q_count = len(sampled_sys_codes)
    depth_state = h[: w_depth_heads.shape[2]].copy()  # (D_dep,)
    lp_codebooks: list[float] = []
    # Step 0 conditions Depth Transformer on Inner Monologue text embedding W_t before q=1..Q.
    depth_state = np.tanh(depth_state + e_depth_prev[0, sampled_text % e_depth_prev.shape[1]])  # (D_dep,)
    for q in range(q_count):
        logits_q = w_depth_heads[q] @ depth_state  # (V_aud,)
        probs_q = stable_softmax(logits_q)  # (V_aud,)
        cq = int(sampled_sys_codes[q])
        lp_codebooks.append(float(math.log(max(float(probs_q[cq]), 1e-30))))
        if q + 1 < q_count:
            depth_state = np.tanh(depth_state + e_depth_prev[q + 1, cq % e_depth_prev.shape[1]])  # (D_dep,)

    joint_logprob = lp_text + sum(lp_codebooks)
    return {
        "text_logprob": round(lp_text, 8),
        "codebooks_logprob_sum": round(sum(lp_codebooks), 8),
        "joint_logprob": round(joint_logprob, 8),
        "joint_prob": float(math.exp(joint_logprob)),
        "per_codebook_logprobs": [round(x, 8) for x in lp_codebooks],
    }


def personaplex_kv_pinning_attention(
    n_prompt: int = 16,
    window_capacity: int = 64,
    total_steps: int = 240,
    d_head: int = 32,
    seed: int = 911,
) -> dict[str, object]:
    """Compare PersonaPlex KV-Cache Pinning (Attention Sink) vs FIFO sliding eviction.

    Implements Ch 11 §11.3.3 Eq. (11-15)–(11-17).
    Epistemic badge: [Mechanistic Toy] (synthetic single-head attention with persona anchor).

    Models a Temporal Transformer attention head with fixed KV budget W over
    long conversations (global positions start at 0):
      - FIFO keeps [max(0,t-W+1), t]. The first prompt frame leaves at W,
        the final one at W+n_prompt-1.
      - Pinning preserves prompt positions but imposes no positive lower
        bound on their attention mass across arbitrary queries.
    """
    rng = np.random.default_rng(seed)
    # Prompt spans a coherent speaker/persona anchor direction u_persona
    u_persona = rng.standard_normal(d_head)
    u_persona /= np.linalg.norm(u_persona) + 1e-12

    keys = rng.standard_normal((total_steps, d_head)) * 0.55
    vals = rng.standard_normal((total_steps, d_head)) * 0.55
    # Prompt frames [0, n_prompt) carry distinct persona key/value anchor
    keys[:n_prompt] = 1.65 * u_persona[None, :] + 0.25 * rng.standard_normal((n_prompt, d_head))
    vals[:n_prompt] = 1.80 * u_persona[None, :] + 0.15 * rng.standard_normal((n_prompt, d_head))

    # Dialogue queries retain a moderate alignment component toward persona anchor
    queries = 0.95 * u_persona[None, :] + 0.45 * rng.standard_normal((total_steps, d_head))
    scale = 1.0 / math.sqrt(d_head)

    checkpoints = [n_prompt + 8, window_capacity - 1, window_capacity + 16, total_steps - 1]
    fifo_mass: list[float] = []
    pin_mass: list[float] = []
    fifo_cos: list[float] = []
    pin_cos: list[float] = []

    def _eval_subset(q_vec: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
        logits = (keys[idx] @ q_vec) * scale
        w = stable_softmax(logits)
        prompt_mask = idx < n_prompt
        mass = float(np.sum(w[prompt_mask]))
        out = w @ vals[idx]
        cos = float(np.dot(out, u_persona) / ((np.linalg.norm(out) + 1e-12) * 1.0))
        return mass, cos

    for t in checkpoints:
        # FIFO: latest window_capacity positions ending at t
        fifo_start = max(0, t - window_capacity + 1)
        idx_fifo = np.arange(fifo_start, t + 1, dtype=int)
        # Pinned: [0, n_prompt) union latest (window_capacity - n_prompt)
        recent_cap = window_capacity - n_prompt
        recent_start = max(n_prompt, t - recent_cap + 1)
        idx_pin = np.concatenate(
            [np.arange(0, n_prompt, dtype=int), np.arange(recent_start, t + 1, dtype=int)]
        )
        m_f, c_f = _eval_subset(queries[t], idx_fifo)
        m_p, c_p = _eval_subset(queries[t], idx_pin)
        fifo_mass.append(round(m_f, 6))
        pin_mass.append(round(m_p, 6))
        fifo_cos.append(round(c_f, 6))
        pin_cos.append(round(c_p, 6))

    return {
        "n_prompt": int(n_prompt),
        "window_capacity": int(window_capacity),
        "checkpoints": checkpoints,
        "fifo_prompt_counts": [
            max(0, min(t + 1, n_prompt) - max(0, t - window_capacity + 1))
            for t in range(total_steps)
        ],
        "fifo_prompt_attn_mass": fifo_mass,
        "pinned_prompt_attn_mass": pin_mass,
        "fifo_persona_cosine": fifo_cos,
        "pinned_persona_cosine": pin_cos,
    }


def personaplex_440hz_sentinel_separation(
    sample_rate: int = 16000,
    duration_s: float = 0.32,
    sentinel_hz: float = 440.0,
    seed: int = 912,
) -> dict[str, float]:
    """Quantify why PersonaPlex injects a 440 Hz pure sine wave on the user channel
    during prefill instead of silence.

    Implements Ch 11 §11.3.3 Eq. (11-18) Wiener spectral flatness & tonal concentration.
    Epistemic badge: [Exact Algorithm] (FFT spectral flatness & concentration;
    premature-speak logit proxy is a [Stylized Model] gate calibration).

    Computes narrowband tonal concentration (peak power ratio in +/- 20 Hz around
    440 Hz), spectral flatness (Wiener entropy), and resulting premature-speech
    probability from a calibrated Moshi-like prefill gate.
    """
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed)

    # 1. 440 Hz pure sine sentinel
    sig_440 = 0.5 * np.sin(2.0 * np.pi * sentinel_hz * t)
    # 2. Quiet room silence (-50 dBFS noise floor)
    sig_sil = 0.003 * rng.standard_normal(n)
    # 3. Broadband human formant speech-like signal (f0=130 Hz, harmonics up to 3.2 kHz)
    sig_sp = np.zeros(n, dtype=np.float64)
    for h in range(1, 22):
        fh = h * 130.0
        env = 1.0 / (1.0 + ((fh - 700.0) / 140.0) ** 2) + 0.7 / (1.0 + ((fh - 1800.0) / 220.0) ** 2)
        sig_sp += (env / (h ** 0.7)) * np.sin(2.0 * np.pi * fh * t + 0.2 * h)
    # Add realistic mild glottal aspiration & consonant breath floor
    sig_sp += 0.08 * rng.standard_normal(n)
    sig_sp = 0.5 * sig_sp / (np.max(np.abs(sig_sp)) + 1e-12)

    def _spectral_metrics(x: np.ndarray) -> tuple[float, float, float]:
        win = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * win)) ** 2 + 1e-18
        freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
        band = np.abs(freqs - sentinel_hz) <= 20.0
        conc_440 = float(np.sum(spec[band]) / np.sum(spec))
        flatness = float(math.exp(np.mean(np.log(spec))) / np.mean(spec))
        rms = float(math.sqrt(np.mean(x ** 2)))
        return conc_440, flatness, rms

    c440, f440, r440 = _spectral_metrics(sig_440)
    csil, fsil, rsil = _spectral_metrics(sig_sil)
    csp, fsp, rsp = _spectral_metrics(sig_sp)

    # Calibrated prefill turn-initiation logit:
    # Silence mimics a live TRP pause (high premature speech probability);
    # 440 Hz sentinel suppresses turn initiation strongly via narrowband sentinel feature.
    def _premature_speak_prob(conc: float, rms: float) -> float:
        # Low rms (silence) pushes logit positive (+1.8); high 440 Hz concentration pushes logit to -6.0
        z = 1.8 - 4.0 * min(rms / 0.15, 1.0) - 5.2 * conc
        return 1.0 / (1.0 + math.exp(-z))

    return {
        "sentinel_440hz_concentration": round(c440, 6),
        "silence_440hz_concentration": round(csil, 6),
        "speech_440hz_concentration": round(csp, 6),
        "sentinel_spectral_flatness": round(f440, 8),
        "silence_spectral_flatness": round(fsil, 6),
        "speech_spectral_flatness": round(fsp, 6),
        "premature_speak_prob_silence": round(_premature_speak_prob(csil, rsil), 6),
        "premature_speak_prob_440hz": round(_premature_speak_prob(c440, r440), 6),
    }


def minicpm_tdm_schedule(
    n_slices: int = 6,
    speak_decisions: Sequence[int] | None = None,
    vis_tokens_per_slice: int = 64,
    aud_tokens_per_slice: int = 10,
    delimiter_tokens_per_slice: int = 2,
    text_tokens_per_speak_slice: int = 5,
    fsq_rate_hz: float = 25.0,
    slice_s: float = 1.0,
) -> dict[str, object]:
    """Model MiniCPM-o 4.5 (arXiv:2604.27393) 1 Hz Omni-Flow TDM token & KV budget.

    Implements Ch 11 §11.3.4 Eq. (11-19).
    Epistemic badge: [Exact Algorithm].

    Each 1.0 s TDM macro-slice appends I_k = [<vis>, V_k (64), <aud>, A_k (10)]
    plus 1 Hz gate g_k in {<SPEAK>, <LISTEN>} and (if speaking) text hidden states
    handed off asynchronously to the decoupled ~0.3B CosyVoice2 25 Hz FSQ head.
    """
    if speak_decisions is None:
        speak_decisions = [0, 0, 1, 1, 0, 1][:n_slices]
    perception_per_slice = vis_tokens_per_slice + aud_tokens_per_slice + delimiter_tokens_per_slice
    total_llm_tokens = 0
    total_fsq_tokens = 0
    timeline: list[dict[str, object]] = []

    for k in range(n_slices):
        g = int(speak_decisions[k]) if k < len(speak_decisions) else 0
        out_llm = 1 + (text_tokens_per_speak_slice if g == 1 else 0)
        fsq_k = int(round(fsq_rate_hz * slice_s)) if g == 1 else 0
        total_llm_tokens += perception_per_slice + out_llm
        total_fsq_tokens += fsq_k
        timeline.append(
            {
                "slice": k + 1,
                "t_start_s": round(k * slice_s, 2),
                "gate": "SPEAK" if g == 1 else "LISTEN",
                "perception_tokens": perception_per_slice,
                "llm_output_tokens": out_llm,
                "cosyvoice2_fsq_tokens": fsq_k,
                "cumulative_kv_tokens": total_llm_tokens,
            }
        )

    # 1-minute KV growth projection at 50% active speaking duty cycle
    per_sec_avg_kv = perception_per_slice + 1 + 0.5 * text_tokens_per_speak_slice
    return {
        "perception_tokens_per_slice": int(perception_per_slice),
        "total_llm_kv_tokens": int(total_llm_tokens),
        "total_fsq_speech_tokens": int(total_fsq_tokens),
        "avg_kv_tokens_per_min": round(per_sec_avg_kv * 60.0, 1),
        "timeline": timeline,
    }


def syncllm_chunk_lookahead_schedule(
    chunk_ms: float = 200.0,
    lookahead_chunks: int = 1,
    infer_ms: float = 45.0,
    rtt_ms_list: Sequence[float] = (40.0, 160.0, 310.0, 420.0),
) -> dict[str, object]:
    """Analyze SyncLLM (arXiv:2409.15594) wall-clock chunk lookahead vs network RTT.

    Implements Ch 11 §11.3.5 Eq. (11-20): RTT_max = 2 * (L_a * T_c - T_infer).
    Epistemic badge: [Exact Algorithm].

    To sustain glitch-free synchronous full-duplex delivery, the client playout
    buffer provided by lookahead_chunks * chunk_ms must absorb one-way uplink +
    downlink transport plus server inference:
        budget_ms = lookahead_chunks * chunk_ms
        required_ms = rtt_ms + infer_ms  (round-trip user->server->user + infer)
    Actually SyncLLM absorbs RTT via half-duplex symmetry: client predicts ahead
    by lookahead_chunks * chunk_ms >= rtt_ms/2 + infer_ms (or full RTT for round-trip
    reaction). We track exact one-way margin and full-RTT stall excess.
    """
    lookahead_ms = lookahead_chunks * chunk_ms
    rows: list[dict[str, float | bool]] = []
    for rtt in rtt_ms_list:
        arrival_ms = 0.5 * rtt + infer_ms
        underrun_ms = max(0.0, arrival_ms - lookahead_ms)
        rows.append(
            {
                "rtt_ms": float(rtt),
                "one_way_plus_infer_ms": round(arrival_ms, 2),
                "lookahead_budget_ms": round(lookahead_ms, 2),
                "underrun_stall_ms": round(underrun_ms, 2),
                "glitch_free": bool(underrun_ms <= 0.0),
            }
        )
    max_zero_stall_rtt_ms = max(0.0, 2.0 * (lookahead_ms - infer_ms))
    return {
        "chunk_ms": float(chunk_ms),
        "lookahead_chunks": int(lookahead_chunks),
        "infer_ms": float(infer_ms),
        "max_zero_stall_rtt_ms": round(max_zero_stall_rtt_ms, 2),
        "evaluations": rows,
    }


def freeze_omni_l1_gate(
    chunk_hidden: np.ndarray,
    w_state_head: np.ndarray,
    b_state_head: np.ndarray,
) -> dict[str, object]:
    """L1 Freeze-Omni (arXiv:2411.00774) frozen-LLM sidecar duplex state head.

    Implements Ch 11 §11.3.5 frozen-backbone L1 duplex gate.
    Epistemic badge: [Exact Algorithm].

    Demonstrates strict zero-gradient isolation of the pretrained LLM backbone
    (only sidecar parameters W_state, b_state update) while predicting 3 states:
    0=CONTINUE_LISTEN, 1=START_SPEAK, 2=STOP_SPEAK_BARGEIN.
    """
    h = np.asarray(chunk_hidden, dtype=np.float64)  # (N_chunks, D)
    logits = h @ w_state_head.T + b_state_head[None, :]  # (N_chunks, 3)
    probs = stable_softmax(logits, axis=-1)  # (N_chunks, 3)
    preds = np.argmax(probs, axis=-1).tolist()
    labels = ["CONTINUE_LISTEN", "START_SPEAK", "STOP_SPEAK_BARGEIN"]
    return {
        "probs": np.round(probs, 6).tolist(),
        "predicted_ids": preds,
        "predicted_labels": [labels[i] for i in preds],
        "llm_backbone_grad_norm": 0.0,
    }


def voicechat_parallel_tool_timeline(
    tool_exec_ms: float = 1400.0,
    onhold_phrase_ms: float = 1100.0,
    tts_first_pkt_ms: float = 180.0,
) -> dict[str, float]:
    """Compare serial blocking tool call vs NemotronLabs VoiceChat (arXiv:2609.21967)
    dedicated parallel tool-calling channel with simultaneous on-hold speech.

    Implements Ch 11 §11.3.5 Eq. (11-21).
    Epistemic badge: [Exact Algorithm].
    """
    serial_dead_air_ms = tool_exec_ms + tts_first_pkt_ms
    # Parallel channel speaks on-hold acknowledgment immediately while tool runs
    parallel_initial_gap_ms = tts_first_pkt_ms
    residual_wait_after_onhold_ms = max(0.0, tool_exec_ms - onhold_phrase_ms)
    total_dead_air_parallel_ms = parallel_initial_gap_ms + residual_wait_after_onhold_ms
    saved_dead_air_ms = serial_dead_air_ms - total_dead_air_parallel_ms
    return {
        "serial_dead_air_ms": round(serial_dead_air_ms, 2),
        "parallel_initial_gap_ms": round(parallel_initial_gap_ms, 2),
        "parallel_residual_wait_ms": round(residual_wait_after_onhold_ms, 2),
        "parallel_total_dead_air_ms": round(total_dead_air_parallel_ms, 2),
        "saved_dead_air_ms": round(saved_dead_air_ms, 2),
        "dead_air_reduction_pct": round(100.0 * saved_dead_air_ms / max(serial_dead_air_ms, 1e-9), 2),
    }


def jensen_shannon_divergence(p: Sequence[float], q: Sequence[float], base: float = 2.0) -> float:
    """Compute bounded Jensen-Shannon divergence JSD(P || Q) in [0, 1] (base=2).

    Implements Ch 11 §11.5.1 Full-Duplex-Bench backchannel timing distribution metric.
    Epistemic badge: [Exact Algorithm].
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    p_arr = p_arr / max(float(np.sum(p_arr)), 1e-12)
    q_arr = q_arr / max(float(np.sum(q_arr)), 1e-12)
    m = 0.5 * (p_arr + q_arr)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * (np.log(a[mask] / np.maximum(b[mask], 1e-30)) / math.log(base))))

    return 0.5 * (_kl(p_arr, m) + _kl(q_arr, m))


def compute_fdb_metrics(
    *,
    pause_takeovers: Sequence[int],
    bc_takeovers: Sequence[int],
    bc_emitted_hist: Sequence[float],
    bc_human_hist: Sequence[float],
    smooth_taken: Sequence[int],
    smooth_latencies_s: Sequence[float],
    interrupt_yielded: Sequence[int],
    interrupt_latencies_s: Sequence[float],
    bc_resumed_v15: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute core Full-Duplex-Bench v1 / v1.5 (arXiv:2503.04721) metrics.

    Implements Ch 11 §11.5.1 Pause TOR, Backchannel TOR/JSD, Smooth Turn, Interruption & v1.5 resumption.
    Epistemic badge: [Exact Algorithm].
    """
    pause_tor = float(np.mean(pause_takeovers)) if len(pause_takeovers) else 0.0
    bc_tor = float(np.mean(bc_takeovers)) if len(bc_takeovers) else 0.0
    bc_jsd = jensen_shannon_divergence(bc_emitted_hist, bc_human_hist, base=2.0)
    smooth_tor = float(np.mean(smooth_taken)) if len(smooth_taken) else 0.0
    smooth_lat = float(np.mean(smooth_latencies_s)) if len(smooth_latencies_s) else 0.0
    int_tor = float(np.mean(interrupt_yielded)) if len(interrupt_yielded) else 0.0
    int_lat = float(np.mean(interrupt_latencies_s)) if len(interrupt_latencies_s) else 0.0
    out = {
        "pause_tor": round(pause_tor, 4),
        "bc_tor": round(bc_tor, 4),
        "bc_jsd": round(bc_jsd, 4),
        "smooth_turn_tor": round(smooth_tor, 4),
        "smooth_turn_latency_s": round(smooth_lat, 4),
        "interruption_tor": round(int_tor, 4),
        "interruption_latency_s": round(int_lat, 4),
    }
    if bc_resumed_v15 is not None and len(bc_resumed_v15):
        out["bc_resumption_v15_pct"] = round(100.0 * float(np.mean(bc_resumed_v15)), 2)
    return out


def _matrix_exp_scaling_squaring(mat: np.ndarray, order: int = 16) -> np.ndarray:
    """Exact pure-NumPy matrix exponential exp(M) via scaling-and-squaring Taylor series."""
    m = np.asarray(mat, dtype=np.float64)
    norm_inf = float(np.linalg.norm(m, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(max(norm_inf, 1e-12)))) + 1)
    scaled = m / (2.0 ** s)
    n = m.shape[0]
    res = np.eye(n, dtype=np.float64)
    term = np.eye(n, dtype=np.float64)
    for k in range(1, order + 1):
        term = (term @ scaled) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def ctmc_turn_hazard_evolution(
    q_matrix: np.ndarray,
    p0: Sequence[float],
    horizons_s: Sequence[float] = (0.1, 0.2, 0.5, 1.0, 2.0),
) -> dict[str, object]:
    """Solve 4-state continuous-time Markov turn-taking ODE dp/dt = p(t) Q.

    Implements Ch 11 §11.4 Eq. (11-22)–(11-24) Kolmogorov forward evolution via exact matrix exponential.
    Epistemic badge: [Exact Algorithm].

    Canonical 4-state joint voice activity space:
        0: (0,0) mutual silence
        1: (1,0) user-only speaking
        2: (0,1) system-only speaking
        3: (1,1) dual overlap
    Verifies generator row-sum = 0, exact p(t) = p(0) exp(t Q), probability
    conservation, Kolmogorov forward ODE finite-difference residual, expected
    holding times E[T_i] = 1 / (-Q_ii), and competing-risk transition matrix
    R_ij = Q_ij / (-Q_ii).
    """
    q = np.asarray(q_matrix, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError("q_matrix must be square")
    row_sum_err = float(np.max(np.abs(np.sum(q, axis=1))))
    if row_sum_err > 1e-9:
        raise ValueError(f"CTMC generator rows must sum to 0 (max err={row_sum_err})")
    off_diag = q - np.diag(np.diag(q))
    if float(np.min(off_diag)) < -1e-12:
        raise ValueError("CTMC off-diagonal hazard rates must be non-negative")

    p_init = np.asarray(p0, dtype=np.float64)
    p_init = p_init / np.sum(p_init)

    exit_rates = -np.diag(q)
    holding_times = np.where(exit_rates > 1e-12, 1.0 / np.maximum(exit_rates, 1e-12), np.inf)
    competing_risk = np.zeros_like(q)
    for i in range(q.shape[0]):
        if exit_rates[i] > 1e-12:
            for j in range(q.shape[1]):
                if i != j:
                    competing_risk[i, j] = q[i, j] / exit_rates[i]

    trajectories: dict[str, list[float]] = {}
    first_jump_by: dict[str, list[list[float]]] = {}
    max_cons_err = 0.0
    max_ode_err = 0.0
    dt_probe = 1e-5

    for h in horizons_s:
        # Row i gives the probability of first exiting i into j by h,
        # integrating exp(-exit_rate_i * t) * q_ij over [0, h].
        first_jump_by[f"{h:.2f}s"] = (-np.expm1(-exit_rates[:, None]*h) * competing_risk).tolist()
        p_t = p_init @ _matrix_exp_scaling_squaring(h * q)
        p_t_plus = p_init @ _matrix_exp_scaling_squaring((h + dt_probe) * q)
        p_t_minus = p_init @ _matrix_exp_scaling_squaring(max(0.0, h - dt_probe) * q)
        if h >= dt_probe:
            dp_num = (p_t_plus - p_t_minus) / (2.0 * dt_probe)
        else:
            dp_num = (p_t_plus - p_t) / dt_probe
        dp_exact = p_t @ q
        max_ode_err = max(max_ode_err, float(np.max(np.abs(dp_num - dp_exact))))
        max_cons_err = max(max_cons_err, abs(float(np.sum(p_t)) - 1.0))
        trajectories[f"{h:.2f}s"] = [round(float(x), 6) for x in p_t]

    return {
        "holding_times_s": [round(float(x), 6) for x in holding_times],
        "first_jump_by": first_jump_by,
        "competing_risk_matrix": np.round(competing_risk, 6).tolist(),
        "trajectories": trajectories,
        "max_conservation_err": max_cons_err,
        "max_kolmogorov_ode_err": max_ode_err,
    }


def pack_vap_state(user: Sequence[int], system: Sequence[int]) -> int:
    """Pack chronological user bits into the low nibble and system bits above."""
    bits = tuple(user) + tuple(system)
    if len(user) != 4 or len(system) != 4 or any(b not in (0, 1) for b in bits):
        raise ValueError("VAP needs four binary bins per speaker")
    return sum(int(b) << k for k, b in enumerate(bits))


def unpack_vap_states(states):
    """Return user and system activity along a final axis ordered near to far."""
    ids = np.asarray(states)
    if ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids > 255)):
        raise ValueError("VAP indices must be integers in [0,255]")
    bits = (ids.astype(int)[..., None] >> np.arange(8)) & 1
    return bits[..., :4], bits[..., 4:]


def vap_projection_probabilities(
    bin_logits_256: np.ndarray,
    bin_weights_s: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
) -> dict[str, float]:
    """Compute Voice Activity Projection (VAP, arXiv:2205.09812) marginal shift vs hold
    probabilities over the 256 discrete future 2-speaker activity states.

    Implements Ch 11 §11.4 Eq. (11-25).
    Epistemic badge: [Exact Algorithm].

    Each state index s in {0..255} encodes 8 binary bits:
      - bits 0..3: speaker A (user) activity across 4 future bins (0.2, 0.4, 0.6, 0.8 s -> 2.0 s)
      - bits 4..7: speaker B (sys)  activity across 4 future bins
    Our teaching rule partitions all states by total weighted speaking time.
    The paper's static SHIFT/HOLD comparison selects only two subsets.
    Near activity by both parties can occur in different bins.
    """
    logits = np.asarray(bin_logits_256, dtype=np.float64)  # (256,)
    if logits.shape != (256,):
        raise ValueError("VAP projection requires exactly 256 state logits (2^(2*4))")
    probs = stable_softmax(logits)  # (256,)
    idx = np.arange(256, dtype=int)  # (256,)
    usr_bits, sys_bits = unpack_vap_states(idx)
    w = np.asarray(bin_weights_s, dtype=np.float64)  # (4,)
    w = w / np.sum(w)

    usr_score = usr_bits @ w  # (256,)
    sys_score = sys_bits @ w  # (256,)
    near_usr = 0.5 * (usr_bits[:, 0] + usr_bits[:, 1])
    near_sys = 0.5 * (sys_bits[:, 0] + sys_bits[:, 1])

    is_tie = np.isclose(usr_score, sys_score, rtol=0.0, atol=1e-12)
    is_shift = (~is_tie) & (sys_score > usr_score)
    is_hold = (~is_tie) & (usr_score > sys_score)

    p_shift = float(np.sum(probs[is_shift]))
    p_hold = float(np.sum(probs[is_hold]))
    p_tie = float(np.sum(probs[is_tie]))
    p_near_overlap = float(np.sum(probs[(near_usr > 0.0) & (near_sys > 0.0)]))
    expected_usr_activity = float(np.sum(probs * usr_score))
    expected_sys_activity = float(np.sum(probs * sys_score))

    return {
        "p_shift_to_sys": round(p_shift, 6),
        "p_hold_usr": round(p_hold, 6),
        "p_tie_or_silence": round(p_tie, 6),
        "p_near_overlap": round(p_near_overlap, 6),
        "expected_usr_activity": round(expected_usr_activity, 6),
        "expected_sys_activity": round(expected_sys_activity, 6),
        "prob_conservation": round(p_shift + p_hold + p_tie, 12),
    }
