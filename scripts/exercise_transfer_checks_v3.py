#!/usr/bin/env python3
"""Independent parameter-sweep transfer probes across G01-G40 v3 kernels.

Every probe calls an underlying pure-NumPy kernel in ``codes/kernels/g01..g40``
under multiple explicit non-default parameter regimes and checks the observed
output against an independent closed-form formula, finite-difference derivative,
exact reference implementation, or algebraic invariant — preventing hardcoded
constant shortcuts.

Usage:
    .venv/bin/python scripts/exercise_transfer_checks_v3.py --check
    .venv/bin/python scripts/exercise_transfer_checks_v3.py --check --id G08
"""
from __future__ import annotations

import argparse
import json
import math
from math import comb, cos, exp, log, log10, pi, sin, sqrt
from pathlib import Path
import sys
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.kernels import (
    g01_stft_cola_ola as g01,
    g02_mel_filterbank_diag as g02,
    g03_sro_clock_drift as g03,
    g04_pitch_yin_cmndf as g04,
    g05_cepstrum_lpc_mfcc as g05,
    g06_spectral_wiener_se as g06,
    g07_vad_schmitt_fsm as g07,
    g08_cache_aware_chunk_attn as g08,
    g09_ctc_forward_backward as g09,
    g10_ctc_prefix_beam as g10,
    g11_shallow_fusion_ilme as g11,
    g12_pruned_rnnt_tdt as g12,
    g13_whisper_seek_window as g13,
    g14_tcpgen_trie_bias as g14,
    g15_ctc_viterbi_forced_align as g15,
    g16_speaker_aam_asnorm_eer as g16,
    g17_powerset_diar_cpwer_der as g17,
    g18_bbpe_vocab_offset as g18,
    g19_tmrope_3d_interleaved as g19,
    g20_moe_modality_balance as g20,
    g21_gated_deltanet_wy as g21,
    g22_rope_decay_reinject as g22,
    g23_audiosae_sarsteer_svd as g23,
    g24_vq_ste_ema_fsq as g24,
    g25_griffin_lim_phase as g25,
    g26_pbfdaf_aec_dtd as g26,
    g27_vap_turn_projection as g27,
    g28_moshi_dual_stream_step as g28,
    g29_xgrammar_fsm_mask as g29,
    g30_flash_online_softmax as g30,
    g31_paged_prefix_async_prefill as g31,
    g32_speculative_exact_sample as g32,
    g33_varlen_packing_tmrope_reset as g33,
    g34_lora_molora_routing as g34,
    g35_six_rlvr_kl_k3 as g35,
    g36_mgrd_duplexpo_counterfactual as g36,
    g37_min_tdcf_mcadams_watermark as g37,
    g38_sisdr_stoi_lufs_blind as g38,
    g39_otcfm_bimodal_euler_heun as g39,
    g40_gcc_phat_mvdr_foa as g40,
)
from scripts.exercise_numeric_checks import matches


ProbeRow = tuple[str, str, str, Any, Any, float]


def alternate_inputs_v3(selected: str | None = None) -> Iterator[ProbeRow]:
    """Yield (probe_id, scenario, field, observed, expected, atol) across all 40 G01-G40 kernels."""
    # 1. G01: COLA hop sweep & STFT/iSTFT perfect reconstruction
    if selected in (None, "G01"):
        for hop, expect_cola in ((1, True), (2, True), (4, False)):
            env = g01.cola_envelope(win_length=8, hop_length=hop, n_frames=16, periodic=True, power=2)
            yield "G01", f"N=8,H={hop},power=2", "is_cola", bool(env["is_cola"]), expect_cola, 0.0
        rng = np.random.default_rng(101)
        sig = rng.standard_normal(512)
        spec = g01.stft(sig, n_fft=64, hop_length=16, win_length=64, periodic=True, center=True)
        rec = g01.istft(spec, hop_length=16, win_length=64, length=len(sig), periodic=True, center=True)
        yield "G01", "N=64,H=16,roundtrip", "max_abs_err", float(np.max(np.abs(rec - sig))), 0.0, 1e-12

    # 2. G02: Slaney 0 dead bands across multiple n_fft values
    if selected in (None, "G02"):
        for n_fft in (256, 400, 512, 1024):
            diag = g02.diagnose_mel_filterbank(
                sample_rate=16000, n_fft=n_fft, n_mels=80, f_min=0.0, f_max=8000.0, scale="slaney", norm="slaney"
            )
            yield "G02", f"16k,80mel,slaney,n_fft={n_fft}", "dead_band_count", int(diag["dead_band_count"]), 0, 0.0

    # 3. G03: SRO linear drift across ppm values
    if selected in (None, "G03"):
        for df_hz in (0.0, 2.4, 4.8):
            fs_nom = 48000.0
            dur = 120.0
            res = g03.simulate_sro_drift(fs_nominal=fs_nom, fs_actual=fs_nom + df_hz, duration_s=dur, target_aec_fs=16000.0)
            expected_ppm = 1e6 * df_hz / fs_nom
            expected_drift = df_hz * dur
            yield "G03", f"df={df_hz}Hz,T={dur}s", "sro_ppm", float(res["sro_ppm"]), expected_ppm, 1e-9
            yield "G03", f"df={df_hz}Hz,T={dur}s", "drift_samples", float(res["drift_samples_nominal"]), expected_drift, 1e-9

    # 4. G04: YIN CMNDF exact f0 recovery across non-default integer-period pitches & d'[0]=1 invariant
    if selected in (None, "G04"):
        sr = 16000.0
        n = np.arange(1024, dtype=np.float64)
        for f0_true in (160.0, 250.0, 320.0):
            frame = np.sin(2.0 * pi * f0_true * n / sr)
            est = g04.estimate_f0_yin(frame, sample_rate=sr, f_min=60.0, f_max=500.0, threshold=0.1)
            yield "G04", f"sine_{int(f0_true)}Hz", "f0_hz", float(est["f0_hz"]), f0_true, 0.5
        _, cmndf = g04.yin_cmndf(np.sin(2.0 * pi * 250.0 * n / sr), k_max=128)
        yield "G04", "cmndf_zero_lag", "d_prime_0", float(cmndf[0]), 1.0, 1e-12

    # 5. G05: Levinson-Durbin AR(1) parameter sweep & DCT-II orthogonality
    if selected in (None, "G05"):
        for r0, r1 in ((4.0, 2.0), (10.0, -6.0), (5.0, 0.0)):
            a_coeffs, _k_refl, err = g05.levinson_durbin(np.array([r0, r1], dtype=np.float64), order=1)
            exp_a1 = -r1 / r0
            exp_e1 = r0 * (1.0 - (r1 / r0) ** 2)
            yield "G05", f"r=[{r0},{r1}]", "a1", float(a_coeffs[1]), exp_a1, 1e-12
            yield "G05", f"r=[{r0},{r1}]", "E1", float(err), exp_e1, 1e-12
        dct = g05.ortho_dct2_matrix(16, 16)
        yield "G05", "DCT-II 16x16", "ortho_err", float(np.max(np.abs(dct @ dct.T - np.eye(16)))), 0.0, 1e-12

    # 5. G06: Wiener gain sweep xi / (1 + xi)
    if selected in (None, "G06"):
        for xi in (0.25, 1.0, 3.0, 9.0):
            g_val = float(g06.wiener_gain(xi))
            yield "G06", f"xi={xi}", "gain", g_val, xi / (1.0 + xi), 1e-12

    # 6. G07: Schmitt VAD hysteresis sweep (low theta_off bridges pause; high theta_off splits)
    if selected in (None, "G07"):
        probs = np.array([0.1, 0.8, 0.8, 0.4, 0.4, 0.8, 0.8, 0.1, 0.1], dtype=np.float64)
        segs_low = g07.schmitt_vad_fsm(probs, theta_on=0.7, theta_off=0.3, min_speech_frames=1, min_silence_frames=1, pad_frames=0)
        segs_high = g07.schmitt_vad_fsm(probs, theta_on=0.7, theta_off=0.5, min_speech_frames=1, min_silence_frames=1, pad_frames=0)
        yield "G07", "theta_off=0.3 (bridge)", "n_segments", len(segs_low["segments"]), 1, 0.0
        yield "G07", "theta_off=0.5 (split)", "n_segments", len(segs_high["segments"]), 2, 0.0

    # 7. G08: Cache-Aware streaming chunk parity across left_context sweep (< 1e-12)
    if selected in (None, "G08"):
        rng = np.random.default_rng(208)
        x = rng.standard_normal((15, 8))
        params = g08._init_block_params(d_model=8, n_heads=2, conv_kernel=3, seed=208)
        for lc in (0, 2, 4):
            y_full = g08.full_sequence_chunk_block(x, params, chunk_size=3, left_context=lc, right_context=0)
            y_stream, _ = g08.streaming_chunk_block(x, params, chunk_size=3, left_context=lc, right_context=0)
            yield "G08", f"chunk=3,left_ctx={lc}", "max_abs_diff", float(np.max(np.abs(y_full - y_stream))), 0.0, 1e-12

    # 8. G09: CTC forward-backward analytic gradient vs central finite differences
    if selected in (None, "G09"):
        rng = np.random.default_rng(209)
        for target in ([1], [1, 2]):
            logits = rng.standard_normal((5, 4))
            res = g09.ctc_forward_backward(logits, target=target, blank_id=0)
            grad = res["grad_logits"]
            eps = 1e-6
            fd = np.zeros_like(logits)
            for t in range(logits.shape[0]):
                for c in range(logits.shape[1]):
                    lp = logits.copy()
                    lm = logits.copy()
                    lp[t, c] += eps
                    lm[t, c] -= eps
                    fd[t, c] = (
                        g09.ctc_forward_backward(lp, target=target, blank_id=0)["loss"]
                        - g09.ctc_forward_backward(lm, target=target, blank_id=0)["loss"]
                    ) / (2.0 * eps)
            yield "G09", f"T=5,V=4,target={target}", "max_fd_err", float(np.max(np.abs(grad - fd))), 0.0, 1e-6

    # 10. G10: CTC Prefix Beam exact 2-frame marginal 1 - p0*q0 vs greedy blank trap
    if selected in (None, "G10"):
        for p0, q0, exp_greedy in ((0.4, 0.4, (1,)), (0.55, 0.55, ())):
            probs = np.array([[p0, 1.0 - p0], [q0, 1.0 - q0]], dtype=np.float64)
            lp = np.log(probs)
            greedy = g10.ctc_greedy_decode(lp, blank_id=0)
            beams = g10.ctc_prefix_beam_search(lp, beam_size=4, blank_id=0)
            top = beams[0]
            yield "G10", f"p0={p0},q0={q0}", "greedy_tokens", list(greedy), list(exp_greedy), 0.0
            yield "G10", f"p0={p0},q0={q0}", "beam_top_prefix", list(top["prefix"]), [1], 0.0
            yield "G10", f"p0={p0},q0={q0}", "acoustic_prob", float(top["acoustic_prob"]), 1.0 - p0 * q0, 1e-12

    # 11. G11: ILME lambda_ilm sweep flips ranking from y1 -> y2 -> hallucinated y3
    if selected in (None, "G11"):
        cands = [
            {"id": "y1", "text": "a b", "log_p_asr": -2.0, "log_p_ilm": -1.0, "log_p_elm": -4.0, "length": 2},
            {"id": "y2", "text": "c d", "log_p_asr": -3.0, "log_p_ilm": -4.0, "log_p_elm": -1.0, "length": 2},
            {"id": "y3", "text": "e f g h", "log_p_asr": -8.0, "log_p_ilm": -15.0, "log_p_elm": -10.0, "length": 4},
        ]
        for lam_ilm, lam_ext, expected_winner in ((0.0, 0.0, "y1"), (0.5, 0.5, "y2"), (1.0, 0.2, "y3")):
            out = g11.rescore_hypotheses(cands, lam_ilm=lam_ilm, lam_ext=lam_ext, beta_len=0.0)
            yield "G11", f"lam_ilm={lam_ilm},lam_ext={lam_ext}", "best_id", str(out["best_id"]), expected_winner, 0.0

    # 10. G12: TDT blank forbids d=0 and renormalizes positive durations to 1
    if selected in (None, "G12"):
        for w in ([0.2, 0.6, 0.2], [0.5, 0.25, 0.25]):
            d_blank = g12.tdt_duration_distribution(np.array(w, dtype=np.float64), is_blank=True)
            exp_p1 = w[1] / (w[1] + w[2])
            yield "G12", f"weights={w},blank", "p_d0", float(d_blank[0]), 0.0, 1e-12
            yield "G12", f"weights={w},blank", "p_d1", float(d_blank[1]), exp_p1, 1e-12
            yield "G12", f"weights={w},blank", "prob_sum", float(np.sum(d_blank)), 1.0, 1e-12

    # 13. G13: Whisper seek realignment, anti-deadlock forced advance & compression-ratio gate
    if selected in (None, "G13"):
        adv_open = g13.advance_seek(0, 6000, [], trailing_open_timestamp=14.2, window_frames=3000)
        yield "G13", "trailing_open=14.2s", "next_seek", int(adv_open["next_seek"]), 1420, 0.0
        adv_dead = g13.advance_seek(0, 6000, [], trailing_open_timestamp=0.0, window_frames=3000)
        yield "G13", "delta_seek=0_guard", "forced_advance", bool(adv_dead["forced_advance"]), True, 0.0
        yield "G13", "delta_seek=0_guard", "next_seek", int(adv_dead["next_seek"]), 3000, 0.0
        gate_rep = g13.evaluate_three_gates("hello " * 30, avg_logprob=-0.1, no_speech_prob=0.05)
        yield "G13", "30x_repetition", "cr_failed", bool(gate_rep["cr_failed"]), True, 0.0
        yield "G13", "30x_repetition", "needs_fallback", bool(gate_rep["needs_fallback"]), True, 0.0

    # 14. G14: TCPGen pointer mixing preserves unit simplex and falls back cleanly on OOB
    if selected in (None, "G14"):
        p_base = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
        for gate in (0.0, 0.5, 0.9):
            res = g14.tcpgen_pointer_mix(
                p_base=p_base,
                valid_tokens=[1],
                ptr_logits_valid=[2.0],
                ptr_logit_oob=-2.0,
                raw_ptr_gate=gate,
            )
            p_final = np.asarray(res["p_final"], dtype=np.float64)
            yield "G14", f"gate={gate}", "prob_sum", float(np.sum(p_final)), 1.0, 1e-12
            if gate == 0.0:
                yield "G14", "gate=0.0", "base_exact_err", float(np.max(np.abs(p_final - p_base))), 0.0, 1e-12

    # 12. G15: CTC-Viterbi forced alignment distinguishes repeated 'aa' vs distinct 'ab'
    if selected in (None, "G15"):
        # Emission favors token 1 on t=0,1 and token 2 on t=2,3; blank (0) has penalty -2
        em_aa = np.array([
            [-2.0, -1.0, -5.0],
            [-1.0, -1.0, -5.0],
            [-2.0, -1.0, -5.0],
            [-1.0, -1.0, -5.0],
        ], dtype=np.float64)
        res_aa = g15.ctc_viterbi_forced_align(em_aa, target=[1, 1], blank_id=0)
        # Must visit blank (state 2) between two identical '1' symbols
        yield "G15", "target=[1,1] (aa)", "visits_inter_blank", (2 in list(res_aa["state_path"])), True, 0.0

        em_ab = np.array([
            [-5.0, -0.5, -5.0],
            [-5.0, -0.5, -5.0],
            [-5.0, -5.0, -0.5],
            [-5.0, -5.0, -0.5],
        ], dtype=np.float64)
        res_ab = g15.ctc_viterbi_forced_align(em_ab, target=[1, 2], blank_id=0)
        # Distinct 'ab' can skip inter-symbol blank (state 2) directly from state 1 -> state 3
        yield "G15", "target=[1,2] (ab)", "skips_inter_blank", (2 not in list(res_ab["state_path"])), True, 0.0

    # 13. G16: AAM-Softmax margin monotonicity & AS-Norm exact closed form
    if selected in (None, "G16"):
        emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        w = np.array([[0.8, 0.6], [0.6, 0.8]], dtype=np.float64)
        labels = np.array([0, 1], dtype=np.int64)
        l0 = float(g16.aam_softmax_loss(emb, w, labels, scale=10.0, margin=0.0)["aam_loss"])
        l2 = float(g16.aam_softmax_loss(emb, w, labels, scale=10.0, margin=0.2)["aam_loss"])
        yield "G16", "margin 0.0->0.2", "loss_strictly_increases", (l2 > l0), True, 0.0
        asn = g16.as_norm_score(0.8, np.array([0.2, 0.4]), np.array([0.1, 0.3]), top_k=2, eps=0.0)
        # mean1=0.3, std1=0.1 -> z1=5.0; mean2=0.2, std2=0.1 -> z2=6.0 -> avg=5.5
        yield "G16", "cohort([.2,.4],[.1,.3])", "as_norm", float(asn["as_norm_score"]), 5.5, 1e-9

    # 14. G17: Powerset class counts & tcpWER collar step transition
    if selected in (None, "G17"):
        for n_spk in (2, 3, 4):
            _mat, labels_ps = g17.build_powerset_mapping(num_speakers=n_spk, max_overlap=2)
            expected_classes = 1 + comb(n_spk, 1) + comb(n_spk, 2)
            yield "G17", f"S={n_spk},max_ov=2", "num_classes", len(labels_ps), expected_classes, 0.0
        ref = [("hello", 0.0, 0.5)]
        hyp = [("hello", 2.0, 2.5)]
        e_tight = int(g17.time_constrained_edit_distance(ref, hyp, collar=1.0))
        e_wide = int(g17.time_constrained_edit_distance(ref, hyp, collar=2.5))
        yield "G17", "shift=2s,collar=1.0s", "edits", e_tight, 2, 0.0
        yield "G17", "shift=2s,collar=2.5s", "edits", e_wide, 0, 0.0

    # 15. G18: BBPE audio token offset encode/decode roundtrip
    if selected in (None, "G18"):
        for q, k in ((0, 0), (2, 513), (7, 2047)):
            gid = g18.encode_audio_token(q, k, v_txt=151936, v_audio=2048, num_codebooks=8)
            exp_gid = 151936 + q * 2048 + k
            domain, dec_q, dec_k = g18.decode_global_token(
                gid, v_txt=151936, v_audio=2048, num_codebooks=8, v_special=0
            )
            yield "G18", f"q={q},k={k}", "global_id", int(gid), exp_gid, 0.0
            yield "G18", f"q={q},k={k}", "decoded", [str(domain), int(dec_q), int(dec_k)], ["audio", q, k], 0.0

    # 16. G19: TMRoPE base scaling ratio (B_high / B_low)^(2j/d_h)
    if selected in (None, "G19"):
        wl_low = g19.tmrope_wavelengths_sec(d_head=128, base=1e4, dt_tick=0.08, ticks_per_step=1)
        wl_high = g19.tmrope_wavelengths_sec(d_head=128, base=1e6, dt_tick=0.08, ticks_per_step=1)
        for j in (15, 31, 63):
            obs_ratio = float(wl_high[j] / wl_low[j])
            exp_ratio = (1e6 / 1e4) ** (2 * j / 128.0)
            yield "G19", f"base 1e4->1e6,j={j}", "wavelength_ratio", obs_ratio, exp_ratio, 1e-9

    # 17. G20: MoE load-balance loss equals 1 for uniform and E for full collapse
    if selected in (None, "G20"):
        for n_exp in (4, 8):
            probs_uni = np.full((n_exp * 2, n_exp), 1.0 / n_exp, dtype=np.float64)
            sel_uni = np.tile(np.arange(n_exp), 2)
            l_uni = float(g20.compute_load_balance_loss(probs_uni, sel_uni, num_experts=n_exp)["loss"])
            probs_col = np.zeros((n_exp * 2, n_exp), dtype=np.float64)
            probs_col[:, 0] = 1.0
            sel_col = np.zeros(n_exp * 2, dtype=np.int64)
            l_col = float(g20.compute_load_balance_loss(probs_col, sel_col, num_experts=n_exp)["loss"])
            yield "G20", f"E={n_exp},uniform", "loss", l_uni, 1.0, 1e-12
            yield "G20", f"E={n_exp},collapse", "loss", l_col, float(n_exp), 1e-12

    # 18. G21: Gated DeltaNet WY chunkwise vs recurrent exact parity (< 1e-12)
    if selected in (None, "G21"):
        rng = np.random.default_rng(221)
        t_len, dk, dv = 16, 6, 4
        q = rng.standard_normal((t_len, dk))
        k = rng.standard_normal((t_len, dk))
        k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-12)
        v = rng.standard_normal((t_len, dv))
        for a_val, b_val in ((0.7, 0.5), (1.0, 1.0)):
            alpha = np.full(t_len, a_val, dtype=np.float64)
            beta = np.full(t_len, b_val, dtype=np.float64)
            y_rec, s_rec = g21.gated_deltanet_recurrent(q, k, v, alpha, beta)
            y_wy, s_wy = g21.gated_deltanet_chunkwise_wy(q, k, v, alpha, beta, chunk_size=4)
            yield "G21", f"alpha={a_val},beta={b_val}", "out_diff", float(np.max(np.abs(y_rec - y_wy))), 0.0, 1e-12
            yield "G21", f"alpha={a_val},beta={b_val}", "state_diff", float(np.max(np.abs(s_rec - s_wy))), 0.0, 1e-12

    # 22. G22: RoPE distance kernel K(0)=1, even symmetry K(-d)=K(d) & duration-conserving merge
    if selected in (None, "G22"):
        for d_head, base in ((64, 1e4), (128, 1e6)):
            k0 = float(g22.rope_distance_kernel(0.0, d_head=d_head, base=base))
            kp = float(g22.rope_distance_kernel(17.5, d_head=d_head, base=base))
            km = float(g22.rope_distance_kernel(-17.5, d_head=d_head, base=base))
            yield "G22", f"d={d_head},base={base:.0e}", "kernel_at_zero", k0, 1.0, 1e-12
            yield "G22", f"d={d_head},base={base:.0e}", "even_sym_err", abs(kp - km), 0.0, 1e-12
        feats = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        dts = np.array([0.05, 0.07, 0.11], dtype=np.float64)
        merged = g22.dynamic_frame_merge(feats, dts, similarity_threshold=0.95)
        yield "G22", "merge_3_to_2", "merged_dt", [float(x) for x in merged["merged_dt"]], [0.12, 0.11], 1e-12
        yield "G22", "merge_3_to_2", "duration_err", float(merged["duration_conservation_error"]), 0.0, 1e-12

    # 23. G23: SARSteer orthogonal projection orthogonality, idempotency & zero benign drift
    if selected in (None, "G23"):
        rng = np.random.default_rng(223)
        for rank in (3, 6):
            safe = rng.standard_normal((24, 12))
            v_ref = rng.standard_normal(12)
            proj1 = g23.sarsteer_orthogonal_projection(v_ref, safe, rank=rank, normalize=False)
            v_perp = np.asarray(proj1["v_perp"], dtype=np.float64)
            q_safe = np.asarray(proj1["q_safe"], dtype=np.float64)
            proj2 = g23.sarsteer_orthogonal_projection(v_perp, safe, rank=rank, normalize=False)
            v_perp2 = np.asarray(proj2["v_perp"], dtype=np.float64)
            yield "G23", f"d=12,rank={rank}", "ortho_err", float(np.max(np.abs(q_safe.T @ v_perp))), 0.0, 1e-12
            yield "G23", f"d=12,rank={rank}", "idempotent_err", float(np.max(np.abs(v_perp2 - v_perp))), 0.0, 1e-12

    # 20. G24: FSQ bijective pack/unpack across odd and even level tuples
    if selected in (None, "G24"):
        for levels in ([5, 3], [4, 4, 3]):
            total = int(np.prod(levels))
            ids = np.arange(total, dtype=np.int64)
            codes = g24.fsq_ids_to_codes(ids, levels, centered=True)
            ids_back = g24.fsq_codes_to_ids(codes, levels, centered=True)
            yield "G24", f"levels={levels}", "bijective_exact", bool(np.array_equal(ids, ids_back)), True, 0.0

    # 25. G25: Griffin-Lim magnitude projection exact scaling & non-default STFT/iSTFT roundtrip
    if selected in (None, "G25"):
        z_proj = complex(g25.project_magnitude(5.0 + 12.0j, 26.0))
        yield "G25", "proj(5+12j,26)", "real_part", z_proj.real, 10.0, 1e-12
        yield "G25", "proj(5+12j,26)", "imag_part", z_proj.imag, 24.0, 1e-12
        rng = np.random.default_rng(225)
        sig = rng.standard_normal(512)
        spec = g25.stft(sig, n_fft=128, hop_length=32)
        rec = g25.istft(spec, n_fft=128, hop_length=32, length=len(sig))
        yield "G25", "n_fft=128,hop=32", "roundtrip_err", float(np.max(np.abs(rec - sig))), 0.0, 1e-12

    # 26. G26: PBFDAF Overlap-Save linear convolution exact parity vs np.convolve
    if selected in (None, "G26"):
        rng = np.random.default_rng(226)
        x = rng.standard_normal(96)
        h = rng.standard_normal(15)
        ref = np.convolve(x, h)[: len(x)]
        for bs in (16, 32):
            y = g26.overlap_save_linear_conv(x, h, block_size=bs)[: len(x)]
            yield "G26", f"L_x=96,L_h=15,B={bs}", "max_abs_err", float(np.max(np.abs(y - ref))), 0.0, 1e-12

    # 22. G27: VAP marginal shift probability sums to 1 with hold & resists backchannel overlap
    if selected in (None, "G27"):
        probs = np.full(256, 1.0 / 256.0, dtype=np.float64)
        res_uni = g27.vap_marginal_shift_prob(probs, current_speaker=0, future_bins=(2, 3), n_bins=4)
        yield "G27", "uniform_256", "p_shift_plus_p_hold", float(res_uni["p_shift"] + res_uni["p_hold"]), 1.0, 1e-12
        # Pure speaker-B future state (all A=0, B=1 -> 0b0000_1111 = 15) should yield p_shift = 1.0
        p_shift_only = np.zeros(256, dtype=np.float64)
        p_shift_only[g27.encode_vap_state_bits([0, 0, 0, 0], [1, 1, 1, 1])] = 1.0
        res_b = g27.vap_marginal_shift_prob(p_shift_only, current_speaker=0, future_bins=(2, 3), n_bins=4)
        yield "G27", "pure_B_takeover", "p_shift", float(res_b["p_shift"]), 1.0, 1e-12

    # 28. G28: Moshi delay align/unalign exact invertibility & skip_user_depth 50% step saving
    if selected in (None, "G28"):
        toks = np.arange(42, dtype=np.int64).reshape(7, 6)
        al = g28.moshi_delay_align(toks, delta_a=2, pad_token=-1, frame_ms=80.0)
        rec_toks = g28.moshi_delay_unalign(al["delayed"], delta_a=2)
        yield "G28", "T=7,Q=6,delta_a=2", "unalign_exact", bool(np.array_equal(rec_toks, toks)), True, 0.0
        yield "G28", "T=7,Q=6,delta_a=2", "first_frame_ready_ms", float(al["first_frame_ready_ms"]), 240.0, 1e-12
        st_skip = g28.moshi_dual_stream_step(np.zeros((13,), dtype=np.int64), n_codebooks=6, skip_user_depth=True)
        st_full = g28.moshi_dual_stream_step(np.zeros((13,), dtype=np.int64), n_codebooks=6, skip_user_depth=False)
        yield "G28", "Q=6,skip_user=True", "depth_steps", int(st_skip["depth_steps_executed"]), 6, 0.0
        yield "G28", "Q=6,skip_user=False", "depth_steps", int(st_full["depth_steps_executed"]), 12, 0.0

    # 29. G29: xgrammar uint32 bitmask roundtrip & barge-in played_ms coverage cutoff
    if selected in (None, "G29"):
        rng = np.random.default_rng(229)
        for v_size in (37, 100):
            mask = rng.random(v_size) > 0.4
            unpacked = g29.unpack_bitmask(g29.pack_bitmask(mask), v_size)
            yield "G29", f"bitmask_V={v_size}", "roundtrip_exact", bool(np.array_equal(mask, unpacked)), True, 0.0
        words = [("alpha", 0.0, 200.0), ("beta", 200.0, 400.0), ("gamma", 400.0, 600.0)]
        t_strict = g29.truncate_by_played_ms(words, played_ms=280.0, theta_cov=0.5)
        t_loose = g29.truncate_by_played_ms(words, played_ms=280.0, theta_cov=0.3)
        yield "G29", "played=280ms,cov=0.5", "kept_text", str(t_strict["kept_text"]), "alpha", 0.0
        yield "G29", "played=280ms,cov=0.3", "kept_text", str(t_loose["kept_text"]), "alpha beta", 0.0

    # 30. G30: FlashAttention tiled online softmax matches exact attention across block sizes (< 1e-12)
    if selected in (None, "G30"):
        rng = np.random.default_rng(230)
        q = rng.standard_normal((8, 6))
        k = rng.standard_normal((8, 6))
        v = rng.standard_normal((8, 5))
        causal = np.tril(np.ones((8, 8), dtype=bool))
        ref = g30.exact_attention_reference(q, k, v, mask=causal)
        for bq, bk in ((1, 2), (2, 4), (4, 2)):
            out = g30.flash_attention_forward(q, k, v, mask=causal, block_q=bq, block_k=bk)
            yield "G30", f"bq={bq},bk={bk}", "max_abs_err", float(np.max(np.abs(out - ref))), 0.0, 1e-12

    # 31. G31: Prefix content-hash modality isolation, DeltaNet snapshot byte ledger & exact rollback
    if selected in (None, "G31"):
        h_aud = g31.compute_block_content_hash("root", b"same_payload", modality="audio")
        h_txt = g31.compute_block_content_hash("root", b"same_payload", modality="text")
        yield "G31", "same_bytes_diff_mod", "hashes_distinct", (h_aud != h_txt), True, 0.0
        ledger = g31.deltanet_snapshot_bytes(
            n_deltanet_layers=12, n_heads=8, d_k=64, d_v=64, bytes_per_elem=2, n_snapshots=6, n_sessions=4
        )
        yield "G31", "L=12,H=8,64x64,S=6,N=4", "total_bytes", int(ledger["total_bytes"]), 12 * 8 * 64 * 64 * 2 * 6 * 4, 0.0
        rng = np.random.default_rng(231)
        k_arr = rng.standard_normal((10, 4))
        k_arr /= np.linalg.norm(k_arr, axis=-1, keepdims=True)
        rb = g31.deltanet_snapshot_rollback(
            k_arr, rng.standard_normal((10, 4)), rng.standard_normal((10, 4)),
            np.full(10, 0.9), np.full(10, 0.5), rollback_to_step=5, snapshot_stride=3,
        )
        yield "G31", "T=10,rb=5,stride=3", "state_max_err", float(rb["state_max_err"]), 0.0, 1e-12

    # 32. G32: Speculative decoding exact marginal recovers target distribution p (< 1e-12)
    if selected in (None, "G32"):
        for p, q in (
            ([0.5, 0.3, 0.2], [0.2, 0.6, 0.2]),
            ([0.1, 0.7, 0.15, 0.05], [0.4, 0.2, 0.3, 0.1]),
        ):
            p_arr = np.array(p, dtype=np.float64)
            q_arr = np.array(q, dtype=np.float64)
            res = g32.speculative_exact_marginal(p_arr, q_arr)
            marg = np.asarray(res["exact_marginal"], dtype=np.float64)
            exp_acc = float(np.sum(np.minimum(p_arr, q_arr)))
            yield "G32", f"V={len(p)}", "marginal_err", float(np.max(np.abs(marg - p_arr))), 0.0, 1e-12
            yield "G32", f"V={len(p)}", "accept_rate", float(res["accept_rate"]), exp_acc, 1e-12

    # 25. G33: Varlen packing cu_seqlens yields zero cross-sample leakage across 2 and 3 docs
    if selected in (None, "G33"):
        rng = np.random.default_rng(233)
        for lens in ((3, 5), (2, 4, 3)):
            q_list = [rng.standard_normal((l, 6)) for l in lens]
            k_list = [rng.standard_normal((l, 6)) for l in lens]
            v_list = [rng.standard_normal((l, 6)) for l in lens]
            res = g33.packed_vs_unpacked_attention(q_list, k_list, v_list, use_tmrope=True)
            yield "G33", f"doc_lens={lens}", "max_abs_diff", float(res["max_abs_diff"]), 0.0, 1e-12

    # 34. G34: MoLoRA text-branch zero drift + active branch exact delta & masked CE ignore_index=-100
    if selected in (None, "G34"):
        rng = np.random.default_rng(234)
        w0 = rng.standard_normal((4, 3))
        a_mat = rng.standard_normal((2, 3))
        b_mat = rng.standard_normal((4, 2))
        x_in = rng.standard_normal((2, 3))
        r_txt = g34.molora_forward_backward(x_in, w0, a_mat, b_mat, False, alpha=4.0, dL_dh=np.ones((2, 4)))
        r_aud = g34.molora_forward_backward(x_in, w0, a_mat, b_mat, True, alpha=4.0, dL_dh=np.ones((2, 4)))
        exp_aud = x_in @ w0.T + (4.0 / 2.0) * (x_in @ a_mat.T @ b_mat.T)
        yield "G34", "text_branch", "text_max_drift", float(r_txt["text_max_drift"]), 0.0, 1e-12
        yield "G34", "text_branch", "dL_dA_max", float(np.max(np.abs(r_txt["dL_dA"]))), 0.0, 1e-12
        yield "G34", "audio_branch", "forward_err", float(np.max(np.abs(r_aud["h"] - exp_aud))), 0.0, 1e-12
        ce = g34.masked_ce_loss_grad(np.zeros((3, 4), dtype=np.float64), np.array([1, -100, 2], dtype=np.int64))
        yield "G34", "uniform_V4_1ignored", "loss", float(ce["loss"]), log(4.0), 1e-12
        yield "G34", "uniform_V4_1ignored", "ignored_grad_norm", float(ce["ignored_grad_norm"]), 0.0, 1e-12

    # 35. G35: Schulman KL k3 autodiff = forward KL (p0 - q0) vs stop-grad = reverse KL
    if selected in (None, "G35"):
        for p0, q0 in ((0.75, 0.5), (0.6, 0.25)):
            res = g35.kl_k3_grad_check(p_probs=[p0, 1.0 - p0], q_probs=[q0, 1.0 - q0], eps_fd=1e-6)
            exp_fwd = p0 - q0
            exp_rev = p0 * (1.0 - p0) * (log(p0 / q0) - log((1.0 - p0) / (1.0 - q0)))
            yield "G35", f"p0={p0},q0={q0}", "fd_k3_autodiff", float(res["fd_k3_autodiff_grad"]), exp_fwd, 1e-6
            yield "G35", f"p0={p0},q0={q0}", "fd_sg_reverse", float(res["fd_sg_reverse_kl_grad"]), exp_rev, 1e-6

    # 36. G36: MGRD ATAR/shortcut closed-form ratios & DuplexPO critical-window zero outer gradient
    if selected in (None, "G36"):
        atar = g36.compute_atar_metrics([1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0])
        yield "G36", "3pos_2grounded_1short", "atar", float(atar["atar"]), 2.0 / 3.0, 1e-12
        yield "G36", "3pos_2grounded_1short", "shortcut_rate", float(atar["shortcut_rate"]), 1.0 / 3.0, 1e-12
        dup = g36.duplexpo_window_grad_mask(10, 3, 7, np.ones(10, dtype=np.float64), advantage=1.0)
        yield "G36", "T=10,win=[3,7]", "n_active_frames", int(dup["n_active_frames"]), 7 - 3 + 1, 0.0
        yield "G36", "T=10,win=[3,7]", "outer_grad_max", float(dup["non_critical_policy_grad_max_abs"]), 0.0, 1e-12

    # 37. G37: C_llr(0)=1 bit, McAdams alpha=1 identity & zero-noise watermark BER=0
    if selected in (None, "G37"):
        cllr_zero = g37.compute_cllr(np.zeros(6, dtype=np.float64), np.zeros(6, dtype=np.float64))
        yield "G37", "zero_llr_6v6", "cllr_bits", float(cllr_zero), 1.0, 1e-12
        lpc = np.array([1.0, -0.7, 0.45, -0.15], dtype=np.float64)
        mc_id = g37.mcadams_pole_warp(lpc, alpha=1.0)
        yield "G37", "mcadams_alpha=1.0", "identity_err", float(np.max(np.abs(np.asarray(mc_id["warped_coeffs"]) - lpc))), 0.0, 1e-12
        wm = g37.embed_extract_watermark_ber(
            np.zeros(128, dtype=np.float64), [1, 0, 1, 1, 0, 0, 1, 0], strength=0.3, seed=202637, noise_std=0.0
        )
        yield "G37", "8bit_clean", "ber", float(wm["ber"]), 0.0, 1e-12

    # 38. G38: SI-SDR positive scale invariance & AR-01 blind shortcut gate flip
    if selected in (None, "G38"):
        ref = np.array([2.0, 0.0, -2.0, 0.0], dtype=np.float64)
        est = np.array([4.0, 2.0, -4.0, -2.0], dtype=np.float64)
        base_db = 10.0 * log10(4.0)
        for scale in (0.05, 1.0, 10.0, 100.0):
            res = g38.compute_si_sdr(ref, scale * est, zero_mean=False, eps=0.0)
            yield "G38", f"scale={scale}", "si_sdr_db", float(res["si_sdr_db"]), base_db, 1e-10
        g_ok = g38.ar01_audio_blind_gate(acc_with_audio=0.82, acc_audio_blind=0.30, min_gain=0.15, max_blind_acc=0.60)
        g_fail = g38.ar01_audio_blind_gate(acc_with_audio=0.82, acc_audio_blind=0.75, min_gain=0.15, max_blind_acc=0.60)
        yield "G38", "AR-01 grounded", "passed", bool(g_ok["passed"]), True, 0.0
        yield "G38", "AR-01 shortcut", "passed", bool(g_fail["passed"]), False, 0.0

    # 28. G39 + G40: OT-CFM Heun < Euler across NFE sweep & GCC-PHAT multi-lag sign fidelity
    if selected in (None, "G39"):
        x0 = np.array([-1.2, 0.7, 1.9], dtype=np.float64)
        ref_t = np.linspace(0.0, 0.98, 200)
        x_ref = g39.ode_integrate_rk4(lambda x, t: g39.otcfm_bimodal_velocity(x, t, mu=8.0), x0, ref_t)
        for nfe in (4, 8, 16):
            t_grid = np.linspace(0.0, 0.98, nfe + 1)
            x_e, _ = g39.ode_integrate_euler(lambda x, t: g39.otcfm_bimodal_velocity(x, t, mu=8.0), x0, t_grid)
            x_h, _ = g39.ode_integrate_heun(lambda x, t: g39.otcfm_bimodal_velocity(x, t, mu=8.0), x0, t_grid)
            err_e = float(np.mean(np.abs(x_e - x_ref)))
            err_h = float(np.mean(np.abs(x_h - x_ref)))
            yield "G39", f"NFE={nfe}", "heun_beats_euler", (err_h < err_e), True, 0.0

    if selected in (None, "G40"):
        rng = np.random.default_rng(240)
        base = rng.standard_normal(256)
        for true_lag in (-4, -1, 0, 2, 6):
            shifted = np.roll(base, true_lag)
            est = g40.gcc_phat_tdoa(base, shifted, max_lag=16)
            yield "G40", f"true_lag={true_lag}", "k_lag", int(est["k_lag"]), true_lag, 0.0


def run_all(selected: str | None = None) -> dict[str, Any]:
    """Execute all v3 transfer probes and raise ValueError on any mismatch."""
    probes_seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for probe_id, scenario, field, observed, expected, atol in alternate_inputs_v3(selected):
        probes_seen.add(probe_id)
        if not matches(observed, expected, atol):
            raise ValueError(
                f"{probe_id} ({scenario}) {field}: got {observed!r}, expected {expected!r} (atol {atol})"
            )
        rows.append(
            {
                "probe_id": probe_id,
                "scenario": scenario,
                "field": field,
                "observed": observed,
                "expected": expected,
                "atol": atol,
            }
        )
    if not rows:
        raise ValueError(f"No transfer probes matched selector {selected!r}")
    return {
        "passed": True,
        "probe_groups": len(probes_seen),
        "probe_ids": sorted(probes_seen),
        "total_assertions": len(rows),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run independent v3 kernel parameter-sweep transfer probes (G01-G40)."
    )
    parser.add_argument("--check", action="store_true", help="Run all probes and exit 0 on pass.")
    parser.add_argument("--id", default=None, help="Run a single probe group ID (e.g. G08, G35, G40).")
    parser.add_argument("--json", action="store_true", help="Print JSON summary report.")
    args = parser.parse_args(argv)

    try:
        report = run_all(selected=args.id)
    except Exception as exc:
        print(f"[FAIL] exercise_transfer_checks_v3: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"exercise_transfer_checks_v3: PASS | probe_groups={report['probe_groups']} | "
            f"assertions={report['total_assertions']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
