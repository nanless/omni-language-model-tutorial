"""Small alternate inputs with scalar controls, separate from the default CLI examples."""
from __future__ import annotations

from math import cos, exp, log, pi, sqrt

import numpy as np

from codes.chapters.appendix_a.core.numerical_traps import _apply_rope
from codes.chapters.ch01.core.rate_mismatch import voice_tax_gap
from codes.chapters.ch05.core.s2st_waitk_diarize import (
    compute_tcpwer,
    emma_monotonic_expected_alpha,
    wait_k_read_write_schedule,
)
from codes.chapters.ch06.core.tts_align_prosody import voicecraft_token_rearrangement
from codes.chapters.ch09.core.data_pretraining import (
    five_domain_temperature_mix,
    salad_kl_alignment_objective,
    sequence_packing_and_varlen_calculator,
    webdataset_shard_throughput,
)
from codes.chapters.ch10.core.data_curriculum_mixer import (
    cross_modal_grad_clip_sim,
    distributed_memory_budget,
)
from codes.chapters.ch10.core.grpo_dpo_diffro_toy import (
    duplexpo_fcdr_windowed_update,
    mgrd_rejection_and_distill_loop,
)
from codes.chapters.ch13.core.kv_cache_vram import hbm_concurrency_ceiling, roofline_ridge_point
from codes.chapters.ch15.core.foa_ambix_so3 import woodworth_itd_seconds
from codes.chapters.ch15.core.hearing_aid_comb import select_frontend_omni_stack
from codes.chapters.ch19.core.neuro_bio_industrial import (
    articulatory_inverse_mapping,
    dcase_domain_shift_anomaly_eval,
)


def alternate_inputs(selected=None):
    """Yield key, explicit change, quantity, observation and independent target."""
    if selected in (None, "E01-12"):
        for text, voice in [(80, 40), (40, 40)]:
            gap = voice_tax_gap(text, voice)
            yield "E01-12", f"text={text}, voice={voice}", "abs_drop_pp", gap["abs_drop_pp"], text - voice
            yield "E01-12", f"text={text}, voice={voice}", "retention_ratio", gap["retention_ratio"], voice / text

    if selected in (None, "E04-12"):
        for k, visible in [(2, 3), (5, 5)]:
            row = wait_k_read_write_schedule(5, 3, k)
            yield "E04-12", f"source=5, k={k}", "g(2)", row["g_steps"][1], visible

    if selected in (None, "E04-14"):
        alpha = emma_monotonic_expected_alpha(np.array([[0., .5, .5], [0., 0., 1.]]))
        # First two nonzero stops have mass 1/2, 1/4. The next row receives all 3/4.
        yield "E04-14", "p_stop=[[0,.5,.5],[0,0,1]]", "mass[1]", float(alpha["row_sums"][1]), .75

    if selected in (None, "E04-18"):
        for delta, edits in [(1, 0), (1.01, 2)]:
            row = compute_tcpwer({"A": [("x", 0.)]}, {"A": [("x", delta)]}, collar_s=1)
            yield "E04-18", f"collar=1s, shift={delta}s", "edits", row["edits"], edits

    if selected in (None, "E05-16"):
        edited = voicecraft_token_rearrangement(np.arange(5), 3, 5, replacement_tokens=np.array([7]))
        yield "E05-16", "[0,1,2,3,4], [3,5) -> [7]", "last_token", int(edited["reconstructed"][-1]), 7
        yield "E05-16", "[0,1,2,3,4], [3,5) -> [7]", "length", len(edited["reconstructed"]), 4

    if selected in (None, "E09-08"):
        for count, shards in [(8, 2), (9, 3)]:
            io = webdataset_shard_throughput(n_clips=count, clips_per_shard=4)
            yield "E09-08", f"{count} clips, 4/shard", "metadata_iops_reduction", io["metadata_iops_reduction"], 3 * count / shards

    if selected in (None, "E09-09"):
        q = salad_kl_alignment_objective(np.zeros((1, 2)), np.array([[0., log(3)]]), np.array([1]))
        yield "E09-09", "teacher=(.5,.5), student=(.25,.75)", "kl_loss", q["kl_loss"], .5 * log(4/3)

    if selected in (None, "E09-10"):
        mix = five_domain_temperature_mix([1, 4, 9, 16, 25], t_mix=2)
        yield "E09-10", "shares=(1,4,9,16,25), T=2", "last_share", float(mix["probs"][-1]), 5 / 15

    if selected in (None, "E09-11"):
        # E09-11 has no input argument. This independent paper count checks its diversity
        # criterion, not the fixed callback. --verify tests that callback separately.
        for repeats, fraction in [(2, 4/5), (6, 4/21)]:
            text = "感谢观看" * repeats
            grams = list(zip(text, text[1:], text[2:], text[3:]))
            yield "E09-11", f"paper: 4 distinct characters x {repeats}", "distinct_4gram_ratio", len(set(grams))/len(grams), fraction

    if selected in (None, "E09-12"):
        packed = sequence_packing_and_varlen_calculator([1, 3], token_rate_hz=1, fixed_batch_size=2, pack_context_tokens=4)
        yield "E09-12", "lengths=(1,3), cap=4", "naive_pad_waste", packed["naive_pad_waste"], 2 / 6
        yield "E09-12", "lengths=(1,3), cap=4", "varlen_pad_waste", packed["varlen_pad_waste"], 0

    if selected in (None, "E10-15"):
        two = np.zeros(2)
        logits = np.zeros((2, 2))
        reward = duplexpo_fcdr_windowed_update(
            np.arange(2), two, two, two, (1, 0, 0), logits, logits, np.array([[1., 0.], [1., 0.]])
        )
        yield "E10-15", "onset=(0,1), offset=0", "r_fcd[1]", float(reward["r_fcd"][1]), exp(-.35)

    if selected in (None, "E10-16"):
        for threshold, count in [(.65, 1), (.66, 0)]:
            row = mgrd_rejection_and_distill_loop(np.ones(2), np.array([.64, .65]), np.ones(2), threshold)
            yield "E10-16", f"scores=(.64,.65), gate={threshold}", "n_mgrd_keep", row["n_mgrd_keep"], count

    if selected in (None, "E10-17"):
        for stage, bytes_per_param in [(0, 16), (3, 4)]:
            mem = distributed_memory_budget(1, n_gpus=4, zero_stage=stage)
            static = sum(mem[k] for k in ("weights_gib", "grads_gib", "opt_gib"))
            yield "E10-17", f"1B, 4 GPUs, ZeRO {stage}", "static_GiB", static, bytes_per_param * 1e9 / 2**30

    if selected in (None, "E10-18"):
        grad = cross_modal_grad_clip_sim(n_steps=1, lr_llm=0)
        yield "E10-18", "one update, frozen LLM", "max_llm_step_bal", grad["max_llm_step_bal"], 0

    if selected in (None, "E13-01"):
        # Explicit prompt inputs where the default CLI demonstrates a different setup.
        for peak in (989, 1979):
            ridge = roofline_ridge_point(peak, 3.35)
            yield "E13-01", f"H100, {peak} TFLOP/s", "FLOP/B", ridge, peak * 1e12 / 3.35e12

    if selected in (None, "E15-09"):
        for angle in (45., 135., -45.):
            expected = (.0875 / 343) * (pi/4 + sqrt(.5))
            yield "E15-09", f"azimuth={angle}", "itd_s", woodworth_itd_seconds(angle), expected if angle > 0 else -expected

    if selected in (None, "E15-14"):
        for budget, feasible in [(19.99, False), (20, True)]:
            stack = select_frontend_omni_stack(budget, 4, True, False)
            yield "E15-14", f"4 mics, DOA, {budget} ms", "feasible", stack["feasible"], feasible

    if selected in (None, "E19-06"):
        # For y=(0,1,0), D=(1,-2,1), (I + lambda D^T D)^(-1)y has endpoint 2 lambda / (1 + 6 lambda).
        for strength, endpoint in [(0, 0), (4, 8/25)]:
            row = articulatory_inverse_mapping(np.array([[0.], [1.], [0.]]), np.eye(1), strength)
            yield "E19-06", f"identity, impulse, lambda={strength}", "last", float(row["u_hat"][-1, 0]), endpoint

    if selected in (None, "E19-11"):
        shift = dcase_domain_shift_anomaly_eval(domain_shift_norm=0)
        yield "E19-11", "no shift", "analytic_mahal_shift_inflation", shift["analytic_mahal_shift_inflation"], 0

    if selected in (None, "E20-13"):
        for theta in (10000, 1000000):
            vec = _apply_rope(np.array([0., 0., 1., 0.]), 100, theta)
            yield "E20-13", f"pos=100, theta={theta}", "plane_2_x", float(vec[2]), cos(100 / sqrt(theta))

    if selected in (None, "E21-11"):
        for rate, max_streams in [(12.5, 174), (25, 80)]:
            # At 25 Hz the step budget halves to 100.5 GB. Subtract 14 GB before dividing by 1 GiB.
            hbm = hbm_concurrency_ceiling(7, 2, 128 * 1024, 8192, token_rate_hz=rate)
            yield "E21-11", f"7B FP16, {rate} Hz", "max_realtime_streams", hbm["max_realtime_streams"], max_streams
