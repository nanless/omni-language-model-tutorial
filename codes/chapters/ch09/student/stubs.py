"""Student TODO stubs for Chapter 9 hands-on micro-labs (E09-02, E09-03, E09-06).

Rules:
- Each ``todo_*`` function raises ``StudentTodoError`` by default.
- Never import target solution functions from ``codes.chapters.ch09.core``.
- Do not hardcode oracle numeric outputs anywhere in this module.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

try:
    from codes.chapters.ch00.cli_runner import StudentTodoError
except ImportError:
    class StudentTodoError(NotImplementedError):  # type: ignore[no-redef]
        """Raised when a student scaffold TODO function has not been implemented."""

        def __init__(
            self,
            todo_id: str,
            *,
            equation: str = "",
            hint_zh: str = "",
            hint_en: str = "",
            expected_contract: str = "",
        ) -> None:
            self.todo_id = todo_id
            self.equation = equation
            self.hint_zh = hint_zh
            self.hint_en = hint_en
            self.expected_contract = expected_contract
            parts = [f"[{todo_id}] Not implemented."]
            if equation:
                parts.append(f"Equation: {equation}.")
            if hint_en:
                parts.append(f"Hint: {hint_en}")
            super().__init__(" ".join(parts))


def todo_e09_02_emilia_funnel(
    clips: Sequence[dict[str, Any]],
    *,
    max_clipping_pct: float = 0.10,
    min_sep_snr_db: float = 2.0,
    max_diar_overlap: float = 0.20,
    min_dur_s: float = 3.0,
    max_dur_s: float = 30.0,
    dnsmos_threshold: float = 3.0,
    snr_threshold_db: float = 10.0,
    max_wer: float = 0.25,
) -> dict[str, Any]:
    """Run the Emilia S1-S6 multiplicative cleaning funnel on a batch of clip dicts."""
    raise StudentTodoError(
        "E09-02",
        equation="H_clean = H_raw * prod_{k=1}^{6} r_k,  r_k = H_k / H_{k-1}",
        hint_zh=(
            "每条片段 dict 包含字段：clip_id, description, duration_s, clipping_pct, has_bgm, "
            "raw_snr_db, sep_snr_db, raw_dnsmos, sep_dnsmos, diar_overlap, wer, truly_clean。"
            "依次施加 S1-S6 门控（累计掩码 s_k = s_{k-1} & cond_k）："
            "S1: clipping_pct < max_clipping_pct；"
            "S2: sep_snr_db >= min_sep_snr_db；"
            "S3: diar_overlap <= max_diar_overlap；"
            "S4: min_dur_s <= duration_s <= max_dur_s；"
            "S5: sep_dnsmos >= dnsmos_threshold 且 sep_snr_db >= snr_threshold_db；"
            "S6: wer <= max_wer。"
            "统计 raw_seconds, raw_hours (= raw_seconds/3600), 每阶段条件通过率 r_k = H_k / H_{k-1}（前阶段为 0 时取 1.0），"
            "乘积误差 product_identity_err = |raw_hours * prod(r_k) - kept_hours|，"
            "以及最终 final_clips_kept, final_precision (TP/kept), final_recall (TP/total_clean), "
            "final_f1 (2*P*R/(P+R))。"
        ),
        hint_en=(
            "Each clip dict has keys: clip_id, description, duration_s, clipping_pct, has_bgm, "
            "raw_snr_db, sep_snr_db, raw_dnsmos, sep_dnsmos, diar_overlap, wer, truly_clean. "
            "Apply S1-S6 gates cumulatively (s_k = s_{k-1} & cond_k): "
            "S1: clipping_pct < max_clipping_pct; "
            "S2: sep_snr_db >= min_sep_snr_db; "
            "S3: diar_overlap <= max_diar_overlap; "
            "S4: duration_s >= min_dur_s and duration_s <= max_dur_s; "
            "S5: sep_dnsmos >= dnsmos_threshold and sep_snr_db >= snr_threshold_db; "
            "S6: wer <= max_wer. "
            "Compute raw_seconds, raw_hours (= raw_seconds / 3600.0), conditional pass ratios r_k = H_k / H_{k-1} "
            "(1.0 if prev_sec <= 0), product_identity_err = abs(raw_hours * prod(r_k) - kept_hours), "
            "final_clips_kept, final_precision (TP/kept, 0 if kept==0), final_recall (TP/total_clean, 0 if total_clean==0), "
            "and final_f1 (2*P*R/(P+R), 0 if P+R==0)."
        ),
        expected_contract=(
            "dict with keys: raw_seconds (float), raw_hours (float), final_clips_kept (int), "
            "kept_seconds (float), kept_hours (float), hour_survival (float), "
            "product_identity_err (float), final_precision (float), final_recall (float), final_f1 (float)"
        ),
    )


def todo_e09_03_minhash_lsh(
    shingles_a: set[int],
    shingles_b: set[int],
    shingles_c: set[int],
    a_coeffs: np.ndarray,
    b_coeffs: np.ndarray,
    prime: int,
    *,
    bands: int = 16,
    rows: int = 8,
) -> dict[str, Any]:
    """Compute shingle Jaccard similarity, universal-hash MinHash signatures, and LSH S-curve."""
    raise StudentTodoError(
        "E09-03",
        equation="h_k(x) = (a_k * x + b_k) mod prime,  P_hit(s; b, r) = 1 - (1 - s^r)^b,  s* = (1 / b)^{1 / r}",
        hint_zh=(
            "输入 shingles_a/b/c 为已按 base=4099 多项式滚动编码（acc = (acc * 4099 + tok + 1) % prime）"
            "的 4-gram 整数集合，a_coeffs 与 b_coeffs 长度为 K = bands * rows。"
            "精确 Jaccard 为 |A cap B| / |A cup B|（并集为空时取 1.0）。"
            "对每个非空集合取 sorted(shingles) 构造整数数组 ids (S,)，"
            "计算 MinHash 签名 sig = min((a_coeffs[:, None] * ids[None, :] + b_coeffs[:, None]) % prime, axis=1)（空集填 prime）；"
            "估计 Jaccard 为 mean(sig_a == sig_b)。"
            "将签名重塑为 (bands, rows)，统计完全相等的波段数 matched_bands_ab 与 matched_bands_ac，"
            "碰撞标记为 bool(matched_bands > 0)。"
            "最后按 P_hit(s) = 1 - (1 - s^rows)^bands 与 s* = (1/bands)^(1/rows) 计算 config_a 字典。"
        ),
        hint_en=(
            "shingles_a/b/c are sets of 4-gram integers pre-encoded via polynomial rolling hash "
            "(acc = (acc * 4099 + tok + 1) % prime); a_coeffs and b_coeffs have length K = bands * rows. "
            "Exact Jaccard is |A cap B| / |A cup B| (1.0 if union is empty). "
            "For each non-empty set, sort ids as int64 array (S,) and compute MinHash signature "
            "sig = min((a_coeffs[:, None] * ids[None, :] + b_coeffs[:, None]) % prime, axis=1) (fill prime if empty). "
            "Estimate Jaccard as mean(sig_a == sig_b). Reshape signatures to (bands, rows), count fully matching "
            "bands as matched_bands_ab and matched_bands_ac, and set lsh_collide_* = bool(matched_bands_* > 0). "
            "Compute config_a with s_star = (1/bands)^(1/rows) and p_hit(s) = 1 - (1 - s^rows)^bands at "
            "s in {0.30, 0.75, 0.80, 0.85}."
        ),
        expected_contract=(
            "dict with keys: exact_jaccard_ab (float), exact_jaccard_ac (float), "
            "minhash_est_jaccard_ab (float), matched_bands_ab (int), matched_bands_ac (int), "
            "lsh_collide_ab (bool), lsh_collide_ac (bool), config_a (dict with s_star, p_hit_s085, "
            "p_hit_s080, p_hit_s075, p_hit_s030)"
        ),
    )


def todo_e09_06_collapse_evolution(
    *,
    rho_reals: Sequence[float] = (0.0, 0.25, 0.50),
    n_generations: int = 10,
    sigma0_sq: float = 1.0,
    gamma_dec: float = 0.85,
    n_eff: float | None = 100.0,
) -> dict[str, Any]:
    """Simulate recursive synthetic model collapse variance evolution from Gen 0 to Gen N."""
    raise StudentTodoError(
        "E09-06",
        equation=(
            "alpha = gamma_dec if n_eff is None else gamma_dec * (1 - 1 / n_eff), "
            "q = (1 - rho) * alpha, sigma_t^2 = rho * sigma_0^2 + q * sigma_{t-1}^2, "
            "sigma_inf^2 = (rho / (1 - q)) * sigma_0^2"
        ),
        hint_zh=(
            "当 n_eff 为 None 时取 alpha = gamma_dec；否则取 alpha = gamma_dec * (1 - 1 / n_eff)。"
            "对每个真人锚定比例 rho，用动态键 f'rho_{rho:.2f}' 存入 trajectories 字典："
            "递推生成长度为 n_generations + 1 的 variance_by_gen，计算不动点 sigma_inf_sq、"
            "gen10_var = variance_by_gen[n_generations]、gap_at_gen10 = abs(gen10_var - sigma_inf_sq)，"
            "以及与闭式通解 sigma_inf_sq + (sigma0_sq - sigma_inf_sq) * q^g 对比的最大误差 closed_form_max_err。"
        ),
        hint_en=(
            "Set alpha = gamma_dec when n_eff is None, else alpha = gamma_dec * (1 - 1 / n_eff). "
            "For each rho in rho_reals, store results under dynamic key f'rho_{rho:.2f}' in trajectories: "
            "iterate variance_by_gen of length n_generations + 1, compute fixed point sigma_inf_sq, "
            "gen10_var = float(variance_by_gen[n_generations]), gap_at_gen10 = abs(gen10_var - sigma_inf_sq), "
            "and closed_form_max_err = max_g |var_iter[g] - (sigma_inf_sq + (sigma0_sq - sigma_inf_sq) * q^g)|."
        ),
        expected_contract=(
            "dict with keys: alpha (float), trajectories (dict keyed dynamically by f'rho_{r:.2f}', "
            "each containing gen10_var, sigma_inf_sq, gap_at_gen10, closed_form_max_err, variance_by_gen)"
        ),
    )


__all__ = [
    "StudentTodoError",
    "todo_e09_02_emilia_funnel",
    "todo_e09_03_minhash_lsh",
    "todo_e09_06_collapse_evolution",
]
