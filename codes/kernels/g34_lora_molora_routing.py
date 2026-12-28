"""G34 (Ch24): LoRA / MoLoRA routing, `labels=-100` gradient isolation & offline preference losses.

Pure-NumPy standalone teaching kernel demonstrating:
1. Modality-gated MoLoRA bypass ``h = W0 x + I[m != txt] * (alpha / r) * B A x``:
   - Exact 0% drift on pure-text tokens (``I[m != txt] == 0``) and zero adapter gradient.
   - Asymmetric zero-init ice-breaking (``d=2, r=1, alpha=2, B0=0, A0!=0``): step 0 has
     zero output perturbation and ``dL/dA == 0`` while ``dL/dB != 0``, unlocking ``A`` on step 1.
2. Token-level cross-entropy with ``labels == -100`` ignore-mask gradient isolation.
3. Offline preference objectives: DPO+NLL, SimPO, KTO, and ORPO (including exact
   odds-ratio ``OR = 4.0`` analytic worked example).
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))


def _log_sigmoid(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return -np.logaddexp(0.0, -arr)


def molora_forward_backward(
    x: np.ndarray,
    W0: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    modality_is_non_text: np.ndarray | bool | int,
    alpha: float,
    dL_dh: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Forward and exact backward pass for modality-gated MoLoRA.

    Formula:
        ``h = W0 @ x + I[m != txt] * (alpha / r) * (B @ (A @ x))``

    Parameters
    ----------
    x:
        Input activations of shape ``(d_in,)`` or ``(N, d_in)``.
    W0:
        Frozen base weight of shape ``(d_out, d_in)``.
    A:
        LoRA down-projection of shape ``(r, d_in)``.
    B:
        LoRA up-projection of shape ``(d_out, r)``.
    modality_is_non_text:
        Scalar or length-``N`` indicator ``I[m != txt]`` (True/1 activates adapter;
        False/0 routes pure-text tokens strictly through ``W0``).
    alpha:
        LoRA scaling numerator; effective scale is ``alpha / r``.
    dL_dh:
        Optional upstream gradient ``dL/dh`` with same shape as ``h``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    W0_arr = np.asarray(W0, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)

    single = x_arr.ndim == 1
    X = x_arr[None, :] if single else x_arr
    if X.ndim != 2:
        raise ValueError("x must be 1-D (d_in,) or 2-D (N, d_in).")
    n_tok, d_in = X.shape
    d_out, d_in_w = W0_arr.shape
    r, d_in_a = A_arr.shape
    d_out_b, r_b = B_arr.shape
    if not (d_in == d_in_w == d_in_a and d_out == d_out_b and r == r_b and r > 0):
        raise ValueError("Incompatible shapes among x, W0, A, B.")

    gate_arr = np.asarray(modality_is_non_text, dtype=np.float64)
    if gate_arr.ndim == 0:
        gate = np.full((n_tok, 1), float(gate_arr != 0.0), dtype=np.float64)
    else:
        gate = (gate_arr.reshape(n_tok, 1) != 0.0).astype(np.float64)

    scale = float(alpha) / float(r)
    h_base = X @ W0_arr.T  # (N, d_out)
    u = X @ A_arr.T  # (N, r)
    delta_h = (gate * scale) * (u @ B_arr.T)  # (N, d_out)
    h = h_base + delta_h

    text_mask = gate[:, 0] == 0.0
    text_max_drift = float(np.max(np.abs(delta_h[text_mask]))) if np.any(text_mask) else 0.0

    result: dict[str, np.ndarray | float] = {
        "h": h[0] if single else h,
        "h_base": h_base[0] if single else h_base,
        "delta_h": delta_h[0] if single else delta_h,
        "scale": scale,
        "text_max_drift": text_max_drift,
    }

    if dL_dh is not None:
        G_raw = np.asarray(dL_dh, dtype=np.float64)
        G = G_raw[None, :] if single else G_raw
        if G.shape != (n_tok, d_out):
            raise ValueError(f"dL_dh shape {G.shape} does not match h shape {(n_tok, d_out)}.")
        g_eff = G * (gate * scale)  # (N, d_out)
        dL_dB = g_eff.T @ u  # (d_out, r)
        dL_du = g_eff @ B_arr  # (N, r)
        dL_dA = dL_du.T @ X  # (r, d_in)
        dL_dx = G @ W0_arr + dL_du @ A_arr  # (N, d_in)
        result["dL_dA"] = dL_dA
        result["dL_dB"] = dL_dB
        result["dL_dx"] = dL_dx[0] if single else dL_dx

    return result


def masked_ce_loss_grad(
    logits: np.ndarray,
    labels: np.ndarray,
    ignore_index: int = -100,
) -> dict[str, np.ndarray | float | int]:
    """Token-level cross-entropy loss & exact logit gradient with ``ignore_index=-100``.

    Any token with ``labels[t] == ignore_index`` contributes zero to the loss and
    receives an exact ``0.0`` gradient row.
    """
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if logits_arr.ndim != 2 or labels_arr.ndim != 1 or logits_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("logits must have shape (T, V) and labels shape (T,).")

    t_len, vocab = logits_arr.shape
    valid_mask = labels_arr != int(ignore_index)
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return {
            "loss": 0.0,
            "dL_dlogits": np.zeros_like(logits_arr),
            "n_valid": 0,
            "n_ignored": t_len,
            "ignored_grad_norm": 0.0,
        }

    valid_labels = labels_arr[valid_mask]
    if np.any((valid_labels < 0) | (valid_labels >= vocab)):
        raise ValueError("Valid labels must lie in [0, V-1].")

    shifted = logits_arr - np.max(logits_arr, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_z
    probs = np.exp(log_probs)

    valid_idx = np.nonzero(valid_mask)[0]
    nll = -log_probs[valid_idx, valid_labels]
    loss = float(np.mean(nll))

    dL_dlogits = np.zeros_like(logits_arr)
    grad_valid = probs[valid_idx].copy()
    grad_valid[np.arange(n_valid), valid_labels] -= 1.0
    dL_dlogits[valid_idx] = grad_valid / float(n_valid)

    ignored_mask = ~valid_mask
    ignored_grad_norm = (
        float(np.max(np.abs(dL_dlogits[ignored_mask]))) if np.any(ignored_mask) else 0.0
    )

    return {
        "loss": loss,
        "dL_dlogits": dL_dlogits,
        "n_valid": n_valid,
        "n_ignored": int(np.sum(ignored_mask)),
        "ignored_grad_norm": ignored_grad_norm,
    }


def offline_preference_losses(
    logp_w: np.ndarray | float,
    logp_l: np.ndarray | float,
    ref_logp_w: np.ndarray | float,
    ref_logp_l: np.ndarray | float,
    len_w: np.ndarray | float = 1.0,
    len_l: np.ndarray | float = 1.0,
    beta: float = 0.1,
    nll_weight: float = 0.2,
    simpo_gamma: float = 0.5,
    kto_z_ref: float = 0.0,
    kto_lambda_d: float = 1.0,
    kto_lambda_u: float = 1.0,
    orpo_lambda: float = 0.1,
) -> dict[str, float]:
    """Compute DPO+NLL, SimPO, KTO, and ORPO offline preference losses and gradients.

    All log-probabilities are total sequence log-likelihoods ``log pi(y|x)`` with
    corresponding sequence lengths ``len_w``, ``len_l`` (positive).
    Returns scalar losses, key diagnostics (including ORPO odds ratio), and exact
    gradients with respect to ``(logp_w, logp_l)`` for finite-difference verification.
    """
    lw = np.asarray(logp_w, dtype=np.float64)
    ll = np.asarray(logp_l, dtype=np.float64)
    rlw = np.asarray(ref_logp_w, dtype=np.float64)
    rll = np.asarray(ref_logp_l, dtype=np.float64)
    nw = np.asarray(len_w, dtype=np.float64)
    nl = np.asarray(len_l, dtype=np.float64)
    if np.any(nw <= 0.0) or np.any(nl <= 0.0):
        raise ValueError("len_w and len_l must be strictly positive.")

    # 1. DPO + NLL
    margin_dpo = beta * ((lw - rlw) - (ll - rll))
    loss_dpo_vec = -_log_sigmoid(margin_dpo)
    loss_nll_vec = -lw / nw
    loss_dpo_nll_vec = loss_dpo_vec + nll_weight * loss_nll_vec
    sig_neg_dpo = _sigmoid(-margin_dpo)  # d(-log sigmoid(m))/dm = -sigmoid(-m)
    n_elem = float(np.size(loss_dpo_nll_vec))
    grad_dpo_nll_lw = float(np.sum((-beta * sig_neg_dpo - nll_weight / nw) / n_elem))
    grad_dpo_nll_ll = float(np.sum((beta * sig_neg_dpo) / n_elem))

    # 2. SimPO (reference-free, length-normalized, target margin gamma)
    avg_lw = lw / nw
    avg_ll = ll / nl
    margin_simpo = beta * (avg_lw - avg_ll) - simpo_gamma
    loss_simpo_vec = -_log_sigmoid(margin_simpo)
    sig_neg_simpo = _sigmoid(-margin_simpo)
    grad_simpo_lw = float(np.sum((-beta / nw * sig_neg_simpo) / n_elem))
    grad_simpo_ll = float(np.sum((beta / nl * sig_neg_simpo) / n_elem))

    # 3. KTO (unpaired Kahneman-Tversky utility)
    r_w = lw - rlw
    r_l = ll - rll
    u_w = beta * (r_w - kto_z_ref)
    u_l = beta * (kto_z_ref - r_l)
    sig_w = _sigmoid(u_w)
    sig_l = _sigmoid(u_l)
    loss_kto_w = kto_lambda_d * (1.0 - sig_w)
    loss_kto_l = kto_lambda_u * (1.0 - sig_l)
    loss_kto_vec = 0.5 * (loss_kto_w + loss_kto_l)
    grad_kto_lw = float(np.sum((-0.5 * kto_lambda_d * beta * sig_w * (1.0 - sig_w)) / n_elem))
    grad_kto_ll = float(np.sum((0.5 * kto_lambda_u * beta * sig_l * (1.0 - sig_l)) / n_elem))

    # 4. ORPO (SFT + odds ratio preference optimization)
    # p = exp(avg_logp), log_odds = avg_logp - log(1 - exp(avg_logp))
    # Clamp exp(avg_logp) safely below 1.0 to avoid log(0).
    p_w = np.clip(np.exp(avg_lw), 1e-15, 1.0 - 1e-15)
    p_l = np.clip(np.exp(avg_ll), 1e-15, 1.0 - 1e-15)
    odds_w = p_w / (1.0 - p_w)
    odds_l = p_l / (1.0 - p_l)
    log_odds_w = avg_lw - np.log1p(-p_w)
    log_odds_l = avg_ll - np.log1p(-p_l)
    log_or = log_odds_w - log_odds_l
    odds_ratio = odds_w / odds_l
    loss_or_vec = -_log_sigmoid(log_or)
    loss_orpo_vec = loss_nll_vec + orpo_lambda * loss_or_vec

    # d(log_odds)/d(avg_logp) = 1 / (1 - p)
    sig_neg_or = _sigmoid(-log_or)
    grad_orpo_lw = float(
        np.sum((-1.0 / nw + orpo_lambda * (-sig_neg_or) * (1.0 / ((1.0 - p_w) * nw))) / n_elem)
    )
    grad_orpo_ll = float(
        np.sum((orpo_lambda * sig_neg_or * (1.0 / ((1.0 - p_l) * nl))) / n_elem)
    )

    return {
        "dpo_loss": float(np.mean(loss_dpo_vec)),
        "dpo_nll_loss": float(np.mean(loss_dpo_nll_vec)),
        "simpo_loss": float(np.mean(loss_simpo_vec)),
        "kto_loss": float(np.mean(loss_kto_vec)),
        "orpo_loss": float(np.mean(loss_orpo_vec)),
        "orpo_or_term": float(np.mean(loss_or_vec)),
        "orpo_odds_w": float(np.mean(odds_w)),
        "orpo_odds_l": float(np.mean(odds_l)),
        "orpo_odds_ratio": float(np.mean(odds_ratio)),
        "grad_dpo_nll_lw": grad_dpo_nll_lw,
        "grad_dpo_nll_ll": grad_dpo_nll_ll,
        "grad_simpo_lw": grad_simpo_lw,
        "grad_simpo_ll": grad_simpo_ll,
        "grad_kto_lw": grad_kto_lw,
        "grad_kto_ll": grad_kto_ll,
        "grad_orpo_lw": grad_orpo_lw,
        "grad_orpo_ll": grad_orpo_ll,
    }


def run_demo() -> dict[str, object]:
    """Run Ch24 MoLoRA ice-breaking, text 0% drift, labels=-100, and ORPO=4.0 demo."""
    # 1. Ice-breaking example: d=2, r=1, alpha=2, B0=0, A0 != 0.
    W0 = np.array([[1.0, 0.5], [-0.5, 1.0]], dtype=np.float64)
    A0 = np.array([[1.0, -1.0]], dtype=np.float64)  # (r=1, d=2)
    B0 = np.zeros((2, 1), dtype=np.float64)  # (d=2, r=1)
    # Batch of 2 tokens: token 0 is pure text (0), token 1 is audio (1).
    X = np.array([[2.0, 1.0], [3.0, 1.0]], dtype=np.float64)
    modality_is_non_text = np.array([False, True])
    dL_dh = np.array([[0.5, -0.5], [1.0, -2.0]], dtype=np.float64)

    step0 = molora_forward_backward(X, W0, A0, B0, modality_is_non_text, alpha=2.0, dL_dh=dL_dh)
    lr = 0.1
    B1 = B0 - lr * step0["dL_dB"]
    A1 = A0 - lr * step0["dL_dA"]
    step1 = molora_forward_backward(X, W0, A1, B1, modality_is_non_text, alpha=2.0, dL_dh=dL_dh)

    # 2. labels=-100 gradient isolation.
    logits = np.array(
        [[1.2, -0.4, 0.3], [0.5, 1.5, -0.2], [-0.3, 0.2, 1.8], [0.7, 0.1, -0.9]],
        dtype=np.float64,
    )
    labels = np.array([-100, -100, 2, 0], dtype=np.int64)
    ce_res = masked_ce_loss_grad(logits, labels, ignore_index=-100)

    # 3. Offline preferences with exact ORPO odds ratio = 4.0:
    # p_w = 0.5 -> odds_w = 1.0; p_l = 0.2 -> odds_l = 0.25 -> OR = 1.0 / 0.25 = 4.0.
    pref = offline_preference_losses(
        logp_w=float(np.log(0.5)),
        logp_l=float(np.log(0.2)),
        ref_logp_w=float(np.log(0.4)),
        ref_logp_l=float(np.log(0.3)),
        len_w=1.0,
        len_l=1.0,
        beta=0.1,
    )

    return {
        "kernel_id": "G34",
        "step0_delta_h_norm": float(np.linalg.norm(step0["delta_h"])),
        "step0_grad_A_norm": float(np.linalg.norm(step0["dL_dA"])),
        "step0_grad_B_norm": float(np.linalg.norm(step0["dL_dB"])),
        "step1_grad_A_norm": float(np.linalg.norm(step1["dL_dA"])),
        "step1_text_max_drift": float(step1["text_max_drift"]),
        "masked_ce_loss": float(ce_res["loss"]),
        "ignored_grad_norm": float(ce_res["ignored_grad_norm"]),
        "orpo_odds_ratio": float(pref["orpo_odds_ratio"]),
        "dpo_nll_loss": float(pref["dpo_nll_loss"]),
        "simpo_loss": float(pref["simpo_loss"]),
        "kto_loss": float(pref["kto_loss"]),
        "orpo_loss": float(pref["orpo_loss"]),
    }


if __name__ == "__main__":
    print(run_demo())
