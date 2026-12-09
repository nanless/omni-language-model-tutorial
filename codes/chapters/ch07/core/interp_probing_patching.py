"""Chapter 7 pure-NumPy core (Part 2): Mechanistic Interpretability & AudioSAE.

Every public kernel maps directly to numbered equations and sections in Chapter 7
(``chapters/07_audio-understanding-reasoning.md`` §7.5):
  1. §7.5.1 Eq. (7-13)–(7-14): Closed-form L2 Ridge Linear Layer Probing [Exact Algorithm]
     across synthetic 12-layer acoustic -> prosody -> phonetic -> semantic -> deep-speaker
     re-emergence activations [Mechanistic Toy].
  2. §7.5.2 Eq. (7-15): Logit Lens layer-to-vocabulary projection & LatentLens cross-modal
     semantic mismatch detector (diagnosing sound-event hallucination despite correct
     attention) [Exact Algorithm].
  3. §7.5.3 Eq. (7-16): Causal Activation Patching (denoising restoration) & exact
     Indirect Effect IE(l) [Exact Algorithm] on a localized residual-stream toy circuit
     [Mechanistic Toy].
  4. §7.5.4 Eq. (7-17)–(7-19): Overcomplete L1-Sparse Autoencoder (AudioSAE) dictionary
     learning, monosemantic recovery MCC, residual-preserving hallucination clamping
     [Exact Algorithm / Mechanistic Toy], and SARSteer orthogonal safe-ablated refusal
     projection [Exact Algorithm].
"""
from __future__ import annotations

import math

import numpy as np

from codes.chapters.ch00.core.math_foundations import kl_divergence, stable_softmax


# ---------------------------------------------------------------------------
# 1. Layer-Wise Closed-Form Ridge Probing & Hierarchical Representation Model
# ---------------------------------------------------------------------------

def fit_ridge_probe(
    x_train: np.ndarray,
    y_train_ids: np.ndarray,
    n_classes: int,
    reg_lambda: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit closed-form L2-regularized multi-class linear probe (one-hot ridge regression).

    Implements Ch 7 §7.5.1 Eq. (7-13)–(7-14).
    Epistemic badge: [Exact Algorithm].
    """
    x = np.asarray(x_train, dtype=np.float64)  # (N, D)
    y = np.asarray(y_train_ids, dtype=np.int64).ravel()  # (N,)
    if x.ndim != 2 or x.shape[0] != y.size:
        raise ValueError("x_train must be (N, D) matching len(y_train_ids)")
    if reg_lambda <= 0.0:
        raise ValueError("reg_lambda must be strictly positive")

    n_samples, dim = x.shape
    # Center X and Y before solving so the intercept b is unpenalized by L2 ridge lambda.
    x_mean = np.mean(x, axis=0)  # (D,)
    xc = x - x_mean  # (N, D)
    y_oh = np.eye(n_classes, dtype=np.float64)[y]  # (N, C)
    y_mean = np.mean(y_oh, axis=0)  # (C,)
    yc = y_oh - y_mean  # (N, C)

    # Eq. (7-14): (X_c^T X_c + lambda * I) W = X_c^T Y_c (solved directly without explicit inversion).
    lhs = xc.T @ xc + reg_lambda * np.eye(dim, dtype=np.float64)  # (D, D)
    rhs = xc.T @ yc  # (D, C)
    w = np.linalg.solve(lhs, rhs)  # (D, C)
    b = y_mean - x_mean @ w  # (C,)
    return w, b


def eval_ridge_probe_acc(
    x_eval: np.ndarray,
    y_eval_ids: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
) -> float:
    """Evaluate top-1 accuracy of a fitted linear probe.

    Implements Ch 7 §7.5.1 linear probe evaluation.
    Epistemic badge: [Exact Algorithm].
    """
    logits = np.asarray(x_eval, dtype=np.float64) @ w + b  # (N_eval, C)
    preds = np.argmax(logits, axis=1)  # (N_eval,)
    return float(np.mean(preds == np.asarray(y_eval_ids, dtype=np.int64).ravel()))


def generate_hierarchical_layer_activations(
    n_samples: int = 240,
    n_layers: int = 12,
    dim: int = 24,
    n_classes: int = 4,
    seed: int = 2026,
) -> dict[str, object]:
    """Generate synthetic 12-layer SSL/LALM hidden states encoding 5 orthogonal subspaces.

    Implements Ch 7 §7.5.1 synthetic layer-hierarchy benchmark.
    Epistemic badge: [Mechanistic Toy] (orthogonal subspaces with smooth depth SNR envelopes).

    Layer SNR profiles mirror Pasad et al. (2021/2022) and 2024-2026 AudioLLM probing:
      - acoustic: peaks in layers 1-3, decays deeply
      - prosody: peaks in intermediate layers 4-7
      - phonetic: peaks in layers 7-9, slight final-layer drop (pretraining target reversion)
      - semantic: rises monotonically into layers 10-12
      - speaker: peaks shallow (1-3), dips in middle linguistic layers (6-8), and exhibits
        deep-layer re-emergence (10-12)
    """
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    if n_samples < 1 or n_layers < 1:
        raise ValueError("n_samples and n_layers must be >= 1")
    attr_names = ("acoustic", "prosody", "phonetic", "semantic", "speaker")
    n_attrs = len(attr_names)
    min_dim = 2 * n_attrs
    if dim < min_dim:
        raise ValueError(f"dim must be >= {min_dim} to hold {n_attrs} orthogonal subspaces")

    rng = np.random.default_rng(seed)
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    if dim >= n_attrs * n_classes:
        # Allocate n_classes orthogonal basis vectors per attribute (exact one-hot prototypes)
        subspaces = {
            name: q_orth[:, idx * n_classes : (idx + 1) * n_classes]
            for idx, name in enumerate(attr_names)
        }
        class_protos = np.eye(n_classes, dtype=np.float64)
    else:
        # Pack n_classes well-separated unit-norm prototypes inside each sub_dim-D orthogonal subspace
        sub_dim = dim // n_attrs
        subspaces = {
            name: q_orth[:, idx * sub_dim : (idx + 1) * sub_dim]
            for idx, name in enumerate(attr_names)
        }
        n_pairs = sub_dim // 2
        c_idx = np.arange(n_classes, dtype=np.float64)[:, None]
        k_idx = np.arange(1, n_pairs + 1, dtype=np.float64)[None, :]
        angles = 2.0 * math.pi * c_idx * k_idx / float(n_classes)
        class_protos = np.zeros((n_classes, sub_dim), dtype=np.float64)
        class_protos[:, 0 : 2 * n_pairs : 2] = np.cos(angles)
        class_protos[:, 1 : 2 * n_pairs : 2] = np.sin(angles)
        class_protos /= np.linalg.norm(class_protos, axis=1, keepdims=True)

    labels = {k: rng.integers(0, n_classes, size=n_samples) for k in subspaces}
    encoded = {k: class_protos[labels[k]] for k in subspaces}

    ell = np.arange(1, n_layers + 1, dtype=np.float64)
    # Deterministic smooth signal amplitudes per layer
    profiles = {
        "acoustic": 1.35 * np.exp(-0.24 * (ell - 1.0)),
        "prosody": 0.25 + 1.10 * np.exp(-0.5 * ((ell - 5.5) / 2.3) ** 2),
        "phonetic": 0.20 + 1.20 * np.exp(-0.5 * ((ell - 8.2) / 2.2) ** 2) - 0.18 * (ell == n_layers),
        "semantic": 0.12 + 1.25 / (1.0 + np.exp(-0.75 * (ell - 8.5))),
        "speaker": 1.25 * np.exp(-0.38 * (ell - 1.0)) + 0.85 * np.exp(-0.5 * ((ell - 11.5) / 1.5) ** 2),
    }

    layers = np.zeros((n_layers, n_samples, dim), dtype=np.float64)
    for l_idx in range(n_layers):
        h = 0.55 * rng.standard_normal((n_samples, dim))
        for name, basis in subspaces.items():
            h += profiles[name][l_idx] * (encoded[name] @ basis.T)
        layers[l_idx] = h

    return {
        "layers": layers,
        "labels": labels,
        "profiles": profiles,
    }


def evaluate_layer_probing(
    layers: np.ndarray,
    labels: dict[str, np.ndarray],
    n_classes: int = 4,
    train_frac: float = 0.65,
    reg_lambda: float = 0.5,
) -> dict[str, list[float]]:
    """Run train/test Ridge linear probing across every layer for every attribute.

    Implements Ch 7 §7.5.1 Eq. (7-13)–(7-14) layerwise probing sweep.
    Epistemic badge: [Exact Algorithm].
    """
    n_layers, n_samples, _ = layers.shape
    split = int(round(n_samples * train_frac))
    curves: dict[str, list[float]] = {attr: [] for attr in labels}
    for l_idx in range(n_layers):
        x_tr, x_te = layers[l_idx, :split], layers[l_idx, split:]
        for attr, y in labels.items():
            w, b = fit_ridge_probe(x_tr, y[:split], n_classes=n_classes, reg_lambda=reg_lambda)
            acc = eval_ridge_probe_acc(x_te, y[split:], w, b)
            curves[attr].append(acc)
    return curves


# ---------------------------------------------------------------------------
# 2. Logit Lens Trajectory & LatentLens Semantic Mismatch Detector
# ---------------------------------------------------------------------------

def rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply RMSNorm along the last dimension.

    Implements Ch 7 §7.5.2 Eq. (7-15) pre-unembedding normalization.
    Epistemic badge: [Exact Algorithm].
    """
    arr = np.asarray(x, dtype=np.float64)  # (..., D)
    rms = np.sqrt(np.mean(arr ** 2, axis=-1, keepdims=True) + eps)  # (..., 1)
    return arr / rms  # (..., D)


def logit_lens_trajectory(
    layer_states: np.ndarray,
    unembed_w: np.ndarray,
    temperature: float = 1.0,
) -> dict[str, object]:
    """Project layer hidden states (L, D) through shared unembedding matrix (V, D).

    Implements Ch 7 §7.5.2 Eq. (7-15).
    Epistemic badge: [Exact Algorithm].

    Returns layer-by-layer vocabulary probabilities, top-1 token IDs, and
    KL divergence D_KL(p_final || p_layer) measuring semantic convergence across depth.
    """
    h = np.asarray(layer_states, dtype=np.float64)  # (L, D)
    wu = np.asarray(unembed_w, dtype=np.float64)  # (V, D)
    if h.ndim != 2 or wu.ndim != 2 or h.shape[1] != wu.shape[1]:
        raise ValueError("layer_states (L, D) and unembed_w (V, D) must share D")
    # Apply RMSNorm before W_U so early-layer residual norms match the final layer scale.
    h_norm = rms_norm(h)  # (L, D)
    logits = h_norm @ wu.T  # (L, V)
    probs = stable_softmax(logits, axis=1, temperature=temperature)  # (L, V)
    p_final = probs[-1]  # (V,)
    kl_to_final = np.array(
        [max(0.0, kl_divergence(p_final, np.maximum(probs[l], 1e-12) / np.sum(np.maximum(probs[l], 1e-12))))
         for l in range(h.shape[0])],
        dtype=np.float64,
    )  # (L,)
    return {
        "logits": logits,
        "probs": probs,
        "top1_ids": np.argmax(probs, axis=1),
        "kl_to_final": kl_to_final,
    }


def latent_lens_semantic_mismatch(
    attn_weights: np.ndarray,
    frame_concept_probs: np.ndarray,
    decoded_probs: np.ndarray,
    true_event_frames: np.ndarray,
) -> dict[str, float]:
    """Diagnose LatentLens sound-event hallucination despite peaked audio attention.

    Implements Ch 7 §7.5.2 LatentLens cross-modal semantic mismatch audit.
    Epistemic badge: [Exact Algorithm].

    Computes:
      - attended_true_mass: total attention mass placed on true acoustic event frames
      - attended_concept_dist: attention-weighted mixture of frame concepts
      - semantic_alignment_cos: cosine similarity between attended concept & decoded token dist
      - semantic_mismatch_jsd: Jensen-Shannon divergence (nats) exposing text-prior override
    """
    w = np.asarray(attn_weights, dtype=np.float64).ravel()  # (T,)
    w = w / np.sum(w)
    fc = np.asarray(frame_concept_probs, dtype=np.float64)  # (T, C)
    dec = np.asarray(decoded_probs, dtype=np.float64).ravel()  # (C,)
    dec = dec / np.sum(dec)
    mask = np.asarray(true_event_frames, dtype=bool).ravel()  # (T,)

    attended_true_mass = float(np.sum(w[mask]))
    # Compute what concept the model actually read from the attended acoustic frames.
    attended_dist = w @ fc  # (C,)
    attended_dist = attended_dist / np.sum(attended_dist)

    cos_align = float(
        np.dot(attended_dist, dec) / (np.linalg.norm(attended_dist) * np.linalg.norm(dec) + 1e-12)
    )
    m = 0.5 * (attended_dist + dec)  # (C,)
    jsd = 0.5 * kl_divergence(attended_dist, np.maximum(m, 1e-12)) + 0.5 * kl_divergence(dec, np.maximum(m, 1e-12))
    return {
        "attended_true_mass": attended_true_mass,
        "semantic_alignment_cos": cos_align,
        "semantic_mismatch_jsd": float(jsd),
        "attended_top_concept": int(np.argmax(attended_dist)),
        "decoded_top_concept": int(np.argmax(dec)),
    }


# ---------------------------------------------------------------------------
# 3. Causal Activation Patching & Exact Indirect Effect IE(l)
# ---------------------------------------------------------------------------

def build_toy_audio_llm_circuit(n_layers: int = 6, dim: int = 12, seed: int = 2026) -> dict[str, object]:
    """Construct a deterministic residual-stream circuit with a localized audio-routing layer.

    Implements Ch 7 §7.5.3 toy circuit for activation patching localization.
    Epistemic badge: [Mechanistic Toy].

    Layer 2 (0-indexed; i.e., 3rd layer) performs the critical cross-modal audio-to-decision
    write into the residual stream; other layers perform minor contextual mixing.
    """
    rng = np.random.default_rng(seed)
    w_audio = []
    w_res = []
    for l_idx in range(n_layers):
        # Small orthogonal-like residual transform
        m = 0.08 * rng.standard_normal((dim, dim))
        w_res.append(m)
        # Critical audio routing concentrated at layer 2 (with minor spill in layer 3)
        gain = 1.65 if l_idx == 2 else (0.30 if l_idx == 3 else 0.04)
        w_audio.append(gain * np.eye(dim, dtype=np.float64))
    # Unembedding head separating true class (dim 0) vs foil class (dim 1)
    u_true = np.zeros(dim, dtype=np.float64)
    u_true[0] = 1.5
    u_foil = np.zeros(dim, dtype=np.float64)
    u_foil[1] = 1.5
    return {
        "n_layers": n_layers,
        "dim": dim,
        "w_res": w_res,
        "w_audio": w_audio,
        "u_true": u_true,
        "u_foil": u_foil,
    }


def forward_toy_circuit(
    circuit: dict[str, object],
    x_prompt: np.ndarray,
    x_audio: np.ndarray,
    patch_layer: int | None = None,
    patch_value: np.ndarray | None = None,
) -> tuple[float, list[np.ndarray]]:
    """Run residual stream forward pass, optionally overwriting post-layer activation."""
    h = np.asarray(x_prompt, dtype=np.float64).copy()
    xa = np.asarray(x_audio, dtype=np.float64)
    states: list[np.ndarray] = []
    for l_idx in range(int(circuit["n_layers"])):
        w_r = circuit["w_res"][l_idx]
        w_a = circuit["w_audio"][l_idx]
        delta = np.tanh(h @ w_r.T + xa @ w_a.T)
        h = h + delta
        if patch_layer is not None and l_idx == patch_layer:
            if patch_value is None:
                raise ValueError("patch_value required when patch_layer is specified")
            h = np.asarray(patch_value, dtype=np.float64).copy()
        states.append(h.copy())
    logit_diff = float(np.dot(circuit["u_true"] - circuit["u_foil"], h))
    return logit_diff, states


def causal_activation_patching(
    circuit: dict[str, object],
    x_prompt: np.ndarray,
    x_audio_clean: np.ndarray,
    x_audio_corrupt: np.ndarray,
) -> dict[str, object]:
    """Compute exact layer-wise Indirect Effect IE(l) via denoising activation patching.

    Implements Ch 7 §7.5.3 Eq. (7-16):
      IE(l) = m_patch(l) - m_corrupt
      IE_norm(l) = IE(l) / (m_clean - m_corrupt)
      Delta_IE(l) = IE(l) - IE(l - 1)
    Epistemic badge: [Exact Algorithm] (denoising causal mediation on toy circuit).
    """
    m_clean, clean_states = forward_toy_circuit(circuit, x_prompt, x_audio_clean)
    m_corrupt, _ = forward_toy_circuit(circuit, x_prompt, x_audio_corrupt)
    total_effect = m_clean - m_corrupt

    n_layers = int(circuit["n_layers"])
    ie = np.zeros(n_layers, dtype=np.float64)
    ie_norm = np.zeros(n_layers, dtype=np.float64)
    for l_idx in range(n_layers):
        m_patch, _ = forward_toy_circuit(
            circuit, x_prompt, x_audio_corrupt,
            patch_layer=l_idx, patch_value=clean_states[l_idx],
        )
        ie[l_idx] = m_patch - m_corrupt
        ie_norm[l_idx] = ie[l_idx] / total_effect if abs(total_effect) > 1e-12 else 0.0

    # Layer-wise marginal contribution Delta_IE(l) = IE(l) - IE(l-1) isolates where info enters!
    marginal_ie = np.diff(ie, prepend=0.0)
    return {
        "m_clean": m_clean,
        "m_corrupt": m_corrupt,
        "total_effect": total_effect,
        "ie_by_layer": ie,
        "ie_norm_by_layer": ie_norm,
        "marginal_ie": marginal_ie,
        "critical_layer": int(np.argmax(marginal_ie)),
    }


# ---------------------------------------------------------------------------
# 4. Toy Audio Sparse Autoencoder (AudioSAE) & Steering Interventions
# ---------------------------------------------------------------------------

def synthesize_polysemantic_audio_features(
    n_samples: int = 320,
    d_model: int = 8,
    n_concepts: int = 12,
    active_k: int = 2,
    seed: int = 2026,
) -> dict[str, object]:
    """Superpose n_concepts > d_model sparse monosemantic acoustic factors into R^{d_model}.

    Implements Ch 7 §7.5.4 superposition data generator for AudioSAE dictionary recovery.
    Epistemic badge: [Mechanistic Toy].

    Concept 0 represents a non-speech hallucination trigger (e.g., silence/noise loop);
    concepts 1..n_concepts-1 represent genuine acoustic/speech features.
    """
    rng = np.random.default_rng(seed)
    # Nearly incoherent unit-norm ground-truth feature dictionary (d_model, n_concepts)
    raw_d = rng.standard_normal((d_model, n_concepts))
    # 5 steps of Welch-bound repulsion to reduce coherence deterministically
    d_gt = raw_d / (np.linalg.norm(raw_d, axis=0, keepdims=True) + 1e-12)
    for _ in range(15):
        gram = d_gt.T @ d_gt - np.eye(n_concepts)
        d_gt = d_gt - 0.15 * (d_gt @ gram)
        d_gt /= np.linalg.norm(d_gt, axis=0, keepdims=True) + 1e-12

    coeffs = np.zeros((n_samples, n_concepts), dtype=np.float64)
    for i in range(n_samples):
        chosen = rng.choice(n_concepts, size=active_k, replace=False)
        coeffs[i, chosen] = rng.uniform(0.8, 1.8, size=active_k)
    x = coeffs @ d_gt.T + 0.03 * rng.standard_normal((n_samples, d_model))
    return {
        "x": x,
        "coeffs": coeffs,
        "dict_gt": d_gt,
    }


def sae_forward(
    x: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    w_dec: np.ndarray,
    b_dec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward pass of overcomplete ReLU Sparse Autoencoder.

    Implements Ch 7 §7.5.4 Eq. (7-17):
      z = ReLU((x - b_dec) @ W_enc^T + b_enc)
      x_hat = z @ W_dec^T + b_dec
    Epistemic badge: [Exact Algorithm].
    """
    # Center inputs around decoder bias b_dec before encoding (standard Bricken et al. SAE tie).
    xc = x - b_dec[None, :]  # (N, d_model)
    z = np.maximum(0.0, xc @ w_enc.T + b_enc[None, :])  # (N, d_sae)
    x_hat = z @ w_dec.T + b_dec[None, :]  # (N, d_model)
    return z, x_hat


def train_audio_sae(
    x: np.ndarray,
    d_sae: int = 24,
    l1_coeff: float = 0.08,
    lr: float = 0.08,
    n_steps: int = 160,
    seed: int = 2026,
) -> dict[str, object]:
    """Train a deterministic L1-sparse overcomplete AudioSAE via Adam in pure NumPy.

    Implements Ch 7 §7.5.4 Eq. (7-17) MSE + lambda_1 * ||z||_1 with unit-norm decoder atoms.
    Epistemic badge: [Exact Algorithm].
    """
    x_arr = np.asarray(x, dtype=np.float64)
    n_samples, d_model = x_arr.shape
    rng = np.random.default_rng(seed)

    # Initialize unit-norm decoder columns and tied encoder transpose
    w_dec = rng.standard_normal((d_model, d_sae))
    w_dec /= np.linalg.norm(w_dec, axis=0, keepdims=True) + 1e-12
    w_enc = w_dec.T.copy()
    b_enc = np.zeros(d_sae, dtype=np.float64)
    b_dec = np.mean(x_arr, axis=0)

    params = [w_enc, b_enc, w_dec, b_dec]
    m_buf = [np.zeros_like(p) for p in params]
    v_buf = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    loss_history: list[float] = []
    for step in range(1, n_steps + 1):
        xc = x_arr - b_dec[None, :]
        pre = xc @ w_enc.T + b_enc[None, :]
        z = np.maximum(0.0, pre)
        x_hat = z @ w_dec.T + b_dec[None, :]
        err = x_hat - x_arr

        mse = float(np.mean(np.sum(err ** 2, axis=1)))
        l1 = float(np.mean(np.sum(z, axis=1)))
        loss_history.append(mse + l1_coeff * l1)

        # Gradients averaged over batch
        d_xhat = (2.0 / n_samples) * err  # (N, d_model)
        g_wdec = d_xhat.T @ z             # (d_model, d_sae)
        g_bdec_out = np.sum(d_xhat, axis=0)

        d_z = d_xhat @ w_dec + (l1_coeff / n_samples) * (z > 0.0)
        d_pre = d_z * (pre > 0.0)
        g_wenc = d_pre.T @ xc             # (d_sae, d_model)
        g_benc = np.sum(d_pre, axis=0)
        g_bdec_in = -np.sum(d_pre @ w_enc, axis=0)
        g_bdec = g_bdec_out + g_bdec_in

        grads = [g_wenc, g_benc, g_wdec, g_bdec]
        for idx, g in enumerate(grads):
            m_buf[idx] = beta1 * m_buf[idx] + (1.0 - beta1) * g
            v_buf[idx] = beta2 * v_buf[idx] + (1.0 - beta2) * (g ** 2)
            m_hat = m_buf[idx] / (1.0 - beta1 ** step)
            v_hat = v_buf[idx] / (1.0 - beta2 ** step)
            params[idx] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Enforce unit L2 norm on every decoder dictionary atom
        params[2] /= np.linalg.norm(params[2], axis=0, keepdims=True) + 1e-12

    w_enc, b_enc, w_dec, b_dec = params
    z_final, x_hat_final = sae_forward(x_arr, w_enc, b_enc, w_dec, b_dec)
    var_total = float(np.sum((x_arr - np.mean(x_arr, axis=0)) ** 2))
    var_resid = float(np.sum((x_arr - x_hat_final) ** 2))
    r2 = 1.0 - var_resid / max(var_total, 1e-12)
    l0_mean = float(np.mean(np.sum(z_final > 1e-4, axis=1)))
    dead_frac = float(np.mean(np.max(z_final, axis=0) <= 1e-4))

    return {
        "w_enc": w_enc,
        "b_enc": b_enc,
        "w_dec": w_dec,
        "b_dec": b_dec,
        "z": z_final,
        "x_hat": x_hat_final,
        "r2": r2,
        "l0_mean": l0_mean,
        "dead_frac": dead_frac,
        "loss_start": loss_history[0],
        "loss_end": loss_history[-1],
    }


def sae_concept_mcc(w_dec: np.ndarray, dict_gt: np.ndarray) -> dict[str, object]:
    """Compute signed Mean Cosine Correlation (MCC) for non-negative ReLU SAE atoms.

    Implements Ch 7 §7.5.4 dictionary recovery metric.
    Epistemic badge: [Exact Algorithm].
    """
    d_dec = w_dec / (np.linalg.norm(w_dec, axis=0, keepdims=True) + 1e-12)  # (d_model, d_sae)
    d_gt = dict_gt / (np.linalg.norm(dict_gt, axis=0, keepdims=True) + 1e-12)  # (d_model, n_concepts)
    cos_mat = d_gt.T @ d_dec  # (n_concepts, d_sae); signed cosine because ReLU z >= 0 fixes sign
    best_latents = np.argmax(cos_mat, axis=1)  # (n_concepts,)
    best_cos = np.max(cos_mat, axis=1)  # (n_concepts,)
    return {
        "mcc": float(np.mean(best_cos)),
        "per_concept_cos": best_cos,
        "matched_latents": best_latents,
    }


def sae_steer_activation(
    x: np.ndarray,
    w_enc: np.ndarray,
    b_enc: np.ndarray,
    w_dec: np.ndarray,
    b_dec: np.ndarray,
    latent_index: int,
    scale: float = 0.0,
) -> np.ndarray:
    """Residual-preserving AudioSAE steering intervention on a target latent.

    Implements Ch 7 §7.5.4 Eq. (7-18):
      x_steered = x + (x_hat_steered - x_hat) = x + (scale - 1) * z_{j*} * W_{dec, :, j*}
    Notice when scale == 1.0, x_steered == x identically (exact zero-perturbation limit).
    Epistemic badge: [Exact Algorithm].
    """
    z, x_hat = sae_forward(x, w_enc, b_enc, w_dec, b_dec)  # (N, d_sae), (N, d_model)
    z_steer = z.copy()
    z_steer[:, latent_index] *= scale
    x_hat_steer = z_steer @ w_dec.T + b_dec[None, :]  # (N, d_model)
    # Adding the delta to raw x preserves the SAE reconstruction residual (x - x_hat) untouched.
    return x + (x_hat_steer - x_hat)


def sae_hallucination_steering_demo(seed: int = 2026) -> dict[str, object]:
    """Train AudioSAE on polysemantic features and clamp the hallucination latent.

    Implements Ch 7 §7.5.4 Eq. (7-17)–(7-18) end-to-end hallucination suppression demo.
    Epistemic badge: [Mechanistic Toy].

    Quantifies non-speech hallucination false-trigger rate before vs. after clamping
    alongside clean-speech preservation (mirroring AudioSAE arXiv:2602.05027).
    """
    syn = synthesize_polysemantic_audio_features(n_samples=320, d_model=8, n_concepts=12, active_k=2, seed=seed)
    sae = train_audio_sae(syn["x"], d_sae=20, l1_coeff=0.25, lr=0.07, n_steps=160, seed=seed)
    mcc_info = sae_concept_mcc(sae["w_dec"], syn["dict_gt"])

    # Concept 0 is the hallucination direction; find the SAE latent most aligned with it
    halluc_latent = int(mcc_info["matched_latents"][0])
    d_gt = syn["dict_gt"]
    rng = np.random.default_rng(seed + 1)

    # Construct 100 non-speech hallucination test vectors (strong concept 0 + minor noise)
    n_eval = 100
    c_halluc = np.zeros((n_eval, 12), dtype=np.float64)
    c_halluc[:, 0] = rng.uniform(1.0, 1.8, size=n_eval)
    for i in range(n_eval):
        c_halluc[i, rng.integers(1, 12)] = rng.uniform(0.2, 0.5)
    x_halluc = c_halluc @ d_gt.T + 0.03 * rng.standard_normal((n_eval, 8))

    # Construct 100 clean speech test vectors (concept 1 speech signal + another non-halluc concept)
    c_clean = np.zeros((n_eval, 12), dtype=np.float64)
    c_clean[:, 1] = rng.uniform(1.0, 1.8, size=n_eval)
    for i in range(n_eval):
        c_clean[i, rng.integers(2, 12)] = rng.uniform(0.3, 0.8)
    x_clean = c_clean @ d_gt.T + 0.03 * rng.standard_normal((n_eval, 8))

    # Linear detector heads (simulating decoder hallucination trigger & clean speech probe)
    w_halluc_head = d_gt[:, 0]
    w_speech_head = d_gt[:, 1]
    halluc_before = float(np.mean((x_halluc @ w_halluc_head) > 0.65))
    clean_before = float(np.mean((x_clean @ w_speech_head) > 0.65))

    # Negative scale (-0.15) compensates L1 shrinkage bias left in residual (x - x_hat)
    x_halluc_steered = sae_steer_activation(
        x_halluc, sae["w_enc"], sae["b_enc"], sae["w_dec"], sae["b_dec"],
        latent_index=halluc_latent, scale=-0.15,
    )
    x_clean_steered = sae_steer_activation(
        x_clean, sae["w_enc"], sae["b_enc"], sae["w_dec"], sae["b_dec"],
        latent_index=halluc_latent, scale=-0.15,
    )
    halluc_after = float(np.mean((x_halluc_steered @ w_halluc_head) > 0.65))
    clean_after = float(np.mean((x_clean_steered @ w_speech_head) > 0.65))
    rel_reduction = (halluc_before - halluc_after) / max(halluc_before, 1e-12)

    return {
        "r2": sae["r2"],
        "l0_mean": sae["l0_mean"],
        "dead_frac": sae["dead_frac"],
        "mcc": mcc_info["mcc"],
        "halluc_latent_idx": halluc_latent,
        "halluc_before": halluc_before,
        "halluc_after": halluc_after,
        "halluc_rel_reduction": rel_reduction,
        "clean_before": clean_before,
        "clean_after": clean_after,
    }


def sarsteer_safe_ablated_projection(
    h_harmful: np.ndarray,
    h_benign: np.ndarray,
    v_refusal: np.ndarray,
    safe_basis: np.ndarray,
    eta: float = 1.0,
) -> dict[str, float]:
    """SARSteer safe-ablated refusal steering geometry (arXiv:2510.17633).

    Implements Ch 7 §7.5.4 Eq. (7-19):
      v_perp = (I - Q Q^T) v_refusal / ||(I - Q Q^T) v_refusal||_2
      h' = h + eta * v_perp
    so steering preserves benign audio utility (zero drift inside safe subspace Q)
    while shifting harmful audio activations onto the refusal direction.
    Epistemic badge: [Exact Algorithm].
    """
    q, _ = np.linalg.qr(np.asarray(safe_basis, dtype=np.float64))  # (D, K_safe) orthonormal basis
    vr = np.asarray(v_refusal, dtype=np.float64).ravel()  # (D,)
    vr_unit = vr / (np.linalg.norm(vr) + 1e-12)  # (D,)
    # Project out component in span(Q) so Q^T v_perp == 0 to machine precision.
    v_perp = vr_unit - q @ (q.T @ vr_unit)  # (D,)
    v_perp /= np.linalg.norm(v_perp) + 1e-12  # (D,)

    hb = np.asarray(h_benign, dtype=np.float64)
    hh = np.asarray(h_harmful, dtype=np.float64)
    # Benign drift measured inside safe subspace Q
    naive_benign_safe_drift = float(np.linalg.norm(q.T @ (eta * vr_unit)))
    sar_benign_safe_drift = float(np.linalg.norm(q.T @ (eta * v_perp)))
    # Refusal alignment gain on harmful activation
    harmful_refusal_before = float(np.dot(hh, vr_unit))
    harmful_refusal_after = float(np.dot(hh + eta * v_perp, vr_unit))
    return {
        "naive_benign_safe_drift": naive_benign_safe_drift,
        "sar_benign_safe_drift": sar_benign_safe_drift,
        "harmful_refusal_before": harmful_refusal_before,
        "harmful_refusal_after": harmful_refusal_after,
        "benign_norm_preservation_err": float(np.linalg.norm((q.T @ (hb + eta * v_perp)) - (q.T @ hb))),
    }
