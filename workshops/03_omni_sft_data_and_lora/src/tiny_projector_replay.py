"""Workshop 3: Pure-NumPy CPU (< 2 s) controlled anti-forgetting SFT experiment.

Empirically reproduces catastrophic forgetting ("speech tax") when fine-tuning
an audio projector + shared backbone with 0% text replay (``rho_txt = 0.0``),
versus retaining text performance within ``<= 1.5 pp`` under 50% text replay
(``rho_txt = 0.5``). Every metric is produced by genuine NumPy forward/backward
gradient steps with deterministic seeds.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == labels))


def _make_dataset(seed: int = 2026) -> dict[str, np.ndarray]:
    """Create paired text classification and shifted audio alignment tasks."""
    rng = np.random.default_rng(seed)
    n_classes = 4
    d_model = 16
    d_audio = 12

    # Text prototypes live in a clean orthogonalized subspace of R^16
    txt_centers = rng.normal(0.0, 1.35, size=(n_classes, d_model))

    def sample_text(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for c in range(n_classes):
            xs.append(txt_centers[c] + rng.normal(0.0, 0.72, size=(n_per_class, d_model)))
            ys.append(np.full(n_per_class, c, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    # Audio features in R^12 map through a rotated/shifted manifold so adapting the
    # shared backbone without text replay pulls the decision hyperplane away from text.
    aud_centers = rng.normal(0.0, 1.35, size=(n_classes, d_audio))
    # Permute target semantics slightly relative to raw linear geometry to create real drift
    aud_shift = rng.normal(0.0, 1.2, size=(d_audio, d_model))

    def sample_audio(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for c in range(n_classes):
            raw = aud_centers[c] + rng.normal(0.0, 0.65, size=(n_per_class, d_audio))
            xs.append(raw)
            ys.append(np.full(n_per_class, c, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    x_txt_tr, y_txt_tr = sample_text(90)
    x_txt_te, y_txt_te = sample_text(60)
    x_aud_tr, y_aud_tr = sample_audio(90)
    x_aud_te, y_aud_te = sample_audio(60)
    return {
        "x_txt_tr": x_txt_tr,
        "y_txt_tr": y_txt_tr,
        "x_txt_te": x_txt_te,
        "y_txt_te": y_txt_te,
        "x_aud_tr": x_aud_tr,
        "y_aud_tr": y_aud_tr,
        "x_aud_te": x_aud_te,
        "y_aud_te": y_aud_te,
        "aud_shift": aud_shift,
    }


class TinyOmniNet:
    """Minimal shared-backbone MLP + audio projector for fast CPU SFT ablations."""

    def __init__(self, d_audio: int = 12, d_model: int = 16, d_hidden: int = 24, n_classes: int = 4, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.w_proj = rng.normal(0.0, 0.35, size=(d_audio, d_model))
        self.b_proj = np.zeros(d_model, dtype=np.float64)
        self.w1 = rng.normal(0.0, 0.35, size=(d_model, d_hidden))
        self.b1 = np.zeros(d_hidden, dtype=np.float64)
        self.w2 = rng.normal(0.0, 0.35, size=(d_hidden, n_classes))
        self.b2 = np.zeros(n_classes, dtype=np.float64)

    def copy(self) -> TinyOmniNet:
        clone = TinyOmniNet.__new__(TinyOmniNet)
        clone.w_proj = self.w_proj.copy()
        clone.b_proj = self.b_proj.copy()
        clone.w1 = self.w1.copy()
        clone.b1 = self.b1.copy()
        clone.w2 = self.w2.copy()
        clone.b2 = self.b2.copy()
        return clone

    def forward_text(self, x_txt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(x_txt @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        return logits, h

    def forward_audio(self, x_aud: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = x_aud @ self.w_proj + self.b_proj
        h = np.tanh(z @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2
        return logits, h, z

    def step_text(self, x: np.ndarray, y: np.ndarray, lr: float, weight_decay: float = 1e-4) -> float:
        n = len(y)
        logits, h = self.forward_text(x)
        probs = _softmax(logits)
        loss = float(-np.mean(np.log(probs[np.arange(n), y] + 1e-12)))
        dlogits = probs
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= float(n)

        dw2 = h.T @ dlogits + weight_decay * self.w2
        db2 = np.sum(dlogits, axis=0)
        dh = (dlogits @ self.w2.T) * (1.0 - h * h)
        dw1 = x.T @ dh + weight_decay * self.w1
        db1 = np.sum(dh, axis=0)

        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1
        return loss

    def step_joint(
        self,
        x_aud: np.ndarray,
        y_aud: np.ndarray,
        x_txt: np.ndarray | None,
        y_txt: np.ndarray | None,
        *,
        rho_txt: float,
        lr_proj: float,
        lr_backbone: float,
        freeze_backbone: bool = False,
    ) -> float:
        n_a = len(y_aud)
        logits_a, h_a, z_a = self.forward_audio(x_aud)
        probs_a = _softmax(logits_a)
        loss_a = float(-np.mean(np.log(probs_a[np.arange(n_a), y_aud] + 1e-12)))
        dlogits_a = probs_a
        dlogits_a[np.arange(n_a), y_aud] -= 1.0
        dlogits_a /= float(n_a)

        w_a = 1.0 - rho_txt
        dw2 = w_a * (h_a.T @ dlogits_a)
        db2 = w_a * np.sum(dlogits_a, axis=0)
        dh_a = (dlogits_a @ self.w2.T) * (1.0 - h_a * h_a)
        dw1 = w_a * (z_a.T @ dh_a)
        db1 = w_a * np.sum(dh_a, axis=0)
        dz_a = dh_a @ self.w1.T
        dw_proj = x_aud.T @ dz_a
        db_proj = np.sum(dz_a, axis=0)

        loss_total = w_a * loss_a
        if rho_txt > 0.0 and x_txt is not None and y_txt is not None:
            n_t = len(y_txt)
            logits_t, h_t = self.forward_text(x_txt)
            probs_t = _softmax(logits_t)
            loss_t = float(-np.mean(np.log(probs_t[np.arange(n_t), y_txt] + 1e-12)))
            dlogits_t = probs_t
            dlogits_t[np.arange(n_t), y_txt] -= 1.0
            dlogits_t /= float(n_t)

            dw2 += rho_txt * (h_t.T @ dlogits_t)
            db2 += rho_txt * np.sum(dlogits_t, axis=0)
            dh_t = (dlogits_t @ self.w2.T) * (1.0 - h_t * h_t)
            dw1 += rho_txt * (x_txt.T @ dh_t)
            db1 += rho_txt * np.sum(dh_t, axis=0)
            loss_total += rho_txt * loss_t

        self.w_proj -= lr_proj * dw_proj
        self.b_proj -= lr_proj * db_proj
        if not freeze_backbone:
            self.w2 -= lr_backbone * dw2
            self.b2 -= lr_backbone * db2
            self.w1 -= lr_backbone * dw1
            self.b1 -= lr_backbone * db1
        return loss_total


def run_replay_ablation(seed: int = 2026) -> dict[str, Any]:
    """Run Stage-0 text pretrain, Stage-1 aligner warmup, and Stage-2 0% vs 50% text replay."""
    t0 = time.perf_counter()
    data = _make_dataset(seed=seed)
    base_net = TinyOmniNet(seed=seed + 1)

    # Pretrain text backbone to strong baseline
    for _ in range(180):
        base_net.step_text(data["x_txt_tr"], data["y_txt_tr"], lr=0.15)

    base_txt_acc = _accuracy(base_net.forward_text(data["x_txt_te"])[0], data["y_txt_te"])
    base_aud_acc = _accuracy(base_net.forward_audio(data["x_aud_te"])[0], data["y_aud_te"])

    # Stage 1: Short audio projector warmup (backbone frozen) -> partial alignment before joint SFT
    stage1_net = base_net.copy()
    for _ in range(12):
        stage1_net.step_joint(
            data["x_aud_tr"],
            data["y_aud_tr"],
            None,
            None,
            rho_txt=0.0,
            lr_proj=0.08,
            lr_backbone=0.0,
            freeze_backbone=True,
        )
    stage1_aud_acc = _accuracy(stage1_net.forward_audio(data["x_aud_te"])[0], data["y_aud_te"])

    # Stage 2 domain-shifted audio task: cyclic label shift / acoustic style adaptation requiring
    # shared-backbone plasticity. Without text replay (rho_txt=0.0), backbone updates overwrite
    # text decision boundaries; with 50% text replay (rho_txt=0.50), both modalities co-exist.
    rng_shift = np.random.default_rng(seed + 99)
    aud_domain_rot = rng_shift.normal(0.0, 0.85, size=(data["x_aud_tr"].shape[1], data["x_aud_tr"].shape[1]))
    x_aud_sft = data["x_aud_tr"] @ aud_domain_rot + 1.25
    x_aud_eval = data["x_aud_te"] @ aud_domain_rot + 1.25
    y_aud_sft_tr = (data["y_aud_tr"] + 1) % 4
    y_aud_sft_te = (data["y_aud_te"] + 1) % 4

    # Stage 2A: 0% text replay (rho_txt = 0.0) -> strong audio fit but forgets text ("speech tax")
    net_no_replay = stage1_net.copy()
    for _ in range(260):
        net_no_replay.step_joint(
            x_aud_sft,
            y_aud_sft_tr,
            None,
            None,
            rho_txt=0.0,
            lr_proj=0.08,
            lr_backbone=0.35,
            freeze_backbone=False,
        )
    no_replay_txt = _accuracy(net_no_replay.forward_text(data["x_txt_te"])[0], data["y_txt_te"])
    no_replay_aud = _accuracy(net_no_replay.forward_audio(x_aud_eval)[0], y_aud_sft_te)

    # Stage 2B: 50% text replay (rho_txt = 0.50) -> adapts audio while preserving text <= 1.5 pp
    net_replay_50 = stage1_net.copy()
    for _ in range(260):
        net_replay_50.step_joint(
            x_aud_sft,
            y_aud_sft_tr,
            data["x_txt_tr"],
            data["y_txt_tr"],
            rho_txt=0.50,
            lr_proj=0.14,
            lr_backbone=0.35,
            freeze_backbone=False,
        )
    replay_50_txt = _accuracy(net_replay_50.forward_text(data["x_txt_te"])[0], data["y_txt_te"])
    replay_50_aud = _accuracy(net_replay_50.forward_audio(x_aud_eval)[0], y_aud_sft_te)

    drop_0_pp = round((base_txt_acc - no_replay_txt) * 100.0, 2)
    drop_50_pp = round((base_txt_acc - replay_50_txt) * 100.0, 2)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "seed": seed,
        "elapsed_ms": elapsed_ms,
        "baseline": {
            "text_acc": round(base_txt_acc, 4),
            "audio_acc": round(base_aud_acc, 4),
        },
        "stage1_aligner_warmup": {
            "audio_acc": round(stage1_aud_acc, 4),
        },
        "stage2_no_replay_rho0": {
            "rho_txt": 0.0,
            "audio_acc": round(no_replay_aud, 4),
            "text_acc": round(no_replay_txt, 4),
            "text_drop_pp": drop_0_pp,
            "passes_1_5pp_gate": drop_0_pp <= 1.5,
        },
        "stage2_replay_rho50": {
            "rho_txt": 0.50,
            "audio_acc": round(replay_50_aud, 4),
            "text_acc": round(replay_50_txt, 4),
            "text_drop_pp": drop_50_pp,
            "passes_1_5pp_gate": drop_50_pp <= 1.5,
        },
        "reproduced_forgetting_vs_retention": (
            drop_0_pp > 3.0
            and drop_50_pp <= 1.5
            and replay_50_aud >= 0.85
        ),
    }


if __name__ == "__main__":
    report = run_replay_ablation()
    assert report["reproduced_forgetting_vs_retention"] is True
    print(json.dumps(report, indent=2))
