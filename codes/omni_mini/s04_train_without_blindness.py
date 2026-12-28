#!/usr/bin/env python3
"""Omni-Mini S04: Train Without Blindness — Packing, labels=-100, KL k3 & MGRD."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codes.omni_mini import read_state, station_main, try_load_kernel, write_state


def _attn(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    s = (q @ k.T) / np.sqrt(q.shape[-1]) + np.where(mask, 0.0, -1e9)
    p = np.exp(s - np.max(s, axis=-1, keepdims=True)) * mask
    return (p / np.sum(p, axis=-1, keepdims=True)) @ v


def run_station(out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    kernels = {k: try_load_kernel(k)[1] for k in ("g33", "g34", "g35", "g36")}
    s03 = read_state(out, "s03_state.json")
    l1 = max(4, min(8, len(str(s03.get("committed_text", ""))) + 1))
    l2 = 6
    tot = l1 + l2
    rng = np.random.default_rng(42)
    q, k, v = rng.normal(size=(tot, 8)), rng.normal(size=(tot, 8)), rng.normal(size=(tot, 8))
    blk = np.zeros((tot, tot), dtype=bool)
    blk[:l1, :l1], blk[l1:, l1:] = np.tril(np.ones((l1, l1), bool)), np.tril(np.ones((l2, l2), bool))
    packing_diff = float(np.max(np.abs(_attn(q, k, v, blk) - np.vstack([_attn(q[:l1], k[:l1], v[:l1], blk[:l1, :l1]), _attn(q[l1:], k[l1:], v[l1:], blk[l1:, l1:])]))))
    labels, logits = np.array([-100, -100, -100, -100, 1, 2, 0, 3]), rng.normal(size=(8, 4))
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    grads, valid = np.zeros_like(logits), labels != -100
    grads[valid] = probs[valid]
    grads[valid, labels[valid]] -= 1.0
    grads /= np.sum(valid)
    masked_ratio = float(np.linalg.norm(grads[~valid]) / max(float(np.linalg.norm(grads[valid])), 1e-12))
    p_th, p_ref = np.array([0.75, 0.25]), np.array([0.50, 0.50])
    r = p_ref / p_th
    kl_k3 = float(np.sum(p_th * (r - 1.0 - np.log(r))))
    r_raw, blind_hit = [1.0, 1.0, -1.0, -1.0], [False, True, False, False]
    r_mgrd = [0.0 if (rv > 0 and bh) else rv for rv, bh in zip(r_raw, blind_hit)]
    state = {
        "station": "S04", "upstream_s03_ok": bool(s03["ok"]), "packing_max_diff": packing_diff,
        "masked_grad_ratio": masked_ratio, "kl_k3_value": round(kl_k3, 6), "mgrd_rewards": r_mgrd,
        "blind_samples_stripped": int(sum(1 for rv, bh in zip(r_raw, blind_hit) if rv > 0 and bh)),
        "kernels_used": kernels,
        "ok": bool(s03["ok"] and packing_diff < 1e-12 and masked_ratio == 0.0 and kl_k3 >= 0.0 and r_mgrd == [1.0, 0.0, -1.0, -1.0]),
    }
    write_state(out, "s04_state.json", state)
    return state


if __name__ == "__main__":
    station_main(run_station, "Omni-Mini S04: Train Without Blindness")
