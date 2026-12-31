# Workshop 5: Thinker Packing Isolation, Six RLVR Optimizers, MGRD/DuplexPO, and SARSteer Safety Red Team

🌐 [简体中文](README.md) ｜ **English**

This workshop focuses on the final mathematical gate before launching post-trained omni-modal Thinker models (SFT/RLVR) and audio safety defenses. Every module uses only the Python standard library and NumPy, completes end-to-end numerical verification offline on CPU in under two seconds, and integrates seamlessly with the six-station stateful [`codes/omni_mini/`](../../codes/omni_mini/README_EN.md) pipeline.

## Workshop Objectives

- Verify numerical equivalence (error $< 10^{-12}$) between variable-length sample packing (`cu_seqlens` block-diagonal causal mask) and isolated per-sample forward passes, count cross-sample attention leak pairs when isolation is omitted, and verify the `labels = -100` contract on audio prefixes (strictly zero gradient, strictly positive forward attention).
- Implement and verify analytical gradients against central finite differences for six RLVR optimizers (GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO) and Schulman's unbiased positive-definite $k_3$ KL estimator.
- Verify MGRD counterfactual-probe reward decomposition that strips out text-shortcut audio-blind samples, together with DuplexPO frame-level gradient gating over critical full-duplex time windows.
- Implement SARSteer orthogonal safety steering vectors via economy SVD null-space projection, verifying high-dimensional orthogonality error $< 10^{-12}$ and `0%` benign false-refusal rate.
- Run the full `AR-01` through `AR-08` anti-blindness and fail-closed audio red-team audit, connecting to the bundled real sarcasm speech clips `sarcasm_zh_ironic.wav` / `sarcasm_zh_sincere.wav` and the `codes/omni_mini/` S04–S06 state ledger.

## Module Data Flow

```text
  Varlen Packed Samples + Real Sarcasm WAVs (sarcasm_zh_ironic / sincere) + codes/omni_mini/ S04-S06 Ledger
         │
         ├──▶ [packing_and_masking.py]  ──▶ cu_seqlens Block-Diagonal Equivalence & labels=-100 Grad/Attn Split
         ├──▶ [rlvr_and_duplexpo.py]    ──▶ Six RLVR Optimizers / KL k3 Finite-Diff / MGRD Unblinding / DuplexPO Gate
         └──▶ [sarsteer_and_redteam.py] ──▶ SARSteer SVD Null-Space Steering & AR-01..AR-08 Fail-Closed Red-Team Gate
                                                      │
                                                      ▼
                                        [run_thinker_rl_safety.py] ──▶ Combined JSON Audit Report (overall_passed)
```

## File Manifest and Responsibilities

| File | Responsibility |
| :--- | :--- |
| [`__init__.py`](__init__.py) | Package entry point for Workshop 5 |
| [`src/__init__.py`](src/__init__.py) | Source subpackage initialization |
| [`src/packing_and_masking.py`](src/packing_and_masking.py) | `cu_seqlens` block-diagonal causal packing, cross-sample leak pair counting, and `labels = -100` gradient/attention split verification |
| [`src/rlvr_and_duplexpo.py`](src/rlvr_and_duplexpo.py) | GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO, KL $k_3$ finite-difference check, MGRD counterfactual unblinding, and DuplexPO critical time windows |
| [`src/sarsteer_and_redteam.py`](src/sarsteer_and_redteam.py) | SARSteer SVD null-space orthogonal safety steering and `AR-01`–`AR-08` audio red-team fail-closed gate |
| [`src/run_thinker_rl_safety.py`](src/run_thinker_rl_safety.py) | Offline CPU CLI entry point integrating all checks, reading real sarcasm WAVs, and emitting a JSON report |
| [`tests/__init__.py`](tests/__init__.py) | Test subpackage initialization |
| [`tests/test_ws05_smoke.py`](tests/test_ws05_smoke.py) | 6 strictly non-circular smoke tests (`WS05-01`–`WS05-06`) |

## Quick Run and Unit Test Verification

Run from the repository root (requires only the repository `.venv`; runtime ~1–2 s):

```bash
# 1. Run Workshop 5 end-to-end offline on CPU and print the JSON audit report
.venv/bin/python workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py --mode cpu-offline

# 2. Run all 6 non-circular smoke tests
.venv/bin/python -m unittest discover -s workshops/05_thinker_rl_and_safety/tests -v
```

## Companion Reading and Related Links

- Workshops overview: [`workshops/README_EN.md`](../README_EN.md)
- Handbook 07 Workshop 5 walkthrough: [HB-07 · Workshop 5: Thinker Packing, Six RLVR Optimizers, MGRD/DuplexPO and SARSteer Safety Red Team](../../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-05)
- Related engineering handbook and stateful pipeline: [HB-03 · Pre-Training, Multimodal SFT, and Audio RL Recipes](../../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md), [`codes/omni_mini/`](../../codes/omni_mini/README_EN.md)
- Linked textbook chapters: [Chapter 16 · Mechanistic Interpretability for Audio LLMs: AudioSAE and SARSteer Orthogonal Safety Steering](../../chapters_en/16_mechanistic-interp-audiosae-steer.md), [Chapter 23 · Dual-Track Audio Data Curation and Omni-Modal Pretraining](../../chapters_en/23_data-pipelines-omni-pretraining.md), [Chapter 24 · Multimodal Supervised Fine-Tuning (SFT), Anti-Forgetting, and Offline Preference Optimization](../../chapters_en/24_multimodal-sft-offline-preference.md), [Chapter 25 · Audio Online Reinforcement Learning (Part I): Policy Gradient Intuition, KL Estimators, and Six RLVR Optimizers](../../chapters_en/25_audio-online-rl-optimizers.md), [Chapter 26 · Audio Online Reinforcement Learning (Part II): Four Thinker Battlefields, Counterfactual Anti-Cheating, and Differentiable Reward Boundaries](../../chapters_en/26_audio-online-rl-domains.md), [Chapter 27 · Omni-Modal Audio Safety Attack Surfaces, Defense-in-Depth Guardrails, and Safety Evaluation](../../chapters_en/27_audio-llm-safety-guardrails.md)
