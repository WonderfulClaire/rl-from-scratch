# Changelog

## v1.1.0 — 2026-12-18

- Added true from-scratch `07_trpo_ppo/trpo.py` (Hessian-free Fisher-Vector Product, Conjugate Gradient solver, and KL-constrained backtracking line search on CartPole-v1), covered by `tests/smoke_deep.py`.
- Added `10_rlhf_dpo_grpo/post_training_zoo.py`: deterministic numerical diagnostics contrasting GRPO vs. Dr.GRPO (length & difficulty-std bias), PPO symmetric clip vs. DAPO (Clip-Higher + Dynamic Sampling), and DPO vs. On-Policy Distillation (OPD).
- Added `12_agentic_post_training/multiturn_credit_demo.py`: quantifies observation-token loss-masking leakage and outcome-only vs. step-level credit assignment in multi-turn tool-use trajectories.

## v1.0.0 — 2026-12-18

- Complete 12-chapter RL curriculum from tabular MDP/DP/MC/TD to DQN, PPO, SAC, MAPPO, RLHF/DPO/GRPO, RL for Trading, and Agentic Post-Training.
- Added interactive Colab/Jupyter quickstart notebook (`notebooks/00_quickstart_tour.ipynb`), `Makefile`, Codespaces `.devcontainer`, `CITATION.cff`, and `SECURITY.md`.
- Fixed Chapter 03 Random Walk smoke test to compare multi-seed final RMSE curves and assert `TD(0) < MC`.
