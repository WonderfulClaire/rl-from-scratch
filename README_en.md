<div align="center">

# RL From Scratch · A Complete Reinforcement Learning Library

**Math Derivations + From-Scratch Implementations + Reproducible Experiments — All in One**

*From tabular methods all the way to RLHF, agentic post-training, and algorithmic trading, using numpy / PyTorch only.*

[![CI](https://github.com/WonderfulClaire/rl-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/WonderfulClaire/rl-from-scratch/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WonderfulClaire/rl-from-scratch/blob/main/notebooks/00_quickstart_tour.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Stars](https://img.shields.io/github/stars/WonderfulClaire/rl-from-scratch?style=social)](https://github.com/WonderfulClaire/rl-from-scratch/stargazers)

[简体中文](README.md) · **English**

[Roadmap](#-roadmap) · [Results](#-results-real-runs) · [Quick Start](#-quick-start) · [Learning Path](#-learning-path) · [Papers](papers.md) · [Contributing](CONTRIBUTING.md)


<img src="assets/rl-curriculum-map.svg" alt="RL From Scratch: 12 chapters from tabular MDP/TD and DQN to PPO/SAC, RLHF/GRPO, and Agentic Post-Training" width="100%" />

</div>

## Post-training: from environment RL to language models

[Chapter 12 (Chinese)](12_agentic_post_training/README.md) extends Chapter 10's optimization objectives into tool-using agent environments: why verifier isolation precedes algorithm choice, how reward hacking emerges, why the harness is part of the training distribution, and how verified trajectories feed SFT → RL.

[Chapter 10 (Chinese)](10_rlhf_dpo_grpo/README.md) connects token-level MDPs, PPO/GAE, GRPO, KL sampling assumptions, reward design and DPO. It includes a computation diagram, worked examples and an explicit audit of the existing toy implementation.

```bash
python 10_rlhf_dpo_grpo/mechanism_demo.py
python 10_rlhf_dpo_grpo/post_training_zoo.py
```

Zero heavy dependencies; checks clipping gradients, equal-reward groups, KL estimation, finite-sample baselines, plus **GRPO vs. Dr.GRPO (length & std bias), DAPO (Clip-Higher + Dynamic Sampling), and On-Policy Distillation (OPD)**.

Chapter 12 ships two runnable Agentic RL diagnostics:

```bash
python 12_agentic_post_training/agentic_grpo_demo.py
python 12_agentic_post_training/multiturn_credit_demo.py
```

The first contrasts naive public-test rewards against a secure verifier under identical GRPO updates; the second quantifies **unmasked observation-token leakage** and **Outcome-Only vs. Step-Level credit assignment** in multi-turn tool-use trajectories.

---

## 💡 Why This Repository?

Most RL learning materials fall into two extremes:

> **Intuition-only, no derivation** — "PPO is just clipping," but you still don't understand where the objective comes from.
>
> **Equations-only, no working code** — Beautiful pseudocode on paper, but nothing converges when you actually implement it.

This repository ties three things together: derivations, learning implementations, and experiment records; validation scope should be checked for each chapter.

12 chapters covering the full spectrum of modern reinforcement learning — from tabular methods to RLHF, agentic post-training, and algorithmic trading.

---

## ✨ Key Features

### 🔢 Complete & Traceable Math Derivations
Every algorithm starts from the objective function and is derived step-by-step to the update rule. We explicitly mark where approximations happen and why they hold. No black boxes.

### 🛠️ Everything Implemented From Scratch
Tabular methods in pure NumPy; deep RL with only basic PyTorch operators — **no wrappers, no inheritance, no black-box libraries** like Stable-Baselines3. Every line of code corresponds to a specific equation in the derivation.

### 🧪 Honest, Reproducible Experiments
The repository includes standard and custom environments; saved benchmark files contain aggregate curves rather than complete per-seed trajectories. Learning curves come from **real runs with fixed seeds**. **Failure cases are reported honestly too** — e.g. in Chapter 11 the DQN trader underperforms buy-and-hold on the test split, a live demonstration of the backtest-overfitting trap.

### 📚 Structured 12-Chapter Curriculum
From MDP fundamentals to RLHF alignment and agentic post-training, from single-agent to multi-agent, from discrete control to quantitative trading — not a random collection of algorithms, but a **complete learning path**.

---

## 🗺️ Roadmap

### Part I: Tabular Methods (NumPy)

| Chapter | Topic | Core Mathematics | Environment |
|:-------:|-------|------------------|-------------|
| [01](01_mdp_bellman/) | MDP & Bellman Equations | Markov Decision Processes, Bellman expectation/optimality equations, contraction mapping & fixed point | GridWorld (custom) |
| [02](02_dynamic_programming/) | Dynamic Programming | Policy evaluation, policy iteration, value iteration & convergence proofs | GridWorld |
| [03](03_monte_carlo_td/) | Monte Carlo & Temporal Difference | First-visit MC, TD(0), bias-variance tradeoff, n-step / TD(λ) | Random Walk |
| [04](04_sarsa_qlearning/) | SARSA & Q-Learning | On-policy vs off-policy, convergence conditions, maximization bias & Double Q | CliffWalking (custom) |

### Part II: Deep Value-Based Methods (PyTorch)

| Chapter | Topic | Core Mathematics | Environment |
|:-------:|-------|------------------|-------------|
| [05](05_dqn_family/) | DQN Family | Deadly triad, target networks, Double DQN overestimation analysis, Dueling decomposition, PER importance sampling | CartPole-v1 |

### Part III: Policy Optimization (PyTorch)

| Chapter | Topic | Core Mathematics | Environment |
|:-------:|-------|------------------|-------------|
| [06](06_policy_gradient/) | Policy Gradient: REINFORCE & A2C | Full policy gradient theorem proof, baseline invariance proof, GAE | CartPole-v1 |
| [07](07_trpo_ppo/) | TRPO & PPO | Performance difference lemma, Hessian-free FVP + Conjugate Gradient + KL line search (`trpo.py`), PPO-clip (`ppo.py`) | CartPole-v1 |
| [08](08_continuous_control/) | Continuous Control: DDPG / TD3 / SAC | Deterministic policy gradient theorem, TD3's three tricks, maximum-entropy RL & soft Bellman equation, reparameterization | Pendulum-v1 |

### Part IV: Frontiers & Applications

| Chapter | Topic | Core Mathematics | Environment |
|:-------:|-------|------------------|-------------|
| [09](09_multi_agent/) | Multi-Agent RL | Stochastic games, non-stationarity, CTDE paradigm, IPPO / MAPPO | Cooperative matrix game + multi-agent grid |
| [10](10_rlhf_dpo_grpo/) | LLM Post-Training: RLHF / DPO / GRPO / Dr.GRPO / DAPO / OPD | Bradley-Terry, closed-form KL optimum, DPO, GRPO vs. Dr.GRPO, DAPO Clip-Higher & OPD | Toy LM + numerical zoo |
| [11](11_rl_for_trading/) | RL for Trading | Trading MDP modeling, position management, cost-aware reward design, backtest pitfalls | Custom trading environment (synthetic-style data) |
| [12](12_agentic_post_training/) | Agentic Post-Training | Verifiable reward, reward hacking, harness generalization, trajectory → SFT → RL | Deterministic toy agent environment |

---

> Verification note: saved curve files contain cross-seed aggregates. Algorithms have different final step counts, and training termination is not a measured first-solve time. See the [data and metric audit](results/RESULTS.md).

## 📊 Results (real runs)

> The saved plots are documented as **mean ± std over 3 random seeds**. CartPole and Pendulum use environment steps; the multi-agent experiment uses training iterations. Available data and verification limits are recorded in [results/RESULTS.md](results/RESULTS.md).

### CartPole-v1: Four Mainstream Algorithms Head-to-Head

![CartPole learning curves](results/cartpole_curves.png)

*Saved training curves for four implementations. Their endpoints have different step counts and cannot be directly ranked as a common-budget evaluation.*

### Pendulum-v1: Three Continuous-Control Algorithms

![Pendulum learning curves](results/pendulum_curves.png)

*Saved curves for three continuous-control implementations; any comparison is specific to this task and configuration.*

### Multi-Agent (Chapter 09): MAPPO vs IPPO

![MAPPO vs IPPO learning curves](results/mappo_gridworld_curves.png)

*Aggregate MAPPO and IPPO curves on the Rendezvous gridworld; not a cross-task ranking.*

Reproduce:

```bash
python tools/benchmark.py --suite cartpole --seeds 3
python tools/benchmark.py --suite pendulum --seeds 3
python tools/mappo_curve.py --seeds 3 --iters 200
```

---

## 🚀 Quick Start

### Requirements
- Python 3.10+
- PyTorch 2.0+ (tabular chapters need only NumPy)

### Three Steps to Your First Run

```bash
# 1. Clone the repo
git clone https://github.com/WonderfulClaire/rl-from-scratch.git
cd rl-from-scratch

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run a demo (every chapter runs standalone)
python 05_dqn_family/dqn.py --double --dueling   # DQN family (stack --per too)
```

More demos:

```bash
python 02_dynamic_programming/dp_solvers.py    # policy iteration vs value iteration
python 07_trpo_ppo/ppo.py                      # PPO-clip
python 11_rl_for_trading/dqn_trader.py         # RL trading + backtest pitfalls

python tests/smoke_test.py                     # fast smoke tests (tabular chapters)
```

All demos are validated on **CPU** (finish in minutes) — no GPU required.

---

## 📁 Project Structure

```
rl-from-scratch/
├── 01_mdp_bellman/           # MDP & Bellman Equations
├── 02_dynamic_programming/   # Dynamic Programming
├── 03_monte_carlo_td/        # Monte Carlo & Temporal Difference
├── 04_sarsa_qlearning/       # SARSA & Q-Learning
├── 05_dqn_family/            # DQN Family (Double / Dueling / PER)
├── 06_policy_gradient/       # Policy Gradient (REINFORCE / A2C)
├── 07_trpo_ppo/              # TRPO & PPO
├── 08_continuous_control/    # Continuous Control (DDPG / TD3 / SAC)
├── 09_multi_agent/           # Multi-Agent RL (IPPO / MAPPO)
├── 10_rlhf_dpo_grpo/         # RLHF / DPO / GRPO
├── 11_rl_for_trading/        # RL for Algorithmic Trading
├── 12_agentic_post_training/ # Verifier / reward hacking / harness generalization
├── results/                  # Real experiment results & plots
├── tests/                    # Smoke tests
├── tools/                    # Benchmark tooling
├── papers.md                 # Per-chapter paper reading list
├── notation.md               # Unified notation conventions
├── requirements.txt          # Dependencies
├── CONTRIBUTING.md           # Contributing guidelines
└── README_en.md              # This file
```

---

## 🛤️ Learning Path

- **Beginner**: 01 → 02 → 03 → 04 → 05 → 06 → 07 covers the backbone of modern RL.
- **For LLM / RLHF / Agentic Training roles**: master the derivations in 06 & 07 (PPO is the heart of RLHF), then study 10 (PPO / GRPO / DPO) and 12 (Verifier / Reward Hacking / Harness).
- **For quant trading**: build foundations with 01-05, then study 11, focusing on reward design and the backtest-pitfalls section.
- **Just want the formulas**: each chapter's README derivation is self-contained.

Skim [notation.md](notation.md) first, then pair with [papers.md](papers.md) for the "README derivation → original paper motivation → this repo's code" loop.

---

## 🎯 Design Principles

1. **Code serves teaching**: single-file, framework-free, comments mapped to equation numbers; not optimized for production performance.
2. **No skipped steps**: every equals sign is either obvious or justified; approximations are explicitly marked.
3. **Honest experiments**: all learning curves come from real runs with fixed seeds; failure cases reported honestly.

---

## 🤝 Contributing

Contributions are welcome — bug fixes, derivation improvements, new algorithms, reproduction reports. Read [CONTRIBUTING.md](CONTRIBUTING.md) and submit a PR.

<a href="https://github.com/WonderfulClaire/rl-from-scratch/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=WonderfulClaire/rl-from-scratch" />
</a>

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=WonderfulClaire/rl-from-scratch&type=Date)](https://star-history.com/#WonderfulClaire/rl-from-scratch&Date)

---

## 📄 License

[MIT](LICENSE) © WonderfulClaire

<div align="center">

**If this repository helps you, please ⭐ Star it to show your support!**

</div>
