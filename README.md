<div align="center">

# RL From Scratch · 强化学习算法全景库

**数学推导 + 从零实现 + 可运行验证 —— 三位一体的强化学习学习库**

*Rigorous math derivations, from-scratch code (numpy / PyTorch only), and honest reproducible experiments — from tabular methods all the way to RLHF, agentic post-training, and quant trading.*

[![CI](https://github.com/WonderfulClaire/rl-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/WonderfulClaire/rl-from-scratch/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WonderfulClaire/rl-from-scratch/blob/main/notebooks/00_quickstart_tour.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Stars](https://img.shields.io/github/stars/WonderfulClaire/rl-from-scratch?style=social)](https://github.com/WonderfulClaire/rl-from-scratch/stargazers)

**简体中文** · [English](README_en.md)

[内容地图](#-内容地图) · [效果一览](#-效果一览real-runs) · [快速开始](#-快速开始) · [学习路线](#-学习路线建议) · [论文清单](papers.md) · [贡献](CONTRIBUTING.md)


<img src="assets/rl-curriculum-map.svg" alt="RL From Scratch: 12 chapters from tabular MDP/TD and DQN to PPO/SAC, RLHF/GRPO, and Agentic Post-Training" width="100%" />

</div>

## 后训练专题：从环境 RL 走向语言模型

[第 12 章](12_agentic_post_training/README.md) 继续把第 10 章的优化目标往前接到 Agent 环境：为什么 verifier 比算法选择更早、reward hacking 怎么出现、harness 为什么是训练分布的一部分，以及 verified trajectory 如何接到 SFT → RL。

[第 10 章](10_rlhf_dpo_grpo/README.md) 串起 token 级 MDP、PPO 与 GAE、GRPO 组内优势、KL 方向与采样分布、奖励设计及 DPO。附计算流程图、数值例子与自测，并逐项说明现有玩具实现的边界。

```bash
python 10_rlhf_dpo_grpo/mechanism_demo.py
python 10_rlhf_dpo_grpo/post_training_zoo.py
```

无需额外依赖；检查裁剪梯度、同分组、KL 估计、有限样本基线，以及 **GRPO vs Dr.GRPO（长度与标准差偏差）、DAPO（Clip-Higher + Dynamic Sampling）与 On-Policy Distillation（OPD）** 机制对照，不训练模型。

第 12 章新增两个 Agentic RL 反例与多轮信用分配实验：

```bash
python 12_agentic_post_training/agentic_grpo_demo.py
python 12_agentic_post_training/multiturn_credit_demo.py
```

前者展示 naive public reward vs secure verifier 如何把同一个 GRPO 更新引向截然相反的策略；后者量化多轮 tool-use 中 **忘记屏蔽 tool observation token 导致的环境词泄漏**，以及 **Outcome-Only vs Step-Level 信用分配** 的收敛差异。

---

## 💡 为什么做这个库？

市面上的强化学习资料通常走两个极端：

> **要么只讲直觉不给推导** —— "PPO 就是裁剪一下"，看完公式从哪来的还是一头雾水；
>
> **要么只给公式不给能跑的代码** —— 伪代码写得很漂亮，一实现就踩坑，学习曲线根本对不上。

这个库把三件事钉在一起：通过推导、实现与实验记录共同学习强化学习；各章节的验证范围需要分别检查。

12 章，从表格方法走到 RLHF、Agentic Post-Training 与量化交易，一条线走完现代强化学习的完整主干。

---

## ✨ 核心特色

### 🔢 数学推导完整可追溯
每个算法从目标函数出发，一步步推导到更新公式，标注每一步近似发生在哪里、为什么成立。拒绝黑盒。

### 🛠️ 全部从零实现，不依赖黑盒库
表格方法用纯 NumPy 手写，深度 RL 仅用 PyTorch 基础算子——**不封装、不继承、不用 Stable-Baselines3 之类的黑盒**。每一行代码都能在推导里找到对应位置。

### 🧪 真实可复现的实验验证
仓库提供标准环境与自定义环境的实现和已保存曲线；当前保存文件主要是跨种子聚合数组，完整逐种子复核仍需要原始轨迹与运行配置。**失败案例也如实呈现**（如第 11 章 DQN 在测试段跑输买入持有，正是回测陷阱的活体演示）。

### 📚 体系化的 12 章内容
从 MDP 基础到 RLHF 与 Agentic Post-Training，从单智能体到多智能体，从离散控制到量化交易应用——不是零散算法堆砌，是一条完整的学习路径。

---

## 🗺️ 内容地图

### 第一部分：表格型方法（NumPy 实现）

| 章节 | 主题 | 核心数学 | 环境 |
|:---:|---|---|---|
| [01](01_mdp_bellman/) | MDP 与 Bellman 方程 | 马尔可夫决策过程、贝尔曼期望/最优方程、压缩映射与不动点 | GridWorld（自实现） |
| [02](02_dynamic_programming/) | 动态规划 | 策略评估、策略迭代、值迭代及其收敛性证明 | GridWorld |
| [03](03_monte_carlo_td/) | 蒙特卡洛与时序差分 | 首次访问 MC、TD(0)、偏差-方差权衡、n-step / TD(λ) | Random Walk |
| [04](04_sarsa_qlearning/) | SARSA 与 Q-learning | on-policy vs off-policy、Q-learning 收敛条件、最大化偏差与 Double Q | CliffWalking（自实现） |

### 第二部分：深度价值方法（PyTorch 实现）

| 章节 | 主题 | 核心数学 | 环境 |
|:---:|---|---|---|
| [05](05_dqn_family/) | DQN 家族 | 致命三要素、目标网络、Double DQN 过估计分析、Dueling 分解、优先经验回放的重要性采样 | CartPole-v1 |

### 第三部分：策略优化（PyTorch 实现）

| 章节 | 主题 | 核心数学 | 环境 |
|:---:|---|---|---|
| [06](06_policy_gradient/) | 策略梯度：REINFORCE 与 A2C | 策略梯度定理完整证明、基线不改变期望的证明、GAE | CartPole-v1 |
| [07](07_trpo_ppo/) | TRPO 与 PPO | 性能差引理、自然梯度 FVP + 共轭梯度 + KL 回溯线搜索 (`trpo.py`)、PPO-clip (`ppo.py`) | CartPole-v1 |
| [08](08_continuous_control/) | 连续控制：DDPG / TD3 / SAC | 确定性策略梯度定理、TD3 三板斧、最大熵 RL 与软贝尔曼方程、重参数化技巧 | Pendulum-v1 |

### 第四部分：前沿与应用

| 章节 | 主题 | 核心数学 | 环境 |
|:---:|---|---|---|
| [09](09_multi_agent/) | 多智能体 RL | 随机博弈、非平稳性问题、CTDE 范式、IPPO / MAPPO | 合作矩阵博弈 + 多智能体网格 |
| [10](10_rlhf_dpo_grpo/) | LLM 时代的 RL：RLHF / DPO / GRPO / Dr.GRPO / DAPO / OPD | Bradley-Terry、KL 闭式解、DPO、GRPO vs Dr.GRPO、DAPO Clip-Higher 与 OPD | 玩具语言模型 + 数值机制库 |
| [11](11_rl_for_trading/) | RL 与量化交易 | 交易 MDP 建模、仓位管理、含交易成本的奖励设计、回测陷阱 | 自实现交易环境（合成风格数据） |
| [12](12_agentic_post_training/) | Agentic Post-Training | Verifiable reward、reward hacking、harness generalization、trajectory→SFT→RL | 确定性 toy agent environment |

---

> 核验说明：当前曲线文件只保存跨种子聚合数组。不同算法末点的步数不同，训练结束步数不等于首次达标步数；详见 [结果口径与已保存数据](results/RESULTS.md)。

## 📊 效果一览（real runs）

> 以下曲线均来自本仓库代码真实运行，由 [`tools/benchmark.py`](tools/benchmark.py) 与 [`tools/mappo_curve.py`](tools/mappo_curve.py) 生成，**3 个随机种子的均值 ± 标准差**，CartPole/Pendulum 横轴为环境步数，多智能体图横轴为训练迭代。统计口径与可核验数字见 [results/RESULTS.md](results/RESULTS.md)。

### CartPole-v1：四种主流算法同台对比

![CartPole learning curves](results/cartpole_curves.png)

*同一任务下四种实现的已保存训练曲线；各算法停止步数不同，不能按曲线末点直接排名。*

### Pendulum-v1：三种连续控制算法

![Pendulum learning curves](results/pendulum_curves.png)

*三种连续控制实现的已保存曲线；结论限于本任务和配置。*

### 多智能体（第 09 章）：MAPPO vs IPPO

![MAPPO vs IPPO learning curves](results/mappo_gridworld_curves.png)

*Rendezvous 网格任务中的 MAPPO 与 IPPO 聚合曲线，不作为跨任务优劣结论。*

复现方式：

```bash
python tools/benchmark.py --suite cartpole --seeds 3
python tools/benchmark.py --suite pendulum --seeds 3
python tools/mappo_curve.py --seeds 3 --iters 200
```

---

## 🚀 快速开始

### 环境要求
- Python 3.10+
- PyTorch 2.0+（表格章节仅需 NumPy）

### 三步跑通第一个算法

```bash
# 1. 克隆仓库
git clone https://github.com/WonderfulClaire/rl-from-scratch.git
cd rl-from-scratch

# 2. 安装依赖
pip install -r requirements.txt

# 3. 跑一个 demo（每章都能独立运行）
python 05_dqn_family/dqn.py --double --dueling   # DQN 家族（开关可叠加 --per）
```

其他 demo：

```bash
python 02_dynamic_programming/dp_solvers.py    # 策略迭代 vs 值迭代
python 07_trpo_ppo/ppo.py                      # PPO-clip
python 11_rl_for_trading/dqn_trader.py         # RL 交易 + 回测陷阱

python tests/smoke_test.py                     # 秒级冒烟测试（表格章节）
```

所有 demo 均在 **CPU** 上验证过（分钟级跑完），不需要 GPU。

---

## 📁 项目结构

```
rl-from-scratch/
├── 01_mdp_bellman/           # MDP 与 Bellman 方程
├── 02_dynamic_programming/   # 动态规划
├── 03_monte_carlo_td/        # 蒙特卡洛与时序差分
├── 04_sarsa_qlearning/       # SARSA 与 Q-Learning
├── 05_dqn_family/            # DQN 家族（Double / Dueling / PER）
├── 06_policy_gradient/       # 策略梯度（REINFORCE / A2C）
├── 07_trpo_ppo/              # TRPO 与 PPO
├── 08_continuous_control/    # 连续控制（DDPG / TD3 / SAC）
├── 09_multi_agent/           # 多智能体 RL（IPPO / MAPPO）
├── 10_rlhf_dpo_grpo/         # RLHF / DPO / GRPO
├── 11_rl_for_trading/        # RL 与量化交易
├── 12_agentic_post_training/ # Verifier / reward hacking / harness generalization
├── results/                  # 真实实验结果与曲线图
├── tests/                    # 冒烟测试
├── tools/                    # 基准测试工具
├── papers.md                 # 逐章论文精读清单
├── notation.md               # 统一符号约定表
├── requirements.txt          # 依赖清单
├── CONTRIBUTING.md           # 贡献指南
└── README.md                 # 你正在看的文件
```

---

## 🛤️ 学习路线建议

- **零基础入门**：01 → 02 → 03 → 04 → 05 → 06 → 07，走完就掌握了现代 RL 的主干。
- **面向 LLM / RLHF / Agentic Training 岗位**：吃透 06、07 的策略优化，再精读 10（PPO/GRPO/DPO）和 12（Verifier/Reward/Harness）。
- **面向量化交易**：01-05 打基础，然后精读 11，重点关注奖励设计与回测陷阱一节。
- **只想查公式**：每章 README 的推导都是自包含的，可独立阅读。

先扫一眼 [notation.md](notation.md) 的统一符号表，再配合 [papers.md](papers.md)——"README 推导 → 原论文动机 → 本库代码"三步闭环。

---

## 🎯 设计原则

1. **代码只为教学服务**：单文件、无框架、注释对应公式编号；不追求工程上的最优性能。
2. **不跳步**：推导中的每个等号要么显然，要么给出理由；近似的地方明确标出"这里是近似"。
3. **诚实的实验**：所有学习曲线来自真实运行，随机种子固定，可复现；失败案例也如实呈现。

---

## 🤝 贡献

欢迎修 bug、补推导、加算法、报告复现结果。请先读 [CONTRIBUTING.md](CONTRIBUTING.md)，提交 PR 即可。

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

**如果这个库对你有帮助，点个 ⭐ Star 支持一下吧！**

</div>
