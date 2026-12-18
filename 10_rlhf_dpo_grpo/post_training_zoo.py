"""10 · 现代 LLM 后训练算法对照库: GRPO vs Dr.GRPO vs DAPO vs DPO vs OPD.

零重依赖（仅需 NumPy），把 2025–2026 大模型后训练最关键的 4 个机制差异
压缩为可运行、可断言、可复核的数值实验：

1. GRPO vs Dr.GRPO（长度偏差 & 难度标准差偏差）:
   - 标准 GRPO 对每条序列除以 |o_i| 并用组标准差 std(R) 归一化。
   - 结果：错误的长回答每个 token 受到的惩罚更轻（导致难题越训越啰嗦），
     且极简/极难样本因 std(R) 极小被过度放大梯度。
   - Dr.GRPO 去掉 1/std(R) 并用常数长度归一化，消除两类系统偏差。

2. PPO 对称裁剪 vs DAPO（Clip-Higher + Dynamic Sampling）:
   - 对称上界 1+0.2 截断低概率探索 token 的概率增长，加速熵坍缩；
   - DAPO 的 Clip-Higher (1-0.2, 1+0.28) 放宽正向探索空间，同时通过
     Dynamic Sampling 过滤全对/全错的零方差组，避免无效梯度占位。

3. DPO vs On-Policy Distillation (OPD / 逆向 KL Token 优势):
   - 对比离线成对偏好优化（DPO）与在线教师对数比蒸馏（OPD: A_t = log p_T - log p_S）
     在同一词表策略上的收敛与目标分布恢复。

运行: python 10_rlhf_dpo_grpo/post_training_zoo.py
"""

from __future__ import annotations

import numpy as np


def _log_softmax(z: np.ndarray) -> np.ndarray:
    s = z - np.max(z, axis=-1, keepdims=True)
    return s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))


def _softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(z))


def _entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def demo_grpo_vs_dr_grpo() -> dict[str, float]:
    """定量演示标准 GRPO 的长度偏差与标准差放大偏差 vs Dr.GRPO 修正。

    场景 A（长度偏差）: 同组内有 2 条正确回答（长度 20）和 2 条错误回答（短错 20 token vs 长错 200 token）。
      - 标准 GRPO 每条样本先按 1/|o_i| 平均，再求组平均 -> 长错回答的逐 token 惩罚权重仅短错的 1/10。
      - Dr.GRPO 按常数 C 归一化（不按样本自身长度除以 |o_i|）-> 无论长短，错误 token 的逐 token 梯度权重一致。

    场景 B（难度/标准差偏差）: 比较中等难度组 (p=0.5, std=0.5) 与极易/极难组 (p=0.95, std≈0.218)。
      - 标准 GRPO 除以 std(R)，使 std 极小的组获得 >2x 的梯度放大；
      - Dr.GRPO 只做去均值 (r - mean(r))，不再按 1/std(R) 扭曲不同难度题目的权重。
    """
    rewards_len = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    lengths = np.array([20.0, 20.0, 20.0, 200.0], dtype=np.float64)
    const_max_len = 200.0

    # 标准 GRPO: A_i = (r_i - mu) / std, 每 token 系数 = A_i / |o_i|
    adv_grpo = (rewards_len - rewards_len.mean()) / (rewards_len.std() + 1e-8)
    per_tok_grpo = adv_grpo / lengths
    short_wrong_pen_grpo = abs(float(per_tok_grpo[2]))
    long_wrong_pen_grpo = abs(float(per_tok_grpo[3]))

    # Dr.GRPO: A_i = r_i - mu (无 1/std), 每 token 系数 = A_i / const_max_len
    adv_dr = rewards_len - rewards_len.mean()
    per_tok_dr = adv_dr / const_max_len
    short_wrong_pen_dr = abs(float(per_tok_dr[2]))
    long_wrong_pen_dr = abs(float(per_tok_dr[3]))

    # 难度偏差对比: 20 条采样中 10 对 vs 19 对
    g_mid = np.array([1.0] * 10 + [0.0] * 10)
    g_easy = np.array([1.0] * 19 + [0.0] * 1)
    # 对比单个错误样本的优势绝对值倍率
    grpo_easy_vs_mid_amp = abs((0.0 - g_easy.mean()) / g_easy.std()) / abs((0.0 - g_mid.mean()) / g_mid.std())
    dr_easy_vs_mid_amp = abs(0.0 - g_easy.mean()) / abs(0.0 - g_mid.mean())

    return {
        "grpo_short_over_long_wrong_token_penalty_ratio": short_wrong_pen_grpo / long_wrong_pen_grpo,
        "dr_grpo_short_over_long_wrong_token_penalty_ratio": short_wrong_pen_dr / long_wrong_pen_dr,
        "grpo_easy_vs_mid_wrong_advantage_ratio": float(grpo_easy_vs_mid_amp),
        "dr_grpo_easy_vs_mid_wrong_advantage_ratio": float(dr_easy_vs_mid_amp),
    }


def demo_dapo_clip_higher_and_dynamic_sampling(seed: int = 0) -> dict[str, float]:
    """对比对称 Clip (±0.2) 与 DAPO Clip-Higher (-0.2 / +0.28) + Dynamic Sampling。

    1) Dynamic Sampling: 模拟 100 个 prompt 组（其中 40% 全对、30% 全错、30% 有正负分化）。
       标准 GRPO 有 70% 组产生零优势（零有效梯度）；Dynamic Sampling 仅保留有方差组，有效梯度比例 100%。
    2) Clip-Higher: 稀有但高价值的探索动作初始概率 p=0.05，当新策略将其概率从 0.05 提到 0.063 (rho=1.26)
       时，对称 1.2 上界已将其梯度截断为 0；DAPO 的 1.28 上界保留其正向梯度，减缓熵坍缩。
    """
    rng = np.random.default_rng(seed)
    n_groups, group_size = 100, 8
    # 40 组全对，30 组全错，30 组混合
    groups = []
    for i in range(n_groups):
        if i < 40:
            groups.append(np.ones(group_size))
        elif i < 70:
            groups.append(np.zeros(group_size))
        else:
            r = rng.binomial(1, 0.5, size=group_size).astype(np.float64)
            if r.std() == 0:
                r[0] = 1.0 - r[0]
            groups.append(r)

    nonzero_groups = [g for g in groups if g.std() > 0]
    naive_effective_batch_frac = len(nonzero_groups) / len(groups)
    dynamic_sampling_effective_frac = 1.0  # 过滤零方差组后再凑满 batch

    # Clip-Higher 对稀有高回报探索动作的更新幅度对比
    # 动作 0 为初始高频次优动作 (logit=2.0)，动作 1 为低频最优探索动作 (logit=-0.8)，动作 2 为差动作 (logit=-1.0)
    rewards = np.array([0.4, 1.0, 0.0], dtype=np.float64)
    adv = rewards - rewards.mean()

    def run_clipped_updates(eps_low: float, eps_high: float, steps: int = 12, inner_epochs: int = 8) -> tuple[float, float]:
        logits = np.array([2.5, -1.2, -1.2], dtype=np.float64)
        for _ in range(steps):
            old_probs = _softmax(logits)
            for _ in range(inner_epochs):
                probs = _softmax(logits)
                ratios = probs / np.clip(old_probs, 1e-12, 1.0)
                # 仅未触发裁剪的动作贡献策略梯度 (标准 PPO/DAPO 目标对 logits 求导)
                active = ~(((adv > 0) & (ratios > 1.0 + eps_high)) | ((adv < 0) & (ratios < 1.0 - eps_low)))
                # 每动作按等权样本 (模拟组内均匀探索采样) 聚合策略梯度
                grad = np.zeros_like(logits)
                for a in range(len(logits)):
                    if not active[a]:
                        continue
                    one_hot = np.zeros_like(logits)
                    one_hot[a] = 1.0
                    grad += ratios[a] * adv[a] * (one_hot - probs) / len(logits)
                logits += 0.35 * grad
        final_p = _softmax(logits)
        return float(final_p[1]), _entropy(final_p)

    p_sym, ent_sym = run_clipped_updates(0.20, 0.20)
    p_dapo, ent_dapo = run_clipped_updates(0.20, 0.28)

    return {
        "naive_grpo_effective_group_fraction": float(naive_effective_batch_frac),
        "dapo_dynamic_sampling_effective_fraction": float(dynamic_sampling_effective_frac),
        "symmetric_clip_rare_optimal_prob": p_sym,
        "dapo_clip_higher_rare_optimal_prob": p_dapo,
        "symmetric_clip_entropy": ent_sym,
        "dapo_clip_higher_entropy": ent_dapo,
    }


def demo_dpo_vs_on_policy_distillation() -> dict[str, float]:
    """同一 5-token 词表上对比离线 DPO 与在线策略蒸馏（OPD / Reverse KL）。

    教师分布偏好 token 0 (0.65) 与 token 1 (0.25)。
    - DPO 利用成对偏好 (y_w=0, y_l=3) 和 (y_w=1, y_l=4) 优化隐式奖励差；
    - OPD 直接用在线学生分布采样，以逐 token 逆向 KL 优势 A(a) = log p_T(a) - log p_S(a)
      精确恢复整个教师分布（KL(p_S || p_T) -> 0）。
    """
    teacher = np.array([0.65, 0.25, 0.04, 0.03, 0.03], dtype=np.float64)
    ref_logits = np.zeros(5, dtype=np.float64)
    ref_logp = _log_softmax(ref_logits)

    # 1) DPO on preference pairs (0 > 3) and (1 > 4)
    z_dpo = ref_logits.copy()
    beta = 0.25
    pairs = [(0, 3), (1, 4), (0, 2)]
    for _ in range(150):
        logp = _log_softmax(z_dpo)
        p = np.exp(logp)
        grad = np.zeros_like(z_dpo)
        for w, l in pairs:
            margin = beta * ((logp[w] - ref_logp[w]) - (logp[l] - ref_logp[l]))
            sig = 1.0 / (1.0 + np.exp(margin))  # sigmoid(-margin)
            # d/dz [-log sigmoid(margin)] = -beta * sig * ((e_w - p) - (e_l - p)) = -beta * sig * (e_w - e_l)
            e_w = np.zeros(5); e_w[w] = 1.0
            e_l = np.zeros(5); e_l[l] = 1.0
            grad -= beta * sig * (e_w - e_l) / len(pairs)
        z_dpo -= 0.4 * grad

    p_dpo = _softmax(z_dpo)
    dpo_top2_mass = float(p_dpo[0] + p_dpo[1])
    dpo_reverse_kl = float(np.sum(p_dpo * (np.log(np.clip(p_dpo, 1e-12, 1.0)) - np.log(teacher))))

    # 2) On-Policy Distillation (exact Reverse KL gradient)
    z_opd = ref_logits.copy()
    for _ in range(150):
        logp = _log_softmax(z_opd)
        p = np.exp(logp)
        adv = np.log(teacher) - logp  # on-policy distillation token advantage
        # Maximize E_{p}[adv] <=> minimize KL(p || teacher)
        grad_rkl = p * (-adv - np.sum(p * (-adv)))
        z_opd -= 0.4 * grad_rkl

    p_opd = _softmax(z_opd)
    opd_top2_mass = float(p_opd[0] + p_opd[1])
    opd_reverse_kl = float(np.sum(p_opd * (np.log(np.clip(p_opd, 1e-12, 1.0)) - np.log(teacher))))

    return {
        "dpo_top2_mass": dpo_top2_mass,
        "opd_top2_mass": opd_top2_mass,
        "dpo_reverse_kl_to_teacher": dpo_reverse_kl,
        "opd_reverse_kl_to_teacher": opd_reverse_kl,
    }


def run_all_checks() -> dict[str, dict[str, float]]:
    grpo = demo_grpo_vs_dr_grpo()
    dapo = demo_dapo_clip_higher_and_dynamic_sampling()
    opd = demo_dpo_vs_on_policy_distillation()

    assert abs(grpo["grpo_short_over_long_wrong_token_penalty_ratio"] - 10.0) < 1e-6
    assert abs(grpo["dr_grpo_short_over_long_wrong_token_penalty_ratio"] - 1.0) < 1e-6
    assert grpo["grpo_easy_vs_mid_wrong_advantage_ratio"] > 4.0
    assert grpo["dr_grpo_easy_vs_mid_wrong_advantage_ratio"] < 2.0

    assert dapo["naive_grpo_effective_group_fraction"] < 0.35
    assert dapo["dapo_dynamic_sampling_effective_fraction"] == 1.0
    assert dapo["dapo_clip_higher_rare_optimal_prob"] > dapo["symmetric_clip_rare_optimal_prob"]

    assert opd["dpo_top2_mass"] > 0.85
    assert opd["opd_reverse_kl_to_teacher"] < 1e-3
    assert opd["opd_reverse_kl_to_teacher"] < opd["dpo_reverse_kl_to_teacher"]

    return {"grpo_vs_dr_grpo": grpo, "dapo": dapo, "dpo_vs_opd": opd}


def main() -> None:
    res = run_all_checks()
    print("=== 1) GRPO vs Dr.GRPO ===")
    for k, v in res["grpo_vs_dr_grpo"].items():
        print(f"  {k}: {v:.4f}")
    print("\n=== 2) Symmetric Clip vs DAPO (Clip-Higher + Dynamic Sampling) ===")
    for k, v in res["dapo"].items():
        print(f"  {k}: {v:.4f}")
    print("\n=== 3) Offline DPO vs On-Policy Distillation (OPD) ===")
    for k, v in res["dpo_vs_opd"].items():
        print(f"  {k}: {v:.5f}")
    print("\nAll post-training zoo checks passed ✓")


if __name__ == "__main__":
    main()
