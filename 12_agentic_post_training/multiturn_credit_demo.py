"""12 · 多轮 Tool-Use Agentic RL: Token Loss Masking 与步级信用分配实验.

仅依赖 NumPy，量化多轮 Agent 后训练里最容易踩的两个工程与算法坑：

1. 助手-环境 Token Loss Masking 审计:
   在多轮轨迹 [assistant_call -> env_observation -> assistant_answer] 中，
   环境返回的 tool observation 里包含高频环境模板词（如 status_token）。
   如果 SFT/RL 忘记把 observation token 从损失里 mask 掉，策略会直接把概率
   质量浪费在环境模板词上，导致工具调用准确率显著下降。

2. Outcome-Only GRPO vs Step-Level 信用分配:
   两轮任务：Turn 1 选择工具（正确工具=0），Turn 2 基于观察作答（正确答案=0）。
   当 Turn 1 选对工具但 Turn 2 答错时，纯结果奖励 (outcome-only) 会给 Turn 1 的
   正确动作也打负优势，拖慢收敛并增大梯度方差；引入步级/verifier 归因信号
   （仅在 Turn 1 合法且命中证据时保护 Turn 1）能显著提升多轮联合成功率。

运行: python 12_agentic_post_training/multiturn_credit_demo.py
"""

from __future__ import annotations

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    s = z - np.max(z)
    e = np.exp(s)
    return e / np.sum(e)


def demo_observation_token_masking() -> dict[str, float]:
    """对比「未屏蔽 tool observation token」vs「严格仅对 assistant token 算梯度」。

    词表 4 个 token:
      0 = valid_tool_call (期望的 assistant 动作)
      1 = wrong_tool_call
      2 = env_obs_boilerplate_A (环境返回高频模板词，不应由模型学着输出)
      3 = env_obs_boilerplate_B
    每条轨迹有 1 个 assistant token (token 0) 和 4 个环境 observation token (token 2, 3, 2, 3)。
    """
    assistant_tokens = [0]
    env_obs_tokens = [2, 3, 2, 3]

    def train_sft(mask_env_tokens: bool, steps: int = 80, lr: float = 0.25) -> np.ndarray:
        logits = np.zeros(4, dtype=np.float64)
        tokens = assistant_tokens if mask_env_tokens else (assistant_tokens + env_obs_tokens)
        for _ in range(steps):
            probs = _softmax(logits)
            # Cross-entropy gradient over included tokens
            grad = np.zeros(4, dtype=np.float64)
            for tok in tokens:
                one_hot = np.zeros(4, dtype=np.float64)
                one_hot[tok] = 1.0
                grad += (probs - one_hot) / len(tokens)
            logits -= lr * grad
        return _softmax(logits)

    p_unmasked = train_sft(mask_env_tokens=False)
    p_masked = train_sft(mask_env_tokens=True)

    return {
        "unmasked_valid_tool_prob": float(p_unmasked[0]),
        "unmasked_env_leakage_prob": float(p_unmasked[2] + p_unmasked[3]),
        "masked_valid_tool_prob": float(p_masked[0]),
        "masked_env_leakage_prob": float(p_masked[2] + p_masked[3]),
    }


def demo_outcome_vs_step_credit_assignment(
    *,
    num_steps: int = 60,
    group_size: int = 16,
    lr: float = 0.25,
    seed: int = 0,
) -> dict[str, float]:
    """两轮工具调用任务中对比 Outcome-Only GRPO 与 Step-Level 信用分配。

    - Turn 1: 4 选 1 工具（仅动作 0 能取回有效证据）。
    - Turn 2: 仅当 Turn 1 取回有效证据时，从 4 选 1 结论中选动作 0 才算任务成功 (R=1)；
      否则无法回答正确 (R=0)。
    - Outcome-Only: 两轮共享同一个组归一化最终奖励优势 A_final。
      当 Turn 1 选对了工具 0 但 Turn 2 恰好猜错时，Turn 1 也会吃到负优势。
    - Step-Level: Turn 1 由可验证的工具证据信号 r_step1 ∈ {0, 1} 归因（加权最终结果），
      Turn 2 仅在拿到证据后由最终结果 r_final 归因。
    """
    def run_policy(use_step_credit: bool) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        logits_t1 = np.zeros(4, dtype=np.float64)
        logits_t2 = np.zeros(4, dtype=np.float64)

        for _ in range(num_steps):
            p1 = _softmax(logits_t1)
            p2 = _softmax(logits_t2)

            a1 = rng.choice(4, size=group_size, p=p1)
            a2 = rng.choice(4, size=group_size, p=p2)
            r_step1 = (a1 == 0).astype(np.float64)
            r_final = ((a1 == 0) & (a2 == 0)).astype(np.float64)

            if r_final.std() > 1e-8:
                adv_final = (r_final - r_final.mean()) / (r_final.std() + 1e-8)
            else:
                adv_final = np.zeros_like(r_final)

            if use_step_credit:
                r1_shaped = 0.5 * r_step1 + 0.5 * r_final
                adv_t1 = (r1_shaped - r1_shaped.mean()) / (r1_shaped.std() + 1e-8) if r1_shaped.std() > 1e-8 else np.zeros_like(r1_shaped)
                # Turn 2 仅在 Turn 1 取到证据的轨迹上学习
                valid_mask = r_step1 > 0.5
                if np.sum(valid_mask) >= 2 and r_final[valid_mask].std() > 1e-8:
                    sub = r_final[valid_mask]
                    adv_t2 = np.zeros_like(r_final)
                    adv_t2[valid_mask] = (sub - sub.mean()) / (sub.std() + 1e-8)
                else:
                    adv_t2 = adv_final
            else:
                adv_t1 = adv_final
                adv_t2 = adv_final

            g1 = np.zeros(4, dtype=np.float64)
            g2 = np.zeros(4, dtype=np.float64)
            for i in range(group_size):
                e1 = np.zeros(4); e1[a1[i]] = 1.0
                e2 = np.zeros(4); e2[a2[i]] = 1.0
                g1 += adv_t1[i] * (e1 - p1) / group_size
                g2 += adv_t2[i] * (e2 - p2) / group_size

            logits_t1 += lr * g1
            logits_t2 += lr * g2

        p1_final = _softmax(logits_t1)
        p2_final = _softmax(logits_t2)
        return {
            "turn1_correct_tool_prob": float(p1_final[0]),
            "turn2_correct_answer_prob": float(p2_final[0]),
            "joint_success_prob": float(p1_final[0] * p2_final[0]),
        }

    out_only = run_policy(use_step_credit=False)
    step_cred = run_policy(use_step_credit=True)
    return {
        "outcome_only_turn1_prob": out_only["turn1_correct_tool_prob"],
        "outcome_only_joint_success": out_only["joint_success_prob"],
        "step_credit_turn1_prob": step_cred["turn1_correct_tool_prob"],
        "step_credit_joint_success": step_cred["joint_success_prob"],
    }


def run_checks() -> dict[str, dict[str, float]]:
    mask = demo_observation_token_masking()
    credit = demo_outcome_vs_step_credit_assignment()

    assert mask["unmasked_env_leakage_prob"] > 0.70
    assert mask["unmasked_valid_tool_prob"] < 0.25
    assert mask["masked_valid_tool_prob"] > 0.90
    assert mask["masked_env_leakage_prob"] < 0.05

    assert credit["step_credit_turn1_prob"] > credit["outcome_only_turn1_prob"]
    assert credit["step_credit_joint_success"] > credit["outcome_only_joint_success"]
    assert credit["step_credit_joint_success"] > 0.85

    return {"token_masking": mask, "credit_assignment": credit}


def main() -> None:
    res = run_checks()
    print("=== 1) Multi-Turn Loss Masking Audit ===")
    for k, v in res["token_masking"].items():
        print(f"  {k}: {v:.4f}")
    print("\n=== 2) Outcome-Only GRPO vs Step-Level Credit Assignment ===")
    for k, v in res["credit_assignment"].items():
        print(f"  {k}: {v:.4f}")
    print("\nAll multi-turn agentic credit checks passed ✓")


if __name__ == "__main__":
    main()
