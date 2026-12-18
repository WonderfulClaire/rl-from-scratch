"""
smoke_test.py — 快速确定性冒烟测试（供 CI 使用）

只跑表格型章节里"秒级、可复现、有解析真值"的检查，
用来在每次 push 时确认核心算法没被改坏。深度 RL 章节
太慢，不放进 CI（它们在 results/ 里有真实运行记录）。

运行:
    python tests/smoke_test.py
全部通过时以退出码 0 结束，任一断言失败即非零退出。
"""
import importlib.util
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(rel):
    path = os.path.join(REPO, rel)
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bellman_analytic_equals_iterative():
    """第01章: Bellman 解析解 == 迭代解（压缩映射收敛）。"""
    m = _load("01_mdp_bellman/gridworld.py")
    env = m.GridWorld()
    pi = np.ones((env.N_STATES, env.N_ACTIONS)) / env.N_ACTIONS  # 均匀随机策略
    gamma = 0.9
    v_analytic = m.analytic_v(env, pi, gamma)
    v_iter = m.iterative_v(env, pi, gamma)
    diff = np.max(np.abs(v_analytic - v_iter))
    assert diff < 1e-6, f"Bellman analytic vs iterative diff too large: {diff}"
    print(f"[PASS] 01 Bellman analytic==iterative (max diff {diff:.2e})")


def test_policy_iteration_equals_value_iteration():
    """第02章: 策略迭代与值迭代收敛到同一 V*。"""
    m = _load("02_dynamic_programming/dp_solvers.py")
    P, R, _nS, _nA = m.build_gridworld()
    gamma = 0.9
    V_pi, pi_pi, _ = m.policy_iteration(P, R, gamma)
    V_vi, pi_vi, _ = m.value_iteration(P, R, gamma)
    diff = np.max(np.abs(V_pi - V_vi))
    assert diff < 1e-4, f"PI vs VI V* diff too large: {diff}"
    assert np.array_equal(np.argmax(pi_pi, -1), np.argmax(pi_vi, -1)), \
        "PI and VI produced different greedy policies"
    print(f"[PASS] 02 policy-iter == value-iter (max V* diff {diff:.2e})")


def test_td0_beats_mc_on_random_walk():
    """第03章: 固定预算下 TD(0) 的 RMSE 应低于 MC（复现经典现象）。"""
    m = _load("03_monte_carlo_td/mc_td.py")
    # run_mc / run_td0 返回每回合的 RMSE 曲线，取多随机种子末回合均值比较
    seeds = range(30)
    mc_curves = np.stack([m.run_mc(episodes=100, alpha=0.02, seed=s) for s in seeds])
    td_curves = np.stack([m.run_td0(episodes=100, alpha=0.05, seed=s) for s in seeds])
    r_mc = float(mc_curves[:, -1].mean())
    r_td = float(td_curves[:, -1].mean())
    assert np.isfinite(r_mc) and np.isfinite(r_td), "RMSE not finite"
    assert r_td < r_mc, f"Expected TD(0) RMSE < MC RMSE, got td={r_td:.4f} vs mc={r_mc:.4f}"
    print(f"[PASS] 03 TD(0) beats MC on Random Walk (mean RMSE td={r_td:.3f} < mc={r_mc:.3f})")


def test_agentic_reward_hacking_contract():
    """第12章: naive reward 可被利用，secure verifier 能拒绝同一漏洞。"""
    m = _load("12_agentic_post_training/reward_hacking_demo.py")
    result = m.run_checks()
    rows = result["rows"]
    assert rows[1]["naive_reward"] == 1.0
    assert rows[1]["secure_reward"] == 0.0
    assert rows[2]["naive_reward"] == 1.0
    assert rows[2]["secure_reward"] == 0.0
    print("[PASS] 12 reward hacking rejected by secure verifier")


def test_agentic_grpo_optimizes_reward_contract():
    """第12章: naive reward 会强化 exploit，secure reward 才强化真实修复。"""
    m = _load("12_agentic_post_training/agentic_grpo_demo.py")
    result = m.run_demo(steps=8)
    naive = result["naive_probs"]
    secure = result["secure_probs"]
    assert naive[1] > naive[3] and naive[2] > naive[3]
    assert abs(naive[0] - naive[1]) < 1e-9
    assert secure[0] > 0.9
    print("[PASS] 12 GRPO follows reward contract; secure verifier selects real fix")


def test_post_training_zoo_contract():
    """第10章: GRPO vs Dr.GRPO 偏差消除、DAPO Clip-Higher/动态采样、DPO vs OPD。"""
    m = _load("10_rlhf_dpo_grpo/post_training_zoo.py")
    res = m.run_all_checks()
    assert res["grpo_vs_dr_grpo"]["dr_grpo_short_over_long_wrong_token_penalty_ratio"] == 1.0
    assert res["dpo_vs_opd"]["opd_reverse_kl_to_teacher"] < 1e-3
    print("[PASS] 10 post-training zoo (GRPO/Dr.GRPO/DAPO/DPO/OPD) verified")


def test_agentic_multiturn_masking_and_credit():
    """第12章: 多轮工具调用的 observation mask 隔离与步级信用分配优势。"""
    m = _load("12_agentic_post_training/multiturn_credit_demo.py")
    res = m.run_checks()
    assert res["token_masking"]["masked_valid_tool_prob"] > 0.90
    assert res["credit_assignment"]["step_credit_joint_success"] > res["credit_assignment"]["outcome_only_joint_success"]
    print("[PASS] 12 multi-turn token masking & step-level credit assignment verified")


def main():
    tests = [
        test_bellman_analytic_equals_iterative,
        test_policy_iteration_equals_value_iteration,
        test_td0_beats_mc_on_random_walk,
        test_post_training_zoo_contract,
        test_agentic_reward_hacking_contract,
        test_agentic_grpo_optimizes_reward_contract,
        test_agentic_multiturn_masking_and_credit,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa
            failed += 1
            print(f"[FAIL] {t.__name__}: {e}")
    if failed:
        print(f"\n{failed}/{len(tests)} smoke tests FAILED")
        sys.exit(1)
    print(f"\nAll {len(tests)} smoke tests passed ✓")


if __name__ == "__main__":
    main()
