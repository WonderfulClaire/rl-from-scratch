"""07 · TRPO 单文件实现 (Fisher-Vector Product + 共轭梯度 CG + KL 回溯线搜索).

对应 README:
  公式 (1)-(3) 性能差引理、自然梯度 F^{-1} g 与信赖域约束 KL <= delta
  对比同目录 ppo.py: TRPO 用二阶 Fisher 矩阵显式约束每步 KL，无需 clip 近似

核心组件（纯 PyTorch，不依赖外部 RL 框架）:
  1. flat_params / set_flat_params : 策略参数与 1D 向量互转
  2. fisher_vector_product (FVP)   : 双重自动求导计算 H_KL @ v + damping * v
  3. conjugate_gradient (CG)       : 无显式构造 Hessian 矩阵求解 F s = g
  4. backtracking_line_search      : 同时校验代理目标严格提升与精确 KL <= delta

运行: python 07_trpo_ppo/trpo.py
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn


def ortho_init(layer, gain=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class PolicyNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            ortho_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, n_actions), gain=0.01),
        )

    def dist(self, x):
        return torch.distributions.Categorical(logits=self.net(x))


class ValueNet(nn.Module):
    def __init__(self, obs_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            ortho_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            ortho_init(nn.Linear(hidden, 1), gain=1.0),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def compute_gae(rew, val, last_v, term, gamma, lam):
    T = len(rew)
    adv, gae, next_v = np.zeros(T, dtype=np.float32), 0.0, last_v
    for t in reversed(range(T)):
        nonterm = 1.0 - term[t]
        delta = rew[t] + gamma * next_v * nonterm - val[t]
        gae = delta + gamma * lam * nonterm * gae
        adv[t] = gae
        next_v = val[t]
    return adv


def flat_params(module):
    return torch.cat([p.data.view(-1) for p in module.parameters()])


def set_flat_params(module, vec):
    offset = 0
    for p in module.parameters():
        n = p.numel()
        p.data.copy_(vec[offset:offset + n].view_as(p))
        offset += n


def flat_grad(loss, module, create_graph=False):
    grads = torch.autograd.grad(loss, module.parameters(), create_graph=create_graph)
    return torch.cat([g.contiguous().view(-1) for g in grads])


def conjugate_gradient(fvp_fn, b, n_iters=10, residual_tol=1e-10):
    """求解 F x = b，每次迭代只需一次 Fisher-Vector Product。"""
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rdotr = torch.dot(r, r)
    for _ in range(n_iters):
        if rdotr < residual_tol:
            break
        fp = fvp_fn(p)
        denom = torch.dot(p, fp)
        if denom <= 1e-12:
            break
        alpha = rdotr / denom
        x = x + alpha * p
        r = r - alpha * fp
        new_rdotr = torch.dot(r, r)
        p = r + (new_rdotr / (rdotr + 1e-12)) * p
        rdotr = new_rdotr
    return x


def train(total_steps=100_000, rollout_len=2048, gamma=0.99, lam=0.95,
          max_kl=0.01, cg_iters=10, cg_damping=0.1, backtrack_iters=10,
          backtrack_coeff=0.5, vf_lr=1e-3, vf_iters=80, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = gym.make("CartPole-v1")
    pi = PolicyNet(env.observation_space.shape[0], env.action_space.n)
    vf = ValueNet(env.observation_space.shape[0])
    vf_opt = torch.optim.Adam(vf.parameters(), lr=vf_lr)

    obs, _ = env.reset(seed=seed)
    ep_ret, ep_returns, step = 0.0, [], 0
    last_kl = 0.0

    while step < total_steps:
        # ---------- 1) 收集 on-policy rollout ----------
        S, A, R, V, LP, TERM = [], [], [], [], [], []
        for _ in range(rollout_len):
            s_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = pi.dist(s_t)
                v = vf(s_t)
            a = dist.sample()
            next_obs, r, terminated, truncated, _ = env.step(int(a))
            S.append(obs); A.append(int(a)); R.append(r)
            V.append(float(v)); LP.append(float(dist.log_prob(a)))
            TERM.append(float(terminated))
            ep_ret += r; step += 1; obs = next_obs
            if terminated or truncated:
                ep_returns.append(ep_ret); ep_ret = 0.0
                obs, _ = env.reset()
        with torch.no_grad():
            last_v = float(vf(torch.as_tensor(obs, dtype=torch.float32)))

        # ---------- 2) GAE 优势与回报 ----------
        adv = compute_gae(np.array(R), np.array(V), last_v,
                          np.array(TERM), gamma, lam)
        ret = adv + np.array(V)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        S_t = torch.as_tensor(np.array(S), dtype=torch.float32)
        A_t = torch.as_tensor(A, dtype=torch.int64)
        LP_old = torch.as_tensor(LP, dtype=torch.float32)
        ADV = torch.as_tensor(adv, dtype=torch.float32)
        RET = torch.as_tensor(ret, dtype=torch.float32)

        with torch.no_grad():
            old_probs = pi.dist(S_t).probs.detach()
            old_dist = torch.distributions.Categorical(probs=old_probs)

        def surrogate_loss():
            logp = pi.dist(S_t).log_prob(A_t)
            return (torch.exp(logp - LP_old) * ADV).mean()

        def mean_kl():
            return torch.distributions.kl_divergence(old_dist, pi.dist(S_t)).mean()

        # ---------- 3) 策略梯度 g 与自然梯度方向 s = F^{-1} g ----------
        surr_before = surrogate_loss()
        g = flat_grad(surr_before, pi).detach()

        def fvp(v):
            kl = mean_kl()
            kl_grad = flat_grad(kl, pi, create_graph=True)
            grad_dot_v = torch.dot(kl_grad, v)
            hvp = flat_grad(grad_dot_v, pi).detach()
            return hvp + cg_damping * v

        step_dir = conjugate_gradient(fvp, g, n_iters=cg_iters)
        shs = 0.5 * torch.dot(step_dir, fvp(step_dir))
        if shs > 0:
            step_scale = torch.sqrt(max_kl / (shs + 1e-8))
            full_step = step_scale * step_dir
        else:
            full_step = torch.zeros_like(g)

        # ---------- 4) 回溯线搜索：保 KL <= max_kl 且代理目标上升 ----------
        theta_old = flat_params(pi).clone()
        accepted = False
        for k in range(backtrack_iters):
            frac = backtrack_coeff ** k
            set_flat_params(pi, theta_old + frac * full_step)
            with torch.no_grad():
                new_surr = surrogate_loss()
                kl_val = float(mean_kl())
            if kl_val <= max_kl and new_surr > surr_before:
                accepted = True
                last_kl = kl_val
                break
        if not accepted:
            set_flat_params(pi, theta_old)
            last_kl = 0.0

        # ---------- 5) 拟合价值函数 ----------
        for _ in range(vf_iters):
            v_loss = nn.functional.mse_loss(vf(S_t), RET)
            vf_opt.zero_grad()
            v_loss.backward()
            vf_opt.step()

        if ep_returns:
            avg20 = np.mean(ep_returns[-20:])
            print(f"  step {step:7d}  episodes {len(ep_returns):4d}  avg20 {avg20:6.1f}"
                  f"  KL {last_kl:.5f}  accepted={accepted}")
            if avg20 >= 475 and len(ep_returns) >= 20:
                print(f"  ✓ TRPO 在 {step} 步解决 CartPole (avg20 = {avg20:.1f})")
                break

    env.close()
    return ep_returns


if __name__ == "__main__":
    print("=== TRPO (CG + FVP + Backtracking Line Search) on CartPole-v1 ===")
    train()
