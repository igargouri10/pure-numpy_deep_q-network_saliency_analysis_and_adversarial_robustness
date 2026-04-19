"""Gaussian-policy actor-critic for continuous actions (CHALLENGE c).

This is the classical one-step actor-critic of Sutton (1984) / Konda & Tsitsiklis
(2000), adapted to a scalar continuous action :math:`a \\in [-k, k]` (continuously
variable rod-insertion rate).

Policy (actor): ``π(a|z) = N(a; μ_θ(z), σ²)`` with ``μ_θ(z) = w_μ^⊤ φ(z)``.
Critic: ``V_w(z) = w_v^⊤ φ(z)``.

With Gaussian log-policy

.. math::
    \\nabla_\\theta \\log \\pi(a|z) = \\frac{a - \\mu_\\theta(z)}{\\sigma^2}\\, \\phi(z),

and one-step TD advantage :math:`\\delta = r + \\gamma V_w(z') - V_w(z)`, the
updates are

.. math::
    w_v \\leftarrow w_v + \\alpha_v \\delta \\phi(z), \\qquad
    w_\\mu \\leftarrow w_\\mu + \\alpha_a \\delta \\frac{a - \\mu_\\theta(z)}{\\sigma^2} \\phi(z).

We keep :math:`\\sigma` fixed for simplicity (a learnable :math:`\\log\\sigma`
head is a common extension).

References
----------
[1] R. S. Sutton, D. McAllester, S. Singh, and Y. Mansour, "Policy gradient
    methods for reinforcement learning with function approximation," in
    *NIPS*, 2000.
[2] V. R. Konda and J. N. Tsitsiklis, "Actor-critic algorithms," in *NIPS*,
    2000.
[3] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*,
    2nd ed., 2018, Ch. 13.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ACConfig:
    n_centers: int = 11
    z_min: float = -2.0
    z_max: float = 12.0
    bandwidth: float = 1.0
    alpha_actor: float = 0.01
    alpha_critic: float = 0.05
    gamma: float = 0.95
    sigma: float = 0.5       # Gaussian policy std
    a_min: float = -2.0
    a_max: float = 2.0
    seed: int = 0


class GaussianActorCritic:
    """One-step linear actor-critic with RBF features."""
    name = "actor_critic_continuous"

    def __init__(self, cfg: ACConfig) -> None:
        self.cfg = cfg
        self.centers = np.linspace(cfg.z_min, cfg.z_max, cfg.n_centers)
        d = cfg.n_centers + 1
        self.w_mu = np.zeros(d, dtype=np.float64)
        self.w_v = np.zeros(d, dtype=np.float64)
        self._rng = np.random.default_rng(cfg.seed)
        self.episode = 0

    # -- features ----------------------------------------------------------
    def features(self, z: float) -> np.ndarray:
        h = self.cfg.bandwidth
        phi = np.exp(-0.5 * ((z - self.centers) / h) ** 2)
        return np.concatenate([phi, [1.0]])

    # -- policy/value ------------------------------------------------------
    def mean_action(self, z: float) -> float:
        return float(self.w_mu @ self.features(z))

    def value(self, z: float) -> float:
        return float(self.w_v @ self.features(z))

    def sample_action(self, z: float) -> float:
        mu = self.mean_action(z)
        a = self._rng.normal(mu, self.cfg.sigma)
        return float(np.clip(a, self.cfg.a_min, self.cfg.a_max))

    def greedy_action(self, z: float) -> float:
        return float(np.clip(self.mean_action(z), self.cfg.a_min, self.cfg.a_max))

    # -- update ------------------------------------------------------------
    def update(self, z: float, a: float, r: float, z_next: float, done: bool) -> None:
        phi = self.features(z)
        v_s = float(self.w_v @ phi)
        if done:
            v_s_next = 0.0
        else:
            v_s_next = float(self.w_v @ self.features(z_next))
        delta = r + self.cfg.gamma * v_s_next - v_s

        # critic: V(z) += alpha_v * delta * phi
        self.w_v += self.cfg.alpha_critic * delta * phi

        # actor: grad log pi = (a - mu)/sigma^2 * phi
        mu = float(self.w_mu @ phi)
        sigma2 = self.cfg.sigma ** 2
        grad_log_pi = (a - mu) / sigma2
        self.w_mu += self.cfg.alpha_actor * delta * grad_log_pi * phi

    # -- episode hooks -----------------------------------------------------
    def begin_episode(self) -> None:
        pass

    def finish_episode(self) -> None:
        self.episode += 1


# ---------------------------------------------------------------------------
#  Continuous-action reactor step adapter
# ---------------------------------------------------------------------------
def step_continuous(env, a: float):
    """Bridge between a continuous action and the reactor's discrete API.

    For CHALLENGE (c) we interpret the continuous action as a *soft* rod
    command: we split it into a deterministic whole-increment action and an
    exploration residual. The simplest faithful mapping is to round to the
    nearest integer in {-k, ..., +k}.
    """
    k = env.spec.k
    a_clip = float(np.clip(a, -k, k))
    a_int = int(round(a_clip))
    return env.step(a_int), a_clip


def run_episode(env, agent: GaussianActorCritic, max_steps: int = 10_000) -> Tuple[float, int, bool]:
    s = env.reset()
    centers = env.spec.bin_centers()
    z = float(centers[s])
    total = 0.0
    meltdown = False
    steps = 0
    agent.begin_episode()
    for _ in range(max_steps):
        a = agent.sample_action(z)
        (s_next, r, done, info), a_clip = step_continuous(env, a)
        z_next = float(centers[s_next])
        total += r
        steps += 1
        agent.update(z, a_clip, r, z_next, done)
        if done:
            meltdown = bool(info.get("meltdown", False))
            break
        z = z_next
    agent.finish_episode()
    return total, steps, meltdown


def train(env_factory, agent: GaussianActorCritic, episodes: int, max_steps: int = 10_000) -> dict:
    returns = np.zeros(episodes, dtype=np.float64)
    steps_hist = np.zeros(episodes, dtype=np.int32)
    meltdowns = np.zeros(episodes, dtype=np.int32)
    env = env_factory()
    for ep in range(episodes):
        R, n, melted = run_episode(env, agent, max_steps=max_steps)
        returns[ep] = R
        steps_hist[ep] = n
        meltdowns[ep] = int(melted)
    return {
        "returns": returns,
        "steps": steps_hist,
        "meltdowns": meltdowns,
    }
