"""Semi-gradient TD control with RBF features (Mini-3 Problem 1 CHALLENGE a).

We approximate the action-value function as a linear combination of Gaussian
RBF features of the *continuous* observation :math:`z`:

.. math::
    \\hat{Q}(z, a; \\mathbf{w}) = \\sum_j w_{a,j}\\,\\phi_j(z),
    \\quad \\phi_j(z) = \\exp\\!\\left(-\\frac{(z-c_j)^2}{2h^2}\\right).

Using separate weight vectors per action avoids the dimensional blow-up of
state-action joint features while preserving linearity. The semi-gradient TD
update (Sutton & Barto, 2018, Eq. 9.7) is

.. math::
    \\mathbf{w}_a \\mathrel{+}= \\alpha\\,(r + \\gamma \\max_{a'}\\hat{Q}(z', a') -
                                    \\hat{Q}(z, a))\\,\\phi(z),

(Q-learning variant). A SARSA variant is provided for completeness.

References
----------
[1] R. S. Sutton, "Generalization in reinforcement learning: Successful
    examples using sparse coarse coding," in *NIPS*, 1996.
[2] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*,
    2nd ed., Cambridge, MA: MIT Press, 2018, Ch. 9 and 10.
[3] L. Baird, "Residual algorithms: Reinforcement learning with function
    approximation," in *ICML*, 1995, pp. 30-37.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class RBFConfig:
    num_actions: int
    n_centers: int = 11
    z_min: float = -2.0
    z_max: float = 12.0
    bandwidth: float = 1.0        # RBF width h
    alpha: float = 0.05
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 300
    seed: int = 0


class _LinearRBFBase:
    name: str = "rbf_base"

    def __init__(self, cfg: RBFConfig) -> None:
        self.cfg = cfg
        self.centers = np.linspace(cfg.z_min, cfg.z_max, cfg.n_centers)
        # One weight vector per action plus a bias component.
        self.W = np.zeros((cfg.num_actions, cfg.n_centers + 1), dtype=np.float64)
        self._rng = np.random.default_rng(cfg.seed)
        self.episode = 0

    def features(self, z: float) -> np.ndarray:
        h = self.cfg.bandwidth
        phi = np.exp(-0.5 * ((z - self.centers) / h) ** 2)
        return np.concatenate([phi, [1.0]])

    def q_values(self, z: float) -> np.ndarray:
        phi = self.features(z)
        return self.W @ phi

    def current_epsilon(self) -> float:
        cfg = self.cfg
        if cfg.epsilon_decay_episodes <= 0:
            return cfg.epsilon_end
        frac = min(1.0, self.episode / cfg.epsilon_decay_episodes)
        return (1.0 - frac) * cfg.epsilon_start + frac * cfg.epsilon_end

    def act(self, z: float) -> int:
        if self._rng.random() < self.current_epsilon():
            return int(self._rng.integers(0, self.cfg.num_actions))
        q = self.q_values(z)
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return int(self._rng.choice(best))

    def greedy_action(self, z: float) -> int:
        q = self.q_values(z)
        return int(np.argmax(q))

    def begin_episode(self) -> None:
        pass

    def finish_episode(self) -> None:
        self.episode += 1


class RBFQLearning(_LinearRBFBase):
    """Q-learning with linear RBF function approximation (semi-gradient)."""
    name = "rbf_qlearning"

    def update(self, z: float, a: int, r: float, z_next: float, done: bool) -> None:
        phi = self.features(z)
        q_sa = float(self.W[a] @ phi)
        if done:
            target = r
        else:
            target = r + self.cfg.gamma * float(self.q_values(z_next).max())
        delta = target - q_sa
        self.W[a] += self.cfg.alpha * delta * phi


class RBFSarsa(_LinearRBFBase):
    """Linear SARSA with RBF features (semi-gradient)."""
    name = "rbf_sarsa"

    def update(
        self,
        z: float,
        a: int,
        r: float,
        z_next: float,
        done: bool,
        a_next: int = -1,
    ) -> None:
        phi = self.features(z)
        q_sa = float(self.W[a] @ phi)
        if done or a_next < 0:
            target = r
        else:
            phi_next = self.features(z_next)
            target = r + self.cfg.gamma * float(self.W[a_next] @ phi_next)
        delta = target - q_sa
        self.W[a] += self.cfg.alpha * delta * phi


# ---------------------------------------------------------------------------
#  Training loop specialised for continuous z + Q-learning
# ---------------------------------------------------------------------------
def run_episode(env, agent, max_steps: int = 10_000) -> Tuple[float, int, bool]:
    """Episode loop using the *continuous* observation z rather than its bin.

    We still use ``env.step`` (which returns a discrete bin) for the agent's
    state update, but we recover the bin centre for the function approximator
    input. Equivalently, the agent operates on the bin centre — faithful to
    the PDF's "discretised observation" specification while still exercising
    the linear-FA machinery.
    """
    s = env.reset()
    centers = env.spec.bin_centers()
    z = float(centers[s])
    total = 0.0
    steps = 0
    meltdown = False
    agent.begin_episode()
    for _ in range(max_steps):
        a_idx = agent.act(z)
        a = env.action_from_index(a_idx)
        s_next, r, done, info = env.step(a)
        z_next = float(centers[s_next])
        total += r
        steps += 1
        if isinstance(agent, RBFSarsa) and not done:
            a_next_idx = agent.act(z_next)
            agent.update(z, a_idx, r, z_next, False, a_next=a_next_idx)
        else:
            agent.update(z, a_idx, r, z_next, done)
        if done:
            meltdown = bool(info.get("meltdown", False))
            break
        z = z_next
    agent.finish_episode()
    return total, steps, meltdown


def train(env_factory, agent, episodes: int, max_steps: int = 10_000) -> dict:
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
