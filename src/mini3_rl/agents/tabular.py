"""Tabular value-based agents for Mini-3 Problem 1.

Implements, in pure NumPy:

* ``QLearningAgent``       — off-policy one-step TD control (Watkins, 1989).
* ``SARSAAgent``           — on-policy one-step TD control (Rummery & Niranjan, 1994).
* ``SarsaLambdaAgent``     — backward-view SARSA(λ) with replacing eligibility
                              traces (Singh & Sutton, 1996).
* ``ExpectedSarsaAgent``   — expected-SARSA (van Seijen et al., 2009).

All four share an ε-greedy behaviour policy and expose the same
``act``/``update``/``finish_episode`` API so a single driver script can
fit/compare them.

References
----------
[1] C. J. C. H. Watkins and P. Dayan, "Q-learning," *Machine Learning*, vol.
    8, no. 3-4, pp. 279-292, 1992.
[2] G. A. Rummery and M. Niranjan, "On-line Q-learning using connectionist
    systems," Tech. Rep. CUED/F-INFENG/TR 166, Cambridge Univ., 1994.
[3] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*,
    2nd ed., Cambridge, MA: MIT Press, 2018.
[4] S. P. Singh and R. S. Sutton, "Reinforcement learning with replacing
    eligibility traces," *Machine Learning*, vol. 22, no. 1-3, pp. 123-158,
    1996.
[5] H. van Seijen, H. van Hasselt, S. Whiteson, and M. Wiering, "A theoretical
    and empirical analysis of expected sarsa," in *IEEE ADPRL*, 2009,
    pp. 177-184.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class TabularConfig:
    """Hyperparameters shared by every tabular agent."""

    num_states: int
    num_actions: int
    alpha: float = 0.10
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 300
    seed: int = 0


# ---------------------------------------------------------------------------
#  Shared base
# ---------------------------------------------------------------------------
class _TabularBase:
    """Q-table, ε-greedy policy, and shared bookkeeping."""

    name: str = "base"

    def __init__(self, cfg: TabularConfig) -> None:
        self.cfg = cfg
        self.Q = np.zeros((cfg.num_states, cfg.num_actions), dtype=np.float64)
        self._rng = np.random.default_rng(cfg.seed)
        self.episode = 0

    # -- schedules ---------------------------------------------------------
    def current_epsilon(self) -> float:
        cfg = self.cfg
        if cfg.epsilon_decay_episodes <= 0:
            return cfg.epsilon_end
        frac = min(1.0, self.episode / cfg.epsilon_decay_episodes)
        return (1.0 - frac) * cfg.epsilon_start + frac * cfg.epsilon_end

    # -- policy ------------------------------------------------------------
    def act(self, s: int) -> int:
        if self._rng.random() < self.current_epsilon():
            return int(self._rng.integers(0, self.cfg.num_actions))
        # break ties randomly to avoid getting stuck biased toward low indices
        q = self.Q[s]
        max_q = q.max()
        best = np.flatnonzero(q >= max_q - 1e-12)
        return int(self._rng.choice(best))

    def greedy_action(self, s: int) -> int:
        q = self.Q[s]
        max_q = q.max()
        best = np.flatnonzero(q >= max_q - 1e-12)
        return int(best[0])

    # -- episode hooks -----------------------------------------------------
    def begin_episode(self) -> None:
        pass

    def finish_episode(self) -> None:
        self.episode += 1


# ---------------------------------------------------------------------------
#  Q-learning (off-policy)
# ---------------------------------------------------------------------------
class QLearningAgent(_TabularBase):
    name = "qlearning"

    def update(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        done: bool,
        a_next: Optional[int] = None,
    ) -> None:
        target = r if done else r + self.cfg.gamma * self.Q[s_next].max()
        self.Q[s, a] += self.cfg.alpha * (target - self.Q[s, a])


# ---------------------------------------------------------------------------
#  SARSA  (on-policy)
# ---------------------------------------------------------------------------
class SARSAAgent(_TabularBase):
    name = "sarsa"

    def update(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        done: bool,
        a_next: Optional[int] = None,
    ) -> None:
        if done or a_next is None:
            target = r
        else:
            target = r + self.cfg.gamma * self.Q[s_next, a_next]
        self.Q[s, a] += self.cfg.alpha * (target - self.Q[s, a])


# ---------------------------------------------------------------------------
#  Expected SARSA  (van Seijen et al., 2009)
# ---------------------------------------------------------------------------
class ExpectedSarsaAgent(_TabularBase):
    name = "expected_sarsa"

    def _policy_probs(self, s: int) -> np.ndarray:
        eps = self.current_epsilon()
        n = self.cfg.num_actions
        pi = np.full(n, eps / n, dtype=np.float64)
        greedy = self.greedy_action(s)
        pi[greedy] += 1.0 - eps
        return pi

    def update(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        done: bool,
        a_next: Optional[int] = None,
    ) -> None:
        if done:
            target = r
        else:
            pi = self._policy_probs(s_next)
            target = r + self.cfg.gamma * float((pi * self.Q[s_next]).sum())
        self.Q[s, a] += self.cfg.alpha * (target - self.Q[s, a])


# ---------------------------------------------------------------------------
#  SARSA(λ)  backward view, replacing traces
# ---------------------------------------------------------------------------
@dataclass
class SarsaLambdaConfig(TabularConfig):
    lam: float = 0.8


class SarsaLambdaAgent(_TabularBase):
    name = "sarsa_lambda"

    def __init__(self, cfg: SarsaLambdaConfig) -> None:
        super().__init__(cfg)
        self.cfg: SarsaLambdaConfig = cfg
        self.E = np.zeros_like(self.Q)

    def begin_episode(self) -> None:
        self.E.fill(0.0)

    def update(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        done: bool,
        a_next: Optional[int] = None,
    ) -> None:
        cfg = self.cfg
        if done or a_next is None:
            delta = r - self.Q[s, a]
        else:
            delta = r + cfg.gamma * self.Q[s_next, a_next] - self.Q[s, a]
        # Replacing trace: set current (s,a) to 1 and decay everywhere.
        self.E[s, a] = 1.0
        self.Q += cfg.alpha * delta * self.E
        self.E *= cfg.gamma * cfg.lam


# ---------------------------------------------------------------------------
#  Training loop -- unified
# ---------------------------------------------------------------------------
def run_episode(env, agent, max_steps: int = 10_000) -> Tuple[float, int, bool]:
    """Play one episode and apply ``agent.update`` on every transition.

    Returns
    -------
    total_return, steps, meltdown
        Undiscounted sum of rewards, episode length in steps, and whether
        the episode ended in a meltdown.
    """
    s = env.reset()
    agent.begin_episode()
    total = 0.0
    steps = 0
    meltdown = False
    # SARSA-family agents need the next action chosen *before* update.
    a = env.action_from_index(agent.act(s))
    for _ in range(max_steps):
        s_next, r, done, info = env.step(a)
        total += r
        steps += 1
        a_idx = env.action_index(a)
        if done:
            agent.update(s, a_idx, r, s_next, done, a_next=None)
            meltdown = bool(info.get("meltdown", False))
            break
        a_next = env.action_from_index(agent.act(s_next))
        a_next_idx = env.action_index(a_next)
        agent.update(s, a_idx, r, s_next, False, a_next=a_next_idx)
        s, a = s_next, a_next
    agent.finish_episode()
    return total, steps, meltdown


def train(
    env_factory,
    agent,
    episodes: int,
    max_steps: int = 10_000,
    eval_every: int = 0,
    eval_episodes: int = 5,
) -> dict:
    """Run ``episodes`` training episodes; optionally evaluate greedily.

    ``env_factory`` is a ``callable`` returning a fresh ``ReactorEnv``; we
    re-use the same env across episodes by ``reset()``-ing, but some callers
    prefer a fresh env per episode (e.g. for different seeds).
    """
    returns = np.zeros(episodes, dtype=np.float64)
    steps_hist = np.zeros(episodes, dtype=np.int32)
    meltdowns = np.zeros(episodes, dtype=np.int32)
    eval_returns = []
    env = env_factory()
    for ep in range(episodes):
        R, n, melted = run_episode(env, agent, max_steps=max_steps)
        returns[ep] = R
        steps_hist[ep] = n
        meltdowns[ep] = int(melted)
        if eval_every > 0 and (ep + 1) % eval_every == 0:
            eval_returns.append(_eval_greedy(env, agent, eval_episodes, max_steps))
    return {
        "returns": returns,
        "steps": steps_hist,
        "meltdowns": meltdowns,
        "eval_returns": np.array(eval_returns, dtype=np.float64),
    }


def _eval_greedy(env, agent, n_episodes: int, max_steps: int) -> float:
    """Average episodic return under a greedy (ε=0) policy."""
    total = 0.0
    # Temporarily disable exploration.
    eps0_start = agent.cfg.epsilon_start
    eps0_end = agent.cfg.epsilon_end
    agent.cfg.epsilon_start = 0.0
    agent.cfg.epsilon_end = 0.0
    try:
        for _ in range(n_episodes):
            s = env.reset()
            R = 0.0
            done = False
            for _ in range(max_steps):
                a = env.action_from_index(agent.greedy_action(s))
                s, r, done, _ = env.step(a)
                R += r
                if done:
                    break
            total += R
    finally:
        agent.cfg.epsilon_start = eps0_start
        agent.cfg.epsilon_end = eps0_end
    return total / n_episodes
