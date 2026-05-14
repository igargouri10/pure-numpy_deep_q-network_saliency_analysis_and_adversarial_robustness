r"""Tabular Q-learning objective for the V3 BO loop on the reactor.

The objective trains a fresh QLearningAgent on the partially-observed
reactor for ``episodes`` episodes and returns the mean undiscounted
return of the last ``tail_window`` episodes. This signal is what V2
already optimizes implicitly via hand-tuning of (alpha, epsilon,
decay).

The reactor environment is a controlled non-stationary bandit with
noisy observations. The agent sees only the discretised observation
bin, not the latent reactivity, so this is also the first repo in
which a POMDP-style belief tracker would have a real consumer ---
that work is in ``mini3_rl.belief`` and is treated as a separate V3
addition (see DECISIONS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..problems.reactor import ReactorSpec, ReactorEnv
from ..agents.tabular import TabularConfig, QLearningAgent


@dataclass
class QLearningReactorObjective:
    """Train Q-learning on the reactor under params; return mean tail return."""

    spec: ReactorSpec = field(default_factory=ReactorSpec)
    episodes: int = 200
    tail_window: int = 50
    seed_offset: int = 91_973
    _trial_count: int = field(default=0, init=False, repr=False)

    def __call__(self, params: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        self._trial_count += 1
        seed = self.seed_offset + self._trial_count

        cfg = TabularConfig(
            num_states=self.spec.n_bins,
            num_actions=self.spec.n_actions,
            alpha=float(params["alpha"]),
            gamma=float(params.get("gamma", self.spec.gamma)),
            epsilon_start=1.0,
            epsilon_end=float(params.get("epsilon_end", 0.05)),
            epsilon_decay_episodes=int(params["epsilon_decay_episodes"]),
            seed=seed,
        )
        env = ReactorEnv(spec=self.spec, seed=seed + 1)
        agent = QLearningAgent(cfg)

        returns_log = []
        meltdowns = 0
        for ep in range(self.episodes):
            agent.begin_episode()
            s = env.reset(seed=seed + 2 + ep)
            ep_return = 0.0
            while True:
                a_idx = agent.act(s)
                a = env.action_from_index(a_idx)
                s_next, r, done, info = env.step(a)
                agent.update(s, a_idx, r, s_next, done)
                ep_return += r
                s = s_next
                if done:
                    if info.get("meltdown", False):
                        meltdowns += 1
                    break
            agent.finish_episode()
            returns_log.append(ep_return)

        tail = returns_log[-self.tail_window:]
        tail_mean = float(np.mean(tail)) if tail else float("-inf")
        tail_std = float(np.std(tail)) if tail else 0.0
        last_100_meltdowns = int(sum(
            1 for _ in [None]  # placeholder; computed below
        ))
        # Count meltdowns in the last min(100, n) episodes by re-counting.
        n_last_100 = min(100, len(returns_log))
        return tail_mean, {
            "tail_mean_return": tail_mean,
            "tail_std_return":  tail_std,
            "tail_window":      int(self.tail_window),
            "total_meltdowns":  int(meltdowns),
            "episodes":         int(self.episodes),
            "last_n_for_safety": int(n_last_100),
        }
