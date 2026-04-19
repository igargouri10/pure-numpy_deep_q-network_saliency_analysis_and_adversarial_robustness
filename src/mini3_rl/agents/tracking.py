"""Non-stationarity tracking for Problem 1 CHALLENGE (b).

Two explicit "trackers" wrap Q-learning and answer the CHALLENGE question
*empirically*:

* ``ConstantAlphaQ``      — baseline with a fixed α (same as tabular Q).
* ``DecayingAlphaQ``      — α_t = α_0 / (1 + t / τ), classical non-stationary
                            learning-rate schedule.
* ``SlidingWindowQ``      — Q is estimated as a rolling mean of the last W
                            TD targets per cell (implemented as an ε-decay of
                            an effective memory).

The goal is *not* to produce the best absolute score but to demonstrate which
scheme is best equipped to follow the drift :math:`d(\\mu)` when it changes
during an episode.

References
----------
[1] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*,
    2nd ed., Cambridge, MA: MIT Press, 2018, Sections 2.5 (non-stationary
    bandits) and 2.9 (step-size schedules).
[2] A. Pavse, A. Gopalan, and P. Stone, "Non-stationary reinforcement learning
    with survey review," arXiv preprint arXiv:2405.02298, 2024.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np

from .tabular import QLearningAgent, TabularConfig


@dataclass
class DecayingAlphaConfig(TabularConfig):
    tau: float = 5000.0            # α halves every τ updates


class DecayingAlphaQ(QLearningAgent):
    """Q-learning with α_t = α_0 / (1 + t/τ)."""
    name = "qlearning_decay"

    def __init__(self, cfg: DecayingAlphaConfig) -> None:
        super().__init__(cfg)
        self.cfg: DecayingAlphaConfig = cfg
        self._alpha0 = cfg.alpha
        self._t = 0

    def update(self, s, a, r, s_next, done, a_next=None):
        alpha_t = self._alpha0 / (1.0 + self._t / self.cfg.tau)
        self.cfg.alpha = float(alpha_t)  # used by superclass update
        super().update(s, a, r, s_next, done, a_next=a_next)
        self._t += 1


@dataclass
class SlidingWindowConfig(TabularConfig):
    window: int = 200              # per-cell mean of last W TD targets


class SlidingWindowQ(QLearningAgent):
    """Q(s,a) = rolling mean of the last ``window`` TD targets that cell saw.

    This is equivalent to the sliding-window Monte-Carlo estimator applied to
    TD targets — it forgets old samples entirely after ``window`` updates and
    thus tracks non-stationary rewards directly.
    """
    name = "qlearning_window"

    def __init__(self, cfg: SlidingWindowConfig) -> None:
        super().__init__(cfg)
        self.cfg: SlidingWindowConfig = cfg
        self._targets: Dict[Tuple[int, int], Deque[float]] = {}

    def update(self, s, a, r, s_next, done, a_next=None):
        target = r if done else r + self.cfg.gamma * self.Q[s_next].max()
        key = (int(s), int(a))
        buf = self._targets.get(key)
        if buf is None:
            buf = deque(maxlen=self.cfg.window)
            self._targets[key] = buf
        buf.append(float(target))
        self.Q[s, a] = float(np.mean(buf))
