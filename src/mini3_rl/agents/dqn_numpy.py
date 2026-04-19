"""Pure-NumPy DQN for mini-Atari (Mini-3 Problem 2).

Follows Mnih *et al.* 2015 in every aspect that matters for this problem set:

* target network synced every ``target_sync`` optimiser steps,
* uniform experience replay (Lin, 1992; Mnih 2015),
* Huber loss on TD error,
* reward clipping to :math:`[-1, +1]` (caller-enforced in the env),
* ε-greedy exploration with linear decay,
* optional Double-DQN target (van Hasselt *et al.* 2016).

The CNN lives in ``mini3_rl.nn.numpy_cnn``; this file implements only the
control loop and the loss / target computations. Training on the Catch
environment for a few thousand steps reliably reaches a super-human score.

References
----------
[1] V. Mnih *et al.*, "Human-level control through deep reinforcement
    learning," *Nature*, vol. 518, pp. 529-533, 2015.
[2] L.-J. Lin, "Self-improving reactive agents based on reinforcement
    learning, planning and teaching," *Machine Learning*, vol. 8, 1992.
[3] H. van Hasselt, A. Guez, and D. Silver, "Deep reinforcement learning
    with double Q-learning," in *AAAI*, 2016.
[4] P. J. Huber, "Robust estimation of a location parameter," *Ann. Math.
    Stat.*, vol. 35, pp. 73-101, 1964.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..buffers import ReplayBuffer, Transition
from ..nn.numpy_cnn import AdamState, NumpyCNN


@dataclass
class DQNConfig:
    num_actions: int
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 32
    min_buffer: int = 500
    buffer_capacity: int = 5000
    target_sync: int = 200         # grad steps between target-net copies
    train_every: int = 1
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 5000
    huber_delta: float = 1.0
    double_dqn: bool = True
    seed: int = 0


class DQNAgent:
    def __init__(self, cfg: DQNConfig) -> None:
        self.cfg = cfg
        self.online = NumpyCNN(cfg.num_actions, seed=cfg.seed)
        self.target = NumpyCNN(cfg.num_actions, seed=cfg.seed + 1)
        self.target.copy_from(self.online)
        self.opt = AdamState(lr=cfg.lr)
        # We let the replay buffer infer the stored observation shape from the
        # first push (see ``state_shape=None`` — matches mini2 DQN behaviour).
        self.buffer: ReplayBuffer = ReplayBuffer(
            cfg.buffer_capacity,
            state_shape=None,
            seed=cfg.seed,
            algo="dqn",
            task="mini_atari",
            freshness="current",
        )
        self._rng = np.random.default_rng(cfg.seed)
        self.step_count = 0
        self.grad_steps = 0

    # -- policy ------------------------------------------------------------
    def current_epsilon(self) -> float:
        c = self.cfg
        if c.epsilon_decay_steps <= 0:
            return c.epsilon_end
        frac = min(1.0, self.step_count / c.epsilon_decay_steps)
        return (1.0 - frac) * c.epsilon_start + frac * c.epsilon_end

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self._rng.random() < self.current_epsilon():
            return int(self._rng.integers(0, self.cfg.num_actions))
        q = self.online.forward(obs[None, ...])[0]
        return int(np.argmax(q))

    def greedy_q(self, obs: np.ndarray) -> np.ndarray:
        return self.online.forward(obs[None, ...])[0]

    # -- learn -------------------------------------------------------------
    def observe(self, s, a, r, s_next, done) -> None:
        self.buffer.push(Transition(s.astype(np.float32), int(a), float(r),
                                    s_next.astype(np.float32), bool(done)))
        self.step_count += 1

    def _huber_grad(self, delta: np.ndarray) -> np.ndarray:
        """d/dδ Huber(δ) using piecewise rule."""
        d = self.cfg.huber_delta
        return np.where(np.abs(delta) <= d, delta, d * np.sign(delta))

    def learn_step(self) -> Optional[float]:
        if len(self.buffer) < self.cfg.min_buffer:
            return None
        if self.cfg.train_every > 1 and (self.step_count % self.cfg.train_every) != 0:
            return None
        batch = self.buffer.sample(self.cfg.batch_size)
        s = batch["state"]
        a = batch["action"]
        r = batch["reward"]
        s_next = batch["next_state"]
        done = batch["done"].astype(np.float32)

        # Target
        if self.cfg.double_dqn:
            q_next_online = self.online.forward(s_next)
            a_next = np.argmax(q_next_online, axis=1)
            q_next_target = self.target.forward(s_next)
            q_next_sel = q_next_target[np.arange(len(a_next)), a_next]
        else:
            q_next_target = self.target.forward(s_next)
            q_next_sel = q_next_target.max(axis=1)
        y = r + self.cfg.gamma * (1.0 - done) * q_next_sel

        # Online forward / loss
        q_pred = self.online.forward(s)
        q_taken = q_pred[np.arange(len(a)), a]
        delta = q_taken - y
        loss = float(np.where(np.abs(delta) <= self.cfg.huber_delta,
                              0.5 * delta ** 2,
                              self.cfg.huber_delta * (np.abs(delta) - 0.5 * self.cfg.huber_delta)).mean())

        # Gradient wrt q_pred  (∂L/∂q_pred has mass only at a)
        dq = np.zeros_like(q_pred)
        huber_grad = self._huber_grad(delta) / len(a)     # mean loss
        dq[np.arange(len(a)), a] = huber_grad
        grads = self.online.backward(dq)
        params = self.online.params()
        self.opt.step(params, grads)
        self.grad_steps += 1

        if self.grad_steps % self.cfg.target_sync == 0:
            self.target.copy_from(self.online)

        return loss


# ----------------------------------------------------------------------------
#  Train loop
# ----------------------------------------------------------------------------
def train_dqn(
    env,
    stacker,
    agent: DQNAgent,
    episodes: int,
    max_steps: int = 2000,
    reward_clip: Optional[Tuple[float, float]] = (-1.0, 1.0),
    verbose_every: int = 50,
) -> Dict[str, np.ndarray]:
    """Train a DQN agent for ``episodes`` episodes. Returns logging dict."""
    returns = np.zeros(episodes, dtype=np.float32)
    losses: List[float] = []
    greedy_eval_returns: List[float] = []
    for ep in range(episodes):
        frame = env.reset()
        obs = stacker.reset(frame)
        total_raw = 0.0
        for _ in range(max_steps):
            a = agent.act(obs, greedy=False)
            next_frame, r_raw, done, info = env.step(a)
            obs_next = stacker.step(next_frame)
            total_raw += r_raw
            if reward_clip is not None:
                r = float(np.clip(r_raw, reward_clip[0], reward_clip[1]))
            else:
                r = r_raw
            agent.observe(obs, a, r, obs_next, done)
            loss = agent.learn_step()
            if loss is not None:
                losses.append(loss)
            obs = obs_next
            if done:
                break
        returns[ep] = total_raw
    return {
        "returns": returns,
        "losses": np.array(losses, dtype=np.float32),
    }


def evaluate_greedy(env, stacker, agent: DQNAgent, n_episodes: int = 5, max_steps: int = 2000) -> np.ndarray:
    """Run ``n_episodes`` evaluation rollouts with ε=0. Returns array of returns."""
    scores = np.zeros(n_episodes, dtype=np.float32)
    for i in range(n_episodes):
        frame = env.reset()
        obs = stacker.reset(frame)
        total = 0.0
        for _ in range(max_steps):
            a = agent.act(obs, greedy=True)
            next_frame, r, done, _ = env.step(a)
            obs = stacker.step(next_frame)
            total += r
            if done:
                break
        scores[i] = total
    return scores
