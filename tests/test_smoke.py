"""Smoke tests — run via:

    PYTHONPATH=src python -m unittest tests.test_smoke

Verifies that every major module of mini3_rl imports, instantiates,
and takes a single learning step without raising. Not a correctness
test — for correctness see plots / results.json produced by
``experiments/run_all.py``.
"""

from __future__ import annotations

import unittest

import numpy as np

from mini3_rl.agents.actor_critic import ACConfig, GaussianActorCritic
from mini3_rl.agents.dqn_numpy import DQNAgent, DQNConfig
from mini3_rl.agents.linear_rbf import RBFConfig, RBFQLearning
from mini3_rl.agents.tabular import (
    ExpectedSarsaAgent,
    QLearningAgent,
    SARSAAgent,
    SarsaLambdaAgent,
    SarsaLambdaConfig,
    TabularConfig,
)
from mini3_rl.agents.tracking import (
    DecayingAlphaConfig,
    DecayingAlphaQ,
    SlidingWindowConfig,
    SlidingWindowQ,
)
from mini3_rl.nn.numpy_cnn import NumpyCNN
from mini3_rl.problems.mini_atari import (
    CatchEnv,
    CatchSpec,
    FrameStacker,
    PongLiteEnv,
    PongSpec,
)
from mini3_rl.problems.reactor import ReactorEnv, ReactorSpec
from mini3_rl.utils.adversarial import pgd_attack
from mini3_rl.utils.saliency import gradient_saliency, perturbation_saliency


class Problem1Smoke(unittest.TestCase):

    def test_reactor_env_runs_one_episode(self) -> None:
        spec = ReactorSpec(sigma=0.3)
        env = ReactorEnv(spec, seed=0)
        _ = env.reset()
        # actions are indices 0..n_actions-1; step takes the index
        for _ in range(10):
            s, r, done, info = env.step(0)
            self.assertIsInstance(r, float)
            if done:
                break

    def test_tabular_agents_update(self) -> None:
        for cls in [QLearningAgent, SARSAAgent, ExpectedSarsaAgent]:
            cfg = TabularConfig(num_states=21, num_actions=5, alpha=0.1,
                                gamma=0.95, epsilon_decay_episodes=10, seed=0)
            agent = cls(cfg)
            agent.begin_episode()
            a = agent.act(0)
            self.assertTrue(0 <= a < cfg.num_actions)
            agent.update(0, a, 1.0, 1, False, a_next=agent.act(1))
            self.assertTrue(np.any(agent.Q != 0))

    def test_sarsa_lambda_updates(self) -> None:
        cfg = SarsaLambdaConfig(num_states=21, num_actions=5, alpha=0.1,
                                gamma=0.95, epsilon_decay_episodes=10,
                                lam=0.7, seed=0)
        agent = SarsaLambdaAgent(cfg)
        agent.begin_episode()
        a = agent.act(0)
        agent.update(0, a, 1.0, 1, False, a_next=agent.act(1))
        self.assertTrue(np.any(agent.Q != 0))

    def test_rbf_learner_updates(self) -> None:
        cfg = RBFConfig(num_actions=5, n_centers=7, bandwidth=1.0, alpha=0.05,
                        gamma=0.95, epsilon_decay_episodes=10, seed=0)
        agent = RBFQLearning(cfg)
        z = 5.0
        a = agent.act(z)
        self.assertTrue(0 <= a < cfg.num_actions)
        agent.update(z, a, 0.5, z + 0.1, False)

    def test_tracking_variants(self) -> None:
        common = dict(num_states=21, num_actions=5, alpha=0.1,
                      gamma=0.95, epsilon_decay_episodes=10, seed=0)
        for cfg_cls, agent_cls, extra in [
            (DecayingAlphaConfig, DecayingAlphaQ, dict(tau=100.0)),
            (SlidingWindowConfig, SlidingWindowQ, dict(window=50)),
        ]:
            cfg = cfg_cls(**common, **extra)
            agent = agent_cls(cfg)
            a = agent.act(0)
            agent.update(0, a, 1.0, 1, False, a_next=agent.act(1))

    def test_actor_critic_step(self) -> None:
        cfg = ACConfig(n_centers=7, bandwidth=1.0, alpha_actor=0.01,
                       alpha_critic=0.05, sigma=0.5, gamma=0.95, seed=0)
        ac = GaussianActorCritic(cfg)
        a_cont = ac.sample_action(5.0)
        self.assertIsInstance(a_cont, float)
        ac.update(z=5.0, a=a_cont, r=0.3, z_next=5.1, done=False)


class Problem2Smoke(unittest.TestCase):

    def test_mini_atari_envs(self) -> None:
        for env_cls, spec_cls in [(CatchEnv, CatchSpec), (PongLiteEnv, PongSpec)]:
            env = env_cls(spec_cls(), seed=0)
            stacker = FrameStacker(4)
            frame = env.reset()
            obs = stacker.reset(frame)
            self.assertEqual(obs.shape[0], 4)
            for _ in range(5):
                next_frame, r, done, _ = env.step(0)
                obs = stacker.step(next_frame)
                if done:
                    break

    def test_numpy_cnn_forward_backward(self) -> None:
        net = NumpyCNN(num_actions=3, seed=0)
        x = np.random.default_rng(0).uniform(0, 1, size=(2, 4, 48, 48)).astype(np.float32)
        q = net.forward(x)
        self.assertEqual(q.shape, (2, 3))
        dq = np.zeros_like(q)
        dq[:, 0] = 1.0
        dx = net.backward_to_input(dq)
        self.assertEqual(dx.shape, x.shape)

    def test_dqn_learn_step_runs(self) -> None:
        env = CatchEnv(CatchSpec(), seed=0)
        stacker = FrameStacker(4)
        cfg = DQNConfig(num_actions=env.num_actions, batch_size=4,
                        min_buffer=5, buffer_capacity=100, target_sync=50,
                        train_every=1, epsilon_decay_steps=100, seed=0)
        agent = DQNAgent(cfg)
        frame = env.reset()
        obs = stacker.reset(frame)
        for _ in range(10):
            a = agent.act(obs)
            next_frame, r, done, _ = env.step(a)
            obs_next = stacker.step(next_frame)
            agent.observe(obs, a, r, obs_next, done)
            obs = obs_next
            if done:
                frame = env.reset()
                obs = stacker.reset(frame)
        loss = agent.learn_step()
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))

    def test_saliency_and_adversarial(self) -> None:
        net = NumpyCNN(num_actions=3, seed=0)
        rng = np.random.default_rng(0)
        frame = rng.uniform(0, 1, size=(4, 48, 48)).astype(np.float32)
        q = net.forward(frame[None, ...])[0]
        a_star = int(np.argmax(q))
        sal_p = perturbation_saliency(net, frame, a_star, patch=8)
        sal_g = gradient_saliency(net, frame, a_star)
        self.assertEqual(sal_p.ndim, 2)
        self.assertEqual(sal_g.ndim, 2)
        res = pgd_attack(net, frame, epsilon=0.05, steps=5, rng=rng)
        self.assertEqual(res.q_adv.shape, q.shape)


if __name__ == "__main__":
    unittest.main()
