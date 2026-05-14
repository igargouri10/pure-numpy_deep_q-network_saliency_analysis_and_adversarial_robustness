r"""Smoke + correctness tests for V3 (HPO + particle filter)."""

from __future__ import annotations

import math
import numpy as np

from mini3_rl.hpo import (
    BayesianOptimizer, SearchSpace,
    UniformParam, LogUniformParam, IntParam,
    GaussianProcess, rbf_kernel, expected_improvement,
    QLearningReactorObjective,
)
from mini3_rl.belief import ReactorParticleFilter
from mini3_rl.problems.reactor import ReactorSpec


# -- HPO tests --------------------------------------------------------------
def test_uniform_param_roundtrip():
    p = UniformParam("x", 0.0, 10.0)
    for u in [0.0, 0.5, 1.0]:
        assert abs(p.to_unit(p.to_native(u)) - u) < 1e-9


def test_log_uniform_param_roundtrip():
    p = LogUniformParam("alpha", 1e-3, 1.0)
    for u in [0.0, 0.5, 1.0]:
        assert abs(p.to_unit(p.to_native(u)) - u) < 1e-9


def test_int_param_range():
    p = IntParam("n", 50, 600)
    seen = sorted({p.to_native(u) for u in np.linspace(0, 1, 1024)})
    assert seen[0] == 50 and seen[-1] == 600


def test_lhs_per_dim_permutation():
    space = SearchSpace([UniformParam("a", 0, 1), UniformParam("b", 0, 1)])
    rng = np.random.default_rng(0)
    U = space.sample_lhs(8, rng)
    for j in range(space.dim):
        strata = (U[:, j] * 8).astype(int)
        assert sorted(strata.tolist()) == list(range(8))


def test_rbf_symmetric_and_diagonal():
    X = np.random.default_rng(0).random((4, 3))
    K = rbf_kernel(X, X, length_scale=0.5, signal_var=1.7)
    assert np.allclose(K, K.T) and np.allclose(np.diag(K), 1.7)


def test_gp_interpolates_noise_free():
    rng = np.random.default_rng(1)
    X = rng.random((6, 2))
    y = np.sin(2 * np.pi * X[:, 0]) + 0.3 * X[:, 1]
    gp = GaussianProcess(length_scale=0.4, signal_var=1.0, noise_var=1e-8).fit(X, y)
    mu, _ = gp.predict(X)
    assert np.allclose(mu, y, atol=1e-3)


def test_ei_sigma_zero():
    ei = expected_improvement(np.array([0.5, 1.5]), np.array([0.0, 0.0]), f_best=1.0)
    assert np.allclose(ei, 0.0)


def test_bo_solves_2d_quadratic():
    space = SearchSpace([UniformParam("x", 0, 1), UniformParam("y", 0, 1)])
    def obj(p):
        return -((p["x"] - 0.7) ** 2 + (p["y"] - 0.3) ** 2), {}
    bo = BayesianOptimizer(space=space, objective=obj,
                           n_init=4, n_iter=12, seed=0,
                           n_candidates_per_iter=2048).run()
    bx, by = bo.best_trial.params_native["x"], bo.best_trial.params_native["y"]
    assert math.hypot(bx - 0.7, by - 0.3) < 0.12


def test_qlearning_reactor_objective_smoke():
    obj = QLearningReactorObjective(episodes=20, tail_window=10)
    s, m = obj({"alpha": 0.1, "epsilon_end": 0.05, "epsilon_decay_episodes": 50})
    assert math.isfinite(s) and "tail_mean_return" in m


# -- Particle filter tests --------------------------------------------------
def test_pf_initial_weights_uniform():
    pf = ReactorParticleFilter(spec=ReactorSpec(), n_particles=200, seed=0)
    pf.reset()
    assert np.allclose(pf.weights, 1.0 / 200)
    assert pf.particles.shape == (200,)


def test_pf_tracks_constant_mu():
    """200 particles fed noisy observations of mu=5 should converge there."""
    spec = ReactorSpec()
    pf = ReactorParticleFilter(spec=spec, n_particles=200, seed=0)
    pf.reset()
    rng = np.random.default_rng(42)
    for _ in range(40):
        pf.predict(action=0)
        z = 5.0 + rng.normal(0.0, spec.sigma)
        pf.update(z)
    # After 40 obs the posterior mean should be within ~0.5 of 5.0
    assert abs(pf.posterior_mean() - 5.0) < 0.5


def test_pf_handles_likelihood_collapse():
    """Feeding an obs far from every particle must not crash."""
    spec = ReactorSpec()
    pf = ReactorParticleFilter(spec=spec, n_particles=50, seed=0)
    pf.reset()
    pf.update(z=spec.mu_max + 5.0)  # way outside support
    # After collapse-recovery the posterior should be near the rescue z.
    # The PF should not crash; it will collapse all particles toward the
    # highest-likelihood particle (closest to z) without raising.
    m = pf.posterior_mean()
    assert spec.mu_min <= m <= spec.mu_max, m
