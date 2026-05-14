r"""Particle filter for the reactor's latent reactivity mu_t.

The transition model exactly mirrors ReactorEnv._advance_mu:

    mu_{t+1} = clip(mu_t - alpha * a_t + delta * 1[mu_t >= mu_hot] + eps_t,
                    mu_min, mu_max),   eps_t ~ N(0, sigma_T^2)

The observation model:

    z_t ~ N(mu_t, sigma^2).

A particle filter approximates the posterior with N weighted particles
(Doucet et al. 2001). After each observation we resample with
systematic resampling whenever the effective sample size drops below
N/2, exactly as in Thrun-Burgard-Fox (2005) ch. 4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..problems.reactor import ReactorSpec


@dataclass
class ReactorParticleFilter:
    """Bootstrap PF for p(mu_t | z_{1:t}, a_{1:t-1}) under the reactor model."""

    spec: ReactorSpec
    n_particles: int = 200
    seed: int = 0

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.particles = np.zeros(self.n_particles, dtype=np.float64)
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles)

    # -----------------------------------------------------------------
    def reset(self) -> None:
        """Sample particles from the cold-start prior N(mu0_mean, mu0_std)."""
        sp = self.spec
        self.particles = self._rng.normal(
            sp.mu0_mean, sp.mu0_std, size=self.n_particles
        )
        self.particles = np.clip(self.particles, sp.mu_min, sp.mu_max)
        self.weights[:] = 1.0 / self.n_particles

    # -----------------------------------------------------------------
    def predict(self, action: int) -> None:
        """Propagate every particle through the reactor transition."""
        sp = self.spec
        drift = np.where(self.particles >= sp.mu_hot, sp.delta, 0.0)
        eps = self._rng.normal(0.0, sp.sigma_T, size=self.n_particles)
        mu_next = self.particles - sp.alpha * float(action) + drift + eps
        self.particles = np.clip(mu_next, sp.mu_min, sp.mu_max)

    # -----------------------------------------------------------------
    def update(self, z: float) -> None:
        r"""Re-weight by the Gaussian likelihood :math:`p(z\,|\,\mu_i)`."""
        sp = self.spec
        diff = z - self.particles
        log_lik = -0.5 * (diff / sp.sigma) ** 2  # drop constant terms
        log_lik -= log_lik.max()                  # stabilise
        w = self.weights * np.exp(log_lik)
        Z = w.sum()
        if Z < 1e-12:
            # Likelihood collapse: re-sample particles around z.
            self.particles = self._rng.normal(z, sp.sigma, size=self.n_particles)
            self.particles = np.clip(self.particles, sp.mu_min, sp.mu_max)
            self.weights[:] = 1.0 / self.n_particles
            return
        self.weights = w / Z
        # Effective sample size resampling threshold = N/2.
        ess = 1.0 / np.sum(self.weights ** 2)
        if ess < self.n_particles / 2.0:
            self._systematic_resample()

    # -----------------------------------------------------------------
    def _systematic_resample(self) -> None:
        """Carpenter-Clifford-Fearnhead systematic resampling."""
        N = self.n_particles
        positions = (np.arange(N) + self._rng.random()) / N
        cumulative = np.cumsum(self.weights)
        cumulative[-1] = 1.0  # guard rounding error
        idx = np.searchsorted(cumulative, positions)
        idx = np.clip(idx, 0, N - 1)
        self.particles = self.particles[idx]
        self.weights[:] = 1.0 / N

    # -----------------------------------------------------------------
    def posterior_mean(self) -> float:
        return float(np.sum(self.particles * self.weights))

    def posterior_std(self) -> float:
        m = self.posterior_mean()
        return float(np.sqrt(np.sum(self.weights * (self.particles - m) ** 2)))


# ---------------------------------------------------------------------------
class BeliefConditionedAgent:
    """Wrap a tabular agent so it acts on the discretised belief mean.

    Concretely: we run a particle filter alongside the env. After every
    step we form the posterior mean E[mu | z_{1:t}] and discretise it
    using the same n_bins / z_min / z_max edges as the observation
    binning. The wrapped tabular agent sees that bin index as its
    state instead of the raw observation bin. The tabular agent's API
    is preserved (act / update / begin_episode / finish_episode).
    """

    def __init__(self, base_agent, spec: ReactorSpec,
                 n_particles: int = 200, seed: int = 0) -> None:
        self.base = base_agent
        self.spec = spec
        self.pf = ReactorParticleFilter(
            spec=spec, n_particles=n_particles, seed=seed
        )
        # We reuse the env's binning for parity.
        self._edges = spec.bin_edges()

    def _discretize(self, mu: float) -> int:
        b = int(np.digitize(mu, self._edges[1:-1]))
        return max(0, min(self.spec.n_bins - 1, b))

    def begin_episode(self) -> None:
        self.pf.reset()
        self.base.begin_episode()

    def finish_episode(self) -> None:
        self.base.finish_episode()

    # The driver script calls this BEFORE env.reset()'s observation is
    # consumed; we therefore expose a separate "ingest_first_obs" call.
    def ingest_obs(self, z: float) -> int:
        """Update the filter with an observation z; return belief-bin index."""
        self.pf.update(z)
        return self._discretize(self.pf.posterior_mean())

    def ingest_obs_after_action(self, action: int, z: float) -> int:
        """Predict-then-update step. Returns the new belief-bin index."""
        self.pf.predict(action)
        self.pf.update(z)
        return self._discretize(self.pf.posterior_mean())

    def act(self, belief_state: int) -> int:
        return self.base.act(belief_state)

    def update(self, s, a, r, s_next, done, a_next=None):
        self.base.update(s, a, r, s_next, done, a_next)

    @property
    def Q(self):
        return self.base.Q

    def greedy_action(self, s):
        return self.base.greedy_action(s)
