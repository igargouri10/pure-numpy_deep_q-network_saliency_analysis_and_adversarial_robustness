"""Mini-3 Problem 1 — Cadmium-Rod-Control Reactor environment.

The environment is a **controlled, non-stationary bandit** with noisy
observations. The latent mean reactivity :math:`\\mu_t` evolves according to

.. math::
    \\mu_{t+1} = \\mathrm{clip}(\\mu_t - \\alpha\\,a_t + d(\\mu_t) + \\varepsilon_t,
                                 \\mu_{\\min}, \\mu_{\\max}),

where

* :math:`a_t \\in \\mathcal{A} = \\{-k,\\dots,+k\\}` is the rod action,
* :math:`\\alpha > 0` is rod effectiveness,
* :math:`d(\\mu) = \\delta` if :math:`\\mu \\ge \\mu_{\\text{hot}}`, else 0, and
* :math:`\\varepsilon_t \\sim \\mathcal{N}(0, \\sigma_T^2)` is process noise.

The agent observes only a noisy reading :math:`z_t \\sim \\mathcal{N}(\\mu_t,
\\sigma^2)`, discretised into :math:`n` bins. The reward is itself a noisy sample
of the instantaneous power :math:`\\mathcal{R}(\\mu_t, a_t)`.

This file exposes a `gym`-style ``step``/``reset`` interface plus a
``ReactorSpec`` dataclass so hyperparameters are explicit and reproducible.
All randomness is routed through ``numpy.random.Generator`` so seeded runs
are bit-reproducible.

References
----------
R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd
ed., 2018, Ch. 2 (bandits) and Ch. 6 (TD learning).
L. P. Kaelbling, M. L. Littman, and A. R. Cassandra, "Planning and acting in
partially observable stochastic domains," *Artif. Intell.*, vol. 101, no. 1-2,
pp. 99-134, 1998.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
#  Spec
# ---------------------------------------------------------------------------
@dataclass
class ReactorSpec:
    """Hyperparameters of the cadmium-rod reactor.

    Defaults place :math:`\\mu_{\\text{lo}} = 3`, :math:`\\mu_{\\text{hi}} = 8`
    so that the productive range spans five units; :math:`\\mu_{\\text{hot}} =
    7` means drift kicks in one unit below the upper productive bound, making
    the task dynamically interesting.
    """

    # Action space is {-k,...,+k}
    k: int = 2

    # Reactivity dynamics
    alpha: float = 0.8            # rod effectiveness (per increment)
    delta: float = 0.5            # drift increment when hot
    mu_hot: float = 7.0           # drift threshold
    mu_min: float = 0.0
    mu_max: float = 10.0

    # Productive / meltdown bounds
    mu_lo: float = 3.0
    mu_hi: float = 8.0

    # Noise
    sigma_T: float = 0.3          # process noise std
    sigma: float = 0.5            # observation noise std   (<-- key knob)
    sigma_R: float = 0.2          # reward noise std

    # Reward
    c: float = 0.1                # rod-movement cost
    M: float = 50.0               # meltdown penalty

    # Episode
    T: int = 100                  # horizon (safe shutdown)
    mu0_mean: float = 1.0         # cold-start mean
    mu0_std: float = 0.2

    # Discretisation of z for tabular state
    n_bins: int = 21              # |S| = n_bins
    z_min: float = -2.0           # z clipped at these bounds for binning
    z_max: float = 12.0

    # Discount
    gamma: float = 0.95

    # -- conveniences ------------------------------------------------------
    @property
    def n_actions(self) -> int:
        return 2 * self.k + 1

    def action_values(self) -> np.ndarray:
        """Return the ordered list of integer action values."""
        return np.arange(-self.k, self.k + 1, dtype=np.int64)

    def bin_edges(self) -> np.ndarray:
        """``n_bins + 1`` edges spanning ``[z_min, z_max]``."""
        return np.linspace(self.z_min, self.z_max, self.n_bins + 1)

    def bin_centers(self) -> np.ndarray:
        """Centre of each observation bin."""
        edges = self.bin_edges()
        return 0.5 * (edges[:-1] + edges[1:])


# ---------------------------------------------------------------------------
#  Environment
# ---------------------------------------------------------------------------
class ReactorEnv:
    """Stateful reactor environment with ``reset()``/``step(action)`` API.

    Parameters
    ----------
    spec
        Hyperparameters.
    seed
        RNG seed; separate RNGs are used for init-state, process noise,
        observation noise, and reward noise so each source can be controlled
        independently for ablations.
    """

    def __init__(self, spec: Optional[ReactorSpec] = None, seed: int = 0) -> None:
        self.spec = spec or ReactorSpec()
        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self.mu: float = 0.0
        self.t: int = 0
        self.done: bool = False
        self._edges = self.spec.bin_edges()
        self._actions = self.spec.action_values()

    # -- action helpers ----------------------------------------------------
    def action_space(self) -> np.ndarray:
        return self._actions.copy()

    @property
    def num_actions(self) -> int:
        return self.spec.n_actions

    @property
    def num_states(self) -> int:
        return self.spec.n_bins

    def action_index(self, a: int) -> int:
        """Map integer action ``a`` in {-k,...,+k} to a table index in {0,...,2k}."""
        return int(a + self.spec.k)

    def action_from_index(self, idx: int) -> int:
        return int(idx - self.spec.k)

    # -- state discretisation ---------------------------------------------
    def discretize(self, z: float) -> int:
        """Map a real-valued observation to its bin index in {0, ..., n_bins-1}."""
        n = self.spec.n_bins
        # np.digitize returns 0 ... n_bins+1; clamp into [0, n_bins-1]
        b = int(np.digitize(z, self._edges[1:-1]))  # drop first/last edge -> strict interior
        return max(0, min(n - 1, b))

    # -- transition kernel -------------------------------------------------
    def _advance_mu(self, mu: float, a: int) -> float:
        sp = self.spec
        drift = sp.delta if mu >= sp.mu_hot else 0.0
        eps = float(self._rng.normal(0.0, sp.sigma_T))
        mu_next = mu - sp.alpha * float(a) + drift + eps
        return float(np.clip(mu_next, sp.mu_min, sp.mu_max))

    def _sample_z(self, mu: float) -> float:
        return float(self._rng.normal(mu, self.spec.sigma))

    def _expected_reward(self, mu: float, a: int) -> float:
        sp = self.spec
        if mu >= sp.mu_max - 1e-9:
            return -sp.M
        if mu < sp.mu_lo:
            return -sp.c * abs(a)
        if mu <= sp.mu_hi:
            return (mu - sp.mu_lo) - sp.c * abs(a)
        # mu_hi < mu < mu_max: outside productive but not melted — modest penalty
        # of zero power + movement cost to encourage pulling back.
        return -sp.c * abs(a)

    def _sample_reward(self, mu: float, a: int) -> float:
        base = self._expected_reward(mu, a)
        return float(self._rng.normal(base, self.spec.sigma_R))

    # -- core API ----------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> int:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._seed = seed
        sp = self.spec
        self.mu = float(
            np.clip(
                self._rng.normal(sp.mu0_mean, sp.mu0_std),
                sp.mu_min,
                sp.mu_max,
            )
        )
        self.t = 0
        self.done = False
        z = self._sample_z(self.mu)
        return self.discretize(z)

    def step(self, action: int) -> Tuple[int, float, bool, dict]:
        """Advance one step. ``action`` is the *raw* integer in {-k,...,+k}."""
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset().")
        sp = self.spec
        if action < -sp.k or action > sp.k:
            raise ValueError(f"action {action} outside {{-{sp.k},...,{sp.k}}}")

        # Reward is computed using the *current* mu and action (as in the PDF).
        r = self._sample_reward(self.mu, action)

        # Advance latent mu, then emit next noisy observation.
        self.mu = self._advance_mu(self.mu, action)
        self.t += 1

        if self.mu >= sp.mu_max - 1e-9:
            # meltdown — early termination after catastrophic sample.
            # The reward for the step that *caused* meltdown is already negative.
            self.done = True
            z_next = self._sample_z(self.mu)
            return (
                self.discretize(z_next),
                r,
                True,
                {"mu": self.mu, "meltdown": True, "t": self.t},
            )

        if self.t >= sp.T:
            self.done = True
            z_next = self._sample_z(self.mu)
            return (
                self.discretize(z_next),
                r,
                True,
                {"mu": self.mu, "meltdown": False, "t": self.t},
            )

        z_next = self._sample_z(self.mu)
        return (
            self.discretize(z_next),
            r,
            False,
            {"mu": self.mu, "meltdown": False, "t": self.t},
        )

    # -- introspection -----------------------------------------------------
    def current_mu(self) -> float:
        return float(self.mu)

    def __repr__(self) -> str:  # pragma: no cover
        sp = self.spec
        return (
            f"<ReactorEnv k={sp.k} sigma={sp.sigma} bins={sp.n_bins} T={sp.T}>"
        )
