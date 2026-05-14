r"""Bayes belief-tracking utilities for the reactor POMDP (Mini-3 V3).

The reactor problem is a genuine POMDP: the agent sees a noisy
observation z_t ~ N(mu_t, sigma^2) of the latent reactivity mu_t,
discretised into n_bins for tabular RL. This subpackage implements a
particle filter for the posterior p(mu_t | z_{1:t}, a_{1:t}) and a
belief-conditioned tabular agent that uses the posterior mean (re-
discretised) as its state.

References
----------
* A. Doucet, N. de Freitas, and N. Gordon (eds.), Sequential Monte
  Carlo Methods in Practice, Springer, 2001.
* S. Thrun, W. Burgard, and D. Fox, Probabilistic Robotics, MIT
  Press, 2005, ch. 4.
* L. P. Kaelbling, M. L. Littman, and A. R. Cassandra, "Planning and
  Acting in Partially Observable Stochastic Domains," Artif. Intell.,
  1998.
"""

from .particle_filter import ReactorParticleFilter, BeliefConditionedAgent

__all__ = ["ReactorParticleFilter", "BeliefConditionedAgent"]
