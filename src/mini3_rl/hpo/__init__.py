r"""Bayesian hyperparameter optimization for mini3_rl (V3).

GP + Expected-Improvement BO loop applied to the tabular Q-learning
agent on the partially-observed reactor environment (Problem 1).

Submodules
----------
``space``         Search-space primitives (uniform / log-uniform / int).
``gp``            Pure-NumPy GP regression with the RBF kernel.
``optimizer``     The BO loop with Expected-Improvement acquisition.
``objectives``    Wrappers that turn a TabularAgent training run into a
                  scalar BO objective on the reactor.

References
----------
* J. Mockus, Bayesian Approach to Global Optimization, Kluwer, 1989.
* J. Snoek, H. Larochelle, R. P. Adams, "Practical Bayesian
  Optimization of Machine Learning Algorithms," NeurIPS, 2012.
* P. I. Frazier, "A Tutorial on Bayesian Optimization," arXiv:1807.02811.
* C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for
  Machine Learning, MIT Press, 2006.
"""

from .space import SearchSpace, UniformParam, LogUniformParam, IntParam
from .gp import GaussianProcess, rbf_kernel
from .optimizer import BayesianOptimizer, BOTrial, expected_improvement
from .objectives import QLearningReactorObjective

__all__ = [
    "SearchSpace",
    "UniformParam",
    "LogUniformParam",
    "IntParam",
    "GaussianProcess",
    "rbf_kernel",
    "BayesianOptimizer",
    "BOTrial",
    "expected_improvement",
    "QLearningReactorObjective",
]
