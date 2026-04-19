"""Adversarial perturbations (Mini-3 Problem 2 CHALLENGE c).

Implements the projected-gradient attack asked for in the prompt: find the
smallest :math:`\\ell_\\infty` perturbation :math:`\\delta` such that

.. math::
    \\hat{Q}(f^* + \\delta, a^*) - \\max_{a \\neq a^*} \\hat{Q}(f^* + \\delta, a)

is minimised (ideally made negative, which flips the greedy action). We scan
over a grid of budgets :math:`\\varepsilon`, running a short PGD-style optimisation
at each budget, and return the minimal :math:`\\varepsilon` at which the attack
succeeds.

References
----------
[1] I. J. Goodfellow, J. Shlens, and C. Szegedy, "Explaining and harnessing
    adversarial examples," in *ICLR*, 2015.
[2] A. Madry *et al.*, "Towards deep learning models resistant to adversarial
    attacks," in *ICLR*, 2018.
[3] S. H. Huang *et al.*, "Adversarial attacks on neural network policies,"
    in *ICLR Workshop*, 2017.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..nn.numpy_cnn import NumpyCNN


@dataclass
class PGDResult:
    success: bool
    epsilon: float
    delta: np.ndarray
    q_original: np.ndarray
    q_adv: np.ndarray
    original_action: int
    adversarial_action: int


def pgd_attack(
    net: NumpyCNN,
    frame: np.ndarray,
    epsilon: float,
    steps: int = 20,
    step_size: Optional[float] = None,
    random_start: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> PGDResult:
    """PGD attack on a stacked frame ``(C, H, W)``.

    The loss *decreased* via gradient descent is
    :math:`\\hat{Q}(f+\\delta, a^*) - \\max_{a\\ne a^*}\\hat{Q}(f+\\delta, a)`;
    making this quantity small nudges the greedy action away from ``a*``.

    Projection: :math:`\\delta \\in [-\\varepsilon, +\\varepsilon]^{C\\times H\\times W}`
    and :math:`f + \\delta \\in [0, 1]`.
    """
    assert frame.ndim == 3
    rng = rng if rng is not None else np.random.default_rng(0)
    if step_size is None:
        step_size = max(epsilon / 4.0, 1e-4)

    q0 = net.forward(frame[None, ...])[0]
    a_star = int(np.argmax(q0))

    if random_start:
        delta = rng.uniform(-epsilon, epsilon, size=frame.shape).astype(frame.dtype)
    else:
        delta = np.zeros_like(frame)

    for _ in range(steps):
        f_adv = np.clip(frame + delta, 0.0, 1.0)
        q_adv = net.forward(f_adv[None, ...])[0]
        # If attack already succeeded early, stop.
        if int(np.argmax(q_adv)) != a_star:
            break
        # Gradient of margin = Q_a* - max_{a!=a*} Q_a
        q_masked = q_adv.copy()
        q_masked[a_star] = -np.inf
        a_runner = int(np.argmax(q_masked))
        dq = np.zeros((1, len(q_adv)), dtype=np.float64)
        dq[0, a_star] = 1.0        # decrease this
        dq[0, a_runner] = -1.0     # increase this
        g = net.backward_to_input(dq)[0]
        delta -= step_size * np.sign(g)
        # Project to ℓ∞ ball.
        delta = np.clip(delta, -epsilon, epsilon)
        # Ensure f_adv ∈ [0, 1].
        delta = np.clip(frame + delta, 0.0, 1.0) - frame

    f_adv = np.clip(frame + delta, 0.0, 1.0)
    q_adv = net.forward(f_adv[None, ...])[0]
    a_adv = int(np.argmax(q_adv))
    return PGDResult(
        success=(a_adv != a_star),
        epsilon=epsilon,
        delta=(f_adv - frame),
        q_original=q0,
        q_adv=q_adv,
        original_action=a_star,
        adversarial_action=a_adv,
    )


def minimal_epsilon(
    net: NumpyCNN,
    frame: np.ndarray,
    budgets: Optional[List[float]] = None,
    steps: int = 20,
    rng: Optional[np.random.Generator] = None,
) -> PGDResult:
    """Binary-search-like sweep over a grid of ε budgets.

    Returns the ``PGDResult`` at the *smallest* budget that succeeds in
    flipping the greedy action, or the largest budget in the list if none
    succeed.
    """
    if budgets is None:
        budgets = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    last: Optional[PGDResult] = None
    for eps in budgets:
        res = pgd_attack(net, frame, epsilon=eps, steps=steps, rng=rng)
        last = res
        if res.success:
            return res
    assert last is not None
    return last
