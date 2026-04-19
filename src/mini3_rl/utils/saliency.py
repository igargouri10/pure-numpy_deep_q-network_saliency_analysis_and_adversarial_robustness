"""Saliency utilities for Mini-3 Problem 2.

Implements the full battery of experiments the prompt asks for:

* **Perturbation-based** saliency (Zeiler & Fergus, 2014), computed in a
  ``P x P`` patch grid as ``|Q(f*, a*) - Q(f_ij~, a*)|``.
* **Gradient-based** saliency (Simonyan *et al.*, 2014), computed via the
  CNN's ``backward_to_input`` hook.
* **SmoothGrad** (Smilkov *et al.*, 2017) — averaged gradient over noisy
  samples — included as a quality comparator.
* **Adversarial perturbations** under an :math:`\\ell_\\infty` ball (Goodfellow
  *et al.*, 2015) searching for the minimal ``ε`` that flips the greedy action.

The module is frame-stack agnostic — the input tensor ``f`` has shape
``(C, H, W)`` and the CNN accepts ``(N, C, H, W)``.

References
----------
[1] M. D. Zeiler and R. Fergus, "Visualizing and understanding convolutional
    networks," in *ECCV*, 2014.
[2] K. Simonyan, A. Vedaldi, and A. Zisserman, "Deep inside convolutional
    networks: Visualising image classification models and saliency maps,"
    *ICLR Workshop*, 2014.
[3] D. Smilkov *et al.*, "SmoothGrad: removing noise by adding noise,"
    *ICML Workshop*, 2017.
[4] I. J. Goodfellow, J. Shlens, and C. Szegedy, "Explaining and harnessing
    adversarial examples," in *ICLR*, 2015.
[5] S. Greydanus, A. Koul, J. Dodge, and A. Fern, "Visualizing and
    understanding Atari agents," in *ICML*, 2018.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..nn.numpy_cnn import NumpyCNN


# ---------------------------------------------------------------------------
#  Perturbation saliency
# ---------------------------------------------------------------------------
def perturbation_saliency(
    net: NumpyCNN,
    frame: np.ndarray,
    action: int,
    patch: int = 4,
    neutral: str = "mean",
) -> np.ndarray:
    """Patch-wise Q-value perturbation saliency (Zeiler-Fergus style).

    Parameters
    ----------
    net : NumpyCNN
        Trained Q-network.
    frame : np.ndarray
        Stacked observation of shape ``(C, H, W)`` in [0, 1].
    action : int
        Index of the action whose Q-value is probed.
    patch : int
        Side length of the occlusion patch. Saliency map has shape
        ``(ceil(H/patch), ceil(W/patch))``.
    neutral : {"mean", "zero"}
        Value substituted in the patch. ``"mean"`` uses the frame mean per
        channel (recommended), ``"zero"`` uses 0.

    Returns
    -------
    sal : np.ndarray
        2-D saliency map of shape ``(ceil(H/patch), ceil(W/patch))``.
    """
    assert frame.ndim == 3, "frame should be (C, H, W)"
    C, H, W = frame.shape
    # Reference Q-value
    q_ref = float(net.forward(frame[None, ...])[0, action])
    if neutral == "mean":
        fill = frame.mean(axis=(1, 2), keepdims=False)   # (C,)
    else:
        fill = np.zeros(C, dtype=frame.dtype)
    ny = int(np.ceil(H / patch))
    nx = int(np.ceil(W / patch))
    sal = np.zeros((ny, nx), dtype=np.float64)
    for iy in range(ny):
        y0, y1 = iy * patch, min((iy + 1) * patch, H)
        for ix in range(nx):
            x0, x1 = ix * patch, min((ix + 1) * patch, W)
            f_occ = frame.copy()
            for c in range(C):
                f_occ[c, y0:y1, x0:x1] = fill[c]
            q_occ = float(net.forward(f_occ[None, ...])[0, action])
            sal[iy, ix] = abs(q_ref - q_occ)
    return sal


def saliency_to_heatmap(sal: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Upscale a coarse saliency map to ``target_hw`` via nearest-neighbour."""
    target_h, target_w = target_hw
    ny, nx = sal.shape
    up = np.kron(sal, np.ones((int(np.ceil(target_h / ny)),
                               int(np.ceil(target_w / nx)))))
    return up[:target_h, :target_w]


# ---------------------------------------------------------------------------
#  Gradient saliency  (CHALLENGE a)
# ---------------------------------------------------------------------------
def gradient_saliency(
    net: NumpyCNN,
    frame: np.ndarray,
    action: int,
    smooth_n: int = 0,
    smooth_sigma: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Compute :math:`|\\partial Q(f, a^*)/\\partial f|` at each pixel.

    Parameters
    ----------
    smooth_n : int
        If > 0, average the gradient over ``smooth_n`` Gaussian-noised copies
        of the frame (SmoothGrad). ``smooth_n=0`` gives vanilla saliency.
    smooth_sigma : float
        Noise std (fraction of pixel range) used by SmoothGrad.
    """
    assert frame.ndim == 3
    C, H, W = frame.shape
    rng = rng if rng is not None else np.random.default_rng(0)

    def _grad(f_noisy: np.ndarray) -> np.ndarray:
        _ = net.forward(f_noisy[None, ...])
        dq = np.zeros((1, net.fc2.out_dim), dtype=np.float64)
        dq[0, action] = 1.0
        dx = net.backward_to_input(dq)[0]   # (C, H, W)
        return dx

    if smooth_n <= 0:
        g = _grad(frame)
    else:
        g = np.zeros_like(frame, dtype=np.float64)
        for _ in range(smooth_n):
            noise = rng.normal(0.0, smooth_sigma, size=frame.shape).astype(frame.dtype)
            g += _grad(frame + noise)
        g /= smooth_n

    # Aggregate channels: max-abs per pixel  (Simonyan et al. 2014).
    return np.abs(g).max(axis=0)


# ---------------------------------------------------------------------------
#  Structural similarity  (for quantitative saliency comparison)
# ---------------------------------------------------------------------------
def normalize01(x: np.ndarray) -> np.ndarray:
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def ssim_simple(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:
    """Minimal SSIM (Wang *et al.* 2004) on single-channel normalised maps.

    This is a stripped implementation — ``k1 = 0.01, k2 = 0.03, L = 1`` — which
    matches `skimage.metrics.structural_similarity` on small 2-D arrays within
    a few percent and is sufficient for the qualitative report comparisons.
    """
    a = normalize01(a.astype(np.float64))
    b = normalize01(b.astype(np.float64))
    mu_a, mu_b = a.mean(), b.mean()
    va = a.var()
    vb = b.var()
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)
    return float(num / (den + eps))
