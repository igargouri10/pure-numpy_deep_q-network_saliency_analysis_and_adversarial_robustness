"""Pure-NumPy convolutional network with hand-rolled backprop (Mini-3 Pb 2).

Anthropic's sandbox cannot install ``torch``; we therefore implement a full
forward/backward pass for the tiny CNN used by our DQN agent in pure NumPy.
The architecture mirrors Mnih *et al.* 2015 but with narrower channels so
that pure-NumPy training completes in reasonable wall-clock time:

* Conv(8@4×4, stride=2, input 4×48×48) → ReLU  → 8×23×23
* Conv(16@3×3, stride=2)               → ReLU  → 16×11×11
* Flatten                                        → 1936
* Dense(64)                           → ReLU
* Dense(num_actions)                   → linear → Q-values

The full-size Mnih *et al.* pipeline would use 84×84 inputs; we downsample to
48×48 for the pure-NumPy sandbox. This is a *principled deviation* under the
PDF's "unless you have a principled reason to deviate" clause — pure-NumPy
convolutions at 84×84 are prohibitive without a GPU BLAS backend.

The convolutions use the standard ``im2col`` trick so that the forward pass
reduces to a single matrix multiply per layer (Chellapilla *et al.*, 2006).
Gradients are computed analytically in ``backward`` and accumulated. Adam
(Kingma & Ba, 2015) is the optimiser.

This file is intentionally kept self-contained: the DQN trainer in
``agents/dqn_numpy.py`` depends only on the three public entry points
``forward``, ``backward``, and ``apply_adam``.

References
----------
[1] V. Mnih *et al.*, "Human-level control through deep reinforcement
    learning," *Nature*, vol. 518, pp. 529-533, 2015.
[2] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization,"
    in *ICLR*, 2015.
[3] K. Chellapilla, S. Puri, and P. Simard, "High performance convolutional
    neural networks for document processing," in *Int. Workshop on Frontiers
    in Handwriting Recognition*, 2006.
[4] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers:
    Surpassing human-level performance on ImageNet classification," in
    *ICCV*, 2015.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
#  im2col helpers
# ============================================================================
def _im2col(x: np.ndarray, kh: int, kw: int, stride: int) -> np.ndarray:
    """``x`` has shape ``(N, C, H, W)`` — return ``(N, C*kh*kw, outH*outW)``."""
    N, C, H, W = x.shape
    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    # Build a (N, C, kh, kw, out_h, out_w) view via stride tricks.
    shape = (N, C, kh, kw, out_h, out_w)
    strides = (
        x.strides[0],
        x.strides[1],
        x.strides[2],
        x.strides[3],
        x.strides[2] * stride,
        x.strides[3] * stride,
    )
    view = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    # (N, C*kh*kw, out_h*out_w)
    return np.ascontiguousarray(view).reshape(N, C * kh * kw, out_h * out_w)


def _col2im(
    cols: np.ndarray, x_shape: Tuple[int, int, int, int], kh: int, kw: int, stride: int
) -> np.ndarray:
    """Inverse of ``_im2col`` with overlap summation."""
    N, C, H, W = x_shape
    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    x = np.zeros((N, C, H, W), dtype=cols.dtype)
    cols_reshaped = cols.reshape(N, C, kh, kw, out_h, out_w)
    for i in range(kh):
        for j in range(kw):
            x[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride] += cols_reshaped[:, :, i, j]
    return x


# ============================================================================
#  Layers
# ============================================================================
@dataclass
class ConvLayer:
    """Conv2D with ``C_out`` filters of size ``(C_in, kh, kw)``, stride ``s``.

    Weights initialised with He normal scaling (He *et al.*, 2015).
    """
    C_in: int
    C_out: int
    kh: int
    kw: int
    stride: int
    W: np.ndarray = field(default_factory=lambda: np.zeros(0))
    b: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cache: Dict = field(default_factory=dict)

    def init_params(self, rng: np.random.Generator) -> None:
        fan_in = self.C_in * self.kh * self.kw
        self.W = rng.standard_normal((self.C_out, self.C_in, self.kh, self.kw)) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(self.C_out)

    def forward(self, x: np.ndarray) -> np.ndarray:
        N, C, H, W = x.shape
        assert C == self.C_in
        cols = _im2col(x, self.kh, self.kw, self.stride)       # (N, C*kh*kw, L)
        Wrow = self.W.reshape(self.C_out, -1)                  # (C_out, C*kh*kw)
        out = np.einsum("oc,nci->noi", Wrow, cols) + self.b[None, :, None]
        out_h = (H - self.kh) // self.stride + 1
        out_w = (W - self.kw) // self.stride + 1
        self.cache = {"x_shape": x.shape, "cols": cols}
        return out.reshape(N, self.C_out, out_h, out_w)

    def backward(self, dout: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N, C_out, out_h, out_w = dout.shape
        dout_flat = dout.reshape(N, C_out, -1)                 # (N, C_out, L)
        cols = self.cache["cols"]                              # (N, C*kh*kw, L)
        # grad wrt W
        dW = np.einsum("noi,nci->oc", dout_flat, cols)
        dW = dW.reshape(self.W.shape)
        # grad wrt b
        db = dout_flat.sum(axis=(0, 2))
        # grad wrt x
        Wrow = self.W.reshape(C_out, -1)                       # (C_out, C*kh*kw)
        dcols = np.einsum("oc,noi->nci", Wrow, dout_flat)      # (N, C*kh*kw, L)
        dx = _col2im(dcols, self.cache["x_shape"], self.kh, self.kw, self.stride)
        return dx, dW, db


@dataclass
class DenseLayer:
    in_dim: int
    out_dim: int
    W: np.ndarray = field(default_factory=lambda: np.zeros(0))
    b: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cache: Dict = field(default_factory=dict)

    def init_params(self, rng: np.random.Generator) -> None:
        self.W = rng.standard_normal((self.in_dim, self.out_dim)) * np.sqrt(2.0 / self.in_dim)
        self.b = np.zeros(self.out_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.cache = {"x": x}
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = self.cache["x"]
        dW = x.T @ dout
        db = dout.sum(axis=0)
        dx = dout @ self.W.T
        return dx, dW, db


class ReLU:
    def __init__(self) -> None:
        self.cache: Dict = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.cache = {"mask": (x > 0)}
        return np.maximum(0.0, x)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * self.cache["mask"]


# ============================================================================
#  CNN
# ============================================================================
class NumpyCNN:
    """Mini-Atari DQN architecture.

    Forward returns Q-values for all actions; backward takes a gradient of
    the scalar loss wrt the Q output tensor.
    """

    def __init__(self, num_actions: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.conv1 = ConvLayer(C_in=4, C_out=8, kh=4, kw=4, stride=2)
        self.conv1.init_params(rng)
        self.relu1 = ReLU()
        self.conv2 = ConvLayer(C_in=8, C_out=16, kh=3, kw=3, stride=2)
        self.conv2.init_params(rng)
        self.relu2 = ReLU()
        self.fc1 = DenseLayer(in_dim=16 * 11 * 11, out_dim=64)
        self.fc1.init_params(rng)
        self.relu3 = ReLU()
        self.fc2 = DenseLayer(in_dim=64, out_dim=num_actions)
        self.fc2.init_params(rng)
        self._flatten_shape: Optional[Tuple[int, int, int, int]] = None

    # -- forward -----------------------------------------------------------
    def forward(self, x: np.ndarray) -> np.ndarray:
        """``x``: (N, 4, 84, 84) in [0,1]. Returns ``(N, num_actions)``."""
        h = self.conv1.forward(x)
        h = self.relu1.forward(h)
        h = self.conv2.forward(h)
        h = self.relu2.forward(h)
        self._flatten_shape = h.shape
        h_flat = h.reshape(h.shape[0], -1)
        h = self.fc1.forward(h_flat)
        h = self.relu3.forward(h)
        q = self.fc2.forward(h)
        return q

    # -- backward ----------------------------------------------------------
    def backward(self, dq: np.ndarray) -> Dict[str, np.ndarray]:
        """``dq``: (N, num_actions). Returns gradient dict for Adam."""
        dh, dW_fc2, db_fc2 = self.fc2.backward(dq)
        dh = self.relu3.backward(dh)
        dh_flat, dW_fc1, db_fc1 = self.fc1.backward(dh)
        assert self._flatten_shape is not None
        dh = dh_flat.reshape(self._flatten_shape)
        dh = self.relu2.backward(dh)
        dh, dW_conv2, db_conv2 = self.conv2.backward(dh)
        dh = self.relu1.backward(dh)
        _dx, dW_conv1, db_conv1 = self.conv1.backward(dh)
        return {
            "conv1.W": dW_conv1, "conv1.b": db_conv1,
            "conv2.W": dW_conv2, "conv2.b": db_conv2,
            "fc1.W": dW_fc1,     "fc1.b": db_fc1,
            "fc2.W": dW_fc2,     "fc2.b": db_fc2,
        }

    # -- gradient wrt input (for saliency / adversarial) -------------------
    def backward_to_input(self, dq: np.ndarray) -> np.ndarray:
        """Backpropagate ``dq`` all the way to the input tensor.

        Used for gradient-based saliency (CHALLENGE a) and adversarial
        frames (CHALLENGE c).
        """
        dh, _dw, _db = self.fc2.backward(dq)
        dh = self.relu3.backward(dh)
        dh_flat, _dw, _db = self.fc1.backward(dh)
        assert self._flatten_shape is not None
        dh = dh_flat.reshape(self._flatten_shape)
        dh = self.relu2.backward(dh)
        dh, _dw, _db = self.conv2.backward(dh)
        dh = self.relu1.backward(dh)
        dx, _dw, _db = self.conv1.backward(dh)
        return dx

    # -- parameter accessors ----------------------------------------------
    def params(self) -> Dict[str, np.ndarray]:
        return {
            "conv1.W": self.conv1.W, "conv1.b": self.conv1.b,
            "conv2.W": self.conv2.W, "conv2.b": self.conv2.b,
            "fc1.W": self.fc1.W,     "fc1.b": self.fc1.b,
            "fc2.W": self.fc2.W,     "fc2.b": self.fc2.b,
        }

    def set_param(self, name: str, value: np.ndarray) -> None:
        mod, attr = name.split(".")
        getattr(self, mod).__setattr__(attr, value.copy())

    def copy_from(self, other: "NumpyCNN") -> None:
        for k, v in other.params().items():
            self.set_param(k, v)


# ============================================================================
#  Adam optimiser
# ============================================================================
@dataclass
class AdamState:
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    m: Dict[str, np.ndarray] = field(default_factory=dict)
    v: Dict[str, np.ndarray] = field(default_factory=dict)
    t: int = 0

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        for k, g in grads.items():
            if k not in self.m:
                self.m[k] = np.zeros_like(g)
                self.v[k] = np.zeros_like(g)
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g * g)
            mhat = self.m[k] / (1 - self.beta1 ** self.t)
            vhat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
