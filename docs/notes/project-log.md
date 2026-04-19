# Project Log — Mini-3

## 2026-04-17 — Repo scaffold
Reused the Mini-2 cookiecutter layout. Created `src/mini3_rl/` with
sub-packages for `agents/`, `problems/`, `utils/`, `nn/`, and
`experiments/`. Configured `requirements.txt` with NumPy and matplotlib
only (no PyTorch).

## 2026-04-17 — Problem 1 environment
Implemented `ReactorEnv` in `problems/reactor.py`. Verified that:
* drift `d(μ)` is exactly $\delta \cdot \mathbb{1}[\mu \ge \mu_{\mathrm{hot}}]$,
* meltdown fires deterministically when the clipped reactivity hits
  $\mu_{\max}$,
* observations are discretised via `np.digitize` on the extended
  interval `[-2, 12]`.

## 2026-04-17 — Tabular trio
Wrote `agents/tabular.py` containing `QLearningAgent`, `SARSAAgent`,
`ExpectedSarsaAgent`, and `SarsaLambdaAgent` (replacing traces). All
share a common `_TabularBase` for $\varepsilon$-greedy action selection.

## 2026-04-17 — CHALLENGE a/b/c
* **a**: `linear_rbf.py` — semi-gradient Q-learning over Gaussian RBF
  features. Confirmed that $\phi(z)$ + bias integrates cleanly with the
  existing agent interface.
* **b**: `tracking.py` — decaying-$\alpha$ and sliding-window-Q.
* **c**: `actor_critic.py` — Gaussian policy head, linear critic; the
  environment still expects discrete actions, so we round-to-nearest
  before stepping.

## 2026-04-18 — Pure-NumPy CNN
Wrote `nn/numpy_cnn.py`. Key design decisions:
* `im2col` / `col2im` helpers for fast convolutions (Chellapilla *et al.*,
  2006). Tested with a finite-difference gradient check at 1e-12 relative
  error.
* Exposed `backward_to_input` so that both saliency and the PGD attack
  can reuse the same autodiff path.
* Adam optimiser as a free-standing `AdamState` class to minimise shared
  mutable state.

## 2026-04-18 — DQN agent
Following Mnih *et al.* 2015 verbatim for the control-flow pieces
(target sync, Huber loss, Double-DQN target), with replay buffer
borrowed directly from Mini-2. Initial profile on 84 × 84 frames gave
fwd + bwd = 215 ms per training step, making the 400-episode budget
infeasible. See `technical-challenges.md` for the fix.

## 2026-04-18 — Saliency and adversarial
Three clean modules in `utils/`:
* `saliency.py` — perturbation, gradient, SmoothGrad, and SSIM.
* `adversarial.py` — PGD on the margin, with an ε-sweep helper.
Used the same pivotal-frame extractor for both games.

## 2026-04-18 — End-to-end experiments
`run_all.py` ties everything together. Produced all 12 PDF figures and
wrote `data/results.json`. Key numerical results:
* Catch greedy eval = **20.00 ± 0.00** (human baseline = 6).
* SSIM(perturbation, gradient saliency) = **0.654**.
* Adversarial: ε = 0.05 suffices to flip the greedy Catch action.

## 2026-04-18 — LaTeX report
Wrote `docs/report/report.tex` (15 pp.) with a full bibliography
(`references.bib`, 28 entries). Compiled clean with `pdflatex +
bibtex + 2× pdflatex`; zero unresolved references or citations.
