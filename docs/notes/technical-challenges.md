# Technical Challenges

A running account of non-obvious problems encountered during the
Mini-3 build, and how each was resolved.

## 1. POMDP aliasing in the reactor task
The 21-bin discretised observation is a strict many-to-one projection
of the latent $\mu_t$, so two different latent states can share the
same bin. Tabular $Q$-learning treats this bin as fully Markov and
therefore converges to a projected fixed point
(Kaelbling–Littman–Cassandra 1998). We quantified the bias
empirically by comparing $\sigma=0.3$ vs.\ $\sigma=0.8$ runs (the noisy
case is closer to a true POMDP): SARSA($\lambda$) retains the best
mean return because its on-policy target averages over the noisy
observations, while $Q$-learning's greedy bootstrap is more biased.

## 2. Non-stationarity / drift term
The drift $d(\mu) = \delta \cdot \mathbb{1}[\mu\ge \mu_{\mathrm{hot}}]$
activates only in hot states and breaks contractivity of the
Bellman operator. We confirmed that:
* a constant step size ($\alpha=0.15$) under-reacts to the drift,
* a decaying step size ($\alpha_0/(1+t/\tau)$) gives Robbins–Monro
  consistency while tracking well for moderate $\tau$,
* the sliding-window mean of TD targets tracks even faster but at the
  cost of $O(|S||A|W)$ extra memory.

## 3. Gradient check of the NumPy CNN
Implementing im2col / col2im correctly is error-prone; we stress-tested
the `forward` / `backward` loop against finite differences on a
random 4 × 48 × 48 input. Max relative error = 3.1 × 10⁻¹². The
convolution indexing bug that caused an initial 0.3 discrepancy turned
out to be an off-by-one in the backward-pass row indexing — fixed by
replacing `np.repeat` with `np.broadcast_to` in `col2im`.

## 4. DQN wall-time at 84 × 48
Profiling revealed that one training step at 84 × 84 cost 215 ms
(47 ms forward + 169 ms backward), making 400 episodes infeasible. We
reduced the input resolution to 48 × 48 and shrank the conv kernels
from 8 × 8 / 4 × 4 (stride 4 / stride 2) to 4 × 4 / 3 × 3 (stride 2 /
stride 2). Post-fix: 26 + 79 ms = 105 ms per training step. This is
documented as a **principled deviation** because:
1. The mini-Atari scenes render natively at 12 × 12 (Catch) and
   12 × 16 (Pong-Lite), so 48 × 48 preserves every task-relevant
   pixel.
2. The smaller CNN has the same inductive bias (two convolutions,
   one hidden dense layer) as the Nature-DQN backbone.

## 5. ReplayBuffer API mismatch
The shared `ReplayBuffer` uses keys `state` / `next_state` (not
`obs` / `next_obs`) and does **not** accept an `rng` argument in
`sample()`. After porting, we also discovered that the 48 × 48
switch broke a `state_shape=(4, 84, 84)` assertion; replacing with
`state_shape=None` lets the buffer infer the shape from the first
push.

## 6. `train_every` guard
`learn_step` was called every environment step but we wanted to train
every 4 steps for Mini-Atari. Added a `if self.cfg.train_every > 1 and
(self.step_count % self.cfg.train_every) != 0: return None` at the top
of `learn_step`.

## 7. Pong-Lite does not yet beat the human baseline
At the 200-episode budget, the agent averages $-1.0$ on Pong-Lite.
This is acknowledged as a limitation: a longer run, prioritised replay,
or a dueling head are likely remedies, but Pong-Lite still serves its
purpose in the saliency section (CHALLENGE b) as a qualitative
second-game comparison.

## 8. LaTeX build — missing `IEEEtranN.bst`
The TeX Live packaging on this machine ships `IEEEtranM.bst` (multi-cite
variant) but not the standard `IEEEtran.bst` or `IEEEtranN.bst`. We
fell back to `unsrtnat.bst`, which produces IEEE-style numbered
citations sorted by first appearance. If building against a full
TeX Live install with `IEEEtran` you may re-enable `\bibliographystyle{IEEEtran}`
(or `IEEEtranN`) verbatim.

## 9. The algorithm{pseudo}code package is not universally available
Initial drafts of the report used `\usepackage{algorithm}` and
`algpseudocode`; both were missing on the build machine. Since our
report presents algorithms prose-first (equations plus plain
paragraphs), we dropped both imports without loss of content.

---

## V3 additions: Bayesian HPO and the particle filter

### N+1. Particle-filter likelihood collapse

**Problem.** With the cold-start prior $\mathcal{N}(1.0, 0.2)$ and a
later observation far from any particle (e.g., the thermal-feedback
trajectory pushes $\mu$ above the support of the current particle
cloud), all particle weights underflow to ~0 and posterior estimates
become NaN.

**Fix.** `belief/particle_filter.py` does two things: (a) numerically
stabilise the log-likelihood by subtracting its max before exponentiating,
and (b) detect terminal collapse ($\sum w < 10^{-12}$) and re-sample the
entire particle cloud from $\mathcal{N}(z, \sigma)$ clipped to
$[\mu_{\min}, \mu_{\max}]$. Tested in `tests/test_v3.py::test_pf_handles_likelihood_collapse`.

### N+2. Belief filter helps at high noise, hurts at low noise

**Problem.** At the V2 default $\sigma = 0.5$, the belief-conditioned
agent under-performs the observation-conditioned baseline by ~20 reward
units (mean over 3 seeds, 300 episodes). Initial expectation was that
explicit Bayes filtering should monotonically help.

**Cause.** At low noise the discretised raw observation is already a
near-sufficient statistic of $\mu_t$ (one bin width $\approx \sigma$,
so the bin index nails the true bin). Re-binning the posterior mean
introduces an extra discretisation step plus PF estimation variance
without adding signal.

**Fix.** Honest negative result documented; the report Section V3
shows that at $\sigma = 1.5$ the PF-conditioned agent wins on every
seed (+12 % return, $-17$ % meltdowns). The two-tier finding is the
key V3 take-away.

### N+3. Tabular state must use the SAME bin edges as the env

**Problem.** Initial draft of `BeliefConditionedAgent` used its own
linspace edges, producing a mismatch with `ReactorEnv.discretize`.
The Q-table effectively saw a permuted state space.

**Fix.** Both `_disc_mu` (in the belief agent) and `env.discretize`
now share `spec.bin_edges()`. Verified by inspecting the BO log: a
config that should converge fast does converge fast.

### N+4. GP Cholesky and EI degeneracies (ported from Mini-1/Mini-2)

Same two issues seen in Mini-1 and Mini-2: (a) GP Cholesky failure
at small $n$, fixed by an incremental-jitter retry loop in
`hpo/gp.py`, and (b) EI returning NaN at $\sigma \to 0$, fixed by a
`sigma < 1e-9` zero-out in `hpo/optimizer.py`. See Mini-1
`docs/technical-challenges.md` for the original write-up.
