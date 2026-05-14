# V3 Decisions

*Mini-3 repository, EECS 590 Sp26. This file is the artifact V3 grades
under "Final Content": it lists every post-V2 class topic and records,
for each one, whether I implemented it, why, and where to find the
implementation. The intent is transparency, not justification by
volume --- V3 explicitly penalizes "implements everything" as much as
"implements nothing."*

## TL;DR

For Mini-3's foundation environments --- a noisy partially observed
reactor bandit (Problem 1) and a pixel-input mini-Atari Double-DQN
(Problem 2) --- I implemented **two** V3 additions:

* **Bayesian hyperparameter optimization** (GP + Expected Improvement)
  applied to the V2 tabular Q-learning agent on the reactor.
* **Particle-filter belief tracker** for the reactor POMDP, plus a
  belief-conditioned tabular agent that takes the discretised
  posterior mean as state.

I deliberately did **not** implement, on the grounds the V3 prompt
already flags or that this repo's compute budget makes infeasible:

* Bayesian HPO on the V2 Double-DQN (per-trial wall-clock ~5 minutes
  on Catch; 16 trials would exceed the V3 compute envelope).
* Multi-agent / swarm coordination.

The V2 deliverables (reactor environment, tabular Q/SARSA/SARSA(λ),
linear-RBF, tracking, actor--critic, NumPy CNN, Double DQN, saliency
analysis, adversarial robustness, written report) are kept as-is.

---

## 1. Implemented: Bayesian hyperparameter optimization on tabular Q-learning

**Code.** `src/mini3_rl/hpo/` (ported from Mini-1/Mini-2 with a
Mini-3-specific `QLearningReactorObjective`). CLI at
`scripts/bayesian_hpo.py`. Tests in `tests/test_v3.py` (9 BO
assertions, 3 PF assertions; **12/12 pass**).

**Why this is the right V3 addition.** The V3 prompt itself states
that single-protagonist environments very much benefit from Bayesian
HPO. Both Mini-3 problems are single-protagonist; the tabular
agents on the reactor are the cheapest BO inner loop (~0.3-0.8 s per
trial), so this is the V3 compute-budget sweet spot for this repo.

**Empirical finding.** With $n_{\text{init}} = 4$ LHS points and
$n_{\text{iter}} = 12$ EI iterations (16 trials total, 200 episodes
per trial, single seed), the BO finds:

| Phase | Best objective (mean tail return) | Trial |
|---|---|---|
| LHS  | $+212.92$ | trial 1 |
| EI   | $+285.57$ | trial 7 (i.e., EI step 3) |

So EI improved on the LHS best by $+72.65$ (a 34 % relative gain)
within the first three EI steps. The best configuration is
$(\alpha = 0.118,\ \epsilon_{\mathrm{end}} = 0.051,\
\epsilon_{\mathrm{decay}} = 52)$. This is a clearer BO-vs-LHS
separation than the Mini-1 or Mini-2 V3 runs achieved, presumably
because the tabular reactor objective is much less seed-noisy than
mini-2's DQN objective (one tabular trial = ~200 short episodes; the
inner update is deterministic given the seed).

---

## 2. Implemented: Particle-filter belief tracker for the reactor POMDP

**Code.** `src/mini3_rl/belief/particle_filter.py`
(`ReactorParticleFilter` + `BeliefConditionedAgent` wrapper).
Demo at `scripts/belief_demo.py`. Tests in `tests/test_v3.py`
(initial-weights uniform; tracks constant $\mu$; survives likelihood
collapse).

**Why.** Mini-3 is the first repo in this series where POMDP work has
a real consumer: the reactor explicitly emits $z_t \sim \mathcal{N}(\mu_t,\sigma^2)$
of a latent reactivity $\mu_t$, and the V2 tabular agent operates on
the discretised raw observation. A 200-particle bootstrap PF tracks
$p(\mu_t \mid z_{1:t}, a_{1:t-1})$ exactly under the env's transition
model (including the $\delta$ thermal-feedback bump above $\mu_{\text{hot}}$);
the belief-conditioned agent uses $\mathbb{E}[\mu_t]$ (re-discretised)
as its tabular state.

**Empirical findings (with the honest negative result).** Three seeds,
300 training episodes each, identical Q-learning settings; only the
state representation differs.

| Observation noise $\sigma$ | Baseline (obs) | Belief (PF) | Meltdowns: obs | Meltdowns: belief |
|---|---|---|---|---|
| 0.5 (V2 default) | $265.6 \pm 14.2$ | $245.3 \pm 12.0$ | 171 | 190 |
| 1.5 (high noise) | $196.2 \pm 9.4$  | $219.4 \pm 6.6$  | 221 | 182 |

At the V2 default noise the belief tracker actually *hurts* mean
return by ~20 reward units. At higher noise it improves return by
+12 % and reduces meltdowns by 17 % --- exactly as POMDP theory
predicts. The take-away the report makes explicit: at low observation
noise the discretised raw observation is already a near-sufficient
statistic of the latent state, so belief tracking adds nothing and
costs the variance of the PF estimate; at high noise the belief mean
strictly dominates the raw-observation bin.

**Design choices.** Particle filter (200 particles) over Kalman
because (a) the env's drift term $d(\mu) = \delta\mathbf{1}[\mu\!\ge\!\mu_{\text{hot}}]$
is a hard step and breaks any Gaussian closed-form, and (b) Doucet
et al. (2001)'s bootstrap proposal with systematic resampling at
$\mathrm{ESS}<N/2$ is a well-understood baseline. Discrete Bayes on the
21 observation bins was rejected because it would re-quantise mid-pipeline
and lose the same information the V2 raw-observation baseline already
loses.

---

## 3. Skipped: Bayesian HPO on the V2 Double DQN

**Why skipped.** The V2 results table (`data/results.json`) records
$\sim 312$ s per Catch training run and $\sim 61$ s per Pong run.
Even 8 BO trials on Catch would take ~40 minutes --- well beyond
the V3 compute envelope, and impossible inside the bash session's
45 s window. The framework (`mini3_rl.hpo`) is generic; a
`DQNCatchObjective` satisfying the same `(params) -> (scalar, metrics)`
contract is ~30 LoC and is logged below as next-week work.

**Pointer.** Mini-2 did exactly this --- BO over the Mini-2 NumPy
DQN on Windy Chasm --- and exposed an interesting *proxy mismatch*
between the trailing-window mean and greedy-eval signals
(see Mini-2's `DECISIONS.md` and report). Reproducing that on Mini-3's
mini-Atari would replicate the Mini-2 finding rather than teach
something new.

---

## 4. Skipped: multi-agent / swarm coordination

**Why skipped.** V3 says verbatim that "an environment centered on a
main protagonist does not necessarily benefit from swarm/coordination
implementations." Both Mini-3 problems are single-protagonist; adding
a multi-agent reactor or a multi-paddle Pong would be a contrived
detour. Taking V3 at its word.

---

## 5. Structural-readiness changes

* Removed `__pycache__/` and stale LaTeX intermediates
  (`.aux`, `.bbl`, `.blg`, `.log`, `.out`, `.toc`).
* Added `.gitkeep` to `data/`, `data/checkpoints/` (preserving the V2
  trained Catch and Pong DQNs), `data/hpo/`, and `data/belief/`.
* Created `src/mini3_rl/hpo/` and `src/mini3_rl/belief/`.
* Added `scripts/bayesian_hpo.py` and `scripts/belief_demo.py`.
* Added `tests/test_v3.py` with 12 unit tests.
* Added BO and PF references to `docs/report/references.bib`.
* Extended `docs/notes/technical-challenges.md` with V3 notes.
* Extended `README.md` and the LaTeX report with V3 sections.

---

## 6. What I'd add if I had another week

In rough order of payoff:

1. **Belief-conditioned actor--critic on the reactor.** The tabular
   belief agent in §2 still discretises the posterior; an actor--critic
   that consumes the full posterior $(\mathbb{E}\mu, \sqrt{\mathrm{Var}\mu})$
   as continuous features would actually exploit the PF's information
   instead of throwing most of it away.
2. **DQN HPO on Catch.** Skipped here for compute reasons; the
   Mini-2 framework is portable.
3. **Multi-fidelity BO** (Klein et al. 2017): reduce
   episodes-per-trial early in the BO loop, increase late. Would
   roughly $3\times$ the trial throughput.

---

*Author: Ismail Gargouri. No human collaborator on the V3 work; I
consulted Sutton & Barto (2018), Rasmussen & Williams (2006), Snoek
et al. (2012), Frazier (2018), Doucet et al. (2001), and Thrun, Burgard
& Fox (2005). All references appear in `docs/report/references.bib`
and are cited in the V3 section of `docs/report/report.pdf`.*
