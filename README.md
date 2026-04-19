# mini3\_rl — EECS 590 Mini-3 Reinforcement Learning Project

A self-contained NumPy implementation of the two problems in
EECS 590 Mini-3: a noisy, non-stationary reactor-control bandit
and a pure-NumPy deep Q-network for mini-Atari, with full saliency and
adversarial-robustness analysis.

## Contents at a glance

```
mini3_rl_repo/
├── data/
│   ├── checkpoints/       # dqn_catch.pkl, dqn_pong.pkl (trained weights)
│   └── results.json       # end-of-run numerical summary used in the report
├── docs/
│   ├── notes/             # project-log.md, technical-challenges.md
│   └── report/
│       ├── figures/       # all 12 PDF figures referenced by the report
│       ├── references.bib # IEEE-style bibliography
│       ├── report.tex     # LaTeX source
│       └── report.pdf     # compiled report (15 pages)
├── scripts/               # thin command-line wrappers
├── src/mini3_rl/          # library code
│   ├── agents/            # tabular.py, linear_rbf.py, tracking.py,
│   │                        actor_critic.py, dqn_numpy.py
│   ├── buffers/           # uniform replay buffer (shared with Mini-2)
│   ├── mdp/               # generic MDP / value-iteration utilities
│   ├── nn/                # numpy_cnn.py (im2col, Adam, backward_to_input)
│   ├── problems/          # reactor.py, mini_atari.py (Catch + Pong-Lite)
│   ├── utils/             # saliency.py, adversarial.py
│   └── experiments/       # run_all.py — the end-to-end driver
└── tests/                 # smoke tests
```

## One-line reproduction

```
pip install -r requirements.txt
pip install -e .
python -m mini3_rl.experiments.run_all      # ~10 min on a laptop CPU
cd docs/report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

`run_all.py` writes every figure used in the report and the numerical
results file `data/results.json`. The LaTeX build produces the
final 15-page PDF.

## Deep RL algorithm choice (V2 requirement)

For Problem 2 we implement **Double DQN** (van Hasselt *et al.*, 2016)
with uniform experience replay (Lin, 1992) and a Huber loss. The choice
is appropriate for a **discrete-action, single-agent, pixel-input**
environment because:

1. **Off-policy efficiency**: the replay buffer allows us to learn from
   every transition multiple times, which is essential with pure-NumPy
   training speeds.
2. **Stable bootstrap**: a target network + Huber loss + Double-DQN
   action selection all help mitigate the deadly-triad instability
   described in Sutton & Barto, §11.
3. **Compatibility with saliency and adversarial tools**: a single
   deterministic $Q$-head makes perturbation / gradient saliency and PGD
   attacks straightforward.

## Principled deviations from canonical DQN

* **Input resolution**: 48 × 48 instead of 84 × 84. Mini-Atari scenes
  render natively into 12 × 12 to 12 × 16 grids, so subsampling beyond
  48 × 48 would discard no task-relevant information. This keeps the
  NumPy forward-and-back under 110 ms per batch.
* **Convolutional stack**: `Conv(8, 4×4, s=2) → Conv(16, 3×3, s=2) →
  Dense(64)`. A smaller variant of the Nature-DQN backbone, appropriate
  to the reduced input resolution.
* **Train-every**: every 4 environment steps, to keep gradient work
  bounded during long episodes on a single CPU.

Every deviation follows the PDF's explicit "unless you have a principled
reason to deviate" clause and is described in
`docs/notes/technical-challenges.md`.

## Reproducing specific figures

| Figure                                | Script entry point                    |
|---------------------------------------|---------------------------------------|
| `p1_learning_curves.pdf`              | `run_problem1` → learning-curves block |
| `p1_meltdown_rate.pdf`                | `run_problem1` → meltdown block        |
| `p1_qheatmap.pdf`                     | `run_problem1` → Q-heatmap block       |
| `p1_rbf_vs_tabular.pdf`               | `run_problem1` → CHALLENGE a           |
| `p1_tracking.pdf`                     | `run_problem1` → CHALLENGE b           |
| `p1_actor_critic.pdf`                 | `run_problem1` → CHALLENGE c           |
| `p2_learning_curves.pdf`              | `run_problem2` → training              |
| `p2_perturbation_saliency.pdf`        | `run_problem2` → saliency              |
| `p2_saliency_across_actions.pdf`      | `run_problem2` → saliency              |
| `p2_gradient_vs_perturbation.pdf`     | `run_problem2` → CHALLENGE a           |
| `p2_pong_saliency.pdf`                | `run_problem2` → CHALLENGE b           |
| `p2_adversarial.pdf`                  | `run_problem2` → CHALLENGE c           |

## Licensing and Provenance

All code original to this project; see the bibliography in
`docs/report/references.bib` for the works being re-implemented.
