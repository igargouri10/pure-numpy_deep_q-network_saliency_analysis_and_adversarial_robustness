r"""Run Bayesian hyperparameter optimization on tabular Q-learning / reactor (V3).

Example
-------
::

    python scripts/bayesian_hpo.py \
        --n-init 4 --n-iter 12 --episodes 200 --tail-window 50 \
        --seed 0 \
        --log data/hpo/qlearning_reactor.json \
        --fig docs/report/figures/fig_v3_bo_history.pdf
"""

from __future__ import annotations

import argparse, json, os, sys
import numpy as np

from mini3_rl.hpo import (
    BayesianOptimizer, SearchSpace,
    LogUniformParam, UniformParam, IntParam,
    QLearningReactorObjective,
)
from mini3_rl.problems.reactor import ReactorSpec


def build_space() -> SearchSpace:
    return SearchSpace(
        params=[
            LogUniformParam("alpha",                   low=5e-3, high=5e-1),
            UniformParam   ("epsilon_end",             low=0.01, high=0.30),
            IntParam       ("epsilon_decay_episodes",  low=50,   high=600),
        ]
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-init", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--tail-window", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--xi", type=float, default=0.01)
    ap.add_argument("--sigma", type=float, default=0.5,
                    help="Observation noise std (V2 default 0.5).")
    ap.add_argument("--log", default=None)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    spec = ReactorSpec(sigma=args.sigma)
    objective = QLearningReactorObjective(
        spec=spec, episodes=args.episodes, tail_window=args.tail_window,
    )
    space = build_space()
    bo = BayesianOptimizer(
        space=space, objective=objective,
        n_init=args.n_init, n_iter=args.n_iter,
        seed=args.seed, xi=args.xi, verbose=args.verbose,
    ).run()

    payload = {
        "version": "v3", "task": "reactor", "algo": "qlearning",
        "n_init": args.n_init, "n_iter": args.n_iter,
        "episodes_per_trial": args.episodes,
        "tail_window": args.tail_window,
        "sigma": args.sigma,
        "seed": args.seed, "xi": args.xi,
        "search_space": [
            {"name": p.name, "kind": type(p).__name__,
             "low": p.low, "high": p.high}
            for p in space.params
        ],
        "best_trial": bo.best_trial.to_dict() if bo.best_trial else None,
        "running_best": bo.running_best(),
        "trials": bo.history(),
    }
    if args.log:
        os.makedirs(os.path.dirname(os.path.abspath(args.log)) or ".", exist_ok=True)
        with open(args.log, "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print("[bayesian_hpo] wrote", args.log)

    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        running = bo.running_best()
        objs = [t.objective for t in bo.trials]
        x = np.arange(1, len(running) + 1)
        os.makedirs(os.path.dirname(os.path.abspath(args.fig)) or ".", exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.0, 3.5))
        ax.plot(x, objs, "o", color="tab:gray", alpha=0.6, label="trial objective")
        ax.plot(x, running, "-", color="tab:blue", lw=2.0, label="running best")
        ax.axvline(args.n_init + 0.5, color="k", ls=":", lw=1.0,
                   label="end of LHS / start of EI")
        ax.set_xlabel("BO trial")
        ax.set_ylabel("mean tail return (last %d ep)" % args.tail_window)
        ax.set_title("V3 BO on Q-learning / reactor (sigma=" + str(args.sigma) + ")")
        ax.legend(loc="lower right", fontsize=9); ax.grid(True, alpha=0.3)
        fig.tight_layout(); fig.savefig(args.fig, bbox_inches="tight"); plt.close(fig)
        print("[bayesian_hpo] wrote", args.fig)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
