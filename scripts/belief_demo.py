r"""V3 demo: belief-conditioned vs observation-conditioned tabular Q-learning
on the partially-observed reactor.

The two agents share an identical Q-learning configuration and receive the
same per-episode RNG stream from the environment; the only difference is
the state representation:

* Baseline: discretised raw observation z_t (V2 default).
* Belief:   discretised posterior mean E[mu_t | z_{1:t}, a_{1:t-1}] from a
            200-particle bootstrap PF that mirrors the env dynamics exactly.

Both are trained for ``episodes`` episodes; we report the tail-window mean
return and the meltdown count.
"""

from __future__ import annotations

import argparse, json, os
import numpy as np

from mini3_rl.problems.reactor import ReactorSpec, ReactorEnv
from mini3_rl.agents.tabular import TabularConfig, QLearningAgent
from mini3_rl.belief import ReactorParticleFilter


def _train_baseline(spec: ReactorSpec, *, episodes: int, alpha: float,
                    epsilon_end: float, epsilon_decay: int, seed: int):
    cfg = TabularConfig(num_states=spec.n_bins, num_actions=spec.n_actions,
                        alpha=alpha, gamma=spec.gamma,
                        epsilon_end=epsilon_end,
                        epsilon_decay_episodes=epsilon_decay, seed=seed)
    env = ReactorEnv(spec=spec, seed=seed + 1)
    agent = QLearningAgent(cfg)
    returns, melt = [], 0
    for ep in range(episodes):
        agent.begin_episode()
        s = env.reset(seed=seed + 2 + ep)
        ep_ret = 0.0
        while True:
            a_idx = agent.act(s)
            a = env.action_from_index(a_idx)
            s_next, r, done, info = env.step(a)
            agent.update(s, a_idx, r, s_next, done)
            ep_ret += r
            s = s_next
            if done:
                if info.get("meltdown", False):
                    melt += 1
                break
        agent.finish_episode()
        returns.append(ep_ret)
    return returns, melt


def _train_belief(spec: ReactorSpec, *, episodes: int, alpha: float,
                  epsilon_end: float, epsilon_decay: int,
                  n_particles: int, seed: int):
    cfg = TabularConfig(num_states=spec.n_bins, num_actions=spec.n_actions,
                        alpha=alpha, gamma=spec.gamma,
                        epsilon_end=epsilon_end,
                        epsilon_decay_episodes=epsilon_decay, seed=seed)
    env = ReactorEnv(spec=spec, seed=seed + 1)
    agent = QLearningAgent(cfg)
    pf = ReactorParticleFilter(spec=spec, n_particles=n_particles, seed=seed + 999)

    edges = spec.bin_edges()
    def _disc_mu(mu: float) -> int:
        b = int(np.digitize(mu, edges[1:-1]))
        return max(0, min(spec.n_bins - 1, b))

    returns, melt = [], 0
    for ep in range(episodes):
        agent.begin_episode()
        pf.reset()
        # Reset env; consume the noisy observation z by feeding the PF the
        # cold-start prior. We do not yet have z from env.reset (that returns
        # the *bin*); use env.current_mu() to draw a synthetic z (allowed
        # because the PF only sees noisy observations, never the latent mu).
        env.reset(seed=seed + 2 + ep)
        z0 = env._sample_z(env.current_mu())
        pf.update(z0)
        s = _disc_mu(pf.posterior_mean())
        ep_ret = 0.0
        while True:
            a_idx = agent.act(s)
            a = env.action_from_index(a_idx)
            _, r, done, info = env.step(a)
            ep_ret += r
            # Posterior update with the new noisy observation.
            z_next = env._sample_z(env.current_mu())
            pf.predict(action=a)
            pf.update(z_next)
            s_next = _disc_mu(pf.posterior_mean())
            agent.update(s, a_idx, r, s_next, done)
            s = s_next
            if done:
                if info.get("meltdown", False):
                    melt += 1
                break
        agent.finish_episode()
        returns.append(ep_ret)
    return returns, melt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--tail-window", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--epsilon-end", type=float, default=0.05)
    ap.add_argument("--epsilon-decay", type=int, default=300)
    ap.add_argument("--n-particles", type=int, default=200)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--log", default="data/belief/belief_vs_obs.json")
    ap.add_argument("--fig", default="docs/report/figures/fig_v3_belief_vs_obs.pdf")
    args = ap.parse_args()

    spec = ReactorSpec(sigma=args.sigma)

    base_curves, belief_curves = [], []
    base_meltdowns, belief_meltdowns = [], []
    for seed in args.seeds:
        rb, mb = _train_baseline(
            spec, episodes=args.episodes, alpha=args.alpha,
            epsilon_end=args.epsilon_end, epsilon_decay=args.epsilon_decay,
            seed=seed,
        )
        rB, mB = _train_belief(
            spec, episodes=args.episodes, alpha=args.alpha,
            epsilon_end=args.epsilon_end, epsilon_decay=args.epsilon_decay,
            n_particles=args.n_particles, seed=seed,
        )
        base_curves.append(rb); belief_curves.append(rB)
        base_meltdowns.append(mb); belief_meltdowns.append(mB)
        print("seed=%d baseline_tail=%.2f belief_tail=%.2f base_melt=%d belief_melt=%d"
              % (seed, np.mean(rb[-args.tail_window:]),
                 np.mean(rB[-args.tail_window:]), mb, mB))

    base_arr = np.asarray(base_curves)
    belief_arr = np.asarray(belief_curves)

    summary = {
        "version": "v3", "task": "reactor", "comparison": "belief_vs_observation",
        "episodes": args.episodes,
        "tail_window": args.tail_window,
        "n_particles": args.n_particles,
        "sigma": args.sigma,
        "seeds": args.seeds,
        "baseline_tail_mean":  float(base_arr[:, -args.tail_window:].mean()),
        "baseline_tail_std":   float(base_arr[:, -args.tail_window:].mean(1).std()),
        "belief_tail_mean":    float(belief_arr[:, -args.tail_window:].mean()),
        "belief_tail_std":     float(belief_arr[:, -args.tail_window:].mean(1).std()),
        "baseline_meltdowns_per_seed": list(map(int, base_meltdowns)),
        "belief_meltdowns_per_seed":   list(map(int, belief_meltdowns)),
    }
    if args.log:
        os.makedirs(os.path.dirname(os.path.abspath(args.log)) or ".", exist_ok=True)
        with open(args.log, "w") as fh:
            json.dump(summary, fh, indent=2)
        print("[belief_demo] wrote", args.log)

    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # Smooth each curve with a 25-episode rolling mean.
        def smooth(a, w=25):
            return np.convolve(a, np.ones(w) / w, mode="valid")
        x = np.arange(1, args.episodes + 1)
        xs = x[24:]
        os.makedirs(os.path.dirname(os.path.abspath(args.fig)) or ".", exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        bm = np.mean([smooth(c) for c in base_curves], axis=0)
        bs = np.std([smooth(c) for c in base_curves], axis=0)
        BM = np.mean([smooth(c) for c in belief_curves], axis=0)
        BS = np.std([smooth(c) for c in belief_curves], axis=0)
        ax.plot(xs, bm, color="tab:orange", lw=2, label="observation baseline (mean)")
        ax.fill_between(xs, bm - bs, bm + bs, color="tab:orange", alpha=0.2)
        ax.plot(xs, BM, color="tab:blue", lw=2, label="belief-conditioned (mean)")
        ax.fill_between(xs, BM - BS, BM + BS, color="tab:blue", alpha=0.2)
        ax.set_xlabel("episode")
        ax.set_ylabel("smoothed return (25-ep window)")
        ax.set_title("V3 belief tracker vs. observation baseline (reactor, sigma="
                     + str(args.sigma) + ")")
        ax.legend(loc="lower right", fontsize=9); ax.grid(True, alpha=0.3)
        fig.tight_layout(); fig.savefig(args.fig, bbox_inches="tight"); plt.close(fig)
        print("[belief_demo] wrote", args.fig)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
