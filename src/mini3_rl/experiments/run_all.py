"""End-to-end experiment driver for Mini-3.

Writes every figure consumed by ``docs/report/report.tex`` and a single
``data/results.json`` summary file. Deliberately structured so that each
block can be re-run independently by commenting-out the others at the foot
of the file.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mini3_rl.agents.actor_critic import (
    ACConfig,
    GaussianActorCritic,
)
from mini3_rl.agents.actor_critic import train as train_ac
from mini3_rl.agents.dqn_numpy import (
    DQNAgent,
    DQNConfig,
    evaluate_greedy,
    train_dqn,
)
from mini3_rl.agents.linear_rbf import (
    RBFConfig,
    RBFQLearning,
)
from mini3_rl.agents.linear_rbf import train as train_rbf
from mini3_rl.agents.tabular import (
    ExpectedSarsaAgent,
    QLearningAgent,
    SARSAAgent,
    SarsaLambdaAgent,
    SarsaLambdaConfig,
    TabularConfig,
    train,
)
from mini3_rl.agents.tracking import (
    DecayingAlphaConfig,
    DecayingAlphaQ,
    SlidingWindowConfig,
    SlidingWindowQ,
)
from mini3_rl.problems.mini_atari import (
    CatchEnv,
    CatchSpec,
    FrameStacker,
    PongLiteEnv,
    PongSpec,
)
from mini3_rl.problems.reactor import ReactorEnv, ReactorSpec
from mini3_rl.utils.adversarial import minimal_epsilon, pgd_attack
from mini3_rl.utils.saliency import (
    gradient_saliency,
    perturbation_saliency,
    saliency_to_heatmap,
    ssim_simple,
)

# ---------------------------------------------------------------------------
#  Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data" / "results"
FIG_DIR = REPO_ROOT / "docs" / "report" / "figures"
CKPT_DIR = REPO_ROOT / "data" / "checkpoints"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
#  Utility
# ---------------------------------------------------------------------------
def smooth(x: np.ndarray, w: int = 20) -> np.ndarray:
    if len(x) < w:
        return x
    k = np.ones(w) / w
    y = np.convolve(x, k, mode="valid")
    # Pad front so length matches.
    pad = np.full(w - 1, y[0])
    return np.concatenate([pad, y])


def _saveplot(fig, name: str) -> None:
    path = FIG_DIR / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ===========================================================================
#  Problem 1  (Reactor) — learning curves + heatmap + comparison
# ===========================================================================
def run_problem1(results: Dict) -> None:
    print("\n=== Problem 1 — Reactor ===")

    # --- (a) Learning curves at two noise levels ---------------------------
    noise_levels = [0.3, 0.8]
    episodes = 400
    p1a_curves = {}
    for sigma in noise_levels:
        spec = ReactorSpec(sigma=sigma)
        agents_curves = {}
        for name, make in [
            ("qlearning",
             lambda s: QLearningAgent(TabularConfig(
                 num_states=s.n_bins, num_actions=s.n_actions,
                 alpha=0.15, gamma=0.95, epsilon_decay_episodes=200, seed=0))),
            ("sarsa",
             lambda s: SARSAAgent(TabularConfig(
                 num_states=s.n_bins, num_actions=s.n_actions,
                 alpha=0.15, gamma=0.95, epsilon_decay_episodes=200, seed=1))),
            ("sarsa_lambda",
             lambda s: SarsaLambdaAgent(SarsaLambdaConfig(
                 num_states=s.n_bins, num_actions=s.n_actions,
                 alpha=0.10, gamma=0.95, epsilon_decay_episodes=200, lam=0.8, seed=2))),
        ]:
            agent = make(spec)
            out = train(lambda s=spec: ReactorEnv(s, seed=42), agent,
                        episodes=episodes)
            agents_curves[name] = out
        p1a_curves[sigma] = agents_curves

    # Plot learning curves (two noise levels, three algorithms per panel)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, sigma in zip(axes, noise_levels):
        for name, out in p1a_curves[sigma].items():
            ax.plot(smooth(out["returns"]), label=name, lw=1.3)
        ax.set_title(fr"$\sigma = {sigma}$")
        ax.set_xlabel("episode")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("episodic return (20-ep MA)")
    axes[0].legend(loc="lower right", fontsize=8)
    _saveplot(fig, "p1_learning_curves")

    # Meltdown rates
    fig, ax = plt.subplots(figsize=(6, 3))
    for sigma in noise_levels:
        for name, out in p1a_curves[sigma].items():
            ax.plot(smooth(out["meltdowns"].astype(float), 40),
                    label=fr"{name}, $\sigma$={sigma}", lw=1.1)
    ax.set_xlabel("episode")
    ax.set_ylabel("meltdown rate (40-ep MA)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    _saveplot(fig, "p1_meltdown_rate")

    # --- (b) Q-function heatmap over (z, a) --------------------------------
    spec = ReactorSpec(sigma=0.5)
    agent = QLearningAgent(TabularConfig(
        num_states=spec.n_bins, num_actions=spec.n_actions,
        alpha=0.15, gamma=0.95, epsilon_decay_episodes=200, seed=0))
    train(lambda: ReactorEnv(spec, seed=7), agent, episodes=600)
    fig, ax = plt.subplots(figsize=(6, 3))
    im = ax.imshow(agent.Q.T, aspect="auto", origin="lower", cmap="RdBu_r")
    ax.set_xlabel("observation bin $z$ (low → high reactivity)")
    ax.set_ylabel("action index $a + k$")
    ax.set_yticks(np.arange(spec.n_actions))
    ax.set_yticklabels([f"{int(a)}" for a in spec.action_values()])
    cb = plt.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Q(z, a)")
    _saveplot(fig, "p1_qheatmap")

    # --- (c) Algorithm comparison summary ---------------------------------
    final_table = {}
    for sigma, curves in p1a_curves.items():
        for name, out in curves.items():
            final_table[f"{name}_sigma_{sigma:.1f}"] = {
                "last50_return_mean": float(out["returns"][-50:].mean()),
                "last100_meltdowns":  int(out["meltdowns"][-100:].sum()),
            }
    results["problem1"] = {
        "noise_levels": noise_levels,
        "episodes": episodes,
        "summary": final_table,
    }

    # --- CHALLENGE a: RBF linear FA ---------------------------------------
    spec = ReactorSpec(sigma=0.5)
    agent = RBFQLearning(RBFConfig(
        num_actions=spec.n_actions, n_centers=11, bandwidth=1.0,
        alpha=0.05, gamma=0.95, epsilon_decay_episodes=200, seed=3))
    rbf_out = train_rbf(lambda: ReactorEnv(spec, seed=48), agent, episodes=400)
    tabular_agent = QLearningAgent(TabularConfig(
        num_states=spec.n_bins, num_actions=spec.n_actions,
        alpha=0.15, gamma=0.95, epsilon_decay_episodes=200, seed=3))
    tab_out = train(lambda: ReactorEnv(spec, seed=48), tabular_agent, episodes=400)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(smooth(tab_out["returns"]), label="tabular Q", lw=1.3)
    ax.plot(smooth(rbf_out["returns"]), label="RBF linear Q", lw=1.3)
    ax.set_xlabel("episode")
    ax.set_ylabel("return (20-ep MA)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    _saveplot(fig, "p1_rbf_vs_tabular")
    results["problem1"]["challenge_a"] = {
        "rbf_last50_mean": float(rbf_out["returns"][-50:].mean()),
        "tabular_last50_mean": float(tab_out["returns"][-50:].mean()),
    }

    # --- CHALLENGE b: non-stationarity tracking ---------------------------
    spec = ReactorSpec(sigma=0.5)
    tracking_curves = {}
    for name, agent in [
        ("constant_alpha",
         QLearningAgent(TabularConfig(
             num_states=spec.n_bins, num_actions=spec.n_actions,
             alpha=0.15, gamma=0.95, epsilon_decay_episodes=200, seed=5))),
        ("decaying_alpha",
         DecayingAlphaQ(DecayingAlphaConfig(
             num_states=spec.n_bins, num_actions=spec.n_actions,
             alpha=0.30, gamma=0.95, epsilon_decay_episodes=200, seed=5,
             tau=2000.0))),
        ("sliding_window",
         SlidingWindowQ(SlidingWindowConfig(
             num_states=spec.n_bins, num_actions=spec.n_actions,
             alpha=0.15, gamma=0.95, epsilon_decay_episodes=200, seed=5,
             window=200))),
    ]:
        out = train(lambda: ReactorEnv(spec, seed=49), agent, episodes=400)
        tracking_curves[name] = out
    fig, ax = plt.subplots(figsize=(6, 3))
    for name, out in tracking_curves.items():
        ax.plot(smooth(out["returns"]), label=name, lw=1.2)
    ax.set_xlabel("episode")
    ax.set_ylabel("return (20-ep MA)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    _saveplot(fig, "p1_tracking")
    results["problem1"]["challenge_b"] = {
        name: float(out["returns"][-50:].mean())
        for name, out in tracking_curves.items()
    }

    # --- CHALLENGE c: continuous-action actor-critic ----------------------
    spec = ReactorSpec(sigma=0.5)
    ac = GaussianActorCritic(ACConfig(
        n_centers=11, bandwidth=1.0,
        alpha_actor=0.005, alpha_critic=0.05,
        sigma=0.7, gamma=0.95, seed=6))
    ac_out = train_ac(lambda: ReactorEnv(spec, seed=50), ac, episodes=600)
    qtab = QLearningAgent(TabularConfig(
        num_states=spec.n_bins, num_actions=spec.n_actions,
        alpha=0.15, gamma=0.95, epsilon_decay_episodes=200, seed=6))
    qtab_out = train(lambda: ReactorEnv(spec, seed=50), qtab, episodes=600)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(smooth(qtab_out["returns"]), label="Q-learning (discrete)", lw=1.2)
    ax.plot(smooth(ac_out["returns"]), label="Actor-critic (continuous)", lw=1.2)
    ax.set_xlabel("episode")
    ax.set_ylabel("return (20-ep MA)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    _saveplot(fig, "p1_actor_critic")
    results["problem1"]["challenge_c"] = {
        "actor_critic_last50_mean": float(ac_out["returns"][-50:].mean()),
        "tabular_q_last50_mean": float(qtab_out["returns"][-50:].mean()),
    }
    print("  problem 1 done.")


# ===========================================================================
#  Problem 2  (DQN + saliency)
# ===========================================================================
def _train_and_save_dqn(
    game: str,
    episodes: int,
    cfg_kwargs: Dict,
    seed: int = 0,
) -> Dict:
    if game == "catch":
        env = CatchEnv(CatchSpec(), seed=seed)
    elif game == "pong":
        env = PongLiteEnv(PongSpec(), seed=seed)
    else:
        raise ValueError(game)
    stacker = FrameStacker(4)
    cfg = DQNConfig(num_actions=env.num_actions, seed=seed, **cfg_kwargs)
    agent = DQNAgent(cfg)
    t0 = time.time()
    out = train_dqn(env, stacker, agent, episodes=episodes,
                    max_steps=500, reward_clip=(-1.0, 1.0))
    dt = time.time() - t0
    eval_scores = evaluate_greedy(env, stacker, agent, n_episodes=10, max_steps=500)
    print(f"  {game}: {episodes} episodes took {dt:.1f}s, "
          f"last-20 mean return = {float(out['returns'][-20:].mean()):.2f}, "
          f"greedy eval mean = {float(eval_scores.mean()):.2f}")

    # Save checkpoint for saliency re-use
    ckpt = {"params": {k: v.copy() for k, v in agent.online.params().items()},
            "cfg": cfg.__dict__}
    with open(CKPT_DIR / f"dqn_{game}.pkl", "wb") as fh:
        pickle.dump(ckpt, fh)

    return {
        "agent": agent,
        "env": env,
        "stacker": stacker,
        "returns": out["returns"],
        "losses": out["losses"],
        "eval_scores": eval_scores,
        "wall_time_s": dt,
    }


def _collect_rollout_frames(env, stacker, agent, every: int = 4,
                            max_steps: int = 500) -> List[Dict]:
    frame = env.reset()
    obs = stacker.reset(frame)
    saved: List[Dict] = []
    for t in range(max_steps):
        q = agent.greedy_q(obs)
        a = int(np.argmax(q))
        if t % every == 0:
            saved.append({
                "t": t,
                "raw_frame": frame.copy(),
                "obs": obs.copy(),
                "q": q.copy(),
                "greedy_action": a,
            })
        next_frame, r, done, _ = env.step(a)
        obs = stacker.step(next_frame)
        frame = next_frame
        if done:
            break
    return saved


def run_problem2(results: Dict) -> None:
    print("\n=== Problem 2 — mini-Atari DQN ===")

    # --- Train on Catch ---------------------------------------------------
    catch = _train_and_save_dqn(
        "catch",
        episodes=90,
        cfg_kwargs=dict(lr=8e-4, batch_size=16, min_buffer=200,
                        buffer_capacity=5000, target_sync=150,
                        train_every=4, epsilon_decay_steps=3500),
        seed=0,
    )
    # --- Train on Pong ---------------------------------------------------
    pong = _train_and_save_dqn(
        "pong",
        episodes=200,
        cfg_kwargs=dict(lr=8e-4, batch_size=16, min_buffer=300,
                        buffer_capacity=8000, target_sync=200,
                        train_every=4, epsilon_decay_steps=6000),
        seed=1,
    )

    # Learning curves -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].plot(smooth(catch["returns"]), lw=1.3)
    axes[0].axhline(CatchEnv.human_baseline, color="r", ls="--", lw=1,
                    label=f"human baseline = {CatchEnv.human_baseline:.0f}")
    axes[0].set_title("DQN on Catch")
    axes[0].set_xlabel("episode")
    axes[0].set_ylabel("episode return (20-ep MA)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(smooth(pong["returns"]), lw=1.3, color="C1")
    axes[1].axhline(PongLiteEnv.human_baseline, color="r", ls="--", lw=1,
                    label=f"human baseline = {PongLiteEnv.human_baseline:.0f}")
    axes[1].set_title("DQN on Pong-Lite")
    axes[1].set_xlabel("episode")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=0.3)
    _saveplot(fig, "p2_learning_curves")

    # --- Saliency experiments on Catch -----------------------------------
    rollout = _collect_rollout_frames(catch["env"], catch["stacker"],
                                      catch["agent"], every=4, max_steps=200)
    if not rollout:
        raise RuntimeError("no rollout frames collected for Catch")
    # Pivotal frames: choose 3 that have the largest |ΔQ| between top-2 actions
    def _gap(q):
        qs = np.sort(q)
        return float(qs[-1] - qs[-2])
    rollout.sort(key=lambda r: _gap(r["q"]), reverse=True)
    pivotals = rollout[:3]
    pivotals.sort(key=lambda r: r["t"])                    # display in time order

    # Perturbation saliency (greedy action) at two patch sizes ------------
    patches = [4, 8]
    fig, axes = plt.subplots(len(pivotals), 1 + len(patches),
                             figsize=(3 * (1 + len(patches)), 2.6 * len(pivotals)))
    if len(pivotals) == 1:
        axes = axes[None, :]
    for i, pv in enumerate(pivotals):
        ax = axes[i, 0]
        ax.imshow(pv["raw_frame"], cmap="gray")
        ax.set_title(f"t={pv['t']}, a*={pv['greedy_action']}", fontsize=9)
        ax.axis("off")
        for j, P in enumerate(patches):
            sal = perturbation_saliency(catch["agent"].online,
                                        pv["obs"], pv["greedy_action"], patch=P)
            hm = saliency_to_heatmap(sal, pv["raw_frame"].shape)
            ax = axes[i, 1 + j]
            ax.imshow(pv["raw_frame"], cmap="gray")
            ax.imshow(hm, cmap="hot", alpha=0.5)
            ax.set_title(f"perturb sal, P={P}", fontsize=9)
            ax.axis("off")
    _saveplot(fig, "p2_perturbation_saliency")

    # Saliency across actions (greedy vs. non-greedy) ---------------------
    pv = pivotals[0]
    other_actions = [a for a in range(3) if a != pv["greedy_action"]]
    a_alt = other_actions[0]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    sal_star = perturbation_saliency(catch["agent"].online, pv["obs"],
                                     pv["greedy_action"], patch=4)
    sal_alt = perturbation_saliency(catch["agent"].online, pv["obs"],
                                    a_alt, patch=4)
    axes[0].imshow(pv["raw_frame"], cmap="gray")
    axes[0].set_title(f"frame, t={pv['t']}", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(pv["raw_frame"], cmap="gray")
    axes[1].imshow(saliency_to_heatmap(sal_star, pv["raw_frame"].shape),
                   cmap="hot", alpha=0.5)
    axes[1].set_title(f"sal for $a^*$={pv['greedy_action']}", fontsize=9)
    axes[1].axis("off")
    axes[2].imshow(pv["raw_frame"], cmap="gray")
    axes[2].imshow(saliency_to_heatmap(sal_alt, pv["raw_frame"].shape),
                   cmap="hot", alpha=0.5)
    axes[2].set_title(f"sal for $a'$={a_alt}", fontsize=9)
    axes[2].axis("off")
    _saveplot(fig, "p2_saliency_across_actions")

    # --- CHALLENGE a: gradient saliency ----------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    pv = pivotals[0]
    perturb_sal = perturbation_saliency(catch["agent"].online, pv["obs"],
                                        pv["greedy_action"], patch=4)
    grad_sal = gradient_saliency(catch["agent"].online, pv["obs"],
                                 pv["greedy_action"])
    smooth_sal = gradient_saliency(catch["agent"].online, pv["obs"],
                                   pv["greedy_action"],
                                   smooth_n=10, smooth_sigma=0.05,
                                   rng=np.random.default_rng(0))
    axes[0].imshow(pv["raw_frame"], cmap="gray")
    axes[0].imshow(saliency_to_heatmap(perturb_sal, pv["raw_frame"].shape),
                   cmap="hot", alpha=0.5)
    axes[0].set_title("perturbation", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(pv["raw_frame"], cmap="gray")
    axes[1].imshow(saliency_to_heatmap(grad_sal, pv["raw_frame"].shape),
                   cmap="hot", alpha=0.5)
    axes[1].set_title("gradient", fontsize=9)
    axes[1].axis("off")
    axes[2].imshow(pv["raw_frame"], cmap="gray")
    axes[2].imshow(saliency_to_heatmap(smooth_sal, pv["raw_frame"].shape),
                   cmap="hot", alpha=0.5)
    axes[2].set_title("SmoothGrad (N=10)", fontsize=9)
    axes[2].axis("off")
    _saveplot(fig, "p2_gradient_vs_perturbation")

    # Quantitative SSIM
    perturb_up = saliency_to_heatmap(perturb_sal, pv["obs"][0].shape)
    grad_up = grad_sal
    ssim_pg = ssim_simple(perturb_up, grad_up)
    print(f"  SSIM(perturb, grad) = {ssim_pg:.3f}")

    # --- CHALLENGE b: saliency on a second game (Pong) -------------------
    pong_rollout = _collect_rollout_frames(pong["env"], pong["stacker"],
                                           pong["agent"], every=4, max_steps=200)
    if pong_rollout:
        pong_rollout.sort(key=lambda r: _gap(r["q"]), reverse=True)
        pong_pivotals = pong_rollout[:3]
        pong_pivotals.sort(key=lambda r: r["t"])
        fig, axes = plt.subplots(len(pong_pivotals), 2,
                                 figsize=(6, 2.6 * len(pong_pivotals)))
        if len(pong_pivotals) == 1:
            axes = axes[None, :]
        for i, pv in enumerate(pong_pivotals):
            axes[i, 0].imshow(pv["raw_frame"], cmap="gray")
            axes[i, 0].set_title(f"t={pv['t']}, a*={pv['greedy_action']}",
                                 fontsize=9)
            axes[i, 0].axis("off")
            sal = gradient_saliency(pong["agent"].online, pv["obs"],
                                    pv["greedy_action"])
            axes[i, 1].imshow(pv["raw_frame"], cmap="gray")
            axes[i, 1].imshow(sal, cmap="hot", alpha=0.5)
            axes[i, 1].set_title("gradient saliency", fontsize=9)
            axes[i, 1].axis("off")
        _saveplot(fig, "p2_pong_saliency")

    # --- CHALLENGE c: adversarial perturbations --------------------------
    pv = pivotals[0]
    attack = minimal_epsilon(
        catch["agent"].online, pv["obs"],
        budgets=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3],
        steps=30, rng=np.random.default_rng(0))
    print(f"  adversarial: min ε = {attack.epsilon:.4f}, "
          f"succeed={attack.success}, a*={attack.original_action} "
          f"→ a_adv={attack.adversarial_action}")
    # Visualise the attack
    adv_frame = np.clip(pv["obs"][0] + attack.delta[0], 0.0, 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    axes[0].imshow(pv["obs"][0], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"orig, a*={attack.original_action}", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(attack.delta[0], cmap="bwr",
                   vmin=-attack.epsilon, vmax=attack.epsilon)
    axes[1].set_title(fr"$\delta$, $\varepsilon$={attack.epsilon:.3f}", fontsize=9)
    axes[1].axis("off")
    axes[2].imshow(adv_frame, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"adv, a={attack.adversarial_action}", fontsize=9)
    axes[2].axis("off")
    _saveplot(fig, "p2_adversarial")

    # Gather results
    results["problem2"] = {
        "catch": {
            "episodes": int(len(catch["returns"])),
            "last20_mean_return": float(catch["returns"][-20:].mean()),
            "greedy_eval_mean": float(catch["eval_scores"].mean()),
            "greedy_eval_std": float(catch["eval_scores"].std()),
            "human_baseline": CatchEnv.human_baseline,
            "wall_time_s": catch["wall_time_s"],
        },
        "pong": {
            "episodes": int(len(pong["returns"])),
            "last20_mean_return": float(pong["returns"][-20:].mean()),
            "greedy_eval_mean": float(pong["eval_scores"].mean()),
            "greedy_eval_std": float(pong["eval_scores"].std()),
            "human_baseline": PongLiteEnv.human_baseline,
            "wall_time_s": pong["wall_time_s"],
        },
        "saliency_ssim_perturb_vs_grad": ssim_pg,
        "adversarial": {
            "epsilon_min": float(attack.epsilon),
            "success": bool(attack.success),
            "original_action": int(attack.original_action),
            "adversarial_action": int(attack.adversarial_action),
        },
    }
    print("  problem 2 done.")


# ===========================================================================
#  Entry point
# ===========================================================================
def main() -> None:
    print("mini3 — running all experiments")
    t0 = time.time()
    results: Dict = {"wall_time_s_total": 0.0}
    run_problem1(results)
    run_problem2(results)
    results["wall_time_s_total"] = time.time() - t0
    out_path = DATA_DIR.parent / "results.json"
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nall done in {results['wall_time_s_total']:.1f}s — "
          f"results written to {out_path}")


if __name__ == "__main__":
    main()
