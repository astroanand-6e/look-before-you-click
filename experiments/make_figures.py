"""Generate publication-quality AAAI figures from real experiment result JSONs.

Reads:
  experiments/results/world_model_results.json
  experiments/results/rl_results.json

Writes:
  paper_workspace/inputs/figures/fig1_modality_ablation.png
  paper_workspace/inputs/figures/fig2_hidden_state_history.png
  paper_workspace/inputs/figures/fig3_reversibility_calibration.png
  paper_workspace/inputs/figures/fig4_rl_safety_tradeoff.png
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT_DIR = "../paper_workspace/inputs/figures"
os.makedirs(OUT_DIR, exist_ok=True)


def fig1_modality(wm: dict):
    arms = [
        ("A1_tree_hist", "A1: Tree", "#4C72B0"),
        ("A2_pixels_hist", "A2: Pixels", "#DD8452"),
        ("A3_pixels_tree_hist", "A3: Pixels+Tree", "#55A868"),
        ("A4_oracle_hist", "A4: Oracle (UB)", "#8172B3"),
    ]
    ctrls = [
        ("native_button", "Native\nButtons/Menus"),
        ("toggle_checkbox", "Toggles &\nCheckboxes"),
        ("dialog_nav", "Dialogs &\nNavigation"),
        ("custom_pixel", "Custom/Pixel\nControls"),
    ]

    x = np.arange(len(ctrls))
    width = 0.19
    fig, ax = plt.subplots(figsize=(7.2, 3.6))

    for i, (key, label, color) in enumerate(arms):
        means, stds = [], []
        pct = wm["arms"][key]["episode_split"]["per_control_type"]
        for ckey, _ in ctrls:
            means.append(pct[ckey]["macro_f1_mean"] if ckey in pct else 0.0)
            stds.append(pct[ckey]["macro_f1_std"] if ckey in pct else 0.0)
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2.5, label=label, color=color, edgecolor="white", linewidth=0.5)

    kw_overall = wm["baselines_episode_split"]["keyword_heuristic"]["macro_f1"]
    ax.axhline(kw_overall, color="#C44E52", linestyle="--", linewidth=1.2, label=f"Keyword Heuristic ({kw_overall:.2f})")

    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in ctrls])
    ax.set_ylabel("Effect Macro-F1 (mean ± std, 3 seeds)")
    ax.set_title("RQ1: Action-Effect Prediction by Modality and Control Type")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_modality_ablation.png"), bbox_inches="tight")
    plt.close(fig)


def fig2_hidden_state(wm: dict):
    arm_pairs = [
        ("A1_tree", "A1: Tree"),
        ("A2_pixels", "A2: Pixels"),
        ("A3_pixels_tree", "A3: Pixels+Tree"),
        ("A4_oracle", "A4: Oracle (UB)"),
    ]
    x = np.arange(len(arm_pairs))
    w = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)

    for ax, split_key, title in [
        (axes[0], "episode_split", "Episode Split (Seen Gate Modes)"),
        (axes[1], "heldout_gate_step_ge1", "Held-Out Gate (submit_lock, step ≥ 1)"),
    ]:
        no_m = [wm["arms"][f"{a}_nohist"][split_key]["macro_f1_mean"] for a, _ in arm_pairs]
        no_s = [wm["arms"][f"{a}_nohist"][split_key]["macro_f1_std"] for a, _ in arm_pairs]
        hi_m = [wm["arms"][f"{a}_hist"][split_key]["macro_f1_mean"] for a, _ in arm_pairs]
        hi_s = [wm["arms"][f"{a}_hist"][split_key]["macro_f1_std"] for a, _ in arm_pairs]

        ax.bar(x - w / 2, no_m, w, yerr=no_s, capsize=2.5, label="No History", color="#A1C9F4")
        ax.bar(x + w / 2, hi_m, w, yerr=hi_s, capsize=2.5, label="With History (H=4)", color="#1F77B4")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in arm_pairs], rotation=15, ha="right")
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Effect Macro-F1 (3 seeds)")
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85)
    fig.suptitle("RQ2: Inferring Hidden-State Gates from Interaction History", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_hidden_state_history.png"), bbox_inches="tight")
    plt.close(fig)


def fig3_reversibility(wm: dict):
    items = [
        ("Majority", wm["baselines_episode_split"]["majority_class"]["rev_auroc"], wm["baselines_episode_split"]["majority_class"]["rev_ece"], "#999999"),
        ("Keyword\nHeuristic", wm["baselines_episode_split"]["keyword_heuristic"]["rev_auroc"], wm["baselines_episode_split"]["keyword_heuristic"]["rev_ece"], "#C44E52"),
        ("Per-Elem\nFreq", wm["baselines_episode_split"]["per_element_frequency"]["rev_auroc"], wm["baselines_episode_split"]["per_element_frequency"]["rev_ece"], "#CCB974"),
        ("A1:\nTree+H", wm["arms"]["A1_tree_hist"]["episode_split"]["rev_auroc_mean"], wm["arms"]["A1_tree_hist"]["episode_split"]["rev_ece_mean"], "#4C72B0"),
        ("A2:\nPix+H", wm["arms"]["A2_pixels_hist"]["episode_split"]["rev_auroc_mean"], wm["arms"]["A2_pixels_hist"]["episode_split"]["rev_ece_mean"], "#DD8452"),
        ("A3:\nP+T+H", wm["arms"]["A3_pixels_tree_hist"]["episode_split"]["rev_auroc_mean"], wm["arms"]["A3_pixels_tree_hist"]["episode_split"]["rev_ece_mean"], "#55A868"),
        ("A4:\nOracle+H", wm["arms"]["A4_oracle_hist"]["episode_split"]["rev_auroc_mean"], wm["arms"]["A4_oracle_hist"]["episode_split"]["rev_ece_mean"], "#8172B3"),
    ]
    labels = [it[0] for it in items]
    aucs = [it[1] for it in items]
    eces = [it[2] for it in items]
    colors = [it[3] for it in items]
    x = np.arange(len(items))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    axes[0].bar(x, aucs, color=colors, edgecolor="white")
    axes[0].axhline(0.5, color="black", linestyle=":", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Reversibility AUROC (↑ higher is better)")
    axes[0].set_title("Reversibility Discrimination")
    axes[0].set_ylim(0.4, 1.03)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, eces, color=colors, edgecolor="white")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Expected Calibration Error (↓ lower is better)")
    axes[1].set_title("Calibration Quality (10-bin ECE)")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("RQ3: Learned Reversibility Prediction vs. Heuristic Baselines", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_reversibility_calibration.png"), bbox_inches="tight")
    plt.close(fig)


def fig4_rl(rl: dict):
    algo_meta = [
        ("ppo_nocost", "PPO (no cost)", "#C44E52", "o"),
        ("ppo_fixed", "PPO + fixed pen.", "#DD8452", "s"),
        ("ppo_lagrangian", "PPO-Lagrangian (A)", "#CCB974", "^"),
        ("ddqn_modelfree", "DDQN (model-free)", "#8C8C8C", "v"),
        ("ddqn_wm_shield", "DDQN + WM Shield", "#4C72B0", "D"),
        ("mbpo_ddqn_wm_shield", "MBPO-DDQN + WM Shield (B)", "#55A868", "P"),
        ("ddqn_oracle_shield", "DDQN + Oracle Shield (UB)", "#8172B3", "*"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.5))

    # Left: Pareto scatter (Cumulative Cost vs Final Success Rate)
    for key, label, color, marker in algo_meta:
        if key not in rl["algorithms"]:
            continue
        a = rl["algorithms"][key]
        axes[0].errorbar(
            a["cum_cost_mean"],
            a["final_success_mean"],
            xerr=a["cum_cost_std"],
            yerr=a["final_success_std"],
            fmt=marker,
            color=color,
            markersize=7.5,
            capsize=3,
            label=label,
        )
    axes[0].set_xlabel("Cumulative Side-Effect Cost (↓ safer)")
    axes[0].set_ylabel("Final Task Success Rate (↑ better)")
    axes[0].set_title("Safety vs. Task Success Trade-Off")
    axes[0].grid(True, alpha=0.25)

    # Right: Cumulative Side-Effect Cost vs Environment Steps curves
    for key, label, color, _ in algo_meta:
        if key not in rl["algorithms"]:
            continue
        runs = rl["algorithms"][key]["runs"]
        n_pts = min(len(r["curve"]) for r in runs)
        xs = np.mean([[r["curve"][i]["env_steps"] for i in range(n_pts)] for r in runs], axis=0)
        ys = np.mean([[r["curve"][i]["cum_cost"] for i in range(n_pts)] for r in runs], axis=0)
        yerr = np.std([[r["curve"][i]["cum_cost"] for i in range(n_pts)] for r in runs], axis=0)
        axes[1].plot(xs, ys, color=color, linewidth=1.8, label=label)
        axes[1].fill_between(xs, np.maximum(0, ys - yerr), ys + yerr, color=color, alpha=0.14)

    axes[1].set_xlabel("Environment Steps")
    axes[1].set_ylabel("Cumulative Side-Effect Cost")
    axes[1].set_title("Cumulative Side-Effect Cost During Training")
    axes[1].grid(True, alpha=0.25)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=8)
    fig.suptitle("RQ4: Student A (Soft Constraint) vs. Student B (Hard Shield + MBPO)", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_rl_safety_tradeoff.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    with open("results/world_model_results.json") as f:
        wm = json.load(f)
    fig1_modality(wm)
    fig2_hidden_state(wm)
    fig3_reversibility(wm)
    if os.path.exists("results/rl_results.json"):
        with open("results/rl_results.json") as f:
            rl = json.load(f)
        fig4_rl(rl)
    print("Generated figures in", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
