"""
plot_results.py — Generate all figures for Task 2 report and video
==================================================================

Reads result JSON files from the results/ directory and produces:

  Figure 1 — Learning curves: smoothed performance score per match
             for all three experiments (Exp 1, 2, 3).
  Figure 2 — Bar chart: final 50-match mean performance comparison.
  Figure 3 — Loss curves: mean training loss per match.
  Figure 4 — Epsilon decay across matches.

Outputs saved to results/figures/.

Usage
-----
    python plot_results.py
"""

import os
import json
import warnings
import numpy as np

warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_OK = True
except ImportError:
    print("[ERROR] matplotlib not installed. Run: pip install matplotlib")
    MATPLOTLIB_OK = False

RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

EXPERIMENT_META = {
    "exp1": {
        "label": "Exp 1: MLP-DQN, Full Obs",
        "color": "#2196F3",
        "linestyle": "-",
    },
    "exp2": {
        "label": "Exp 2: MLP-DQN, Partial Obs (memoryless)",
        "color": "#FF9800",
        "linestyle": "--",
    },
    "exp3": {
        "label": "Exp 3: LSTM-DQN, Partial Obs (memory-based)",
        "color": "#4CAF50",
        "linestyle": "-.",
    },
}

WINDOW = 20  # smoothing window for learning curves


def _smooth(values, window=WINDOW):
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def load_results():
    data = {}
    for key in EXPERIMENT_META:
        path = os.path.join(RESULTS_DIR, f"{key}_results.json")
        if os.path.exists(path):
            with open(path) as f:
                data[key] = json.load(f)
    return data


def plot_learning_curves(data: dict):
    fig, ax = plt.subplots(figsize=(10, 5))
    for key, meta in EXPERIMENT_META.items():
        if key not in data:
            continue
        raw = data[key]["performance_scores"]
        if len(raw) < WINDOW:
            ax.plot(raw, label=meta["label"], color=meta["color"],
                    linestyle=meta["linestyle"], alpha=0.4)
        else:
            smoothed = _smooth(raw)
            x = np.arange(WINDOW - 1, len(raw))
            ax.plot(x, smoothed, label=meta["label"], color=meta["color"],
                    linestyle=meta["linestyle"], linewidth=2)
            ax.plot(raw, color=meta["color"], alpha=0.15, linewidth=0.8)

    ax.set_xlabel("Match", fontsize=12)
    ax.set_ylabel("Cumulative Performance Score", fontsize=12)
    ax.set_title(
        "Learning Curves — Partial Observability Variant\n"
        f"(smoothed over {WINDOW}-match window)",
        fontsize=13,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig1_learning_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_final_performance_bar(data: dict):
    labels, means, stds = [], [], []
    for key, meta in EXPERIMENT_META.items():
        if key not in data:
            continue
        scores = data[key]["performance_scores"]
        tail = scores[-50:] if len(scores) >= 50 else scores
        labels.append(meta["label"].replace(", ", "\n"))
        means.append(float(np.mean(tail)))
        stds.append(float(np.std(tail)))

    colors = [EXPERIMENT_META[k]["color"] for k in EXPERIMENT_META if k in data]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=6, color=colors, alpha=0.85,
                  edgecolor="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Mean Performance Score (last 50 matches)", fontsize=11)
    ax.set_title(
        "Final Performance Comparison — Three Experimental Conditions",
        fontsize=13,
    )
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig2_final_performance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_loss_curves(data: dict):
    fig, ax = plt.subplots(figsize=(10, 4))
    for key, meta in EXPERIMENT_META.items():
        if key not in data:
            continue
        losses = data[key].get("episode_losses", [])
        if not losses:
            continue
        if len(losses) >= WINDOW:
            smoothed = _smooth(losses)
            ax.plot(np.arange(WINDOW - 1, len(losses)), smoothed,
                    label=meta["label"], color=meta["color"],
                    linestyle=meta["linestyle"], linewidth=2)
        else:
            ax.plot(losses, label=meta["label"], color=meta["color"],
                    linestyle=meta["linestyle"])

    ax.set_xlabel("Match", fontsize=12)
    ax.set_ylabel("Mean Training Loss (MSE)", fontsize=12)
    ax.set_title("Training Loss Curves", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig3_loss_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_epsilon_decay(data: dict):
    fig, ax = plt.subplots(figsize=(8, 3))
    for key, meta in EXPERIMENT_META.items():
        if key not in data:
            continue
        n = len(data[key]["performance_scores"])
        # Reconstruct epsilon curve from decay parameters
        eps = 1.0
        eps_vals = [eps]
        for _ in range(n - 1):
            eps = max(0.05, eps * 0.99)
            eps_vals.append(eps)
        ax.plot(eps_vals, label=meta["label"], color=meta["color"],
                linestyle=meta["linestyle"], linewidth=1.5)

    ax.set_xlabel("Match", fontsize=12)
    ax.set_ylabel("Epsilon (exploration rate)", fontsize=12)
    ax.set_title("Epsilon Decay Schedule", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig4_epsilon_decay.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def print_summary_table(data: dict):
    print("\n" + "="*70)
    print(f"  {'Agent':<45} {'Mean':>8}  {'Std':>8}  {'Last50':>8}")
    print("="*70)
    for key, meta in EXPERIMENT_META.items():
        if key not in data:
            print(f"  {meta['label']:<45}  (no data)")
            continue
        scores = data[key]["performance_scores"]
        tail = scores[-50:] if len(scores) >= 50 else scores
        print(
            f"  {meta['label']:<45} "
            f"{np.mean(scores):>8.4f}  "
            f"{np.std(scores):>8.4f}  "
            f"{np.mean(tail):>8.4f}"
        )
    print("="*70)


if __name__ == "__main__":
    if not MATPLOTLIB_OK:
        raise SystemExit(1)

    data = load_results()
    if not data:
        print("[ERROR] No result files found in results/. Run train.py first.")
        raise SystemExit(1)

    print(f"\nGenerating figures for {len(data)} experiment(s)...\n")
    plot_learning_curves(data)
    plot_final_performance_bar(data)
    plot_loss_curves(data)
    plot_epsilon_decay(data)
    print_summary_table(data)
    print(f"\nAll figures saved to {FIGURES_DIR}/")
