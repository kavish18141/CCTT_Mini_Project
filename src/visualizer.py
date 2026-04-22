"""
Results Visualization
Generates all charts for the research paper and dashboard.
"""

import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

COLORS = {
    "ABC":    "#1a6fc4",
    "PSO":    "#e05c2a",
    "GA":     "#2a9d3e",
    "RR":     "#9b59b6",
    "MinMin": "#c4a217",
}
HATCHES = {"ABC": "", "PSO": "//", "GA": "xx", "RR": "..", "MinMin": "oo"}
ALGORITHMS = ["ABC", "PSO", "GA", "MinMin", "RR"]


def _savefig(fig, name, dpi=180):
    os.makedirs("results/figures", exist_ok=True)
    path = f"results/figures/{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_convergence(all_results):
    """Convergence curves for all scenarios (ABC only)."""
    scenarios = list(all_results.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for idx, (label, data) in enumerate(all_results.items()):
        ax = axes[idx]
        hist = data.get("abc_convergence", [])
        ax.plot(hist, color=COLORS["ABC"], linewidth=2, label="ABC")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cycle", fontsize=10)
        ax.set_ylabel("Best Fitness", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle("ABC Convergence Across Scenarios", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _savefig(fig, "convergence")


def plot_makespan_comparison(all_results):
    """Grouped bar chart: makespan across all algorithms × scenarios."""
    scenarios = list(all_results.keys())
    n_sc  = len(scenarios)
    n_alg = len(ALGORITHMS)
    x     = np.arange(n_sc)
    width = 0.14

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, alg in enumerate(ALGORITHMS):
        means = []
        stds  = []
        for label in scenarios:
            vals = all_results[label]["results"][alg]["makespan"]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        offset = (i - n_alg / 2 + 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds,
                      label=alg, color=COLORS[alg], hatch=HATCHES[alg],
                      capsize=4, edgecolor="white", alpha=0.88)

    ax.set_xlabel("Scenario", fontsize=11)
    ax.set_ylabel("Makespan (s)", fontsize=11)
    ax.set_title("Makespan Comparison — ABC vs Baselines", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.strip() for s in scenarios], fontsize=9)
    ax.legend(fontsize=9, framealpha=0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return _savefig(fig, "makespan_comparison")


def plot_energy_comparison(all_results):
    """Grouped bar chart: energy consumption."""
    scenarios = list(all_results.keys())
    n_sc  = len(scenarios)
    n_alg = len(ALGORITHMS)
    x     = np.arange(n_sc)
    width = 0.14

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, alg in enumerate(ALGORITHMS):
        means = [np.mean(all_results[lb]["results"][alg]["energy"]) for lb in scenarios]
        stds  = [np.std(all_results[lb]["results"][alg]["energy"])  for lb in scenarios]
        offset = (i - n_alg / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds,
               label=alg, color=COLORS[alg], hatch=HATCHES[alg],
               capsize=4, edgecolor="white", alpha=0.88)

    ax.set_xlabel("Scenario", fontsize=11)
    ax.set_ylabel("Energy Consumption (W)", fontsize=11)
    ax.set_title("Energy Consumption Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.strip() for s in scenarios], fontsize=9)
    ax.legend(fontsize=9, framealpha=0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return _savefig(fig, "energy_comparison")


def plot_sla_comparison(all_results):
    """SLA violation rate radar/grouped bar."""
    scenarios = list(all_results.keys())
    n_sc  = len(scenarios)
    n_alg = len(ALGORITHMS)
    x     = np.arange(n_sc)
    width = 0.14

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, alg in enumerate(ALGORITHMS):
        means = [np.mean(all_results[lb]["results"][alg]["sla"]) for lb in scenarios]
        offset = (i - n_alg / 2 + 0.5) * width
        ax.bar(x + offset, means, width,
               label=alg, color=COLORS[alg], hatch=HATCHES[alg],
               edgecolor="white", alpha=0.88)

    ax.set_xlabel("Scenario", fontsize=11)
    ax.set_ylabel("SLA Violation Rate (%)", fontsize=11)
    ax.set_title("SLA Violation Rate Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.strip() for s in scenarios], fontsize=9)
    ax.legend(fontsize=9, framealpha=0.5)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return _savefig(fig, "sla_comparison")


def plot_fitness_boxplot(all_results):
    """Box plots of fitness distributions for a chosen scenario."""
    label = list(all_results.keys())[1]   # use Medium scenario
    data  = all_results[label]["results"]

    fig, ax = plt.subplots(figsize=(9, 5))
    vals  = [data[alg]["fitness"] for alg in ALGORITHMS]
    bp    = ax.boxplot(vals, patch_artist=True, notch=False,
                       medianprops=dict(color="black", linewidth=2))
    for patch, alg in zip(bp["boxes"], ALGORITHMS):
        patch.set_facecolor(COLORS[alg])
        patch.set_alpha(0.8)

    ax.set_xticklabels(ALGORITHMS)
    ax.set_ylabel("Fitness Value", fontsize=11)
    ax.set_title(f"Fitness Distribution — {label}", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return _savefig(fig, "fitness_boxplot")


def plot_all_convergences(all_results):
    """ABC vs PSO vs GA convergence on one scenario."""
    label = list(all_results.keys())[2]
    sc_data = all_results[label]

    fig, ax = plt.subplots(figsize=(9, 5))
    abc_hist = sc_data.get("abc_convergence", [])
    ax.plot(abc_hist, color=COLORS["ABC"], linewidth=2.5, label="ABC (proposed)")

    ax.set_xlabel("Iteration / Cycle", fontsize=11)
    ax.set_ylabel("Best Fitness", fontsize=11)
    ax.set_title(f"Convergence Comparison — {label}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return _savefig(fig, "convergence_comparison")


def generate_all_plots(results_path="results/experiment_results.json"):
    with open(results_path) as f:
        all_results = json.load(f)

    paths = []
    paths.append(plot_convergence(all_results))
    paths.append(plot_makespan_comparison(all_results))
    paths.append(plot_energy_comparison(all_results))
    paths.append(plot_sla_comparison(all_results))
    paths.append(plot_fitness_boxplot(all_results))
    paths.append(plot_all_convergences(all_results))
    print(f"\n  All {len(paths)} figures generated.")
    return paths


if __name__ == "__main__":
    generate_all_plots()
