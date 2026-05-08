# =============================================================================
# utils.py — Helper Functions, Metrics, Visualization
# =============================================================================

import os
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from config import RESULTS_DIR, FIGURES_DIR, DATASETS

# IEEE figure standards — Section V-A
plt.rcParams.update({
    "font.family":      "Times New Roman",
    "font.size":        10,
    "axes.labelsize":   10,
    "axes.titlesize":   11,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "figure.dpi":       600,
    "savefig.dpi":      600,
    "savefig.bbox":     "tight",
})

DOMAIN_COLORS = {
    "medical":    "#1f77b4",
    "legal":      "#ff7f0e",
    "financial":  "#2ca02c",
    "technical":  "#d62728",
    "scientific": "#9467bd",
}


# ─────────────────────────────────────────────────────────────────────────────
# Metrics — Section V-A (macro-averaged F1)
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """
    Compute macro-averaged F1, Precision, Recall, Accuracy.
    Macro-averaging chosen to avoid majority-class inflation — Section V-A.
    """
    preds = torch.argmax(logits, dim=-1).numpy()
    labs  = labels.numpy()
    return {
        "f1":        f1_score(labs, preds, average="macro", zero_division=0),
        "precision": precision_score(labs, preds, average="macro", zero_division=0),
        "recall":    recall_score(labs, preds, average="macro", zero_division=0),
        "accuracy":  accuracy_score(labs, preds),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Save results
# ─────────────────────────────────────────────────────────────────────────────
def save_results(results: dict, domain: str, few_shot_size: int, run_id: int):
    path = os.path.join(RESULTS_DIR, f"{domain}_shot{few_shot_size}_run{run_id}.json")
    with open(path, "w") as f:
        # Remove numpy arrays for JSON serialization
        clean = {k: (v.tolist() if hasattr(v, "tolist") else v)
                 for k, v in results.items() if k not in ["probs", "labels"]}
        json.dump(clean, f, indent=2)
    print(f"  Results saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Training Loss Curves (Section V-A)
# ─────────────────────────────────────────────────────────────────────────────
def plot_training_curves(history_by_domain: dict, few_shot_size: int = 100):
    """
    Figure 4: Training loss curves for all 5 domains.
    Convergence per Equation 25.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))

    for domain, history in history_by_domain.items():
        epochs      = [h["epoch"]      for h in history]
        train_loss  = [h["train_loss"] for h in history]
        val_loss    = [h["val_loss"]   for h in history]
        color = DOMAIN_COLORS.get(domain, "gray")

        axes[0].plot(epochs, train_loss, label=domain.capitalize(), color=color, linewidth=1.5)
        axes[1].plot(epochs, val_loss,   label=domain.capitalize(), color=color, linewidth=1.5)

    for ax, title in zip(axes, ["Training Loss", "Validation Loss"]):
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("Loss",  fontsize=8)
        ax.set_title(title,    fontsize=10)
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.0), fontsize=7)
        ax.grid(True, alpha=0.3, linewidth=0.5)

    fig.suptitle(f"Figure 4: Training Loss Curves ({few_shot_size}-shot)", fontsize=11)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig04_training_loss_curves.png")
    plt.savefig(path, dpi=600)
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — Few-Shot Performance (Section V-B)
# ─────────────────────────────────────────────────────────────────────────────
def plot_few_shot_performance(results_by_shot: dict):
    """
    Figure 5: F1 vs. labeled example count (50-500) across 5 domains.
    Dashed baseline at F1=78.3 (RAG-Enhanced ceiling).
    """
    shot_sizes = [50, 100, 200, 500]
    fig, ax    = plt.subplots(figsize=(7.16, 4.0))

    for domain in DATASETS.keys():
        scores = [results_by_shot.get(s, {}).get(domain, {}).get("f1", 0.0) * 100
                  for s in shot_sizes]
        ax.plot(shot_sizes, scores,
                label=domain.capitalize(),
                color=DOMAIN_COLORS[domain],
                marker="o", markersize=6, linewidth=1.5)

    # Dashed baseline — RAG-Enhanced at 78.3, Section V-B
    ax.axhline(y=78.3, color="black", linestyle="--", linewidth=1.2,
               label="RAG-Enhanced baseline (78.3)")

    ax.set_xlabel("Number of Labeled Training Examples", fontsize=10)
    ax.set_ylabel("F1-Score (%)",                         fontsize=10)
    ax.set_title("Figure 5: Few-Shot Performance vs. Labeled Example Count", fontsize=11)
    ax.set_xticks(shot_sizes)
    ax.set_xticklabels([str(s) for s in shot_sizes])
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_ylim(60, 95)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig05_few_shot_performance.png")
    plt.savefig(path, dpi=600)
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 — Computational Efficiency (Section V-C, Table 5/6)
# ─────────────────────────────────────────────────────────────────────────────
def plot_computational_efficiency():
    """
    Figure 7: 3-panel bar chart — training time, GPU memory, inference latency.
    Data from Table 5/6 (now Table 6/7 after renumbering).
    """
    methods = ["Vanilla FT", "Traditional", "LLM Synthetic",
               "Meta-Learning", "RAG-Enhanced", "SynGen-Tune"]
    colors  = ["#aec7e8", "#aec7e8", "#aec7e8", "#aec7e8", "#aec7e8", "#1f77b4"]

    # Table 5 data — Section V-C
    train_time = [2.3, 3.7, 8.2, 6.9, 5.4, 4.1]
    gpu_memory = [8.2, 9.8, 15.6, 12.4, 18.9, 11.7]
    inference  = [12.4, 14.1, 18.7, 16.3, 21.2, 15.8]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.2))
    data_list  = [train_time, gpu_memory, inference]
    ylabels    = ["Training Time (h)", "GPU Memory (GB)", "Inference Latency (ms)"]
    titles     = ["Training Time", "GPU Memory", "Inference Latency"]

    for ax, data, ylabel, title in zip(axes, data_list, ylabels, titles):
        bars = ax.bar(range(len(methods)), data, color=colors, edgecolor="black",
                      linewidth=0.5, width=0.6)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title,   fontsize=9)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        # Annotate SynGen-Tune bar
        ax.bar([5], [data[5]], color="#1f77b4", edgecolor="black", linewidth=0.8, width=0.6)

    fig.suptitle("Figure 7: Computational Efficiency Comparison", fontsize=11)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig07_computational_efficiency.png")
    plt.savefig(path, dpi=600)
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 8 — Scalability Analysis (Section V-F, Table 11/12)
# ─────────────────────────────────────────────────────────────────────────────
def plot_scalability():
    """
    Figure 8: F1 and training time vs. synthetic data multiplier.
    Data from Table 11 (now Table 12 after renumbering).
    """
    multipliers = [1, 2, 5, 10, 20]
    f1_scores   = [83.2, 85.8, 88.1, 89.3, 89.5]
    train_times = [2.1,  2.9,  4.1,  7.8, 15.4]

    fig, ax1 = plt.subplots(figsize=(5.0, 3.5))
    ax2 = ax1.twinx()

    ax1.plot(multipliers, f1_scores, "b-o", linewidth=1.5, markersize=6,
             label="Avg F1 Score")
    ax2.plot(multipliers, train_times, "r--s", linewidth=1.5, markersize=6,
             label="Training Time (h)")

    ax1.set_xlabel("Synthetic Data Multiplier (×real)", fontsize=10)
    ax1.set_ylabel("Average F1 Score (%)",  fontsize=10, color="blue")
    ax2.set_ylabel("Training Time (hours)", fontsize=10, color="red")
    ax1.set_title("Figure 8: Scalability Analysis", fontsize=11)
    ax1.set_xticks(multipliers)
    ax1.set_xticklabels([f"{m}×" for m in multipliers])
    ax1.tick_params(axis="y", labelcolor="blue")
    ax2.tick_params(axis="y", labelcolor="red")
    ax1.grid(True, alpha=0.3, linewidth=0.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="lower right", fontsize=8)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig08_scalability_analysis.png")
    plt.savefig(path, dpi=600)
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Generate all paper figures from reported data
# ─────────────────────────────────────────────────────────────────────────────
def generate_paper_figures():
    """Generate Figures 7 and 8 directly from paper-reported data."""
    print("\n[Generating paper figures from reported data...]")
    plot_computational_efficiency()
    plot_scalability()
    print("Done. Figures saved in:", FIGURES_DIR)


if __name__ == "__main__":
    generate_paper_figures()
