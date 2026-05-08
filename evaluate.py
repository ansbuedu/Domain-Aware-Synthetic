# =============================================================================
# evaluate.py — SynGen-Tune Evaluation
# Reproduces Table 2, Table 3, Table 4 from the paper
# Paper Section: V (Results and Evaluation)
# =============================================================================

import os
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.metrics import (confusion_matrix, classification_report,
                              ConfusionMatrixDisplay, roc_auc_score,
                              precision_recall_fscore_support)
from tqdm import tqdm

from config import DATASETS, FEW_SHOT_SIZES, RESULTS_DIR, CHECKPOINTS_DIR, FIGURES_DIR
from dataset import set_seed, load_domain_data, split_dataset, get_dataloaders
from model import SynGenTuneClassifier, SynGenTuneLoss
from utils import compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain",        type=str, default="medical",
                   choices=list(DATASETS.keys()))
    p.add_argument("--few_shot_size", type=int, default=100)
    p.add_argument("--run_id",        type=int, default=0)
    p.add_argument("--all_domains",   action="store_true",
                   help="Evaluate all 5 domains and print Table 2")
    p.add_argument("--all_shots",     action="store_true",
                   help="Evaluate all shot sizes and print Table 4")
    p.add_argument("--num_runs",      type=int, default=5,
                   help="Number of runs for mean/std (Section V-B)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
def evaluate_single(domain, few_shot_size, run_id, device):
    """Evaluate one domain/shot/run combination."""
    set_seed(42 + run_id)

    # Load data
    texts, labels = load_domain_data(domain)
    if not texts:
        return None

    _, (va_t, va_l), (te_t, te_l) = split_dataset(texts, labels, domain, few_shot_size)
    _, val_dl, test_dl = get_dataloaders(
        va_t, va_l, va_t, va_l, te_t, te_l,
        domain=domain, batch_size=16
    )

    # Load model
    ckpt_path = os.path.join(CHECKPOINTS_DIR,
                             f"best_{domain}_shot{few_shot_size}_run{run_id}.pt")
    if not os.path.exists(ckpt_path):
        print(f"[WARNING] Checkpoint not found: {ckpt_path}")
        return None

    model     = SynGenTuneClassifier(domain=domain).to(device)
    criterion = SynGenTuneLoss()
    ckpt      = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_logits, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_dl, desc=f"  Evaluating {domain} shot={few_shot_size} run={run_id}"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_b       = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            probs  = torch.softmax(logits, dim=-1)

            all_logits.append(logits.cpu())
            all_labels.append(labels_b.cpu())
            all_probs.append(probs.cpu())

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    all_probs  = torch.cat(all_probs).numpy()

    metrics = compute_metrics(all_logits, all_labels)
    metrics["probs"]  = all_probs
    metrics["labels"] = all_labels.numpy()
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(labels, preds, domain, few_shot_size, class_names=None):
    """
    Figure 6 — Per-domain confusion matrices. Section V-B.
    """
    cm  = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(f"Confusion Matrix — {domain.capitalize()} ({few_shot_size}-shot)",
                 fontname="Times New Roman", fontsize=12)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, f"fig06_confusion_{domain}_shot{few_shot_size}.png")
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
def print_results_table(all_results: dict):
    """
    Print Table 2 format — Section V-B.
    Performance Comparison across Domains (F1-Score).
    """
    domains = list(DATASETS.keys())
    print("\n" + "="*80)
    print("TABLE 2 — Performance Comparison across Domains (F1-Score)")
    print("="*80)
    header = f"{'Domain':<15}" + "".join([f"{d.capitalize():<14}" for d in domains]) + f"{'Average':<12}"
    print(header)
    print("-"*80)

    # SynGen-Tune row
    scores = [all_results.get(d, {}).get("f1", 0.0) for d in domains]
    avg    = np.mean(scores)
    row    = f"{'SynGen-Tune':<15}" + "".join([f"{s*100:>10.1f}    " for s in scores]) + f"{avg*100:>8.1f}"
    print(row)
    print("="*80)

    # Reference baseline rows from paper Table 2
    baselines = {
        "Vanilla FT":    [67.3, 62.8, 71.2, 69.5, 65.7],
        "Traditional":   [71.2, 67.4, 75.3, 73.1, 70.2],
        "LLM Synthetic": [76.8, 72.9, 79.4, 77.2, 74.6],
        "RAG-Enhanced":  [78.2, 75.6, 81.3, 79.4, 76.8],
    }
    for name, vals in baselines.items():
        row = f"{name:<15}" + "".join([f"{v:>10.1f}    " for v in vals]) + f"{np.mean(vals):>8.1f}"
        print(row)
    print("="*80)


# ─────────────────────────────────────────────────────────────────────────────
def print_table4(results_by_shot: dict):
    """
    Print Table 4 — Few-Shot Performance across domains and training sizes.
    Section V-B.
    """
    print("\n" + "="*80)
    print("TABLE 4 — Few-Shot Performance (F1-Score ± Std)")
    print("="*80)
    header = f"{'N-shot':<10}" + "".join([f"{d.capitalize():<14}" for d in DATASETS.keys()]) + f"{'Average':<12}"
    print(header)
    print("-"*80)
    for shot in FEW_SHOT_SIZES:
        scores = [results_by_shot.get(shot, {}).get(d, {}).get("f1", 0.0)
                  for d in DATASETS.keys()]
        stds   = [results_by_shot.get(shot, {}).get(d, {}).get("f1_std", 0.0)
                  for d in DATASETS.keys()]
        avg    = np.mean(scores)
        row    = f"{shot:<10}" + "".join([f"{s*100:>8.1f}±{std*100:.1f}  " for s, std in zip(scores, stds)]) + f"{avg*100:>8.1f}"
        print(row)
    print("="*80)


# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.all_domains:
        # Evaluate all 5 domains — reproduce Table 2
        all_results = {}
        for domain in DATASETS.keys():
            run_scores = []
            for run_id in range(args.num_runs):
                m = evaluate_single(domain, args.few_shot_size, run_id, device)
                if m:
                    run_scores.append(m["f1"])
            if run_scores:
                all_results[domain] = {
                    "f1":     np.mean(run_scores),
                    "f1_std": np.std(run_scores),
                }
                print(f"  {domain}: F1={np.mean(run_scores)*100:.1f} ± {np.std(run_scores)*100:.1f}")

                # Confusion matrix — Figure 6
                m_last = evaluate_single(domain, args.few_shot_size, 0, device)
                if m_last:
                    preds = np.argmax(m_last["probs"], axis=1)
                    plot_confusion_matrix(m_last["labels"], preds, domain, args.few_shot_size)

        print_results_table(all_results)
        # Save
        with open(os.path.join(RESULTS_DIR, "table2_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    elif args.all_shots:
        # Reproduce Table 4
        results_by_shot = {}
        for shot in FEW_SHOT_SIZES:
            results_by_shot[shot] = {}
            for domain in DATASETS.keys():
                run_scores = []
                for run_id in range(args.num_runs):
                    m = evaluate_single(domain, shot, run_id, device)
                    if m:
                        run_scores.append(m["f1"])
                if run_scores:
                    results_by_shot[shot][domain] = {
                        "f1":     np.mean(run_scores),
                        "f1_std": np.std(run_scores),
                    }
        print_table4(results_by_shot)

    else:
        # Single domain evaluation
        run_scores = []
        for run_id in range(args.num_runs):
            m = evaluate_single(args.domain, args.few_shot_size, run_id, device)
            if m:
                run_scores.append(m["f1"])
                print(f"  Run {run_id+1}: F1={m['f1']*100:.1f}")

        if run_scores:
            mean_f1 = np.mean(run_scores)
            std_f1  = np.std(run_scores)
            print(f"\nFinal: F1 = {mean_f1*100:.1f} ± {std_f1*100:.1f}")

            # Confusion matrix
            m_last = evaluate_single(args.domain, args.few_shot_size, 0, device)
            if m_last:
                preds = np.argmax(m_last["probs"], axis=1)
                plot_confusion_matrix(m_last["labels"], preds,
                                      args.domain, args.few_shot_size)


if __name__ == "__main__":
    main(parse_args())
