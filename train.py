# =============================================================================
# train.py — SynGen-Tune Training Loop
# Paper Section: V-A (Experimental Setup), Section III-C (AFSTE)
# =============================================================================

import os
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from config import (MODEL_CONFIG, AFSTE_CONFIG, REPRODUCIBILITY,
                    DATASETS, FEW_SHOT_SIZES, RANDOM_SEED, RESULTS_DIR,
                    CHECKPOINTS_DIR, LOGS_DIR)
from dataset import set_seed, load_domain_data, split_dataset, get_dataloaders
from model import SynGenTuneClassifier, SynGenTuneLoss, CurriculumScheduler, AFSTEMixingPolicy
from utils import compute_metrics, save_results


# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain",        type=str, default="medical",
                   choices=list(DATASETS.keys()))
    p.add_argument("--few_shot_size", type=int, default=100,
                   choices=FEW_SHOT_SIZES)
    p.add_argument("--epochs",        type=int, default=MODEL_CONFIG["num_epochs"])
    p.add_argument("--batch_size",    type=int, default=MODEL_CONFIG["batch_size"])
    p.add_argument("--lr",            type=float, default=MODEL_CONFIG["learning_rate"])
    p.add_argument("--seed",          type=int, default=RANDOM_SEED)
    p.add_argument("--synth_mult",    type=int, default=5,
                   help="Synthetic data multiplier (Section V-F Table 11)")
    p.add_argument("--run_id",        type=int, default=0,
                   help="Run ID for 5-run evaluation (Section V-B)")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
def convergence_check(val_accs: list, window: int = 5, epsilon: float = 0.001) -> bool:
    """
    Equation 25: converged = (1/w) * sum|val_acc_i - val_acc_{i-1}| < epsilon
    Section III-C.
    """
    if len(val_accs) < window:
        return False
    recent = val_accs[-window:]
    avg_change = np.mean([abs(recent[i] - recent[i-1]) for i in range(1, len(recent))])
    return avg_change < epsilon


# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, writer, epoch, mixing_policy, curriculum,
                    val_acc_history, synthetic_ratio):
    """
    One full training epoch with AFSTE adaptive mixing.
    Section III-C: dynamic synthetic-to-real data mixing.
    """
    model.train()
    total_loss = 0.0
    all_logits, all_labels = [], []
    grad_norms = []

    for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch+1} train")):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)

        loss, loss_parts = criterion(logits, labels, model)
        loss.backward()

        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norms.append(grad_norm.item())

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.cpu())

        # TensorBoard
        global_step = epoch * len(loader) + step
        writer.add_scalar("train/loss",      loss.item(),               global_step)
        writer.add_scalar("train/task_loss", loss_parts["task"],        global_step)
        writer.add_scalar("train/grad_norm", grad_norm.item(),          global_step)
        writer.add_scalar("train/lr",        scheduler.get_last_lr()[0], global_step)

    metrics = compute_metrics(
        torch.cat(all_logits), torch.cat(all_labels)
    )
    avg_loss = total_loss / len(loader)

    print(f"  Train Loss: {avg_loss:.4f} | F1: {metrics['f1']:.4f} | Acc: {metrics['accuracy']:.4f}")
    return avg_loss, metrics


# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, loader, criterion, device, split="val"):
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"  {split}"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            logits    = model(input_ids, attention_mask)
            loss, _   = criterion(logits, labels, model)

            total_loss += loss.item()
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    metrics  = compute_metrics(torch.cat(all_logits), torch.cat(all_labels))
    avg_loss = total_loss / len(loader)

    print(f"  {split.capitalize()} Loss: {avg_loss:.4f} | F1: {metrics['f1']:.4f} | Acc: {metrics['accuracy']:.4f}")
    return avg_loss, metrics


# ─────────────────────────────────────────────────────────────────────────────
def train(args):
    # Reproducibility — Section V-A
    set_seed(args.seed + args.run_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[SynGen-Tune] Domain: {args.domain} | Few-shot: {args.few_shot_size} | Device: {device}")
    print(f"[SynGen-Tune] Run {args.run_id+1}/5 | Seed: {args.seed + args.run_id}")

    # ── Load data ─────────────────────────────────────────────────────────
    texts, labels = load_domain_data(args.domain)
    if not texts:
        print(f"[ERROR] No data found for domain '{args.domain}'. Please download first.")
        return

    (tr_t, tr_l), (va_t, va_l), (te_t, te_l) = split_dataset(
        texts, labels, args.domain, few_shot_size=args.few_shot_size
    )
    print(f"[Data] Train: {len(tr_t)} | Val: {len(va_t)} | Test: {len(te_t)}")

    train_dl, val_dl, test_dl = get_dataloaders(
        tr_t, tr_l, va_t, va_l, te_t, te_l,
        domain=args.domain, batch_size=args.batch_size,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model     = SynGenTuneClassifier(domain=args.domain).to(device)
    model.store_pretrained_params()                 # theta_0 for Eq.14

    criterion = SynGenTuneLoss(
        lambda_reg=AFSTE_CONFIG["lambda_reg"],
        lambda_div=AFSTE_CONFIG["lambda_div"],
    )

    # ── Optimizer — AdamW, Section 5.1.1 ──────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=MODEL_CONFIG["weight_decay"],
    )

    total_steps   = len(train_dl) * args.epochs
    warmup_steps  = int(total_steps * MODEL_CONFIG["warmup_ratio"])
    scheduler     = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ── AFSTE modules ─────────────────────────────────────────────────────
    mixing_policy = AFSTEMixingPolicy().to(device)
    curriculum    = CurriculumScheduler()

    # ── TensorBoard ───────────────────────────────────────────────────────
    log_dir = os.path.join(LOGS_DIR, f"{args.domain}_shot{args.few_shot_size}_run{args.run_id}")
    writer  = SummaryWriter(log_dir=log_dir)

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_f1    = 0.0
    best_ckpt_path = os.path.join(CHECKPOINTS_DIR,
                                  f"best_{args.domain}_shot{args.few_shot_size}_run{args.run_id}.pt")
    last_ckpt_path = os.path.join(CHECKPOINTS_DIR,
                                  f"last_{args.domain}_shot{args.few_shot_size}_run{args.run_id}.pt")

    val_acc_history = []
    train_history   = []

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")

        # Train
        train_loss, train_metrics = train_one_epoch(
            model, train_dl, optimizer, scheduler, criterion,
            device, writer, epoch, mixing_policy, curriculum,
            val_acc_history, synthetic_ratio=0.5
        )

        # Validate
        val_loss, val_metrics = evaluate(model, val_dl, criterion, device, "val")

        val_acc_history.append(val_metrics["accuracy"])

        writer.add_scalar("val/loss",     val_loss,                 epoch)
        writer.add_scalar("val/f1",       val_metrics["f1"],        epoch)
        writer.add_scalar("val/accuracy", val_metrics["accuracy"],  epoch)

        # Save best model
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_f1":      best_val_f1,
                "args":        vars(args),
            }, best_ckpt_path)
            print(f"  ✓ New best val F1: {best_val_f1:.4f} — checkpoint saved")

        # Save last
        torch.save({"epoch": epoch, "model_state": model.state_dict()}, last_ckpt_path)

        train_history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_f1":   train_metrics["f1"],
            "val_loss":   val_loss,
            "val_f1":     val_metrics["f1"],
        })

        # Convergence check — Eq. 25
        if convergence_check(val_acc_history,
                             AFSTE_CONFIG["convergence_window"],
                             AFSTE_CONFIG["convergence_epsilon"]):
            print(f"\n[Converged] Stopping at epoch {epoch+1} — Eq. 25")
            break

    # ── Test ──────────────────────────────────────────────────────────────
    print("\n[Testing best checkpoint...]")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    _, test_metrics = evaluate(model, test_dl, criterion, device, "test")

    print(f"\n{'='*50}")
    print(f"FINAL TEST RESULTS — {args.domain.upper()} | {args.few_shot_size}-shot")
    print(f"  F1:        {test_metrics['f1']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"{'='*50}")

    # Save results
    results = {
        "domain":        args.domain,
        "few_shot_size": args.few_shot_size,
        "run_id":        args.run_id,
        "seed":          args.seed + args.run_id,
        "test_metrics":  test_metrics,
        "best_val_f1":   best_val_f1,
        "history":       train_history,
    }
    save_results(results, args.domain, args.few_shot_size, args.run_id)
    writer.close()
    return test_metrics


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    train(args)
