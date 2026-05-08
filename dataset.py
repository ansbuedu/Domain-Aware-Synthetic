# =============================================================================
# dataset.py — SynGen-Tune Dataset Loading, Preprocessing, Splitting
# Paper Section: V-A (Experimental Setup), Section 5.1.2 (Pre-processing)
# =============================================================================

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from config import DATASETS, SPLIT_RATIOS, RANDOM_SEED, FEW_SHOT_SIZES, REPRODUCIBILITY

# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility — Section V-A
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = REPRODUCIBILITY["cudnn_deterministic"]
    torch.backends.cudnn.benchmark     = REPRODUCIBILITY["cudnn_benchmark"]

set_seed()

# ─────────────────────────────────────────────────────────────────────────────
# Pre-processing — Section 5.1.2, Table 2
# Applied identically to real and synthetic data
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_text(text: str, domain: str) -> str:
    """
    Per-domain preprocessing as described in Section 5.1.2 Table 2.
    - Medical:    lowercase applied
    - Legal:      preserve §, para., clause markers — no lowercase
    - Financial:  preserve %, $, ratios, decimals — no lowercase
    - Technical:  preserve code tokens — no lowercase
    - Scientific: preserve scientific notation — no lowercase
    """
    cfg = DATASETS[domain]

    # Lowercasing — only Medical domain (Section 5.1.2)
    if cfg.get("lowercase", False):
        text = text.lower()

    # Strip excessive whitespace — applied to all domains
    text = " ".join(text.split())

    # Numeric handling — preserved without normalization (Section 5.1.2)
    # Special characters preserved — no removal of %, $, §, para.
    # (no stripping of domain-specific symbols)

    return text


# ─────────────────────────────────────────────────────────────────────────────
# Tokenizer loader
# ─────────────────────────────────────────────────────────────────────────────
_tokenizer_cache = {}

def get_tokenizer(domain: str):
    tokenizer_name = DATASETS[domain]["tokenizer"]
    if tokenizer_name not in _tokenizer_cache:
        _tokenizer_cache[tokenizer_name] = AutoTokenizer.from_pretrained(tokenizer_name)
    return _tokenizer_cache[tokenizer_name]


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────
class DomainNLPDataset(Dataset):
    """
    Generic NLP dataset for all five domains.
    Handles tokenization with per-domain max_length — Section 5.1.2.
    """

    def __init__(self, texts, labels, domain: str, is_synthetic: bool = False):
        self.domain       = domain
        self.is_synthetic = is_synthetic
        self.labels       = labels
        self.tokenizer    = get_tokenizer(domain)
        self.max_length   = DATASETS[domain]["max_length"]

        # Preprocess — Section 5.1.2 (applied identically to real and synthetic)
        self.texts = [preprocess_text(t, domain) for t in texts]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset splitting — Section V-A (60/20/20, seed=42)
# ─────────────────────────────────────────────────────────────────────────────
def split_dataset(texts, labels, domain: str, few_shot_size: int = None):
    """
    Split into 60/20/20 train/val/test using fixed seed=42.
    Optionally subsample train to few_shot_size for few-shot experiments.
    Section V-A: few_shot_size in [50, 100, 200, 500].
    """
    assert len(texts) == len(labels)
    n = len(texts)

    indices = list(range(n))
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(indices)

    train_end = int(n * SPLIT_RATIOS["train"])
    val_end   = train_end + int(n * SPLIT_RATIOS["val"])

    train_idx = indices[:train_end]
    val_idx   = indices[train_end:val_end]
    test_idx  = indices[val_end:]

    # Few-shot subsampling — Section V-A
    if few_shot_size is not None:
        train_idx = train_idx[:few_shot_size]

    def subset(idx):
        return [texts[i] for i in idx], [labels[i] for i in idx]

    train_texts, train_labels = subset(train_idx)
    val_texts,   val_labels   = subset(val_idx)
    test_texts,  test_labels  = subset(test_idx)

    # Save split indices as JSON — Section V-A (reproducibility)
    splits_dir = os.path.join("data", "splits")
    os.makedirs(splits_dir, exist_ok=True)
    split_file = os.path.join(splits_dir, f"{domain}_splits.json")
    with open(split_file, "w") as f:
        json.dump({
            "train": train_idx,
            "val":   val_idx,
            "test":  test_idx,
            "seed":  RANDOM_SEED,
            "few_shot_size": few_shot_size,
        }, f, indent=2)

    return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────
def get_dataloaders(
    train_texts, train_labels,
    val_texts,   val_labels,
    test_texts,  test_labels,
    domain: str,
    batch_size: int = 16,
    synthetic_texts=None, synthetic_labels=None,
    synthetic_ratio: float = 0.5,
):
    """
    Build DataLoaders. Optionally mix synthetic data into training set
    at ratio alpha_t (static version; AFSTE handles dynamic version).
    Section III-C.
    """
    if synthetic_texts and synthetic_ratio > 0.0:
        n_syn = int(len(train_texts) * synthetic_ratio / (1 - synthetic_ratio))
        n_syn = min(n_syn, len(synthetic_texts))
        syn_subset_t = synthetic_texts[:n_syn]
        syn_subset_l = synthetic_labels[:n_syn]
        combined_texts  = train_texts  + syn_subset_t
        combined_labels = train_labels + syn_subset_l
    else:
        combined_texts  = train_texts
        combined_labels = train_labels

    train_ds = DomainNLPDataset(combined_texts,  combined_labels, domain)
    val_ds   = DomainNLPDataset(val_texts,       val_labels,      domain)
    test_ds  = DomainNLPDataset(test_texts,      test_labels,     domain)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_dl, val_dl, test_dl


# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace dataset loader helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_mednli(data_dir: str):
    """Load MedNLI from HuggingFace datasets."""
    try:
        from datasets import load_dataset
        ds = load_dataset("bigbio/mednli", trust_remote_code=True)
        label_map = {"entailment": 0, "neutral": 1, "contradiction": 2}
        texts  = [f"{ex['premise']} [SEP] {ex['hypothesis']}" for ex in ds["train"]]
        labels = [label_map[ex["label"]] for ex in ds["train"]]
        return texts, labels
    except Exception as e:
        print(f"[WARNING] Could not load MedNLI: {e}")
        print("Please download MedNLI from: https://jgc128.github.io/mednli/")
        return [], []


def load_scierc(data_dir: str):
    """Load SciERC from HuggingFace datasets."""
    try:
        from datasets import load_dataset
        ds = load_dataset("scierc", trust_remote_code=True)
        texts, labels = [], []
        for ex in ds["train"]:
            texts.append(" ".join(ex["tokens"]))
            labels.append(0)  # Adjust label extraction per task
        return texts, labels
    except Exception as e:
        print(f"[WARNING] Could not load SciERC: {e}")
        return [], []


def load_domain_data(domain: str, data_dir: str = "data"):
    """
    Master loader. Returns (texts, labels) for the given domain.
    Download instructions printed if data not found.
    """
    loaders = {
        "medical":    load_mednli,
        "scientific": load_scierc,
    }
    if domain in loaders:
        return loaders[domain](data_dir)

    # For other domains, expect pre-downloaded JSON files
    path = os.path.join(data_dir, domain, "data.json")
    if not os.path.exists(path):
        print(f"[INFO] Please download {DATASETS[domain]['name']} from: {DATASETS[domain]['url']}")
        print(f"[INFO] Place data.json in: {os.path.dirname(path)}")
        return [], []

    with open(path) as f:
        data = json.load(f)
    texts  = [item["text"]  for item in data]
    labels = [item["label"] for item in data]
    return texts, labels
