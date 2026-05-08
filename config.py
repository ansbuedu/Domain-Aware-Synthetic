# =============================================================================
# config.py — SynGen-Tune Configuration
# Paper: "Domain Aware Synthetic Text Generation and Few Shot Learning in NLP
#         Based on the Neuro-Symbolic SynGen-Tune Framework"
# All hyperparameters match exactly what is reported in the paper.
# =============================================================================

import os

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
FIGURES_DIR     = os.path.join(BASE_DIR, "figures")
LOGS_DIR        = os.path.join(BASE_DIR, "logs")

for d in [DATA_DIR, CHECKPOINTS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# DATASETS — Section V-A, Table 1
# ─────────────────────────────────────────────────────────────────────────────
DATASETS = {
    "medical": {
        "name":       "MedNLI",
        "url":        "https://jgc128.github.io/mednli/",
        "hf_name":    "mednli",
        "local_path": os.path.join(DATA_DIR, "mednli"),
        "num_labels": 3,
        "vocab_size":  15432,
        "avg_length":  127.3,
        "tokenizer":  "bert-base-uncased",   # Section 5.1.2 Table 15
        "max_length":  256,                  # Section 5.1.2 Table 15
        "lowercase":   True,                 # Section 5.1.2 Table 15
    },
    "legal": {
        "name":       "LegalBERT",
        "url":        "https://huggingface.co/nlpaueb/legal-bert-base-uncased",
        "hf_name":    "lex_glue",
        "local_path": os.path.join(DATA_DIR, "legal"),
        "num_labels": 7,
        "vocab_size":  18765,
        "avg_length":  234.7,
        "tokenizer":  "bert-base-uncased",   # Section 5.1.2 Table 15
        "max_length":  512,                  # Section 5.1.2 Table 15
        "lowercase":   False,
    },
    "financial": {
        "name":       "FinQA",
        "url":        "https://finqasite.github.io/",
        "hf_name":    "ibm/finqa",
        "local_path": os.path.join(DATA_DIR, "finqa"),
        "num_labels": 4,
        "vocab_size":  12894,
        "avg_length":  89.4,
        "tokenizer":  "bert-base-uncased",   # Section 5.1.2 Table 15
        "max_length":  256,
        "lowercase":   False,
    },
    "technical": {
        "name":       "TechDoc",
        "url":        "https://arxiv.org/abs/1911.02984",
        "hf_name":    "tech_doc",
        "local_path": os.path.join(DATA_DIR, "techdoc"),
        "num_labels": 5,
        "vocab_size":  22341,
        "avg_length":  156.8,
        "tokenizer":  "bert-base-uncased",   # Section 5.1.2 Table 15
        "max_length":  256,
        "lowercase":   False,
    },
    "scientific": {
        "name":       "SciERC",
        "url":        "https://www.kaggle.com/datasets/hectorrabago/scierc-processed",
        "hf_name":    "scierc",
        "local_path": os.path.join(DATA_DIR, "scierc"),
        "num_labels": 6,
        "vocab_size":  19567,
        "avg_length":  143.2,
        "tokenizer":  "allenai/scibert_scivocab_uncased",  # Section 5.1.2 Table 15
        "max_length":  256,
        "lowercase":   False,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA SPLIT — Section V-A
# ─────────────────────────────────────────────────────────────────────────────
SPLIT_RATIOS    = {"train": 0.60, "val": 0.20, "test": 0.20}
RANDOM_SEED     = 42          # Section V-A reproducibility statement
FEW_SHOT_SIZES  = [50, 100, 200, 500]   # Section V-A, Table 4

# ─────────────────────────────────────────────────────────────────────────────
# KNOWLEDGE GRAPH — Section III-A (3.1.1)
# ─────────────────────────────────────────────────────────────────────────────
KG_CONFIG = {
    "entity_confidence_threshold": 0.75,    # Section 3.1.1
    "relation_confidence_threshold": 0.75,  # Section 3.1.1
    "kg_embedding_dim": 128,               # Section 3.4 Fusion Mechanisms
    "expert_review_ratio": 0.10,           # Section 3.1.1 (10% expert review)
    "tfidf_vocab_size": 50000,             # Section 3.1.1
    "tfidf_min_df": 2,                     # Section 3.1.1
    "ner_models": {
        "medical":    "en_core_sci_lg",
        "legal":      "en_core_web_lg",
        "financial":  "en_core_web_lg",
        "technical":  "en_core_web_lg",
        "scientific": "en_core_sci_lg",
    },
    "coverage": {                          # Section 3.1.1
        "medical":    {"entities": 45000, "relations": 128000, "coverage_pct": 87.3},
        "legal":      {"coverage_pct": 82.1},
        "financial":  {"coverage_pct": 79.5},
        "technical":  {"coverage_pct": 84.7},
        "scientific": {"coverage_pct": 89.2},
    },
    # KG attention injected into decoder layers 8–12 — Section 3.4
    "attention_layers": [8, 9, 10, 11, 12],
}

# ─────────────────────────────────────────────────────────────────────────────
# QUALITY ASSESSMENT (QAFM) — Section III-B, Equations 7–11
# ─────────────────────────────────────────────────────────────────────────────
QAFM_CONFIG = {
    # Composite weights — Section 3.2.1 (grid search optimized)
    "weights": {
        "syntactic":   0.15,   # omega_1, Eq. 7
        "semantic":    0.25,   # omega_2
        "domain":      0.30,   # omega_3
        "factual":     0.30,   # omega_4
    },
    # Thresholds — Section 3.2.1
    "thresholds": {
        "syntactic":   0.85,   # Q_syn >= 0.85
        "semantic":    0.70,   # Q_sem >= 0.70
        "domain":      0.60,   # Q_dom >= 0.60
        "factual":     0.80,   # Q_fact >= 0.80
        "composite":   0.70,   # Q_t overall threshold
    },
    # Tools — Section 3.2.1
    "syntactic_tool":    "stanford-corenlp",
    "grammar_tool":      "language-tool-python",
    "semantic_model":    "all-mpnet-base-v2",   # Sentence-BERT
    "semantic_dim":      768,
    "factual_threshold": 0.75,                   # entity linking confidence
    "perplexity_lambda": 0.1,                    # lambda in Eq. 8
}

# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE FEW-SHOT TUNING (AFSTE) — Section III-C, Equations 12–25
# ─────────────────────────────────────────────────────────────────────────────
AFSTE_CONFIG = {
    # FOMAML — Section 3.3.1
    "inner_lr":         0.01,     # alpha, Section 3.3.1
    "outer_lr":         0.001,    # beta, Section 3.3.1
    "meta_update_freq": 100,      # every 100 steps, Section 3.3.1
    "ema_decay":        0.99,     # EMA for meta-feature update

    # Mixing ratio bounds — Section III-C, Eq. 16
    "lambda_min":       0.2,
    "lambda_max":       0.8,

    # Curriculum learning — Eq. 22–24
    "tau_0":            1.0,      # initial temperature
    "tau_min":          0.1,      # minimum temperature
    "rho":              0.95,     # decay rate

    # Difficulty weights — Eq. 24
    "gamma_length":     0.3,
    "gamma_complexity": 0.4,
    "gamma_rarity":     0.3,

    # Uncertainty sampling — Eq. 20
    "beta_uncertainty":  1.0,

    # Convergence — Eq. 25
    "convergence_window":   5,    # w = 5 epochs
    "convergence_epsilon":  0.001, # epsilon

    # Diversity loss — Eq. 15
    "lambda_reg":       0.01,
    "lambda_div":       0.01,
}

# ─────────────────────────────────────────────────────────────────────────────
# BASE MODEL — Section V-A (5.1.1)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_CONFIG = {
    "base_model":    "bert-base-uncased",   # 110M params, Section 5.1.1
    "num_epochs":    10,                    # Section 5.1.1
    "learning_rate": 2e-5,                  # Section 5.1.1
    "batch_size":    16,                    # Section 5.1.1
    "optimizer":     "AdamW",              # Section 5.1.1
    "weight_decay":  0.01,
    "warmup_ratio":  0.1,
    "dropout":       0.1,
}

# ─────────────────────────────────────────────────────────────────────────────
# LLM SYNTHETIC GENERATION (GPT-3.5 baseline) — Section 5.1.1
# ─────────────────────────────────────────────────────────────────────────────
LLM_CONFIG = {
    "model":        "gpt-3.5-turbo-0125",
    "temperature":  0.7,          # Section 5.1.1 (best over 0.3,0.5,0.7,0.9)
    "max_tokens":   512,
    "augment_factor": 5,          # 5x augmentation, Section 5.1.1
    "n_seed_examples": 3,         # 3 in-context seed examples
}

# ─────────────────────────────────────────────────────────────────────────────
# SCALABILITY — Section V-F, Table 11
# ─────────────────────────────────────────────────────────────────────────────
SYNTHETIC_MULTIPLIERS = [1, 2, 5, 10, 20]  # Section V-F Table 11
RECOMMENDED_MULTIPLIER = 5                  # best performance/compute tradeoff

# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY — Section V-A
# ─────────────────────────────────────────────────────────────────────────────
REPRODUCIBILITY = {
    "seed":                    42,
    "cudnn_deterministic":     True,
    "cudnn_benchmark":         False,
    "num_runs":                5,        # 5 independent runs per result
    "confidence_level":        0.99,     # p < 0.01
}

# ─────────────────────────────────────────────────────────────────────────────
# HARDWARE — Section V-A
# ─────────────────────────────────────────────────────────────────────────────
HARDWARE = {
    "gpu":         "NVIDIA Quadro P1000",
    "python":      "3.9",
    "pytorch":     "1.13",
    "transformers":"4.30.0",
    "spacy":       "3.5",
}
