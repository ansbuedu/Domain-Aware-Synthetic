# SynGen-Tune: Domain-Aware Synthetic Text Generation and Few-Shot Learning

**Paper:** Domain Aware Synthetic Text Generation and Few Shot Learning in Natural Language Processing Based on the Neuro-Symbolic SynGen-Tune Framework

**Framework:** SynGen-Tune — Neuro-Symbolic integration of Knowledge Graphs with LLMs for domain-specific NLP

---

## Abstract

SynGen-Tune addresses labeled data scarcity in expert domains (medical, legal, financial, technical, scientific) through three coordinated modules: a Knowledge-Augmented Synthetic Text Generator (KASTG), a Quality Assessment and Filtering Module (QAFM), and an Adaptive Few-Shot Tuning Engine (AFSTE). Achieves **+11.2 pp F1** improvement over RAG-Enhanced baseline with **75% fewer labeled examples**.

---

## Model Architecture

```
Input Text + Seed Examples
        │
   ┌────▼─────┐
   │  KASTG   │  KG-constrained synthetic text generation
   │ (blue)   │  Eq. 1–6 | Layers 8-12 attention injection
   └────┬─────┘
        │ Synthetic Data
   ┌────▼─────┐
   │   QAFM   │  4-layer quality filtering
   │ (orange) │  Q_t = 0.15*Q_syn + 0.25*Q_sem + 0.30*Q_dom + 0.30*Q_fact
   └────┬─────┘
        │ Filtered Data
   ┌────▼─────┐
   │  AFSTE   │  Adaptive few-shot tuning (FOMAML + curriculum)
   │ (green)  │  alpha_t = sigma(w^T * m_t + b)
   └────┬─────┘
        │
   Classification Head
```

---

## Results (Table 2 — 100-shot, macro F1)

| Method | Medical | Legal | Financial | Technical | Scientific | Average |
|---|---|---|---|---|---|---|
| Vanilla Fine-tuning | 67.3 | 62.8 | 71.2 | 69.5 | 65.7 | 67.3 |
| RAG-Enhanced | 78.2 | 75.6 | 81.3 | 79.4 | 76.8 | 78.3 |
| **SynGen-Tune** | **89.4** | **87.2** | **92.1** | **90.3** | **88.7** | **89.5** |

---

## Datasets

| Domain | Dataset | Classes | Download |
|---|---|---|---|
| Medical | MedNLI | 3 | https://jgc128.github.io/mednli/ |
| Legal | LegalBERT | 7 | https://huggingface.co/nlpaueb/legal-bert-base-uncased |
| Financial | FinQA | 4 | https://finqasite.github.io/ |
| Technical | TechDoc | 5 | https://arxiv.org/abs/1911.02984 |
| Scientific | SciERC | 6 | https://www.kaggle.com/datasets/hectorrabago/scierc-processed |

Place downloaded data in:
```
data/
├── mednli/
├── legal/
├── finqa/
├── techdoc/
└── scierc/
```

---

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

---

## Training

```bash
# Train on medical domain, 100-shot
python train.py --domain medical --few_shot_size 100

# Train all domains, all shot sizes
for domain in medical legal financial technical scientific; do
    for shot in 50 100 200 500; do
        python train.py --domain $domain --few_shot_size $shot
    done
done
```

---

## Evaluation

```bash
# Evaluate single domain (reproduces Table 2 row)
python evaluate.py --domain medical --few_shot_size 100 --num_runs 5

# Evaluate all domains (reproduce full Table 2)
python evaluate.py --all_domains --few_shot_size 100

# Evaluate all shot sizes (reproduce Table 4)
python evaluate.py --all_shots
```

---

## Inference

```bash
python inference.py \
  --domain medical \
  --text "The patient presents with acute dyspnea and bilateral crackles." \
  --few_shot_size 100
```

---

## Generate Figures

```bash
# Generate Figures 7 and 8 from paper-reported data
python utils.py

# Generate training curves (Figure 4) after training
# Confusion matrices (Figure 6) generated automatically during evaluate.py
```

---

## Folder Structure

```
SynGen-Tune/
├── config.py           # All hyperparameters (Section V-A)
├── dataset.py          # Data loading + preprocessing (Section 5.1.2)
├── model.py            # KASTG + QAFM + AFSTE architecture (Section III)
├── train.py            # Training loop with AFSTE (Section III-C)
├── evaluate.py         # Evaluation + Table 2/4 reproduction (Section V)
├── inference.py        # Single sample prediction
├── utils.py            # Metrics + IEEE-standard figure generation
├── requirements.txt    # Exact versions (Python 3.9, PyTorch 1.13)
├── data/               # Datasets (download separately)
├── checkpoints/        # Saved model weights
├── results/            # JSON result files
├── figures/            # Generated figures (600 DPI PNG)
├── logs/               # TensorBoard logs
└── notebooks/
    └── demo.ipynb      # Step-by-step walkthrough
```

---

## Reproducibility

All experiments use **seed=42** with CUDA determinism:
```python
numpy.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```
Dataset split JSON files are saved to `data/splits/` for exact reproduction.
Results reported as mean ± std over **5 independent runs** (Section V-B).
