# =============================================================================
# inference.py — SynGen-Tune Single Sample Inference
# =============================================================================

import os
import argparse
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from config import DATASETS, CHECKPOINTS_DIR
from dataset import preprocess_text
from model import SynGenTuneClassifier

LABEL_MAPS = {
    "medical":    {0: "Entailment", 1: "Neutral", 2: "Contradiction"},
    "legal":      {i: f"Class_{i}" for i in range(7)},
    "financial":  {i: f"Class_{i}" for i in range(4)},
    "technical":  {i: f"Class_{i}" for i in range(5)},
    "scientific": {i: f"Class_{i}" for i in range(6)},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain",        type=str, default="medical")
    p.add_argument("--text",          type=str, required=True)
    p.add_argument("--few_shot_size", type=int, default=100)
    p.add_argument("--run_id",        type=int, default=0)
    return p.parse_args()


def predict(text: str, domain: str, few_shot_size: int = 100,
            run_id: int = 0, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preprocess — Section 5.1.2
    text = preprocess_text(text, domain)

    # Tokenize
    tokenizer  = AutoTokenizer.from_pretrained(DATASETS[domain]["tokenizer"])
    max_length = DATASETS[domain]["max_length"]
    encoding   = tokenizer(text, max_length=max_length, padding="max_length",
                           truncation=True, return_tensors="pt")

    # Load model
    ckpt_path = os.path.join(CHECKPOINTS_DIR,
                             f"best_{domain}_shot{few_shot_size}_run{run_id}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}\n"
                                f"Please train first: python train.py --domain {domain}")

    model = SynGenTuneClassifier(domain=domain).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        logits = model(
            encoding["input_ids"].to(device),
            encoding["attention_mask"].to(device)
        )
        probs     = F.softmax(logits, dim=-1).squeeze(0)
        pred_idx  = probs.argmax().item()
        pred_conf = probs[pred_idx].item()

    label_map = LABEL_MAPS.get(domain, {})
    pred_label = label_map.get(pred_idx, str(pred_idx))

    print(f"\n{'='*50}")
    print(f"Domain:     {domain}")
    print(f"Input text: {text[:100]}...")
    print(f"Prediction: {pred_label} (class {pred_idx})")
    print(f"Confidence: {pred_conf*100:.1f}%")
    print(f"\nAll class probabilities:")
    for i, prob in enumerate(probs.tolist()):
        lbl = label_map.get(i, str(i))
        bar = "█" * int(prob * 20)
        print(f"  {lbl:<20} {bar:<20} {prob*100:.1f}%")
    print(f"{'='*50}")

    return {"prediction": pred_label, "confidence": pred_conf, "probabilities": probs.tolist()}


if __name__ == "__main__":
    args = parse_args()
    predict(args.text, args.domain, args.few_shot_size, args.run_id)
