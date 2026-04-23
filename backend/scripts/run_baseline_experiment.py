import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "app" / "docs"
ARTIFACTS_DIR = ROOT / "artifacts"
SEED = 42
VAL_RATIO = 0.25
ALPHA = 1.0


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [p.strip() for p in parts if p.strip() and len(p.strip()) >= 20]


def load_dataset() -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    for p in sorted(DOCS_DIR.glob("*.txt")):
        label = p.stem
        content = p.read_text(encoding="utf-8")
        for sentence in split_sentences(content):
            rows.append((sentence, label))
    if not rows:
        raise RuntimeError("No training rows found from backend/app/docs/*.txt")
    return rows


def stratified_split(rows: List[Tuple[str, str]], val_ratio: float, seed: int):
    by_label: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for text, label in rows:
        by_label[label].append((text, label))

    rnd = random.Random(seed)
    train, val = [], []
    for label, items in by_label.items():
        rnd.shuffle(items)
        n_val = max(1, int(len(items) * val_ratio))
        n_val = min(n_val, len(items) - 1) if len(items) > 1 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rnd.shuffle(train)
    rnd.shuffle(val)
    if not train or not val:
        raise RuntimeError("Split failed: empty train or validation set.")
    return train, val


@dataclass
class NaiveBayesModel:
    classes: List[str]
    class_log_prior: Dict[str, float]
    class_token_counts: Dict[str, Counter]
    class_total_tokens: Dict[str, int]
    vocab: set
    alpha: float

    def predict_proba(self, text: str) -> Dict[str, float]:
        tokens = tokenize(text)
        scores: Dict[str, float] = {}
        vocab_size = max(1, len(self.vocab))

        for c in self.classes:
            score = self.class_log_prior[c]
            total = self.class_total_tokens[c]
            counts = self.class_token_counts[c]
            denom = total + (self.alpha * vocab_size)
            for t in tokens:
                num = counts.get(t, 0) + self.alpha
                score += math.log(num / denom)
            scores[c] = score

        max_s = max(scores.values())
        exps = {k: math.exp(v - max_s) for k, v in scores.items()}
        z = sum(exps.values()) or 1.0
        return {k: v / z for k, v in exps.items()}

    def predict(self, text: str) -> str:
        probs = self.predict_proba(text)
        return max(probs.items(), key=lambda x: x[1])[0]


def train_naive_bayes(rows: List[Tuple[str, str]], alpha: float = 1.0) -> NaiveBayesModel:
    label_counts = Counter([label for _, label in rows])
    classes = sorted(label_counts.keys())
    total_rows = len(rows)

    class_token_counts = {c: Counter() for c in classes}
    class_total_tokens = {c: 0 for c in classes}
    vocab = set()

    for text, label in rows:
        toks = tokenize(text)
        class_token_counts[label].update(toks)
        class_total_tokens[label] += len(toks)
        vocab.update(toks)

    class_log_prior = {c: math.log(label_counts[c] / total_rows) for c in classes}
    return NaiveBayesModel(
        classes=classes,
        class_log_prior=class_log_prior,
        class_token_counts=class_token_counts,
        class_total_tokens=class_total_tokens,
        vocab=vocab,
        alpha=alpha,
    )


def accuracy(y_true: List[str], y_pred: List[str]) -> float:
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / max(1, len(y_true))


def classification_f1(y_true: List[str], y_pred: List[str]) -> Tuple[float, float]:
    labels = sorted(set(y_true) | set(y_pred))
    per_label = {}
    supports = {}
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_label[lbl] = f1
        supports[lbl] = sum(1 for t in y_true if t == lbl)

    macro = sum(per_label.values()) / max(1, len(per_label))
    total = max(1, len(y_true))
    weighted = sum(per_label[lbl] * supports[lbl] for lbl in labels) / total
    return macro, weighted


def log_loss(y_true: List[str], y_prob: List[Dict[str, float]]) -> float:
    eps = 1e-15
    losses = []
    for yt, probs in zip(y_true, y_prob):
        p = min(max(probs.get(yt, 0.0), eps), 1 - eps)
        losses.append(-math.log(p))
    return sum(losses) / max(1, len(losses))


def save_metrics(metrics: Dict[str, float], train_n: int, val_n: int) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    out_json = ARTIFACTS_DIR / "initial_experiment_metrics.json"
    payload = {
        "seed": SEED,
        "train_samples": train_n,
        "val_samples": val_n,
        **metrics,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_csv = ARTIFACTS_DIR / "initial_experiment_metrics.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "train_samples", "val_samples", "accuracy", "val_loss", "macro_f1", "weighted_f1"])
        writer.writerow(
            [
                SEED,
                train_n,
                val_n,
                f"{metrics['accuracy']:.6f}",
                f"{metrics['val_loss']:.6f}",
                f"{metrics['macro_f1']:.6f}",
                f"{metrics['weighted_f1']:.6f}",
            ]
        )


def main() -> None:
    rows = load_dataset()
    train_rows, val_rows = stratified_split(rows, val_ratio=VAL_RATIO, seed=SEED)
    model = train_naive_bayes(train_rows, alpha=ALPHA)

    y_true = [label for _, label in val_rows]
    y_pred = []
    y_prob = []
    for text, _ in val_rows:
        probs = model.predict_proba(text)
        y_prob.append(probs)
        y_pred.append(max(probs.items(), key=lambda x: x[1])[0])

    acc = accuracy(y_true, y_pred)
    macro, weighted = classification_f1(y_true, y_pred)
    vloss = log_loss(y_true, y_prob)

    metrics = {
        "accuracy": acc,
        "val_loss": vloss,
        "macro_f1": macro,
        "weighted_f1": weighted,
    }
    save_metrics(metrics, train_n=len(train_rows), val_n=len(val_rows))

    print(json.dumps({"train_samples": len(train_rows), "val_samples": len(val_rows), **metrics}, indent=2))


if __name__ == "__main__":
    main()
