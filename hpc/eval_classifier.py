import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from protgen.data import AA, FAMILIES, total_tokens
from protgen.models import LSTM, ClassifierLSTM

ROOT = Path(__file__).resolve().parent.parent
VOCAB = dict(zip(total_tokens, range(len(total_tokens))))
BATCH = 128
# Prefix lengths to report. Dense where the curve moves - the first few residues - and sparse
# after, where it has flattened.
LENGTHS = [1, 2, 3, 5, 8, 12, 16, 20, 30, 40, 50, 65, 80, 100]


def load_classifier(device):
    with open(ROOT / "src/protgen/models/ClassifierLSTM_config.json", encoding="utf-8") as handle:
        config = json.load(handle)
    backbone = LSTM.LSTMModel(
        vocab_size=config["vocab_size"], embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"], num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    classifier = ClassifierLSTM.NoisyPredictor(
        LSTM_model=backbone, num_classes=config["num_classes"]
    ).to(device)
    classifier.load_state_dict(
        torch.load(ROOT / "src/protgen/models/best_ClassifierLSTM_model.pt",
                   map_location=device, weights_only=False)
    )
    classifier.eval()
    return classifier


def encode_batch(sequences, device):
    lengths = [len(sequence) + 1 for sequence in sequences]
    tokens = torch.zeros(len(sequences), max(lengths), dtype=torch.long)
    tokens[:, 0] = VOCAB["<BOS>"]
    for row, sequence in enumerate(sequences):
        tokens[row, 1:len(sequence) + 1] = torch.tensor(
            [VOCAB[residue] for residue in sequence], dtype=torch.long
        )
    return tokens.to(device), torch.tensor(lengths, dtype=torch.long, device=device)


@torch.no_grad()
def accuracy(classifier, sequences, labels, device):
    """Fraction of `sequences` the classifier assigns to their true family."""
    correct = 0
    for start in range(0, len(sequences), BATCH):
        chunk = sequences[start:start + BATCH]
        tokens, lengths = encode_batch(chunk, device)
        predictions = classifier(tokens, lengths).argmax(dim=-1).cpu()
        correct += (predictions == torch.tensor(labels[start:start + BATCH])).sum().item()
    return correct / len(sequences)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default=str(ROOT / "data/test.csv"),
                        help="CSV with `sequence` and `family` (default: data/test.csv)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random prefixes")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = load_classifier(device)

    frame = pd.read_csv(args.split)
    frame["sequence"] = frame["sequence"].fillna("").astype(str).str.strip().str.upper()
    frame = frame[frame["sequence"].map(lambda s: bool(s) and set(s) <= set(AA))]
    family_index = {name: i for i, name in enumerate(FAMILIES)}
    labels = [family_index[name] for name in frame["family"]]
    sequences = frame["sequence"].tolist()
    print(f"classifier on {device}, {len(sequences)} sequences from "
          f"{Path(args.split).name}")

    clean = accuracy(classifier, sequences, labels, device)

    # One random prefix per sequence, drawn the way make_noisy draws it during training.
    random.seed(args.seed)
    prefixes = [sequence[:random.randint(1, len(sequence))] for sequence in sequences]
    partial = accuracy(classifier, prefixes, labels, device)

    print(f"\n  clean (full sequence)      {clean:.4f}")
    print(f"  partial (random prefix)    {partial:.4f}")

    rows = []
    for length in LENGTHS:
        keep = [(s[:length], y) for s, y in zip(sequences, labels) if len(s) >= length]
        if not keep:
            continue
        subset, subset_labels = [s for s, _ in keep], [y for _, y in keep]
        rows.append({"context_length": length, "n": len(subset),
                     "accuracy": accuracy(classifier, subset, subset_labels, device)})
    rows.append({"context_length": "full", "n": len(sequences), "accuracy": clean})
    table = pd.DataFrame(rows)

    out = ROOT / "results/eval/classifier"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "by_context.csv", index=False)
    print("\n" + table.to_string(index=False,
                                 float_format=lambda value: f"{value:.4f}"))

    curve = table[table["context_length"] != "full"]
    plt.figure(figsize=(6.4, 4.8))
    plt.plot(curve["context_length"], curve["accuracy"], marker="o", label="Test accuracy")
    plt.axhline(clean, color="tab:orange", linestyle="--",
                label=f"Full sequence ({clean:.3f})")
    plt.axhline(1 / len(FAMILIES), color="grey", linestyle=":",
                label=f"Chance ({1 / len(FAMILIES):.3f})")
    plt.xlabel("Observed context (residues)")
    plt.ylabel("Family accuracy")
    plt.ylim(0, 1.02)
    plt.legend()
    plt.tight_layout()
    figure = ROOT / "results/classifier_context.png"
    plt.savefig(figure, dpi=150)
    print(f"\nWrote {(out / 'by_context.csv').relative_to(ROOT)} and "
          f"{figure.relative_to(ROOT)}")


if __name__ == "__main__":
    main()