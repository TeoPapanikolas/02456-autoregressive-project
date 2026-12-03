import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from protgen.data import AA, FAMILIES, total_tokens
from protgen.models import LSTM, ClassifierLSTM

ROOT = Path(__file__).resolve().parent.parent
VOCAB = dict(zip(total_tokens, range(len(total_tokens))))
BATCH = 128


def load_classifier(device):
    with open(ROOT / "src/protgen/models/ClassifierLSTM_config.json", encoding="utf-8") as handle:
        config = json.load(handle)
    backbone = LSTM.LSTMModel(
        vocab_size=config["vocab_size"],
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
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
    """<BOS> + residues, right-padded with <PAD>; lengths count the <BOS>."""
    lengths = [len(sequence) + 1 for sequence in sequences]
    width = max(lengths)
    tokens = torch.zeros(len(sequences), width, dtype=torch.long)
    tokens[:, 0] = VOCAB["<BOS>"]
    for row, sequence in enumerate(sequences):
        tokens[row, 1:len(sequence) + 1] = torch.tensor(
            [VOCAB[residue] for residue in sequence], dtype=torch.long
        )
    return tokens.to(device), torch.tensor(lengths, dtype=torch.long, device=device)


@torch.no_grad()
def predict(classifier, sequences, device):
    probabilities = []
    for start in range(0, len(sequences), BATCH):
        chunk = sequences[start:start + BATCH]
        tokens, lengths = encode_batch(chunk, device)
        logits = classifier(tokens, lengths)
        probabilities.append(F.softmax(logits, dim=-1).cpu())
    return torch.cat(probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, help="CSV with a `sequence` column")
    parser.add_argument("--target-family", type=int, default=0, choices=[0, 1, 2],
                        help=f"0..2 = {', '.join(FAMILIES)} (default: 0)")
    parser.add_argument("--out", help="output directory (default: results/eval/<csv name>)")
    parser.add_argument("--reference", default=str(ROOT / "data/test.csv"),
                        help="held-out proteins, scored as the ceiling for comparison")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = load_classifier(device)
    target_name = FAMILIES[args.target_family]
    print(f"classifier on {device}, target family {args.target_family} ({target_name})")

    frame = pd.read_csv(args.samples, skip_blank_lines=False)
    frame["sequence"] = frame["sequence"].fillna("").astype(str).str.strip().str.upper()
    if "setting" not in frame.columns:
        frame["setting"] = Path(args.samples).stem
    # A sample with a non-standard residue has no token id; it keeps its row and gets NaN, the
    # same way eval.py treats an invalid sample.
    usable = frame["sequence"].map(lambda s: bool(s) and set(s) <= set(AA))
    if (~usable).any():
        print(f"  {(~usable).sum()} sample(s) empty or non-standard, scored as NaN")

    probabilities = predict(classifier, frame.loc[usable, "sequence"].tolist(), device)
    frame.loc[usable, "predicted_family"] = [FAMILIES[i] for i in probabilities.argmax(dim=-1)]
    frame.loc[usable, "target_probability"] = probabilities[:, args.target_family].numpy()
    frame["hits_target"] = frame["predicted_family"] == target_name

    summary = frame.groupby("setting", sort=True).agg(
        n=("sequence", "size"),
        frac_target=("hits_target", "mean"),
        mean_target_probability=("target_probability", "mean"),
    )

    # The ceiling: real held-out proteins of the target family, scored the same way.
    reference = pd.read_csv(args.reference)
    real = reference.loc[reference["family"] == target_name, "sequence"]
    real = real[real.map(lambda s: bool(s) and set(str(s).upper()) <= set(AA))]
    if len(real):
        real_probabilities = predict(classifier, real.str.upper().tolist(), device)
        summary.loc[f"real_{target_name}"] = [
            len(real),
            (real_probabilities.argmax(dim=-1) == args.target_family).float().mean().item(),
            real_probabilities[:, args.target_family].mean().item(),
        ]

    out = Path(args.out) if args.out else ROOT / "results/eval" / Path(args.samples).stem
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "family.csv", index=False)

    print("\n" + summary.to_string(float_format=lambda value: f"{value:.3f}"))
    print(f"\nWrote {(out / 'family.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()