import argparse
import pandas as pd
import json
import torch

from protgen.models import ClassifierGuidance as CG
from protgen.models import ClassifierGuidanceFree as CGF

def parse_args():
    parser = argparse.ArgumentParser(description="Generate Guidance")
    parser.add_argument("--model-name", type=str, default='CG') # CG, CGF
    parser.add_argument("--target-family", type=int, default=0, choices=[0, 1, 2]) # {'AcyP': 0, 'HPr': 1, 'HU': 2}
    parser.add_argument("--output-number", type=int, default=200)

    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    with open(f"src/protgen/models/{args.model_name}_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    if config["model_name"] == 'CG':
        generator = CG.Generator(device)
        classifier = CG.Classifier(device)

        model = [generator.to(device), classifier.to(device)]

        generate_guided = CG.generate_guided

    elif config["model_name"] == 'CGF':
        model = CGF.CFGLSTM(
            vocab_size=config["vocab_size"],
            embed_dim=config["embed_dim"],
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            num_classes=config["num_classes"],
            dropout=config["dropout"]
        ).to(device)
        generate_guided = CGF.generate_cfg

        model.load_state_dict(
            torch.load(f"src/protgen/models/best_{config["model_name"]}_model.pt", map_location=device, weights_only=True)
        )

    vocab = {v: k for k, v in config["vocab"].items()}

    print(f"All guidance param: {config["guidance_param"]}")
    for guidance_param in config["guidance_param"]:
        rows = []

        print(f"Guidance param: {guidance_param}")
        for num in range(args.output_number):
            generated = generate_guided(model, config, args.target_family, guidance_param, device)
            sequence = ''.join(
                vocab[i] for i in generated
            )
            rows.append({'sequence': sequence})
            
        pd.DataFrame(rows).to_csv(f"results/sequences/generated_{config["model_name"]}_{args.output_number}_{guidance_param}_{args.target_family}.csv", index=False)


if __name__ == "__main__":
    main()