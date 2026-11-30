import json
import torch
import torch.nn.functional as F
from protgen.models import LSTM, ClassifierLSTM

def Generator(device):
    with open(f"src/protgen/models/LSTM_config.json", "r", encoding="utf-8") as f:
        generator_config = json.load(f)

    generator = LSTM.LSTMModel(
        vocab_size = generator_config["vocab_size"],
        embed_dim = generator_config["embed_dim"], 
        hidden_dim = generator_config["hidden_dim"],
        num_layers = generator_config["num_layers"],
        dropout = generator_config["dropout"]
    )

    generator.load_state_dict(
        torch.load("src/protgen/models/best_LSTM_model.pt", map_location = device, weights_only = False)
    )

    return generator

def Classifier(device):
    with open(f"src/protgen/models/ClassifierLSTM_config.json", "r", encoding="utf-8") as f:
        classifier_config = json.load(f)

        LSTM_model = LSTM.LSTMModel(
            vocab_size = classifier_config["vocab_size"],
            embed_dim = classifier_config["embed_dim"], 
            hidden_dim = classifier_config["hidden_dim"],
            num_layers = classifier_config["num_layers"],
            dropout = classifier_config["dropout"]
        ).to(device)

        classifier = ClassifierLSTM.NoisyPredictor(
            LSTM_model = LSTM_model,
            num_classes = classifier_config["num_classes"]
        ).to(device)

    classifier.load_state_dict(
        torch.load("src/protgen/models/best_ClassifierLSTM_model.pt", map_location = device, weights_only = False)
    )

    return classifier

@torch.no_grad()
def generate_guided(model, config, target_family, lambda_guidance=1.0, device="cuda"):
    generator = model[0]
    classifier = model[1]

    generator.eval()
    classifier.eval()

    # Start with BOS
    sequence = torch.tensor([[config["bos_id"]]], dtype=torch.long, device=device)
    aa_ids = torch.arange(3, config["vocab_size"], device=device)

    for step in range(config["max_length"]):
        # 1. Generator predicts next-token logits
        logits = generator(sequence)
        next_logits = logits[:, -1, :].clone()

        # Never generate PAD or BOS
        next_logits[:, config["pad_id"]] = -float("inf")
        next_logits[:, config["bos_id"]] = -float("inf")

        # 2. Apply classifier guidance
        if lambda_guidance > 0:
            # Construct a prefix for each candidate amino acid
            candidates = sequence.repeat(len(aa_ids), 1)
            candidates = torch.cat([candidates, aa_ids.unsqueeze(1)], dim=1)
            lengths = torch.full((len(aa_ids),), candidates.size(1), dtype=torch.long, device=device)

            # 3. Predict target family probability
            class_logits = classifier(candidates, lengths)
            log_probs = F.log_softmax(class_logits, dim=-1)
            target_log_probs = log_probs[:, target_family]

            # 4. Reweight generator logits
            next_logits[0, aa_ids] += (lambda_guidance * target_log_probs)
            
        # 5. Sample from guided distribution
        probabilities = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)

        # Stop on EOS
        if next_token.item() == config["eos_id"]:
            break

        sequence = torch.cat([sequence, next_token], dim=1)

    return sequence.squeeze(0)[1:].tolist()

