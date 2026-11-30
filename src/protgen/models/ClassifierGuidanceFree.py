import pandas as pd
import numpy as np
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader
from protgen.data import AA, FAMILIES, IGNORE_INDEX, special_tokens
import random
from torch.nn.utils.rnn import pad_sequence

import matplotlib.pyplot as plt

from protgen.models import MLP, LSTM, ClassifierLSTM

criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")

class CFGLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout=0.2):
        super().__init__()
        
        self.null_id = num_classes
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.family_embedding = nn.Embedding(num_classes + 1, embed_dim)

        nn.init.zeros_(self.family_embedding.weight)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers, 
                           batch_first=True,
                           dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor, y):
        x = self.embedding(x)
        y = self.family_embedding(y)
        x = x + y.unsqueeze(1)
        
        output, (h_n, c_n) = self.rnn(x)
        result = self.fc(output)

        return result

def train(model, train_loader, optimizer, config, device):
    model.train()
    total_loss, total_correct, total_tokens = 0.0, 0, 0

    for x, x_shifted, y, length in train_loader:
        x = x.to(device)
        x_shifted = x_shifted.to(device)
        y = y.to(device)

        # Drop a family label for the whole sequence, not individual tokens.
        mask = torch.rand(y.shape, device=device) < config["drop_probability"]
        y_drop = y.masked_fill(mask, model.null_id)

        logits = model(x, y_drop)

        token_mask = x_shifted != IGNORE_INDEX
        n_tokens = token_mask.sum().item()
        if n_tokens == 0:
            continue
        loss_sum = criterion(logits.transpose(1, 2), x_shifted)
        loss = loss_sum / n_tokens

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss_sum.item()
        predictions = logits.argmax(dim=-1)
        total_correct += ((predictions == x_shifted) & token_mask).sum().item()
        total_tokens += n_tokens

    return total_loss / total_tokens, total_correct / total_tokens

@torch.no_grad()
def validation(model, val_loader, optimizer, config, device):
    model.eval()
    cond_sum, uncond_sum, total_tokens = 0.0, 0.0, 0
    cond_correct, uncond_correct = 0, 0

    for x, x_shifted, y, length in val_loader:
        x = x.to(device)
        x_shifted = x_shifted.to(device)
        y = y.to(device)
        y_null = torch.full_like(y, model.null_id)

        logits_cond = model(x, y)
        logits_uncond = model(x, y_null)

        cond_sum += criterion(logits_cond.transpose(1, 2), x_shifted).item()
        uncond_sum += criterion(logits_uncond.transpose(1, 2), x_shifted).item()

        token_mask = x_shifted != IGNORE_INDEX
        pred_cond = logits_cond.argmax(dim=-1)
        pred_uncond = logits_uncond.argmax(dim=-1)
        cond_correct += ((pred_cond == x_shifted) & token_mask).sum().item()
        uncond_correct += ((pred_uncond == x_shifted) & token_mask).sum().item()
        total_tokens += token_mask.sum().item()

    cond_loss = cond_sum / total_tokens
    uncond_loss = uncond_sum / total_tokens

    return cond_loss, uncond_loss

@torch.no_grad()
def generate_cfg(model, config, target_family, w=1.0, device="cpu"):
    model.eval()

    sequence = torch.tensor([[config["bos_id"]]], dtype=torch.long, device=device)
    y_cond = torch.tensor([target_family], dtype=torch.long, device=device)
    y_null = torch.full_like(y_cond, model.null_id)

    for step in range(config["max_length"]):
        logits_cond = model(sequence, y_cond)[:, -1, :]
        logits_uncond = model(sequence, y_null)[:, -1, :]

        log_p_cond = F.log_softmax(logits_cond, dim=-1)
        log_p_uncond = F.log_softmax(logits_uncond, dim=-1)

        log_p_guided = (1 + w) * log_p_cond - w * log_p_uncond
        log_p_guided[:, config["pad_id"]] = -float("inf")
        log_p_guided[:, config["bos_id"]] = -float("inf")

        probabilities = F.softmax(log_p_guided / 1.0, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        if next_token.item() == config["eos_id"]:
            break
        sequence = torch.cat([sequence, next_token], dim=1)

    return sequence.squeeze(0)[1:].tolist()

