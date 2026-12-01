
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
import argparse

from protgen.models import MLP, LSTM, ClassifierLSTM

def parse_args():
    parser = argparse.ArgumentParser(description="Graph")
    parser.add_argument("--model-name", type=str, default='ClassifierLSTM') # MLP, LSTM, ClassifierLSTM, CGF
    parser.add_argument("--yaxis", type=str, default='Loss') # Loss, Accuracy
    parser.add_argument("--show-best-point", type=str, default=True) # True, False

    return parser.parse_args()

def main():
    args = parse_args()

    with open(f"src/protgen/models/{args.model_name}_history.json", "r", encoding="utf-8") as f:
        history = json.load(f)

    if args.yaxis == "Loss":
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["val_loss"], label="Validation Loss")

        if args.model_name == "CGF":
            plt.plot(history["val_cond_loss"], label="Validation Condition Loss")
            plt.plot(history["val_uncond_loss"], label="Validation Uncondition Loss")

        best_epoch = history["best_epoch"]
        best_sorce = history["best_val_loss"]

    elif args.yaxis == "Accuracy":
        plt.plot(history["train_acc"], label="Train Accuracy")
        plt.plot(history["val_acc"], label="Validation Accuracy")

        best_epoch = history["best_epoch"]
        best_sorce = history["best_val_acc"]

    # Mark best validation
    if args.show_best_point:
        plt.scatter(best_epoch - 1, best_sorce, color="red", zorder=5)
        plt.annotate(
            f"Best Val {args.yaxis}: {best_sorce:.4f}\n"
            f"Epoch: {best_epoch}",
            xy=(best_epoch - 1, best_sorce),
            xytext=(-15, 20),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="red",
            arrowprops=dict(arrowstyle="->", color="red")
        )

    plt.xlabel("Epoch")
    plt.ylabel(args.yaxis)
    plt.legend()
    plt.savefig(f'results/{args.model_name}_{args.yaxis}.png')

if __name__ == "__main__":
    main()