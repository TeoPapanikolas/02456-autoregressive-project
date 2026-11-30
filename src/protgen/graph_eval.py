import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Graph")
    parser.add_argument("--file-name", type=str, default="generated_LSTM_200") # generated_MLP_200, generated_LSTM_200
    parser.add_argument("--eval-dir", type=str, default=".")
    parser.add_argument("--plot", type=str, default="all")
    return parser.parse_args()


def main():
    args = parse_args()

    data = pd.read_csv(f"results/eval/{args.file_name}/eval.csv")
    summary = pd.read_csv(f"results/eval/{args.file_name}/summary.csv")
    summary = summary[summary["setting"] == args.file_name].iloc[0]

    os.makedirs("results", exist_ok=True)

    if args.plot == "all":
        plots = ["length", "identity", "plddt", "length-plddt",
                 "identity-plddt", "summary"]
    else:
        plots = [args.plot]

    for plot in plots:
        plt.figure()

        if plot == "length":
            plt.hist(data["length"], bins=20)
            plt.axvline(data["length"].mean(), color="red", label="Mean")
            plt.xlabel("Sequence Length")
            plt.ylabel("Count")
            plt.legend()

        elif plot == "identity":
            plt.hist(data["nearest_identity"], bins=20)
            plt.axvline(summary["nearest_identity_median"], color="red", label="Median")
            plt.xlabel("Nearest Identity")
            plt.ylabel("Count")
            plt.legend()

        elif plot == "plddt":
            plt.hist(data["mean_plddt"], bins=20)
            plt.axvline(summary["mean_plddt"], color="red", label="Mean")
            plt.xlabel("Mean pLDDT")
            plt.ylabel("Count")
            plt.legend()

        elif plot == "length-plddt":
            plt.scatter(data["length"], data["mean_plddt"])
            plt.xlabel("Sequence Length")
            plt.ylabel("Mean pLDDT")

        elif plot == "identity-plddt":
            plt.scatter(data["nearest_identity"], data["mean_plddt"])
            plt.xlabel("Nearest Identity")
            plt.ylabel("Mean pLDDT")

        elif plot == "summary":
            plt.subplot(1, 2, 1)
            plt.bar(["Valid", "Unique", "Median\nIdentity"],
                    [summary["frac_valid"] * 100,
                     summary["frac_unique"] * 100,
                     summary["nearest_identity_median"] * 100])
            plt.ylabel("Percentage (%)")
            plt.ylim(0, 100)

            plt.subplot(1, 2, 2)
            plt.bar(["Mean pLDDT"], [summary["mean_plddt"]])
            plt.ylabel("pLDDT Score")
            plt.ylim(0, 100)

        else:
            print("Unknown plot:", plot)
            plt.close()
            continue

        plt.tight_layout()
        plt.savefig(f"results/{args.file_name}_{plot}.png")
        plt.close()


if __name__ == "__main__":
    main()
