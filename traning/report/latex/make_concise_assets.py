from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
COUNTS_PATH = ROOT / "report" / "tables" / "dataset_counts.csv"
OUTPUT_PATH = Path(__file__).resolve().parent / "figures" / "dataset_counts_grouped.png"
ACCURACY_OUTPUT_PATH = Path(__file__).resolve().parent / "figures" / "training_vs_testing_accuracy.png"
HISTORY_OUTPUT_PATH = Path(__file__).resolve().parent / "figures" / "final_configuration_history_test.png"
METRICS_PATH = ROOT / "results" / "metrics.json"
HISTORY_PATH = ROOT / "report" / "tables" / "final_configuration_history.csv"
LABELS = ["Open Palm", "Fist", "none"]
GROUPS = {
    "Session 1": [1],
    "Session 2": [2],
    "Sessions 3+4": [3, 4],
    "Sessions 6+7": [6, 7],
}


def main() -> None:
    counts = pd.read_csv(COUNTS_PATH)
    counts = counts[counts["session"] != "TOTAL"].copy()
    counts["session"] = counts["session"].astype(int)

    grouped = pd.DataFrame(
        {
            name: counts.loc[counts["session"].isin(sessions), LABELS].sum()
            for name, sessions in GROUPS.items()
        }
    ).T

    axis = grouped.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        color=["#1479B8", "#E66100", "#0AA174"],
        width=0.72,
    )
    axis.set_title("Gesture samples by grouped recording session", fontsize=16)
    axis.set_xlabel("Session group")
    axis.set_ylabel("Frames")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(title="Class")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.figure.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    axis.figure.savefig(OUTPUT_PATH, dpi=180)
    plt.close(axis.figure)

    with METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    names = ["Training", "Test"]
    values = [
        metrics["train"]["accuracy"] * 100.0,
        metrics["test"]["accuracy"] * 100.0,
    ]
    figure, axis = plt.subplots(figsize=(7.4, 4.8))
    bars = axis.bar(names, values, color=["#1479B8", "#E66100"], width=0.56)
    axis.set_title("Training vs test accuracy", fontsize=15)
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 105)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.2,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    figure.tight_layout()
    figure.savefig(ACCURACY_OUTPUT_PATH, dpi=180)
    plt.close(figure)

    history = pd.read_csv(HISTORY_PATH)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["evaluation_loss"], label="test")
    axes[0].set_title("Final Configuration loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(history["epoch"], history["train_accuracy"], label="train")
    axes[1].plot(history["epoch"], history["evaluation_accuracy"], label="test")
    axes[1].set_title("Final Configuration accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(HISTORY_OUTPUT_PATH, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
