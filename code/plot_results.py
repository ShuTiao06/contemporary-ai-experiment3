"""读取训练产物绘图；不需要重新训练模型。"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default="figures")
    args = parser.parse_args()
    runs, out = Path(args.runs), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    summary = json.loads((runs / "summary.json").read_text(encoding="utf-8"))
    selected = summary["selected_by_validation"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
    for name, color in [("baseline", "#446580"), ("augmented", "#bd6035")]:
        with (runs / name / "history.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        epochs = [int(r["epoch"]) for r in rows]
        for ax, metric in zip(axes, ["loss", "acc"]):
            for split, style in [("train", "--"), ("val", "-")]:
                values = [float(r[f"{split}_{metric}"]) for r in rows]
                if metric == "acc":
                    values = np.array(values) * 100
                ax.plot(epochs, values, style, color=color, label=f"{name} {split}", linewidth=1.7)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Cross-entropy loss" if metric == "loss" else "Accuracy (%)")
            ax.grid(alpha=.18)
            ax.legend(fontsize=10)
    fig.savefig(out / "training_curves.png")
    plt.close(fig)

    cm = np.loadtxt(runs / selected / "confusion_matrix.csv", delimiter=",", dtype=int)
    fig, ax = plt.subplots(figsize=(7.4, 6.6), layout="constrained")
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1000)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > 500 else "#233444")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="True class")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(im, ax=ax, shrink=.8, label="Number of images")
    fig.savefig(out / "confusion_matrix.png")
    plt.close(fig)

    examples = np.load(runs / selected / "examples.npz")
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 6.0), layout="constrained")
    for i, ax in enumerate(axes.flat):
        ax.imshow(examples["images"][i], interpolation="nearest")
        label, pred = CLASSES[examples["labels"][i]], CLASSES[examples["predictions"][i]]
        ax.set_title(f"#{examples['indices'][i]}  {label} -> {pred}\np={examples['confidence'][i]:.3f}", fontsize=13.5)
        ax.axis("off")
    fig.savefig(out / "misclassified.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(11.8, 6.0), layout="constrained")
    for row, pair in enumerate([(0, 1), (8, 9)]):
        for col, i in enumerate(pair):
            for offset in (0, 1):
                ax = axes[row, col * 2 + offset]
                ax.imshow(examples["images"][i], interpolation="nearest")
                if offset:
                    ax.imshow(examples["cams"][i], cmap="jet", alpha=.45, vmin=0, vmax=1,
                              interpolation="bilinear")
                ax.axis("off")
                true = CLASSES[examples["labels"][i]]
                pred = CLASSES[examples["predictions"][i]]
                ax.set_title(f"#{examples['indices'][i]} true: {true}" if not offset
                             else f"Grad-CAM: {pred}", fontsize=13.5)
    fig.savefig(out / "gradcam.png")
    plt.close(fig)
    # 便于报告引用的每类指标，分母始终为该真实类别的 1,000 张图。
    with (out / "per_class_accuracy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "correct", "total", "accuracy"])
        for i, name in enumerate(CLASSES):
            writer.writerow([name, cm[i, i], int(cm[i].sum()), cm[i, i] / cm[i].sum()])
    print("Figures saved to", out)


if __name__ == "__main__":
    main()
