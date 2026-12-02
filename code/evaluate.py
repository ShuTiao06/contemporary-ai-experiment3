"""从保存的最佳权重独立复核测试集结果。"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import CIFAR10
from model import SmallCNN
from train import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = SmallCNN().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    config = checkpoint["config"]
    data = CIFAR10(args.data, train=False, download=True)
    images = torch.from_numpy(data.data.transpose(0, 3, 1, 2).copy()).to(device)
    labels = torch.tensor(data.targets, device=device)
    stats = tuple(torch.tensor(config[key], device=device).view(1, 3, 1, 1)
                  for key in ("mean", "std"))
    loss, acc, probabilities = evaluate(model, (images, labels), stats, 256)
    predictions = probabilities.argmax(1)
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (data.targets, predictions), 1)
    print(f"checkpoint epoch: {checkpoint['epoch']}")
    print(f"test loss: {loss:.6f}; accuracy: {acc:.4%} ({np.trace(cm)}/10000)")
    for index, name in enumerate(data.classes):
        print(f"{name:12s} {cm[index, index]}/1000 = {cm[index,index]/10:.2f}%")
    saved = Path(args.checkpoint).parent / "predictions.npz"
    if saved.exists():
        old = np.load(saved)
        assert np.array_equal(old["predictions"], predictions), "预测与归档结果不同"
        print("Predictions match the archived results.")


if __name__ == "__main__":
    main()
