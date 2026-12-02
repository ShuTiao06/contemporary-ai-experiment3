"""完整训练、验证、测试和 Grad-CAM；默认比较有/无数据增强。"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import json
import random
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.datasets import CIFAR10

from model import SmallCNN


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def stratified_split(labels, seed):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in range(10):
        indices = np.flatnonzero(labels == cls)
        rng.shuffle(indices)
        val_idx.extend(indices[:500])
        train_idx.extend(indices[500:])
    train_idx, val_idx = np.array(train_idx), np.array(val_idx)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    assert len(train_idx) == 45000 and len(val_idx) == 5000
    assert len(set(train_idx) & set(val_idx)) == 0
    assert np.all(np.bincount(labels[train_idx], minlength=10) == 4500)
    assert np.all(np.bincount(labels[val_idx], minlength=10) == 500)
    return train_idx, val_idx


def prepare_images(raw, mean, std, augment=False, generator=None):
    """uint8 BCHW -> 归一化浮点张量；增强为逐图随机裁剪及翻转。

    张量批处理等价于 RandomCrop(32, padding=4) 和 RandomHorizontalFlip(0.5)。
    在显卡上执行可避免 Windows 多进程数据加载的额外开销。
    """
    x = raw.float().div(255.0)
    if augment:
        padded = F.pad(x, (4, 4, 4, 4), value=0).permute(0, 2, 3, 1)
        b = len(x)
        offsets = torch.randint(0, 9, (b, 2), device=x.device, generator=generator)
        rows = offsets[:, 0, None, None] + torch.arange(32, device=x.device)[None, :, None]
        cols = offsets[:, 1, None, None] + torch.arange(32, device=x.device)[None, None, :]
        x = padded[torch.arange(b, device=x.device)[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2)
        flip = torch.rand(b, 1, 1, 1, device=x.device, generator=generator) < 0.5
        x = torch.where(flip, x.flip(-1), x)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def load_data(root, device, seed):
    train_data = CIFAR10(root, train=True, download=True)
    test_data = CIFAR10(root, train=False, download=True)
    labels = np.asarray(train_data.targets)
    train_idx, val_idx = stratified_split(labels, seed)
    # 归一化统计量只使用 45,000 张训练图片，避免验证集信息泄漏。
    selected = train_data.data[train_idx].astype(np.float64) / 255.0
    mean = selected.mean(axis=(0, 1, 2)).tolist()
    std = selected.std(axis=(0, 1, 2)).tolist()
    del selected
    def pack(images, targets):
        return (torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).to(device),
                torch.tensor(targets, dtype=torch.long, device=device))
    train = pack(train_data.data[train_idx], labels[train_idx])
    val = pack(train_data.data[val_idx], labels[val_idx])
    test = pack(test_data.data, test_data.targets)
    stats = (torch.tensor(mean, device=device).view(1, 3, 1, 1),
             torch.tensor(std, device=device).view(1, 3, 1, 1))
    return train, val, test, stats, train_idx, val_idx, mean, std, train_data.classes


@torch.no_grad()
def evaluate(model, data, stats, batch_size):
    model.eval()
    images, targets = data
    losses, correct = torch.zeros((), device=images.device), torch.zeros((), device=images.device)
    probs = []
    for start in range(0, len(images), batch_size):
        x = prepare_images(images[start:start + batch_size], *stats)
        y = targets[start:start + batch_size]
        logits = model(x)
        losses += F.cross_entropy(logits, y, reduction="sum")
        correct += (logits.argmax(1) == y).sum()
        probs.append(logits.softmax(1).cpu())
    return (losses.item() / len(images), correct.item() / len(images),
            torch.cat(probs).numpy())


def train_one(name, augment, args, data, stats, classes, mean, std):
    seed_all(args.seed)  # 两组模型采用相同初始权重。
    out = Path(args.output) / name
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = data
    device = train[0].device
    model = SmallCNN().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    aug_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    config = dict(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  lr=args.lr, weight_decay=5e-4, dropout=0.3, augment=augment,
                  mean=mean, std=std, classes=classes, optimizer="AdamW",
                  scheduler="CosineAnnealingLR", eta_min=1e-5, pretrained=False,
                  parameters=sum(p.numel() for p in model.parameters()),
                  python_version=platform.python_version(), numpy_version=np.__version__,
                  torch_version=str(torch.__version__), torchvision_version=str(torchvision.__version__),
                  device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                  mixed_precision=device.type == "cuda", deterministic=True)
    save_json(out / "config.json", config)
    history, best_acc, best_epoch = [], -1.0, 0
    start_time = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        shuffle_rng = torch.Generator(device=device).manual_seed(args.seed + epoch)
        order = torch.randperm(len(train[0]), device=device, generator=shuffle_rng)
        total_loss, correct = torch.zeros((), device=device), torch.zeros((), device=device)
        lr = optimizer.param_groups[0]["lr"]
        for indices in order.split(args.batch_size):
            x = prepare_images(train[0][indices], *stats, augment=augment, generator=aug_rng)
            y = train[1][indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("训练出现非有限损失")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach().float() * len(indices)
            correct += (logits.detach().argmax(1) == y).sum()
        val_loss, val_acc, _ = evaluate(model, val, stats, args.batch_size)
        row = dict(epoch=epoch, lr=lr, train_loss=total_loss.item() / len(train[0]),
                   train_acc=correct.item() / len(train[0]), val_loss=val_loss, val_acc=val_acc,
                   seconds=time.perf_counter() - epoch_start)
        history.append(row)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            # 权重转到 CPU 保存；评估时可在 CPU 或 CUDA 上加载。
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(dict(state_dict=state, config=config, epoch=epoch,
                            val_acc=val_acc), out / "best.pt")
        scheduler.step()
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(f"{name} {epoch:02d}/{args.epochs} loss={row['train_loss']:.4f} "
              f"train={row['train_acc']:.4f} val={val_acc:.4f} "
              f"best={best_acc:.4f} time={row['seconds']:.1f}s", flush=True)
    training_seconds = time.perf_counter() - start_time
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    # 所有轮次结束后，才用最佳验证权重对测试集评估一次。
    test_loss, test_acc, probs = evaluate(model, test, stats, args.batch_size)
    labels = test[1].cpu().numpy()
    predictions = probs.argmax(1)
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (labels, predictions), 1)
    assert cm.sum() == 10000 and np.all(cm.sum(1) == 1000)
    assert np.isclose(np.trace(cm) / cm.sum(), test_acc)
    np.savetxt(out / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    np.savez_compressed(out / "predictions.npz", labels=labels, predictions=predictions,
                        probabilities=probs)
    metrics = dict(best_epoch=best_epoch, best_val_acc=best_acc, test_loss=test_loss,
                   test_accuracy=test_acc, test_correct=int(np.trace(cm)), test_total=int(cm.sum()),
                   per_class_accuracy=(cm.diagonal() / cm.sum(1)).tolist(),
                   training_seconds=training_seconds, parameters=config["parameters"])
    save_json(out / "metrics.json", metrics)
    print(f"FINISHED {name}: {json.dumps(metrics)}", flush=True)
    return metrics


def export_cam(run_dir, test, stats):
    """固定选择 8 个错误与 4 个正确样本，保存用于可视化的热图。"""
    run_dir = Path(run_dir)
    checkpoint = torch.load(run_dir / "best.pt", map_location=test[0].device, weights_only=True)
    model = SmallCNN().to(test[0].device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    pred_file = np.load(run_dir / "predictions.npz")
    labels, predictions = pred_file["labels"], pred_file["predictions"]
    # 优先给出多种错误类别；不按置信度挑选最夸张的个例。
    wrong = []
    seen = set()
    for i in np.flatnonzero(labels != predictions):
        pair = (int(labels[i]), int(predictions[i]))
        if pair not in seen:
            wrong.append(int(i))
            seen.add(pair)
        if len(wrong) == 8:
            break
    right = np.flatnonzero(labels == predictions)[:4].tolist()
    indices = wrong + right
    captures = []
    handle = model.features[19].register_forward_hook(lambda m, a, out: captures.append(out))
    images, maps = [], []
    for index in indices:
        captures.clear()
        x = prepare_images(test[0][index:index + 1], *stats)
        logits = model(x)
        feature = captures[0]
        gradients = torch.autograd.grad(logits[0, predictions[index]], feature)[0]
        cam = (gradients.mean((2, 3), keepdim=True) * feature).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / max(float(cam.max() - cam.min()), 1e-8)
        maps.append(cam)
        images.append(test[0][index].permute(1, 2, 0).cpu().numpy())
    handle.remove()
    np.savez_compressed(run_dir / "examples.npz", indices=np.array(indices),
                        images=np.array(images), cams=np.array(maps), labels=labels[indices],
                        predictions=predictions[indices],
                        confidence=pred_file["probabilities"][indices].max(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="runs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--experiment", default="both", choices=["both", "baseline", "augmented"])
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs 和 batch-size 必须为正整数")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(4)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    train, val, test, stats, ti, vi, mean, std, classes = load_data(args.data, device, args.seed)
    np.savez_compressed(Path(args.output) / "split_indices.npz", train=ti, val=vi)
    print(f"device={device}; train=45000 val=5000 test=10000; mean={mean}; std={std}", flush=True)
    results = {}
    names = ["baseline", "augmented"] if args.experiment == "both" else [args.experiment]
    for name in names:
        results[name] = train_one(name, name == "augmented", args, (train, val, test),
                                  stats, classes, mean, std)
    # 主模型按验证集准确率选择，不根据测试集结果作选择。
    best_name = max(results, key=lambda name: results[name]["best_val_acc"])
    save_json(Path(args.output) / "summary.json", dict(selected_by_validation=best_name, runs=results))
    export_cam(Path(args.output) / best_name, test, stats)


if __name__ == "__main__":
    main()
