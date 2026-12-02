"""Train and compare Fashion-MNIST CNNs using the original project split."""

import argparse
import copy
import gzip
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def idx_data(file, kind, shape):
    header_length = 16 if kind == 2051 else 8
    if file.is_file():
        raw = file.read_bytes()
    else:
        with gzip.open(file.with_name(file.name + '.gz'), 'rb') as compressed:
            raw = compressed.read()
    magic, count = struct.unpack(">II", raw[:8])
    assert (magic, count) == (kind, shape[0]), file
    if kind == 2051:
        assert struct.unpack(">II", raw[8:16]) == shape[1:], file
    data = np.frombuffer(raw, dtype=np.uint8, offset=header_length).reshape(shape)
    return torch.from_numpy(data.copy())


def split_data(raw, prefix, size):
    image_file = raw / f"{prefix}-images-idx3-ubyte"
    label_file = raw / f"{prefix}-labels-idx1-ubyte"
    images = idx_data(image_file, 2051, (size, 28, 28)).unsqueeze(1).float().div_(255)
    labels = idx_data(label_file, 2049, (size,)).long()
    return images, labels


def loader(x, y, batch, sequence=None, shuffle=False):
    if sequence is not None:
        x, y = x[sequence], y[sequence]
    generator = torch.Generator().manual_seed(SEED) if shuffle else None
    return DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=shuffle, generator=generator)


class OriginalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.network(x)


class CompactCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.network(x.contiguous(memory_format=torch.channels_last))


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    matrix = torch.zeros((10, 10), dtype=torch.int64)
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for x, y in batches:
        logits = model(x)
        loss_sum += criterion(logits, y).item()
        prediction = logits.argmax(dim=1)
        matrix += torch.bincount(y * 10 + prediction, minlength=100).reshape(10, 10)
    correct = matrix.diag()
    total = int(matrix.sum())
    macro_f1 = (2 * correct / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)).mean().item()
    return {
        "correct": int(correct.sum()), "total": total,
        "accuracy": int(correct.sum()) / total,
        "cross_entropy": loss_sum / total,
        "macro_f1": macro_f1,
        "confusion_matrix": matrix.tolist(),
    }


def fit(train, validation, epochs):
    model = CompactCNN().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    best_state, best_epoch = None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        schedule.step()
        stats = evaluate(model, validation)
        history.append({k: stats[k] for k in ("correct", "total", "accuracy", "cross_entropy")})
        if best_state is None or stats["cross_entropy"] < history[best_epoch]["cross_entropy"]:
            best_state, best_epoch = copy.deepcopy(model.state_dict()), epoch
        print(f"epoch {epoch + 1:02d}: validation {stats['accuracy']:.2%}, loss {stats['cross_entropy']:.4f}", flush=True)
    return best_state, best_epoch + 1, history


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--original-weight", type=Path, default=Path(__file__).parent / "weights/original_cnn.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    x, y = split_data(args.raw_dir, "train", 60000)
    index = torch.randperm(60000, generator=torch.Generator().manual_seed(SEED))
    training = loader(x, y, 128, index[:50000], shuffle=True)
    validation = loader(x, y, 256, index[50000:])
    state, epoch, history = fit(training, validation, args.epochs)

    # Freeze the model via validation before reading the official test split.
    weight_path = args.output_dir / "compact_cnn.pt"
    torch.save(state, weight_path)
    upgraded = CompactCNN().to(memory_format=torch.channels_last)
    upgraded.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    original = OriginalCNN()
    original.load_state_dict(torch.load(args.original_weight, map_location="cpu", weights_only=True))
    x_test, y_test = split_data(args.raw_dir, "t10k", 10000)
    test = loader(x_test, y_test, 256)

    metrics = {
        "split_seed": SEED,
        "sample_sizes": {"training": 50000, "validation": 10000, "official_test": 10000},
        "torch": torch.__version__,
        "epochs": args.epochs,
        "selected_epoch": epoch,
        "classes": CLASSES,
        "history": history,
        "original": {
            "parameters": sum(p.numel() for p in original.parameters()),
            "weight_sha256": sha256(args.original_weight),
            "validation": evaluate(original, validation),
            "official_test": evaluate(original, test),
        },
        "upgraded": {
            "parameters": sum(p.numel() for p in upgraded.parameters()),
            "weight_sha256": sha256(weight_path),
            "validation": evaluate(upgraded, validation),
            "official_test": evaluate(upgraded, test),
        },
        "runtime_seconds": round(time.monotonic() - start, 2),
    }
    path = args.output_dir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for name in ("original", "upgraded"):
        stats = metrics[name]["official_test"]
        print(name, "test", json.dumps({k: v for k, v in stats.items() if k != "confusion_matrix"}), flush=True)
    print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
