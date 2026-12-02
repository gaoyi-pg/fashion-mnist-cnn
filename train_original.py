"""Repeat the early exercise using SGD and validation-loss early stopping."""

import argparse
from pathlib import Path

import torch
from torch import nn

from benchmark_fashion import SEED, OriginalCNN, evaluate, loader, split_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint.exists():
        parser.error("Choose an unused checkpoint filename.")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    x, y = split_data(args.raw_dir, "train", 60000)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(SEED))
    train = loader(x, y, 64, order[:50000], shuffle=True)
    valid = loader(x, y, 256, order[50000:])
    model = OriginalCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    best_loss, stale = float("inf"), 0
    for epoch in range(1, 31):
        model.train()
        for images, labels in train:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        validation = evaluate(model, valid)
        print(f"epoch {epoch:02d}, validation loss {validation['cross_entropy']:.5f}", flush=True)
        if validation["cross_entropy"] < best_loss - 0.001:
            best_loss, stale = validation["cross_entropy"], 0
            torch.save(model.state_dict(), args.checkpoint)
        else:
            stale += 1
            if stale >= 5:
                break


if __name__ == "__main__":
    main()
