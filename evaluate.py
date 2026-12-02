"""Evaluate the two archived checkpoints on the official Fashion-MNIST test set."""

import argparse
from pathlib import Path

import torch

from benchmark_fashion import CompactCNN, OriginalCNN, evaluate, loader, split_data

WEIGHTS = Path(__file__).resolve().parent / "weights"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, labels = split_data(args.raw_dir, "t10k", 10000)
    batches = loader(images, labels, 256)
    models = [(OriginalCNN(), "original_cnn.pt"), (CompactCNN(), "compact_cnn.pt")]
    for model, filename in models:
        state = torch.load(WEIGHTS / filename, weights_only=True, map_location="cpu")
        model.load_state_dict(state)
        result = evaluate(model, batches)
        print(f"{filename}: {result['correct']}/{result['total']}, "
              f"accuracy {result['accuracy']:.2%}, macro-F1 {result['macro_f1']:.4f}, "
              f"cross-entropy {result['cross_entropy']:.4f}")


if __name__ == "__main__":
    main()
