# Fashion-MNIST CNN comparison

A small PyTorch image-recognition experiment compares a one-convolution baseline with a two-block CNN. Both checkpoints are included so you can score 10,000 test images before deciding whether to retrain.

## Quick start

Use Python 3.11 or 3.12. Run commands from the repository root in a virtual environment.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the four IDX files from the [Fashion-MNIST distribution](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion). Place them in `data/`. The reader accepts the original gzip files or their decompressed equivalents.

| File | Contents |
| --- | --- |
| `train-images-idx3-ubyte.gz` | 60,000 training images |
| `train-labels-idx1-ubyte.gz` | Training labels |
| `t10k-images-idx3-ubyte.gz` | 10,000 test images |
| `t10k-labels-idx1-ubyte.gz` | Test labels |

```sh
python evaluate.py --raw-dir data
python benchmark_fashion.py --raw-dir data --output-dir runs/compact-01
```

To repeat the earlier SGD exercise, run `python train_original.py --raw-dir data --checkpoint runs/early-01/best.pt`. A fresh fit can differ from the archived training run. To compare your new baseline, pass that file via `--original-weight` when running the compact benchmark.

The first command evaluates the supplied weights. The second trains the compact CNN for eight CPU epochs, saves the best validation checkpoint, and writes a new metrics file. Supply a fresh output directory for each run.

## Recorded results

| Model | Trainable parameters | Test correct | Test accuracy | Macro F1 | Mean cross-entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original CNN | 201,578 | 7,450 / 10,000 | 74.50% | 0.7193 | 0.6857 |
| Compact CNN | 105,914 | 9,174 / 10,000 | 91.74% | 0.9169 | 0.2337 |

The improvement was **17.24 percentage points** on the official test set. The compact model uses about 47.5% fewer trainable parameters. Class order, both confusion matrices, checkpoint hashes, and per-epoch validation scores are in [the recorded run](results/metrics.json).

## How the experiment evolved

1. The original learning exercise used a single 3×3 convolution, max pooling, a dense head, and SGD. Validation loss governed early stopping. Its saved weights are in `weights/original_cnn.pt`.
2. The extension added a second convolution block and batch normalization, cut the flattened feature size through pooling, and used dropout in the classifier. Training switched to AdamW and cosine annealing.
3. The original 60,000 training images were split into 50,000 training and 10,000 validation samples with seed 42. Pixels were divided by 255. The compact checkpoint with the smallest validation cross-entropy was from epoch 8. The official test split was scored after selection.

Several choices changed at once, so the observed improvement cannot be attributed to batch normalization or optimizer choice alone. Fashion-MNIST contains centered, grayscale 28×28 product images. These scores describe this benchmark and a single data split.

## Attribution

The Python implementations and trained parameters are released under the [MIT license](LICENSE). Images and labels are distributed by [Han Xiao, Kashif Rasul, and Roland Vollgraf](https://github.com/zalandoresearch/fashion-mnist). The repository contains no dataset files.
