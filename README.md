# Mobile-STGCN

Mobile-STGCN recognizes actions from 3D skeleton sequences. Each of the five models fuses joint coordinates, bone vectors, and joint motion in a single network. The graph convolution updates a fixed subset of channels in each block. The remaining channels bypass the graph operator.

This release includes PyTorch code, 20 trained student checkpoints, and recipes for supervised training and two-teacher knowledge distillation (KD). It covers the four NTU RGB+D evaluation protocols in the paper.

## Paper results

Each cell links directly to a **student checkpoint** and gives **Top-1 / Top-5 accuracy (%)**. The checkpoints use KD during training. Inference requires only the selected student.

| Model | NTU60 X-Sub | NTU60 X-View | NTU120 X-Sub | NTU120 X-Set |
|:--|--:|--:|--:|--:|
| B0 | [89.63 / 98.47](weights/NTU60_XSub/B0.pt) | [93.45 / 99.26](weights/NTU60_XView/B0.pt) | [83.64 / 97.19](weights/NTU120_XSub/B0.pt) | [84.30 / 96.68](weights/NTU120_XSet/B0.pt) |
| B1 | [89.78 / 98.48](weights/NTU60_XSub/B1.pt) | [93.59 / 99.29](weights/NTU60_XView/B1.pt) | [84.16 / 97.31](weights/NTU120_XSub/B1.pt) | [84.20 / 96.82](weights/NTU120_XSet/B1.pt) |
| B2 | [89.93 / 98.43](weights/NTU60_XSub/B2.pt) | [93.50 / 99.29](weights/NTU60_XView/B2.pt) | [84.07 / 97.35](weights/NTU120_XSub/B2.pt) | [85.01 / 96.93](weights/NTU120_XSet/B2.pt) |
| B3 | [90.12 / 98.51](weights/NTU60_XSub/B3.pt) | [93.93 / 99.32](weights/NTU60_XView/B3.pt) | [84.91 / 97.43](weights/NTU120_XSub/B3.pt) | [85.38 / 97.00](weights/NTU120_XSet/B3.pt) |
| B4 | [90.25 / 98.54](weights/NTU60_XSub/B4.pt) | [94.18 / 99.32](weights/NTU60_XView/B4.pt) | [84.97 / 97.48](weights/NTU120_XSub/B4.pt) | [85.59 / 97.11](weights/NTU120_XSet/B4.pt) |

### NTU60 X-Sub comparison

The paper compares 12 baselines with the five **Mobile-STGCN** models on the NTU RGB+D 60 cross-subject split. J denotes joints, B bones, V velocity, and JM joint motion.

| Model | Modality | Frames | Top-1 (%) | Top-5 (%) | Params (M) | GFLOPs | FPS | Train time (s/epoch) | Weight size (MB) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| ST-GCN | B | 100 | 88.10 | 97.46 | 3.09883 | 11.39523 | 1028.87 | 118.75 | 12.497 |
| ST-GCN++ | B | 100 | 89.66 | 97.76 | 1.40314 | 5.85005 | 350.39 | 257.88 | 5.664 |
| ShiftGCN++ | B | 300 | 88.34 | 97.86 | 0.47374 | 1.91368 | 196.03 | 567.27 | 2.093 |
| LightGCN V1 | J+V+B fusion | 288 | 91.49 | 98.74 | 1.73232 | 22.54324 | 159.73 | 914.19 | 8.643 |
| BlockGCN | J | 64 | 91.08 | 98.64 | 1.37278 | 3.97692 | 91.78 | 692.05 | 5.610 |
| EfficientGCN-B0 | J+V+B fusion | 288 | 89.94 | 98.29 | 0.34533 | 7.15185 | 474.77 | 286.66 | 1.489 |
| EfficientGCN-B4 | J+V+B fusion | 288 | 91.67 | 98.78 | 2.05559 | 31.56120 | 124.83 | 921.79 | 8.418 |
| EfficientGCN-B0-SG | J+V+B fusion | 288 | 90.20 | 98.44 | 0.30620 | 6.46409 | 464.78 | 282.11 | 1.331 |
| EfficientGCN-B4-SG | J+V+B fusion | 288 | 92.08 | 98.71 | 1.11994 | 17.96362 | 134.41 | 796.23 | 4.652 |
| TSGCNeXt SCR 432 | J | 256 | 92.02 | 98.56 | 3.78764 | 9.28609 | 178.03 | N/A | 15.152 |
| Hyper-GCN Base | B | 64 | 91.45 | 98.57 | 1.04168 | 3.14860 | 295.04 | N/A | 4.493 |
| Hyper-GCN Large | B | 64 | 91.98 | 98.59 | 2.30529 | 5.61448 | 270.18 | N/A | 9.570 |
| **Mobile-STGCN-B0** | J+B+JM fusion | 64 | 89.63 | 98.47 | 0.15780 | 0.34379 | 1142.92 | 43.09 | 0.804 |
| **Mobile-STGCN-B1** | J+B+JM fusion | 64 | 89.78 | 98.48 | 0.18133 | 0.39290 | 1118.84 | 44.74 | 0.900 |
| **Mobile-STGCN-B2** | J+B+JM fusion | 64 | 89.93 | 98.43 | 0.21660 | 0.46581 | 1072.12 | 45.34 | 1.042 |
| **Mobile-STGCN-B3** | J+B+JM fusion | 64 | 90.12 | 98.51 | 0.25838 | 0.51036 | 832.45 | 46.96 | 1.213 |
| **Mobile-STGCN-B4** | J+B+JM fusion | 64 | 90.25 | 98.54 | 0.30760 | 0.65681 | 963.86 | 46.77 | 1.409 |

### Efficiency reported in the paper

The paper measured batch-one inference on an NVIDIA Tesla V100 PCIe 32 GB with FP16 autocast and TorchInductor. The figures below come from the paper's efficiency evaluation. Checkpoint file sizes in this repository may differ because the release stores tensor-only state dictionaries.

| Model | Deployed parameters (M) | GFLOPs | FPS | Latency (ms) | Training (s/epoch) | Weight size (MB) |
|:--|--:|--:|--:|--:|--:|--:|
| B0 | 0.15780 | 0.34379 | 1142.92 | 0.87496 | 43.09 | 0.804 |
| B1 | 0.18133 | 0.39290 | 1118.84 | 0.89378 | 44.74 | 0.900 |
| B2 | 0.21660 | 0.46581 | 1072.12 | 0.93273 | 45.34 | 1.042 |
| B3 | 0.25838 | 0.51036 | 832.45 | 1.20128 | 46.96 | 1.213 |
| B4 | 0.30760 | 0.65681 | 963.86 | 1.03750 | 46.77 | 1.409 |

## Getting started

Follow [the environment setup](ENVIRONMENT.md) to create the Python 3.9 environment. Run all commands from the repository root. To try a checkpoint without the dataset, use a synthetic input.

```python
import torch
from evaluate import load_model

model = load_model("NTU60_XSub", "B4")
with torch.inference_mode():
    logits = model(torch.randn(1, 9, 64, 25, 2))
print(logits.shape)  # torch.Size([1, 60])
```

The input layout is batch, channels, frames, joints, people. Channels contain XYZ triples for joints, bones and joint motion, in that order. Pad an absent person with zeros. Models for NTU120 have 120 output classes. [paper.json](paper.json) lists the SHA-256 checksum, training seed, worker count, teachers, selected epoch and online or EMA track for each checkpoint.

## Prepare the data

Obtain the official NTU RGB+D 60 and NTU RGB+D 120 skeleton files and missing-skeleton lists from the [dataset providers](https://rose1.ntu.edu.sg/dataset/actionRecognition/). Extract the original 60 classes and the additional 60 classes under one directory with a single copy of each `.skeleton` file. Use a complete exclusion list for each dataset. If the NTU120 list contains only additional exclusions, combine it with the NTU60 list first.

```bash
python tools/prepare_ntu_annotations.py \
  --raw-dir /path/to/skeletons --output-dir data \
  --missing-skeleton-list /path/to/ntu60-missing.txt \
  --missing-skeleton-list-120 /path/to/ntu120-missing.txt
```

For NTU60 alone, omit the last argument and supply just the original 60 classes. If you have already prepared the filtered annotation files, point `--data` at their directory. Only use trusted pickle files.

| Split argument | Annotation file | Train | Test | Axis alignment |
|:--|:--|--:|--:|:--|
| NTU60_XSub | ntu60_3danno.pkl | 40,091 | 16,487 | Off |
| NTU60_XView | ntu60_3danno.pkl | 37,646 | 18,932 | On |
| NTU120_XSub | ntu120_3danno.pkl | 63,026 | 50,919 | Off |
| NTU120_XSet | ntu120_3danno.pkl | 54,468 | 59,477 | On |

The loader checks split counts, applies the corresponding alignment, crops the central 95% of the observed interval at evaluation time, and resamples to 64 frames. It suppresses motion at invalid observations and derives the three modalities after centering and scale normalization.

## Evaluate

```bash
# One checkpoint
python evaluate.py --data data --split NTU60_XSub --model B4

# All 20 checkpoints
python evaluate.py --data data

# Compare both metrics strictly at the precision printed in the paper
python evaluate.py --data data --split NTU120_XSet --model B0 --compile --check
```

The default evaluation uses eager CUDA FP16 autocast and batches of 64, including the final partial batch. Add `--compile` for the historical TorchInductor mode. Before scoring, compiled evaluation warms up with one full batch and the final partial batch if present. It then evaluates every clip from the beginning. The loader checks the checksum of each bundled checkpoint and requires an exact state-dictionary match. The evaluator prints sample counts, correct counts, Top-1 and Top-5. With `--check`, any difference from the table at two decimals produces a nonzero exit status. A small number of rankings can change across hardware and numerical backends.

## Train

### Supervised training

```bash
python train.py --data data --model B4 --split NTU60_XSub \
  --seed 314 --compile --output runs/B4-supervised

python evaluate.py --data data --model B4 --split NTU60_XSub \
  --weights runs/B4-supervised/best.pt
```

Use a new output directory for each run. The trainer writes its arguments, per-epoch metrics, the selected epoch and track, and a reloadable `best.pt`. It starts from random initialization. The default supervised seed is 17. The example uses the paper's B4 supervised ablation seed.

### Knowledge distillation

Supply two independently generated teacher caches for the **training partition** of the selected split. Teacher models, weights and caches are excluded from this release. See [the training recipes](TRAINING.md) for the teacher pairs, cache format, loss and optimizer schedule.

```bash
python train.py --data data --model B4 --split NTU60_XSub --compile \
  --teachers teachers/lightgcn_v1.npz teachers/blockgcn.npz \
  --output runs/B4-distilled
```

### Short supervised training check

```bash
for model in B0 B1 B2 B3 B4; do
  python train.py --data data --split NTU60_XSub --model "$model" \
    --smoke --epochs 3 --workers 1 --output "runs/smoke-$model"
done
```

This checks forward and backward passes on 512 training examples, evaluates 128 held-out examples each epoch, and reloads the best checkpoint. These small samples are for testing the training pipeline.

## Measure inference speed

```bash
python benchmark.py --data data --model B4
```

Omit `--model` to time all five architectures. Use `--quick` for a shorter diagnostic. The script folds learned edge scores into the adjacency matrices, checks compiled outputs against eager execution, and times a two-person NTU60 X-Sub clip already on the GPU. Timing includes the forward pass, softmax, aggregation and synchronization. It excludes data loading, preprocessing and compilation.

The full protocol warms up for seven seconds, then runs five sessions with 1,200 warm-up and 12,000 timed iterations each. If the FPS range exceeds five, it repeats with twice as many iterations. The result is the mean of the session FPS values. This script uses the released accuracy checkpoints. The paper timed separate checkpoints with the same deployed architectures.

See [third-party acknowledgments](THIRD_PARTY.md) for data and implementation credits.
