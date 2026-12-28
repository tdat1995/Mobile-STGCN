# Training recipes

Use [train.py](train.py) for all five budgets and all four protocols. Both recipes train the same student architecture. Inference uses the student alone.

## Architecture

The four stages have widths 32, 64, 96 and 128, with 2, 3, 3 and 2 blocks. The first block in each stage has temporal stride 1, 2, 2 and 2 respectively. Each block applies a graph convolution to the specified number of channels, followed by temporal and pointwise convolutions and a residual connection. The stage-four graph has four groups of learned edge weights.

| Model | Active channels per stage | Stem width per modality | Temporal expansion |
|:--|:--|--:|:--|
| B0 | 16, 16, 44, 56 | 8 | None |
| B1 | 16, 16, 56, 72 | 12 | None |
| B2 | 16, 24, 64, 96 | 8 | None |
| B3 | 16, 16, 56, 72 | 8 | 1.125× in stages 3 and 4 |
| B4 | 24, 24, 96, 128 | 8 | None |

## Supervised recipe

1. Select a protocol and model. Use the filtered training split, a batch size of 64 and 140 epochs. Shuffle the training partition and drop the incomplete training batch. Evaluation keeps every clip.
2. Apply a random temporal crop, rotation and isotropic scale. Through epoch 110, the crop fraction is 0.75–1.0, rotation is bounded by 0.3 radians per axis and scale is 0.9–1.1. Linearly narrow these to 0.875–1.0, 0.15 radians and 0.95–1.05 by epoch 140.
3. Apply joint mixing and propagate the same mixing proportions to labels. Recompute bones and motion after mixing. Smooth the class distribution with a uniform weight of 0.1 and minimize the batch-mean KL divergence to the student prediction.
4. Use FP16 autocast and gradient scaling with Nesterov SGD, momentum 0.9 and weight decay 0.0004. Increase the learning rate from 0.01 to 0.05 over the first five epochs. Use 0.005 from epoch 111 and 0.0005 from epoch 121.
5. Start the exponential moving average (EMA) after five epochs' worth of successful optimizer steps. Use decay 0.999 for parameters and floating-point batch-normalization statistics. Copy the other buffers.
6. Evaluate every five epochs on NTU60 X-Sub, NTU60 X-View and NTU120 X-Set, and every epoch on NTU120 X-Sub. Compare the online student with the initialized EMA student. Save the highest observed Top-1 checkpoint. The final epoch is always evaluated.

Use `--compile` for the paper's TorchInductor mode. Omitting the flag runs eager PyTorch. Use `--seed` or `--workers` to override the defaults. The historical initialization order and fixed graph-channel selection are preserved in [model.py](mobilestgcn/model.py). A seed alone does not guarantee identical numerical results on different hardware.

## Paired knowledge distillation

The paper's released checkpoints use the following teacher pairs. The seed and worker defaults for KD come from [paper.json](paper.json).

| Split | Students | Teacher 1 | Teacher 2 | Seed | Workers |
|:--|:--|:--|:--|--:|--:|
| NTU60 X-Sub | B0 | BlockGCN | EfficientGCN-B4-SG | 4096 | 4 |
| NTU60 X-Sub | B1, B3 | EfficientGCN-B0 | EfficientGCN-B4-SG | 4096 | 2 |
| NTU60 X-Sub | B2 | BlockGCN | EfficientGCN-B4-SG | 4096 | 2 |
| NTU60 X-Sub | B4 | LightGCN V1 | BlockGCN | 4096 | 4 |
| NTU60 X-View | B0–B4 | EfficientGCN-B0 | EfficientGCN-B4 | 4096 | 4 |
| NTU120 X-Sub | B0–B4 | EfficientGCN-B0 | EfficientGCN-B4-SG | 777 | 4 |
| NTU120 X-Set | B0–B4 | EfficientGCN-B0-SG | EfficientGCN-B4-SG | 17 | 4 |

### Prepare a cache for each teacher

Use a teacher trained for the same split. Run its evaluation preprocessing on each **unmixed training clip** and save the class scores before softmax. Use one row per training ID. Both teachers must use the NTU action order, where A001 is column zero. No teacher code or weights are needed during student training.

| NPZ field | Shape | Contents |
|:--|:--|:--|
| `ids` | `[N]` | Unicode skeleton IDs without filename extensions |
| `labels` | `[N]` | Integer class indices starting at zero |
| `logits` | `[N, C]` | Finite raw floating-point scores for C = 60 or 120 |

```python
import numpy as np

def save_teacher_cache(path, ids, labels, logits):
    np.savez(path, ids=np.asarray(ids, dtype=str),
             labels=np.asarray(labels, dtype=np.int64),
             logits=np.asarray(logits, dtype=np.float32))
```

The loader reorders cache rows by ID, rejects missing and duplicate clips, and checks each label. The student applies a temperature of 2 to each teacher's logits, mixes the resulting probabilities with the same sample contributions as joint mixing, and averages the two teacher distributions. The loss is 0.7 times the supervised loss plus 0.3 times the teacher-to-student KL divergence scaled by the squared temperature.

```bash
python train.py --split NTU120_XSet --model B2 --data data --compile \
  --teachers teachers/xset/efficientgcn_b0_sg.npz teachers/xset/efficientgcn_b4_sg.npz \
  --output runs/B2-xset-kd
```

Omit `--teachers` for supervised training. See the [README](README.md) for evaluation, benchmarking and a short training check.
