"""Two-teacher distillation from user-provided raw train-set logits."""

import numpy as np
import torch
from torch.nn import functional as F


def read_teacher(path, items, classes):
    with np.load(path, allow_pickle=False) as cache:
        ids, labels, logits = (cache[k] for k in ("ids", "labels", "logits"))
    n = len(items)
    if (
        ids.shape != (n,)
        or ids.dtype.kind != "U"
        or labels.shape != (n,)
        or labels.dtype.kind not in "iu"
    ):
        raise ValueError(
            f"{path}: expected one Unicode ID and integer label per training clip"
        )
    if (
        logits.shape != (n, classes)
        or logits.dtype.kind != "f"
        or not np.isfinite(logits).all()
    ):
        raise ValueError(
            f"{path}: expected finite floating point logits of shape {(n, classes)}"
        )
    rows = {sid: i for i, sid in enumerate(ids)}
    if len(rows) != n or set(rows) != {x["frame_dir"] for x in items}:
        raise ValueError(f"{path}: duplicate or missing IDs, check the training split")
    order = [rows[x["frame_dir"]] for x in items]
    if not np.array_equal(labels[order], [x["label"] for x in items]):
        raise ValueError(f"{path}: inconsistent training labels")
    return torch.from_numpy(logits[order].astype(np.float32))


def classification(logits, targets, weights, teachers=()):
    z = logits.float()
    supervised = F.kl_div(
        F.log_softmax(z, dim=1), 0.9 * targets + 0.1 / z.shape[1], reduction="batchmean"
    )
    if not teachers:
        return supervised
    if len(teachers) != 2:
        raise ValueError("Supply two teachers")
    probabilities = [weights.float() @ F.softmax(t.float() / 2, -1) for t in teachers]
    target = torch.stack(probabilities).mean(0)
    kd = 4 * F.kl_div(F.log_softmax(z / 2, -1), target.detach(), reduction="batchmean")
    return 0.7 * supervised + 0.3 * kd
