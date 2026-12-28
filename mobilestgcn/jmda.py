"""Apply the frozen JDA decisions to coordinates, labels and source masks."""

import random

import numpy as np
import torch
import torch.nn.functional as F

from .data import derived_tensor, resize_observed


def spatial(x, y, origins):
    n, c, _, _, _ = x.shape
    if not n:
        return x, y, origins
    order = torch.randperm(n).to(x.device)
    permuted = x[order].clone()
    permuted_origins = origins[order]
    shared = c // 3
    retained = 0
    for i in range(shared):
        if random.random() < 0.5:
            x[:, i * 3 : (i + 1) * 3] = permuted[:, i * 3 : (i + 1) * 3]
            origins[:, i] = permuted_origins[:, i]
        else:
            retained += 1
    coefficient = retained / shared
    return x, coefficient * y + (1 - coefficient) * y[order], origins


def temporal(x, y, origins):
    n, _, time, _, _ = x.shape
    if not n:
        return x, y, origins
    length = max(1, int(time * np.random.beta(1.0, 1.0)))
    coefficient = length / time
    order = torch.randperm(n).to(x.device)
    a, a_mask = resize_observed(x, origins, length)
    b, b_mask = resize_observed(x[order], origins[order], time - length)
    return (
        torch.cat((a, b), dim=2),
        coefficient * y + (1 - coefficient) * y[order],
        torch.cat((a_mask, b_mask), dim=2),
    )


def mix(inputs, labels, valid, classes):
    joint = inputs[:, :3].float()
    n, _, time, joints, people = joint.shape
    assert valid.shape == (n, time, people) and valid.dtype == torch.bool
    assert valid.device == inputs.device
    variants = []
    for i in range(3):
        part = joint.clone()
        part[:, i] = 0
        variants.append(part)
    x = torch.cat(variants, dim=1)
    y = torch.cat(
        (F.one_hot(labels, classes).float(), torch.eye(n, device=labels.device)), dim=1
    )
    ids = torch.arange(n, device=x.device)[:, None, None]
    origins = torch.where(valid, ids, -1)[:, None].repeat(1, 3, 1, 1)
    operations = (spatial, temporal)
    for i in np.random.permutation(2):
        count = int(random.random() * 0.5 * n)
        x[:count], y[:count], origins[:count] = operations[i](
            x[:count], y[:count], origins[:count]
        )
        order = torch.randperm(n).to(x.device)
        x, y, origins = x[order], y[order], origins[order]
    # All three variants contribute to reconstructed XYZ. Drop partial poses
    # instead of normalizing only some coordinates or changing JDA label weights.
    frame_valid = origins.ge(0).all(dim=1)
    mixed = x.view(n, 3, 3, time, joints, people).sum(1) / 2
    mixed = mixed.masked_fill(~frame_valid[:, None, :, None, :], 0)
    continuity = origins[:, :, 1:].eq(origins[:, :, :-1]).all(dim=1)
    motion_valid = frame_valid[:, 1:] & frame_valid[:, :-1] & continuity
    result = derived_tensor(mixed)
    result[:, 6:9, :-1].masked_fill_(~motion_valid[:, None, :, None, :], 0)
    return result, y[:, :classes], y[:, classes:]
