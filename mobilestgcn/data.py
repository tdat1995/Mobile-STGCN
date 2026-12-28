"""Canonical skeleton representation, masked temporal interpolation and alignment."""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import PARENTS as CANONICAL_PARENTS

SPLITS = {
    "NTU60_XSub": (60, "xsub", 40091, 16487),
    "NTU60_XView": (60, "xview", 37646, 18932),
    "NTU120_XSub": (120, "xsub", 63026, 50919),
    "NTU120_XSet": (120, "xset", 54468, 59477),
}


def augment(cfg, epoch):
    q = min(1.0, max(0.0, (epoch - 110) / 30))
    return dict(
        blockgcn_rotation=True,
        temporal_crop=[0.75 + 0.125 * q, 1.0],
        historical_scale=[0.9 + 0.05 * q, 1.1 - 0.05 * q],
        rotation_radians=0.3 - 0.15 * q,
    )


Z = np.array([0.0, 0.0, 1.0])
X = np.array([1.0, 0.0, 0.0])
EPS = 1e-8


def rotation_between(vector, target):
    unit = vector / np.linalg.norm(vector)
    cross = np.cross(unit, target)
    sine = np.linalg.norm(cross)
    cosine = np.clip(unit @ target, -1.0, 1.0)
    if sine <= EPS:
        if cosine >= 0:
            return np.eye(3)
        basis = np.eye(3)[np.argmin(np.abs(unit))]
        axis = np.cross(unit, basis)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    x, y, z = cross / sine
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)


def sequence_rotation(source, valid):
    anchors = source[0, :, :, :][:, [0, 1, 4, 8]].astype(np.float64)
    usable = (
        valid[0]
        & np.isfinite(anchors).all((1, 2))
        & np.any(anchors != 0, axis=-1).all(1)
    )
    for idx in np.flatnonzero(usable):
        base, mid, left, right = anchors[idx]
        spine, shoulder = mid - base, right - left
        if min(np.linalg.norm(spine), np.linalg.norm(shoulder)) > EPS:
            vertical = rotation_between(spine, Z)
            # PYSKL's second rotation is a full 3D shoulder-to-X rotation.
            horizontal = rotation_between(vertical @ shoulder, X)
            return horizontal @ vertical, int(idx)
    return np.eye(3), None


def align(source, valid, cfg):
    if not cfg.get("skeletal_axis_alignment", False):
        return source
    rotation, index = sequence_rotation(source, valid)
    if index is None:
        return source
    result = np.zeros_like(source)
    observed = valid[..., None] & np.isfinite(source).all(axis=-1)
    result[observed] = source[observed].astype(np.float64) @ rotation.T
    return result


PARENTS = np.asarray(CANONICAL_PARENTS)
ROOT_JOINT = 20
NONSELF = np.flatnonzero(PARENTS != np.arange(len(PARENTS)))


def lengths(joints):
    offsets = joints[:, :, NONSELF, :] - joints[:, :, PARENTS[NONSELF], :]
    return np.linalg.norm(offsets, axis=-1)


def body_scale(joints):
    values = lengths(joints)
    eligible = values[values > 1e-5]
    return float(np.median(eligible)) if eligible.size else 1.0


def derived_numpy(joints):
    bone = joints - joints[:, :, PARENTS, :]
    bone[:, :, ROOT_JOINT] = 0
    motion = np.zeros_like(joints)
    motion[:, :-1] = joints[:, 1:] - joints[:, :-1]
    return np.concatenate((joints, bone, motion), axis=-1).transpose(3, 1, 2, 0).copy()


def derived_tensor(joints):
    parents = torch.as_tensor(CANONICAL_PARENTS, device=joints.device)
    bone = joints - joints[:, :, :, parents, :]
    bone[:, :, :, ROOT_JOINT] = 0
    motion = torch.zeros_like(joints)
    motion[:, :, :-1] = joints[:, :, 1:] - joints[:, :, :-1]
    return torch.cat((joints, bone, motion), dim=1)


def _rot(rot):
    """
    rot: T,3
    """
    cos_r, sin_r = rot.cos(), rot.sin()  # T,3
    zeros = torch.zeros(rot.shape[0], 1)  # T,1
    ones = torch.ones(rot.shape[0], 1)  # T,1

    r1 = torch.stack((ones, zeros, zeros), dim=-1)  # T,1,3
    rx2 = torch.stack((zeros, cos_r[:, 0:1], sin_r[:, 0:1]), dim=-1)  # T,1,3
    rx3 = torch.stack((zeros, -sin_r[:, 0:1], cos_r[:, 0:1]), dim=-1)  # T,1,3
    rx = torch.cat((r1, rx2, rx3), dim=1)  # T,3,3

    ry1 = torch.stack((cos_r[:, 1:2], zeros, -sin_r[:, 1:2]), dim=-1)
    r2 = torch.stack((zeros, ones, zeros), dim=-1)
    ry3 = torch.stack((sin_r[:, 1:2], zeros, cos_r[:, 1:2]), dim=-1)
    ry = torch.cat((ry1, r2, ry3), dim=1)

    rz1 = torch.stack((cos_r[:, 2:3], sin_r[:, 2:3], zeros), dim=-1)
    r3 = torch.stack((zeros, zeros, ones), dim=-1)
    rz2 = torch.stack((-sin_r[:, 2:3], cos_r[:, 2:3], zeros), dim=-1)
    rz = torch.cat((rz1, rz2, r3), dim=1)

    rot = rz.matmul(ry).matmul(rx)
    return rot


def random_rot(data_numpy, theta=0.3):
    """
    data_numpy: C,T,V,M
    """
    data_torch = torch.from_numpy(data_numpy)
    C, T, V, M = data_torch.shape
    data_torch = (
        data_torch.permute(1, 0, 2, 3).contiguous().view(T, C, V * M)
    )  # T,3,V*M
    rot = torch.zeros(3).uniform_(-theta, theta)
    rot = torch.stack(
        [
            rot,
        ]
        * T,
        dim=0,
    )
    rot = _rot(rot)  # T,3,3
    data_torch = torch.matmul(rot, data_torch)
    data_torch = data_torch.view(T, C, V, M).permute(1, 0, 2, 3).contiguous()

    return data_torch


def crop_span(mask, interval, rng):
    valid = np.flatnonzero(mask.any(axis=0))
    if valid.size == 0:
        return 0, 0
    first, last = int(valid[0]), int(valid[-1]) + 1
    extent = last - first
    if len(interval) == 1:
        bias = int((1 - interval[0]) * extent / 2)
        return first + bias, last - bias
    p = rng.rand(1) * (interval[1] - interval[0]) + interval[0]
    count = int(np.minimum(np.maximum(int(np.floor(extent * p)), 64), extent))
    bias = int(rng.randint(0, extent - count + 1))
    return first + bias, first + bias + count


def contributors(source_frames, frames, device):
    """Exact indices having positive weight under align_corners=False."""
    denominator = 2 * frames
    numerator = (2 * torch.arange(frames, device=device) + 1) * source_frames - frames
    coordinate = numerator.clamp(0, (source_frames - 1) * denominator)
    lo = coordinate // denominator
    hi = lo + (coordinate % denominator != 0).to(lo.dtype)
    return lo, hi


def resize_observed(x, origins, frames):
    """Resize N,C,T,V,M and propagate N,K,T,M origins for K modality parts.

    A negative origin marks a missing observation. A target receiving two
    positive-weight observations must get both from the same source clip.
    """
    n, c, t, v, m = x.shape
    groups = origins.shape[1]
    assert origins.shape == (n, groups, t, m) and c % groups == 0 and frames > 0
    assert origins.device == x.device
    if t == 0:
        return (
            x.new_zeros(n, c, frames, v, m),
            origins.new_full((n, groups, frames, m), -1),
        )
    lo, hi = contributors(t, frames, x.device)
    first, second = origins.index_select(2, lo), origins.index_select(2, hi)
    keep = first.ge(0) & first.eq(second)
    observed = first.masked_fill(~keep, -1)
    raw = x.permute(0, 1, 3, 4, 2).contiguous().view(1, 1, n * c * v * m, t)
    resized = F.interpolate(
        raw, size=(n * c * v * m, frames), mode="bilinear", align_corners=False
    )
    resized = resized.view(n, c, v, m, frames).permute(0, 1, 4, 2, 3).contiguous()
    # Copy exact observations from source to avoid roundoff at integral positions.
    resized = torch.where(
        lo.eq(hi)[None, None, :, None, None], x.index_select(2, lo), resized
    )
    mask = keep.repeat_interleave(c // groups, dim=1).unsqueeze(-2)
    return resized.masked_fill(~mask, 0), observed


def masked_joints(keypoint, cfg, training, rng, epoch=1):
    assert cfg["data"]["frames"] == 64 and cfg["evaluation"]["primary"] == "E2-64"
    settings = augment(cfg, epoch) if training else cfg["augmentation"]
    source = np.zeros((2, keypoint.shape[1], 25, 3), dtype=np.float32)
    people = min(len(keypoint), 2)
    source[:people] = keypoint[:people]
    valid = np.any(source != 0, axis=(2, 3))
    source = align(source, valid, cfg)
    scale = 1.0
    if training:
        # Reserve exactly the legacy NumPy angle draw and isotropic scale draw.
        rng.uniform(-10.0, 10.0, size=3)
        scale = rng.uniform(*settings["historical_scale"])
    interval = (
        settings["temporal_crop"] if training else cfg["evaluation"]["center_crop"]
    )
    assert interval is not None and not settings.get("sampling")
    a, b = crop_span(valid, interval, rng)
    cropped = torch.from_numpy(source[:, a:b].transpose(3, 1, 2, 0).copy()).unsqueeze(0)
    present = torch.from_numpy(valid[:, a:b].T.copy())[None, None]
    origins = torch.where(present, 0, -1)
    sampled, origins = resize_observed(cropped, origins, frames=64)
    sampled_valid = origins[0, 0].ge(0).T.numpy()
    sampled = sampled[0].numpy()
    if training and settings["blockgcn_rotation"]:
        sampled = random_rot(sampled, theta=settings["rotation_radians"]).numpy()
    if training:
        sampled = sampled * scale
    joints = sampled.transpose(3, 1, 2, 0)
    joints = joints - joints[:, :, 0:1, :].copy()
    joints[~sampled_valid] = 0
    joints /= body_scale(joints)
    return joints, sampled_valid, (a, b)


def features(keypoint, cfg, training, rng, epoch=1):
    joints, valid, _ = masked_joints(keypoint, cfg, training, rng, epoch)
    x = derived_numpy(joints)
    same_person = (valid[:, :-1] & valid[:, 1:]).T
    x[6:9, :-1] *= same_person[None, :, None, :]
    return x, valid.T.copy()


class Skeletons(torch.utils.data.Dataset):
    def __init__(self, directory, split, training=False, seed=17):
        classes, protocol, n_train, n_eval = SPLITS[split]
        filename = Path(directory) / f"ntu{classes}_3danno.pkl"
        with filename.open("rb") as handle:
            data = pickle.load(handle)
        key = protocol + ("_train" if training else "_val")
        ids = data["split"][key]
        if len(ids) != (n_train if training else n_eval) or len(set(ids)) != len(ids):
            raise ValueError(
                f"Unexpected split {key} in {filename}. Check missing skeleton exclusions."
            )
        by_id = {item["frame_dir"]: item for item in data["annotations"]}
        self.items = [by_id[name] for name in ids]
        self.training = training
        self.epoch = 1
        self.rng = np.random.RandomState(seed)
        self.cfg = dict(
            skeletal_axis_alignment=protocol in ("xset", "xview"),
            data=dict(frames=64),
            augmentation={},
            evaluation=dict(primary="E2-64", center_crop=[0.95]),
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        x, valid = features(
            item["keypoint"], self.cfg, self.training, self.rng, self.epoch
        )
        return (
            torch.from_numpy(x),
            int(item["label"]),
            torch.from_numpy(valid),
            item["frame_dir"],
        )
