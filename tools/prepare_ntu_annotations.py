#!/usr/bin/env python3
"""Convert official NTU `.skeleton` files to the PYSKL-compatible 3D pickle.

This is a compact, dependency-free adaptation of PYSKL's `ntu_preproc.py`
(Apache-2.0). It preserves the official X-Sub/X-View/X-Set split definitions.
"""

import argparse
import multiprocessing as mp
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

TRAINING_SUBJECTS = {
    1,
    2,
    4,
    5,
    8,
    9,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    25,
    27,
    28,
    31,
    34,
    35,
    38,
    45,
    46,
    47,
    49,
    50,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    70,
    74,
    78,
    80,
    81,
    82,
    83,
    84,
    85,
    86,
    89,
    91,
    92,
    93,
    94,
    95,
    97,
    98,
    100,
    103,
}
SAMPLE_ID_RE = re.compile(r"^S[0-9]{3}C[0-9]{3}P[0-9]{3}R[0-9]{3}A[0-9]{3}$")


def parse_file(path_text: str) -> Optional[Dict[str, object]]:
    path = Path(path_text)
    lines = path.read_text().splitlines()
    index, frame_index, bodies = 1, 0, {}
    for _ in range(int(lines[0])):
        count = int(lines[index])
        index += 1
        if count == 0:
            continue
        for _ in range(count):
            body_id = int(lines[index].split()[0])
            index += 1
            joints_count = int(lines[index])
            index += 1
            if joints_count != 25:
                raise ValueError("unexpected joint count in {}".format(path))
            joints = np.empty((25, 3), dtype=np.float32)
            for joint in range(25):
                joints[joint] = np.asarray(lines[index].split()[:3], dtype=np.float32)
                index += 1
            record = bodies.setdefault(body_id, {"start": frame_index, "frames": []})
            record["frames"].append(joints)
        frame_index += 1
    candidates = []
    for record in bodies.values():
        keypoints = np.stack(record["frames"])
        candidates.append(
            (
                float(np.var(keypoints.reshape(-1, 3), axis=0).sum()),
                record["start"],
                keypoints,
            )
        )
    if not candidates:
        return None
    candidates.sort(reverse=True, key=lambda value: value[0])
    total = max(start + points.shape[0] for _, start, points in candidates)
    output = np.zeros((min(2, len(candidates)), total, 25, 3), dtype=np.float16)
    for person, (_, start, points) in enumerate(candidates[:2]):
        output[person, start : start + points.shape[0]] = points.astype(np.float16)
    sample_id = path.stem
    return {
        "frame_dir": sample_id,
        "label": int(sample_id.split("A")[-1]) - 1,
        "keypoint": output,
        "total_frames": total,
    }


def subject(sample_id: str) -> int:
    return int(sample_id.split("P")[1][:3])


def setup(sample_id: str) -> int:
    return int(sample_id.split("S")[1][:3])


def read_missing_ids(path: Optional[Path]) -> set:
    if path is None:
        return set()
    missing = set()
    for raw_line in path.read_text().splitlines():
        sample_id = raw_line.strip().split()[0] if raw_line.strip() else ""
        if not sample_id or sample_id.startswith("#"):
            continue
        sample_id = sample_id[:-9] if sample_id.endswith(".skeleton") else sample_id
        if SAMPLE_ID_RE.match(sample_id):
            missing.add(sample_id)
    return missing


def dump_dataset(
    annotations: List[Dict[str, object]], output: Path, ntu120: bool
) -> None:
    ids = [item["frame_dir"] for item in annotations]
    xsub_train = [item for item in ids if subject(item) in TRAINING_SUBJECTS]
    xsub_val = [item for item in ids if subject(item) not in TRAINING_SUBJECTS]
    split = {"xsub_train": xsub_train, "xsub_val": xsub_val}
    if ntu120:
        split.update(
            {
                "xset_train": [item for item in ids if setup(item) % 2 == 0],
                "xset_val": [item for item in ids if setup(item) % 2 == 1],
            }
        )
    else:
        split.update(
            {
                "xview_train": [item for item in ids if "C001" not in item],
                "xview_val": [item for item in ids if "C001" in item],
            }
        )
    with output.open("wb") as handle:
        pickle.dump({"split": split, "annotations": annotations}, handle, protocol=4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--missing-skeleton-list",
        type=Path,
        default=None,
        help="Official NTU-60 missing/incomplete sample IDs to exclude.",
    )
    parser.add_argument(
        "--missing-skeleton-list-120",
        type=Path,
        default=None,
        help="Official NTU-120 missing/incomplete sample IDs to exclude.",
    )
    args = parser.parse_args()
    files = sorted(args.raw_dir.rglob("*.skeleton"))
    if not files:
        raise SystemExit("no .skeleton files found")
    with mp.Pool(args.workers) as pool:
        annotations = [
            item
            for item in pool.imap(parse_file, map(str, files), chunksize=64)
            if item is not None
        ]
    annotations.sort(key=lambda item: item["frame_dir"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    missing60 = read_missing_ids(args.missing_skeleton_list)
    missing120 = read_missing_ids(args.missing_skeleton_list_120)
    ntu60_all = [item for item in annotations if item["label"] < 60]
    ntu60 = [item for item in ntu60_all if item["frame_dir"] not in missing60]
    dump_dataset(ntu60, args.output_dir / "ntu60_3danno.pkl", ntu120=False)
    if any(item["label"] >= 60 for item in annotations):
        ntu120 = [item for item in annotations if item["frame_dir"] not in missing120]
        dump_dataset(ntu120, args.output_dir / "ntu120_3danno.pkl", ntu120=True)
    else:
        ntu120 = []
    print(
        "processed {} NTU60 samples (excluded {} official IDs) and {} NTU120 samples (excluded {} official IDs)".format(
            len(ntu60),
            len(ntu60_all) - len(ntu60),
            len(ntu120),
            len(annotations) - len(ntu120),
        )
    )


if __name__ == "__main__":
    main()
