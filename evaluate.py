"""Evaluate a single public checkpoint or the complete paper matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from mobilestgcn.data import SPLITS, Skeletons
from mobilestgcn.model import BUDGETS, MobileSTGCN

ROOT = Path(__file__).resolve().parent
PAPER = json.loads((ROOT / "paper.json").read_text())


def load_model(split, name, weights=None):
    key = f"{split}/{name}"
    path = Path(weights) if weights else ROOT / "weights" / (key + ".pt")
    if (
        weights is None
        and hashlib.sha256(path.read_bytes()).hexdigest() != PAPER[key]["sha256"]
    ):
        raise ValueError(f"Weight checksum mismatch for {key}")
    model = MobileSTGCN(name, SPLITS[split][0])
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval()


@torch.inference_mode()
def warm_up_compiled(models, dataset, batch_size, device):
    """Compile the full and final batch shapes before scoring any clips."""
    size = len(dataset)
    batches = [range(min(size, batch_size))]
    remainder = size % batch_size
    if size > batch_size and remainder:
        batches.append(range(size - remainder, size))
    for indices in batches:
        inputs = torch.stack([dataset[index][0] for index in indices]).to(device)
        for model in models.values():
            torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast(
                "cuda", enabled=device.type == "cuda", dtype=torch.float16
            ):
                model(inputs)


@torch.inference_mode()
def evaluate(models, loader, device):
    counts = {name: [0, 0] for name in models}
    total = 0
    for x, labels, _, _ in loader:
        x, labels = x.to(device), labels.to(device)
        for name, model in models.items():
            torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast(
                "cuda", enabled=device.type == "cuda", dtype=torch.float16
            ):
                scores = model(x)
            if not torch.isfinite(scores).all():
                raise RuntimeError(f"Nonfinite logits for {name}")
            counts[name][0] += int(scores.argmax(1).eq(labels).sum())
            counts[name][1] += int(
                scores.topk(5, dim=1).indices.eq(labels[:, None]).any(1).sum()
            )
        total += len(labels)
    return total, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=BUDGETS)
    parser.add_argument(
        "--weights", type=Path, help="User checkpoint, requires a model and split"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--compile", action="store_true", help="TorchInductor reduce-overhead"
    )
    parser.add_argument(
        "--check", action="store_true", help="Require both paper scores at two decimals"
    )
    args = parser.parse_args()
    if args.weights and not (args.model and args.split):
        parser.error("Use --weights with --split and --model")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    failures = []
    for split in [args.split] if args.split else SPLITS:
        print(f"Loading {split}", flush=True)
        dataset = Skeletons(args.data, split)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=64, num_workers=args.workers
        )
        models = {}
        for name in [args.model] if args.model else BUDGETS:
            model = load_model(split, name, args.weights).to(device)
            models[name] = (
                torch.compile(model, mode="reduce-overhead") if args.compile else model
            )
        if args.compile:
            warm_up_compiled(models, dataset, loader.batch_size, device)
        total, counts = evaluate(models, loader, device)
        for name, (one, five) in counts.items():
            key = f"{split}/{name}"
            expected = PAPER[key]
            actual = [f"{100 * v / total:.2f}" for v in (one, five)]
            match = actual == [expected["top1"], expected["top5"]]
            print(
                json.dumps(
                    dict(
                        key=key,
                        samples=total,
                        correct=one,
                        correct5=five,
                        top1=actual[0],
                        top5=actual[1],
                        matches_table=match,
                    )
                ),
                flush=True,
            )
            if not match:
                failures.append(key)
        del models, model, loader, dataset
    if args.check and failures:
        raise SystemExit("Paper score differences: " + ", ".join(failures))


if __name__ == "__main__":
    main()
