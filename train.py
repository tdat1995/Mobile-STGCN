"""Train a Mobile-STGCN student with supervised learning or cached paired teachers."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate import PAPER, evaluate, load_model
from mobilestgcn.data import SPLITS, Skeletons
from mobilestgcn.distillation import classification, read_teacher
from mobilestgcn.ema import MultiDecayEMA
from mobilestgcn.jmda import mix
from mobilestgcn.model import BUDGETS, MobileSTGCN


def worker_seed(_worker_id):
    torch.utils.data.get_worker_info().dataset.rng = np.random.RandomState(
        torch.initial_seed() % 2**32
    )


def learning_rate(epoch):
    if epoch <= 5:
        return 0.05 * epoch / 5
    return 0.05 * 0.1 ** sum(epoch > m for m in (110, 120))


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="A fresh experiment directory"
    )
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--model", choices=BUDGETS, required=True)
    parser.add_argument("--teachers", type=Path, nargs=2, metavar=("FIRST", "SECOND"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--smoke", action="store_true", help="Use 512 training and 128 evaluation clips"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use the paper's TorchInductor training mode",
    )
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 3 if args.smoke else 140
    if args.smoke and args.teachers:
        parser.error("Smoke tests use supervised training only")
    if args.epochs < 1:
        parser.error("Expected at least one epoch")
    if args.teachers and args.teachers[0].resolve() == args.teachers[1].resolve():
        parser.error("Two distinct teacher files are required")
    recipe = PAPER[f"{args.split}/{args.model}"]
    if args.seed is None:
        args.seed = recipe["seed"] if args.teachers else 17
    if args.workers is None:
        args.workers = recipe["workers"]
    return args


def main():
    args = options()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    classes = SPLITS[args.split][0]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "args.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n"
    )
    train = Skeletons(args.data, args.split, True, args.seed)
    if args.smoke:
        train.items = random.Random(args.seed).sample(train.items, 512)
    val = Skeletons(args.data, args.split)
    if args.smoke:
        val.items = random.Random(args.seed).sample(val.items, 128)
    settings = dict(
        batch_size=64,
        num_workers=args.workers,
        worker_init_fn=worker_seed,
        generator=torch.Generator().manual_seed(args.seed),
        pin_memory=True,
    )
    batches = DataLoader(train, shuffle=True, drop_last=True, **settings)
    test = DataLoader(val, **settings)
    indices = {item["frame_dir"]: i for i, item in enumerate(train.items)}
    teachers = [read_teacher(p, train.items, classes) for p in args.teachers or []]
    raw = MobileSTGCN(args.model, classes).to(device)
    optimizer = torch.optim.SGD(
        raw.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=0.0004
    )
    scaler = torch.amp.GradScaler("cuda")
    ema = MultiDecayEMA(raw, 5 * len(batches))

    def prepare(model):
        return (
            torch.compile(model, backend="inductor", mode="reduce-overhead")
            if args.compile
            else model
        )

    model = prepare(raw)
    shadow = prepare(ema.shadows["ema_medium"].module)
    interval = 1 if args.smoke or args.split == "NTU120_XSub" else 5
    step = 0
    best = -1
    print(
        f"{args.model} {args.split} train={len(train)} eval={len(val)} teachers={len(teachers)}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        train.epoch = epoch
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch)
        losses = []
        for x, labels, valid, ids in batches:
            x, q, w = mix(x.to(device), labels.to(device), valid.to(device), classes)
            targets = [bank[[indices[s] for s in ids]].to(device) for bank in teachers]
            optimizer.zero_grad(set_to_none=True)
            torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(x)
            loss = classification(z, q, w, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                continue
            step += 1
            ema.after_optimizer_step(raw, step)
            losses.append(loss.item())
        if not losses:
            raise RuntimeError("No successful optimizer steps")
        row = dict(
            epoch=epoch,
            steps=len(losses),
            loss=float(np.mean(losses)),
            lr=learning_rate(epoch),
        )
        if epoch % interval == 0 or epoch == args.epochs:
            models = {"online": model.eval()}
            if ema.updates:
                models["ema_medium"] = shadow.eval()
            total, counts = evaluate(models, test, device)
            for name, (one, five) in counts.items():
                row[name] = dict(top1=100 * one / total, top5=100 * five / total)
                if one > best:
                    best = one
                    student = raw if name == "online" else ema.shadows[name].module
                    torch.save(student.state_dict(), args.output / "best.pt")
                    (args.output / "best.json").write_text(
                        json.dumps(dict(epoch=epoch, track=name, **row[name])) + "\n"
                    )
        print(json.dumps(row), flush=True)
        with (args.output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
    if args.smoke:
        reloaded = load_model(args.split, args.model, args.output / "best.pt").to(
            device
        )
        total, counts = evaluate({"reload": reloaded}, test, device)
        if counts["reload"][0] != best:
            raise RuntimeError("Reloaded Top-1 count differs")
        print(f"Reload passed on {total} clips", flush=True)


if __name__ == "__main__":
    main()
