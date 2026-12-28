"""Batch-one FP16 inference including softmax and clip aggregation."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluate import load_model
from mobilestgcn.data import Skeletons
from mobilestgcn.model import BUDGETS


class Scores(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).float().softmax(-1).mean(0, keepdim=True)


def trial_set(compiled, x, warmups, iterations, sessions):
    fps = []
    for _ in range(sessions):
        for _ in range(warmups):
            torch.compiler.cudagraph_mark_step_begin()
            compiled(x)
        torch.cuda.synchronize()
        lat = np.empty(iterations, dtype=np.float64)
        for j in range(iterations):
            torch.compiler.cudagraph_mark_step_begin()
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            compiled(x)
            torch.cuda.synchronize()
            lat[j] = (time.perf_counter_ns() - start) / 1e6
        fps.append(1000 / lat.mean())
    return fps


def representative_input(directory):
    dataset = Skeletons(directory, "NTU60_XSub")
    for x, _, _, name in dataset:
        if x[..., 0].ne(0).any() and x[..., 1].ne(0).any():
            print("Input", name, flush=True)
            return x.unsqueeze(0)
    raise ValueError("No two-person clip found")


def measure(name, x, quick):
    model = Scores(load_model("NTU60_XSub", name).export()).cuda().eval()
    compiled = torch.compile(
        model,
        backend="inductor",
        mode="reduce-overhead",
        fullgraph=False,
        dynamic=False,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = model(x).clone()
        torch.compiler.cudagraph_mark_step_begin()
        actual = compiled(x).clone()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.02)
        torch.testing.assert_close(actual.argmax(1), expected.argmax(1))
        deadline = time.monotonic() + (1 if quick else 7)
        while time.monotonic() < deadline:
            for _ in range(256):
                torch.compiler.cudagraph_mark_step_begin()
                compiled(x)
            torch.cuda.synchronize()
        if quick:
            fps = trial_set(compiled, x, 200, 1000, 3)
        else:
            fps = trial_set(compiled, x, 1200, 12000, 5)
            if max(fps) - min(fps) > 5:
                fps = trial_set(compiled, x, 2400, 24000, 5)
    print(f"{name} mean FPS {np.mean(fps):.2f} sessions {fps}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=BUDGETS)
    parser.add_argument(
        "--quick", action="store_true", help="Short diagnostic timing only"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(torch.cuda.get_device_name(), flush=True)
    x = representative_input(args.data).cuda()
    for name in [args.model] if args.model else BUDGETS:
        print("Compiling", name, flush=True)
        measure(name, x, args.quick)
        torch._dynamo.reset()


if __name__ == "__main__":
    main()
