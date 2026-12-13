"""Measure an unaugmented training epoch, including CPU to GPU copies."""

import gc
import random
import statistics
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from _digitlab import Network
from torch.nn import functional as F

from digitlab.mnist import load
from digitlab.model import RUN, SEED, initial_weights, save_json
from digitlab.reference import Reference

IMPLEMENTATIONS = ("cpu", "naive", "tiled", "torch")
BATCHES = (32, 64, 128, 256, 512, 1024)
REPEATS = 5
LR = 0.02
MOMENTUM = 0.9


def run(impl, batch, images, labels):
    use_gpu = impl != "cpu"
    initial = initial_weights()
    if use_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    if impl in ("naive", "tiled"):
        model = Network(batch, initial, impl)

        def step(i):
            model.stage(images[i : i + batch], labels[i : i + batch])
            model.train(LR, MOMENTUM)
    else:
        device = "cuda" if use_gpu else "cpu"
        model = Reference(initial, device)
        opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
        x, y = torch.from_numpy(images), torch.from_numpy(labels).long()

        def step(i):
            opt.zero_grad(set_to_none=True)
            logits, _ = model(x[i : i + batch].to(device))
            loss = F.cross_entropy(logits, y[i : i + batch].to(device))
            loss.backward()
            opt.step()

    if use_gpu:
        torch.cuda.synchronize()
    start = perf_counter_ns()
    for i in range(0, len(labels), batch):
        step(i)
    if use_gpu:
        torch.cuda.synchronize()
    elapsed = (perf_counter_ns() - start) / 1e6
    peak = None
    if impl == "torch":
        peak = torch.cuda.max_memory_allocated() - before
    elif use_gpu:
        peak = model.allocated_bytes
    return elapsed, peak


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.init()
    x, y = load("train")
    order = np.random.default_rng(SEED).permutation(len(y))
    x, y = x[order], y[order]
    for impl in IMPLEMENTATIONS:
        run(impl, 128, x[:2048], y[:2048])
    rng = random.Random(SEED)
    cases = [(impl, b) for b in BATCHES for impl in IMPLEMENTATIONS]
    results = {
        (impl, b): {"impl": impl, "batch": b, "timesMs": [], "gpuBytes": None}
        for impl, b in cases
    }
    for repeat in range(REPEATS):
        rng.shuffle(cases)
        for impl, batch in cases:
            gc.collect()
            elapsed, peak = run(impl, batch, x, y)
            row = results[impl, batch]
            row["timesMs"].append(round(elapsed, 3))
            row["gpuBytes"] = peak
            print(repeat, impl, batch, round(elapsed, 1), peak, flush=True)
    for row in results.values():
        row["medianMs"] = statistics.median(row["timesMs"])
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    driver = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
            "-i",
            "0",
        ],
        text=True,
    ).strip()
    save_json(
        RUN / "benchmark.json",
        {
            "cpu": cpu,
            "gpu": torch.cuda.get_device_name(0),
            "driver": driver,
            "pytorch": torch.__version__,
            "threads": torch.get_num_threads(),
            "repeats": REPEATS,
            "samples": len(x),
            "batches": BATCHES,
            "results": list(results.values()),
        },
    )


if __name__ == "__main__":
    main()
