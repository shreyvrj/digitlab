"""Train a small MLP on MNIST and serialize independent, exact FP32 checkpoints."""

import base64
import hashlib
from time import perf_counter

import numpy as np
from _digitlab import Network

from digitlab.mnist import load
from digitlab.model import RUN, SEED, SHAPES, initial_weights, save_json

BATCH = 128
EPOCHS = 12
MOMENTUM = 0.9
EARLY_STEPS = {1, 10, 50, 200}


def shifted_images(images, rng):
    # Keep half of every epoch unmodified. The rest simulate off-center writing.
    result = images.reshape(-1, 28, 28).copy()
    shifts = rng.integers(-2, 3, (len(images), 2))
    shifts[rng.random(len(images)) < 0.5] = 0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx == dy == 0:
                continue
            idx = np.flatnonzero((shifts[:, 0] == dy) & (shifts[:, 1] == dx))
            chunk = np.roll(result[idx], (dy, dx), axis=(1, 2))
            if dy:
                chunk[:, : dy if dy > 0 else 0, :] = 0
                if dy < 0:
                    chunk[:, dy:, :] = 0
            if dx:
                chunk[:, :, : dx if dx > 0 else 0] = 0
                if dx < 0:
                    chunk[:, :, dx:] = 0
            result[idx] = chunk
    return result.reshape(-1, 784)


def evaluate(net, test):
    x, y = test
    chunks = []
    for i in range(0, len(y), BATCH):
        net.stage(x[i : i + BATCH], y[i : i + BATCH])
        chunks.append(net.predict())
    logits = np.concatenate(chunks)
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return logp, {
        "correct": int((logits.argmax(1) == y).sum()),
        "loss": round(float(-logp[np.arange(len(y)), y].mean()), 6),
    }


def samples(test, logp):
    """Keep easy, ambiguous and misclassified cases for each digit."""
    x, y = test
    prob = np.exp(logp)
    predicted = prob.argmax(axis=1)
    examples = []
    used = set()
    for label in range(10):
        for kind, target in [("close", 0.84), ("clear", 0.999), ("miss", 0.65)]:
            ids = np.flatnonzero(
                (y == label) & ((predicted != y) if kind == "miss" else (predicted == y))
            )
            if not ids.size:
                continue
            order = np.argsort(abs(prob[ids].max(axis=1) - target))
            index = next(int(ids[i]) for i in order if int(ids[i]) not in used)
            used.add(index)
            pixels = np.rint(x[index] * 255).astype(np.uint8)
            examples.append(
                {
                    "index": index,
                    "label": label,
                    "kind": kind,
                    "pixels": base64.b64encode(pixels).decode("ascii"),
                    "scores": [round(float(p), 8) for p in prob[index]],
                }
            )
    return examples


def main():
    x, y = load("train")
    test = load("t10k")
    rng = np.random.default_rng(SEED)
    net = Network(BATCH, initial_weights())
    RUN.mkdir(parents=True, exist_ok=True)
    history = []
    step = 0
    elapsed = 0.0

    def checkpoint(epoch):
        weights = net.weights().astype("<f4")
        filename = f"step-{step:04d}.f32"
        (RUN / filename).write_bytes(weights.tobytes())
        logp, stats = evaluate(net, test)
        record = {
            "step": step,
            "epoch": epoch,
            **stats,
            "seconds": round(elapsed, 4),
            "file": filename,
            "sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
        }
        history.append(record)
        print(step, epoch, stats, flush=True)
        return logp

    checkpoint(0)
    for epoch in range(1, EPOCHS + 1):
        t0 = perf_counter()
        rate = 0.08 if epoch <= 7 else 0.035 if epoch <= 10 else 0.012
        images = shifted_images(x, rng)
        order = rng.permutation(len(y))
        for start in range(0, len(y), BATCH):
            ids = order[start : start + BATCH]
            net.stage(images[ids], y[ids])
            net.train(rate, MOMENTUM)
            step += 1
            if step in EARLY_STEPS:
                net.sync()
                elapsed += perf_counter() - t0
                checkpoint(round((start + len(ids)) / len(y), 5))
                t0 = perf_counter()
        net.sync()
        elapsed += perf_counter() - t0
        logp = checkpoint(epoch)
    save_json(
        RUN / "training.json",
        {
            "seed": SEED,
            "batch": BATCH,
            "trainSize": len(x),
            "testSize": len(test[1]),
            "parameters": int(sum(np.prod(s) for s in SHAPES)),
            "history": history,
            "samples": samples(test, logp),
        },
    )


if __name__ == "__main__":
    main()
