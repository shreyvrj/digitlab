"""Replay every exported model against the MNIST test split with NumPy on CPU."""

import hashlib
import json

import numpy as np

from digitlab.mnist import load
from digitlab.model import RUN, unpack


def verify():
    data = json.loads((RUN / "training.json").read_text())
    pixels, labels = load("t10k")
    for record in data["history"]:
        raw = (RUN / record["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"Checksum failed at step {record['step']}")
        w1, b1, w2, b2 = unpack(np.frombuffer(raw, "<f4"))
        logits = np.maximum(pixels @ w1 + b1, 0) @ w2 + b2
        correct = int((logits.argmax(axis=1) == labels).sum())
        logits -= logits.max(axis=1, keepdims=True)
        loss = np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(labels)), labels]
        np.testing.assert_equal(correct, record["correct"])
        np.testing.assert_allclose(loss.mean(), record["loss"], atol=1e-5)
        print(
            f"Step {record['step']:4d}  {correct}/{len(labels)} correct  loss {loss.mean():.6f}"
        )


if __name__ == "__main__":
    verify()
