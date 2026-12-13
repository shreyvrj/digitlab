"""The weight layout is shared by the CUDA, PyTorch and browser implementations."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "site" / "public" / "run"
SHAPES = ((784, 128), (128,), (128, 10), (10,))
SEED = 42


def initial_weights(seed=SEED):
    rng = np.random.default_rng(seed)
    arrays = [
        rng.normal(0, np.sqrt(2 / shape[0]), shape) if len(shape) == 2 else np.zeros(shape)
        for shape in SHAPES
    ]
    return np.concatenate([a.ravel() for a in arrays]).astype(np.float32)


def unpack(weights):
    # Works for both NumPy arrays and flat tensors in the autograd graph.
    start = 0
    for shape in SHAPES:
        stop = start + int(np.prod(shape))
        yield weights[start:stop].reshape(shape)
        start = stop


def save_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
