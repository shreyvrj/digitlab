"""Fetch the four MNIST IDX archives and decode them without a framework."""

import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "mnist"
ARCHIVES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def archive(name):
    path = CACHE / name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen("https://ossci-datasets.s3.amazonaws.com/mnist/" + name, timeout=60) as f:
            raw = f.read()
    if hashlib.md5(raw, usedforsecurity=False).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Invalid MNIST checksum for {name}")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return gzip.decompress(raw)


def load(split):
    count = {"train": 60_000, "t10k": 10_000}[split]
    pixels = archive(f"{split}-images-idx3-ubyte.gz")
    targets = archive(f"{split}-labels-idx1-ubyte.gz")
    if struct.unpack_from(">4I", pixels) != (2051, count, 28, 28):
        raise ValueError("Invalid image header")
    if struct.unpack_from(">2I", targets) != (2049, count):
        raise ValueError("Invalid label header")
    x = np.frombuffer(pixels, np.uint8, offset=16).reshape(count, 784)
    y = np.frombuffer(targets, np.uint8, offset=8).reshape(count)
    return x.astype(np.float32) / 255, y.astype(np.int32)


if __name__ == "__main__":
    for name in ("train", "t10k"):
        print(name, *(a.shape for a in load(name)))
