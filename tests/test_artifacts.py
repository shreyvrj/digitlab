"""Tests for the published experiment, independent of CUDA hardware."""

import base64
import hashlib
import json
import statistics

import numpy as np

from digitlab.model import RUN, unpack


def test_checkpoint_integrity_and_sample_scores():
    data = json.loads((RUN / "training.json").read_text())
    steps = []
    for record in data["history"]:
        raw = (RUN / record["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]
        assert len(raw) == 4 * data["parameters"]
        assert np.isfinite(np.frombuffer(raw, "<f4")).all()
        steps.append(record["step"])
    assert sorted(set(steps)) == steps
    w1, b1, w2, b2 = unpack(np.frombuffer(raw, "<f4"))
    for example in data["samples"]:
        x = (
            np.frombuffer(base64.b64decode(example["pixels"]), np.uint8).astype(np.float32)
            / 255
        )
        z = np.maximum(0, x @ w1 + b1) @ w2 + b2
        p = np.exp(z - z.max())
        np.testing.assert_allclose(p / p.sum(), example["scores"], atol=1e-5)


def test_benchmark_reports():
    data = json.loads((RUN / "benchmark.json").read_text())
    assert len(data["results"]) == len(data["batches"]) * 4
    for row in data["results"]:
        assert row["medianMs"] == statistics.median(row["timesMs"])
        assert len(row["timesMs"]) == data["repeats"]
        assert min(row["timesMs"]) > 0
        if row["impl"] != "cpu":
            assert row["gpuBytes"] > 0
    profile = json.loads((RUN / "profile.json").read_text())["launches"]
    assert len(profile) == 22
    assert all(row["ns"] > 0 and 0 <= row["occupancyPct"] <= 100 for row in profile)


def test_nsight_export_reproduces_profile():
    from digitlab.model import ROOT
    from digitlab.profile import parse

    assert parse(ROOT / "docs" / "nsight.csv") == json.loads((RUN / "profile.json").read_text())
