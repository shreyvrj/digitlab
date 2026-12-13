"""Extract the 22 kernel launches from the standalone Nsight Compute experiment."""

import csv
import sys
from pathlib import Path

from digitlab.model import RUN, save_json

OPERATIONS = [
    "Input projection",
    "Hidden bias and ReLU",
    "Output projection",
    "Cross-entropy",
    "Output weights gradient",
    "Output bias gradient",
    "Hidden gradient",
    "ReLU gradient",
    "Input weights gradient",
    "Hidden bias gradient",
    "Momentum SGD",
]


def parse(path):
    with path.open(newline="") as handle:
        rows = [row for row in csv.reader(handle) if len(row) >= 10]
    if len(rows) != 24 or "Kernel Name" not in rows[0]:
        raise ValueError("Expected two steps with 11 kernel launches each")
    data = []
    for i, row in enumerate(rows[2:]):
        metrics = dict(zip(rows[0], row, strict=True))
        name = metrics["Kernel Name"].split("(")[0].split("::")[-1]
        data.append(
            {
                "variant": "naive" if i < 11 else "tiled",
                "operation": OPERATIONS[i % 11],
                "kernel": name,
                "ns": int(float(metrics["gpu__time_duration.sum"])),
                "occupancyPct": float(
                    metrics["sm__warps_active.avg.pct_of_peak_sustained_active"]
                ),
                "registers": int(metrics["launch__registers_per_thread"]),
                "sharedBytes": int(metrics["launch__shared_mem_per_block_static"]),
                "smThroughputPct": float(
                    metrics["sm__throughput.avg.pct_of_peak_sustained_elapsed"]
                ),
            }
        )
    if "gemm_naive" not in data[0]["kernel"] or "gemm_tiled" not in data[11]["kernel"]:
        raise ValueError("Unexpected kernel order")
    return {"batch": 256, "launches": data}


if __name__ == "__main__":
    save_json(RUN / "profile.json", parse(Path(sys.argv[1])))
