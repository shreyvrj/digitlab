"""Compare forward values, all gradients and two momentum updates to CPU autograd."""

import numpy as np
import torch
from _digitlab import Network
from torch.nn import functional as F

from digitlab.mnist import load
from digitlab.model import RUN, initial_weights, save_json
from digitlab.reference import Reference


def check_case(x, y, variant):
    initial = initial_weights()
    net = Network(len(y), initial, variant)
    ref = Reference(initial, dtype=torch.float64)
    opt = torch.optim.SGD(ref.parameters(), lr=0.04, momentum=0.9)
    worst = {}
    matches = 0

    def compare(name, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5, err_msg=name)
        worst[name] = max(worst.get(name, 0.0), float(np.abs(actual - expected).max()))

    # Both runs start from the same FP32 parameters. The
    # reference keeps its own velocity so update #2 tests momentum history.
    for _ in range(2):
        net.stage(x, y)
        values = net.inspect()
        opt.zero_grad(set_to_none=True)
        logits, hidden = ref(torch.from_numpy(x).double())
        losses = F.cross_entropy(logits, torch.from_numpy(y).long(), reduction="none")
        losses.mean().backward()
        compare("logits", values["logits"], logits.detach().numpy())
        compare("hidden", values["hidden"], hidden.detach().numpy())
        compare("losses", values["losses"], losses.detach().numpy())
        compare("gradients", values["gradients"], ref.flat(True))
        truth = logits.argmax(dim=1).numpy()
        np.testing.assert_array_equal(values["logits"].argmax(axis=1), truth)
        matches += len(y)
        net.train(0.04, 0.9)
        opt.step()
        compare("weights", net.weights(), ref.flat())

    return {
        "variant": variant,
        "batch": len(y),
        "predictions": matches,
        "maxAbsoluteError": worst,
    }


def main():
    torch.set_num_threads(1)
    x, y = load("t10k")
    cases = [
        check_case(x[:n], y[:n], variant)
        for variant in ("naive", "tiled")
        for n in (1, 17, 32, 127, 256, 511)
    ]
    report = {
        "reference": "PyTorch CPU float64",
        "updates": 2,
        "rtol": 2e-4,
        "atol": 1e-5,
        "cases": cases,
    }
    save_json(RUN / "validation.json", report)
    print(
        len(cases),
        "cases,",
        sum(c["predictions"] for c in cases),
        "matching classifications",
    )
    for key in cases[0]["maxAbsoluteError"]:
        print(key, max(c["maxAbsoluteError"][key] for c in cases))


if __name__ == "__main__":
    main()
