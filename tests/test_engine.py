import numpy as np
import pytest
import torch
from _digitlab import Network, parameters

from digitlab.model import initial_weights
from digitlab.validate import check_case

torch.set_num_threads(1)


@pytest.mark.parametrize("variant", ["naive", "tiled"])
@pytest.mark.parametrize("n", [1, 15, 16, 32, 65, 127, 256])
def test_two_steps_against_autograd(variant, n):
    rng = np.random.default_rng(38)
    x = rng.random((n, 784), dtype=np.float32)
    y = rng.integers(0, 10, n, dtype=np.int32)
    report = check_case(x, y, variant)
    assert report["predictions"] == 2 * n


def test_extreme_logits():
    weights = np.zeros(parameters, dtype=np.float32)
    weights[-1] = 10000
    engine = Network(2, weights)
    engine.stage(np.zeros((2, 784), np.float32), np.array([2, 9], np.int32))
    values = engine.inspect()
    assert np.isfinite(values["gradients"]).all()
    np.testing.assert_array_equal(values["losses"], [10000, 0])
    np.testing.assert_array_equal(values["hidden"], 0)


def test_reset_restores_optimizer_and_rejects_stale_batch():
    initial = initial_weights()
    net = Network(3, initial)
    x = np.ones((3, 784), np.float32)
    y = np.arange(3, dtype=np.int32)
    net.stage(x, y)
    net.train(0.02, 0.9)
    after = net.weights()
    net.reset(initial)
    with pytest.raises(RuntimeError):
        net.train(0.02)
    net.stage(x, y)
    net.train(0.02, 0.9)
    np.testing.assert_array_equal(after, net.weights())


def test_invalid_input():
    with pytest.raises(ValueError):
        Network(0, initial_weights())
    with pytest.raises(ValueError):
        Network(1, initial_weights()[:-1])
    with pytest.raises(ValueError):
        Network(1, initial_weights(), "unknown")
    net = Network(1, initial_weights())
    x = np.zeros((1, 784), np.float32)
    y = np.array([1], np.int32)
    for bad in (-1, 10):
        with pytest.raises(ValueError):
            net.stage(x, np.array([bad], np.int32))
    with pytest.raises(TypeError):
        net.stage(x.astype(np.float64), y)
    with pytest.raises(ValueError):
        net.stage(x[:, :3].copy(), y)
    with pytest.raises(ValueError):
        net.stage(np.repeat(x, 2, axis=0), np.repeat(y, 2))
    net.stage(x, y)
    for rate, momentum in [(0.0, 0.9), (1.0, 1.0), (0.1, -1.0), (np.nan, 0.0)]:
        with pytest.raises(ValueError):
            net.train(rate, momentum)
