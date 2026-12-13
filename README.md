# DigitLab

A C++ and CUDA training engine for handwritten digits. Draw on a 28 × 28 grid, keep your input fixed and replay the network from random initialization to the end of training.

[Open the playground](https://shreyvrj.github.io/digitlab/) · [Explore the benchmarks](https://shreyvrj.github.io/digitlab/#benchmarks) · [Read the experiment notes](docs/experiments.md)

[![DigitLab classifying an editable eight, with the hidden layer and training controls visible](docs/playground.png)](https://shreyvrj.github.io/digitlab/)

## Try the first eight

The starting image is MNIST test example 4123. Before training, the network picks **2**. After 12 epochs it picks **8** with 84.20% confidence, with **3** in second place at 13.83%. Erase part of the left loop, select a class score to trace its connections, or replay training on your own handwriting. The gallery includes examples the final model got wrong.

The browser downloads the selected weights and computes each prediction locally. The CUDA code runs during training and benchmarking. A visitor can use the entire playground without a GPU.

## Results

The final checkpoint classified **9,830 of 10,000** held-out MNIST images correctly. The network has 101,770 trainable parameters. Its operations are small enough that kernel launch and data transfer costs matter.

| Examples per batch | Baseline CUDA | Tiled CUDA | PyTorch GPU | PyTorch CPU, 1 thread |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 151.60 ms | 210.57 ms | 673.60 ms | 580.09 ms |
| 128 | 78.49 ms | 73.27 ms | 211.73 ms | 305.56 ms |
| 256 | 64.77 ms | 59.08 ms | 123.33 ms | 256.53 ms |
| 1,024 | 54.15 ms | 44.00 ms | 59.12 ms | 227.72 ms |

Each cell is the median time to train one unaugmented epoch of 60,000 examples over five runs on a GeForce RTX 4070 Laptop GPU and a Ryzen 9 8945HS. The baseline won at 32 and 64. Tiling first paid off at 128 in this sweep. The timings include framework and transfer overhead. They describe this small network, hardware and eager PyTorch implementation. [All 120 timings and allocation sizes](site/public/run/benchmark.json)

## How a step works

- [CUDA kernels](engine/network.cu) multiply the input batch by a 784 × 128 weight matrix, apply a bias and ReLU, then project onto ten classes. A shifted softmax computes cross-entropy and its gradient. Backpropagation uses transposed reads, warp reductions for biases and a fused momentum update.
- [The C++ engine](engine/network.hpp) uses one device allocation for weights, gradients, momentum and batch buffers. The [Python bindings](engine/python.cpp) expose training and inspection without making PyTorch a dependency of the native code.
- [Training](digitlab/train.py) shuffles images, translates a subset by up to two pixels and saves 17 FP32 checkpoints. [Browser inference](site/src/network.ts) uses the same weight layout and verifies checkpoint hashes on HTTPS.
- [Validation](digitlab/validate.py) checks both implementations against independent PyTorch layers in float64. All 3,776 prediction comparisons agreed. The largest absolute error across the gradient checks was **3.09 × 10⁻⁷**. These comparisons use overlapping batches and two SGD updates. Test accuracy is measured separately.

## Run the browser demo

Use Node 22.12+ and npm. All checkpoints and measurements are included.

```sh
git clone https://github.com/shreyvrj/digitlab.git
cd digitlab
npm --prefix site ci
npm --prefix site run dev
```

Open the local URL printed by Vite. To test the static build, run the following from the repository root.

```sh
npm --prefix site run build
(cd site && npx playwright install chromium)
npm --prefix site test
```

## Verify the model on a CPU

With Python 3.11+ and Make, these commands fetch the four MNIST archives, check their digests and recompute all 17 checkpoints' test results with NumPy.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make verify
python -m pytest -q tests/test_artifacts.py
```

## Train and profile on NVIDIA hardware

Use Linux, CMake 3.24+, a C++17 compiler supported by your CUDA toolkit, and an NVIDIA GPU. Put `nvcc` on your path. The recorded run used CUDA 13.2, GCC 15 and a CUDA-enabled PyTorch wheel. In the virtual environment above, install [PyTorch for your driver](https://pytorch.org/get-started/locally/). This is the wheel index used here.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
make build
make test
make validate
make train
make bench
```

Training takes place in the custom kernels. PyTorch is used for the tests, reference and benchmark. The experiment commands replace their corresponding files in `site/public/run/`. Run the browser build again to include new results. The browser regression tests check the published run's values.

With Nsight Compute on the path and access to the GPU performance counters, run `make profile`. The standalone target takes a deterministic synthetic batch through both implementations. You can also inspect the [captured launch metrics](docs/nsight.csv) without running the profiler.

`make check` runs the native tests, lint and formatting checks, site build and Playwright suite. It needs the Python, CUDA and browser setup above. [Experiment notes](docs/experiments.md) explain the memory accounting, profiler results and limitations.

## Data and dependencies

MNIST was created by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The loader uses the [MNIST mirror and checksums listed by Torchvision](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py). The demo includes 30 labeled test examples. See the [third-party notices](site/public/third-party-notices.txt) for the bundled fonts and icons.
