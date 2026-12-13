# Experiments

The playground replays a single 12-epoch run. The benchmark starts over for each timing. The profiler uses synthetic data so the same pair of steps can run independently of the MNIST loader.

## Training and evaluation

The input is a row of 784 grayscale values in [0, 1]. The first matrix has 784 rows and 128 columns. Bias and ReLU produce a 128-element hidden vector. A second matrix and bias produce ten logits. For each image the loss kernel subtracts the maximum logit before exponentiation, then calculates the log-sum-exp and the gradient of the mean cross-entropy.

The implementation uses FP32 throughout. For momentum SGD the update is `v = 0.9v + gradient`, followed by `weight -= learning_rate * v`. The initialization and the training permutation generators each start at seed 42. A random half of the images are eligible for translation by up to two pixels per axis, with zero padding. The batch size is 128, including a final batch of 96. The learning rate is 0.08 for epochs 1–7, 0.035 for 8–10 and 0.012 for 11–12.

| Checkpoint | Correct out of 10,000 | Mean test loss |
| --- | ---: | ---: |
| Random initialization | 1,110 | 2.428826 |
| Step 10 | 6,609 | 1.088509 |
| Step 200 | 9,410 | 0.209614 |
| Epoch 1 | 9,634 | 0.121504 |
| Epoch 6 | 9,778 | 0.065404 |
| Epoch 11 | 9,842 | 0.049075 |
| Epoch 12 | 9,830 | 0.051091 |

The demo opens on the final epoch. The slight dip from epoch 11 is visible on playback. No test samples contribute to training updates. The gallery was selected after the run to include correct, ambiguous and incorrect examples for each class. Its 30 examples are deliberately unrepresentative. Confidence is the softmax score for one image. The test accuracy covers the entire held-out split.

### Checkpoint format

Each [checkpoint](../site/public/run/training.json) contains 101,770 little-endian FP32 values, or 407,080 bytes. In order, the blocks are W1 [784,128], b1 [128], W2 [128,10] and b2 [10]. Matrices are row-major. The first four updates saved after initialization are steps 1, 10, 50 and 200. The remaining 12 checkpoints are epoch boundaries. Positions on the slider index these files at equal intervals. Elapsed time in the manifest covers augmentation, shuffling and training, excluding test evaluation and export.

The [diagram](../site/src/canvas.ts) draws all 128 ReLU outputs, scaled to the largest activation for that image. It groups units in rows of eight. On the left a line aggregates the signed weighted inputs from one image row to one group. On the right it aggregates the signed contributions from one group to a logit. Line strength uses the absolute value of each net sum, scaled separately on each side. Very weak connections are omitted. The diagram does not identify individual causal features or distinguish a positive effect from a negative one.

## Correctness

[Validation](../digitlab/validate.py) uses the first 1, 17, 32, 127, 256 and 511 images of the test split. Both kernel variants take two updates on each batch. This exercises partial tiles, non-power-of-two reductions and the optimizer state. The 3,776 prediction comparisons include repeated examples. The PyTorch reference starts at the same FP32 weights, converted to float64, and uses CPU autograd and its own SGD state.

| Quantity | Largest absolute difference |
| --- | ---: |
| Hidden activations | 1.07 × 10⁻⁶ |
| Logits | 8.49 × 10⁻⁷ |
| Individual losses | 7.53 × 10⁻⁷ |
| Parameter gradients | 3.09 × 10⁻⁷ |
| Updated parameters | 2.81 × 10⁻⁸ |

The tests compare each value using an absolute tolerance of 10⁻⁵ plus a relative tolerance of 2 × 10⁻⁴, and require identical winning classes. The [report](../site/public/run/validation.json) records the maximum errors per case. A separate [NumPy replay](../digitlab/verify.py) checked every saved model against all 10,000 test images, matching the correct counts and mean loss to within 10⁻⁵.

## Batch size sweep

Hardware was an NVIDIA GeForce RTX 4070 Laptop GPU (8 GiB, compute capability 8.9) and an AMD Ryzen 9 8945HS. The local build used Linux, driver 620.73.04, CUDA Toolkit 13.2.1, GCC 15.3, PyTorch 2.14.1+cu130 and Nsight Compute 2026.1.1. Timings depend on GPU clock, power state, other GPU clients and framework version. The laptop also drove a desktop session.

[The benchmark](../digitlab/benchmark.py) warms each implementation on 2,048 examples, then runs five shuffled rounds of 24 cases. Every case processes the same permutation of 60,000 host-resident images once, including any final short batch. It resets weights and momentum, uses a learning rate of 0.02 and momentum of 0.9, and skips augmentation. Time starts after initialization and ends after the last update. GPU synchronization brackets the wall clock interval. Batch transfers, Python calls and optimizer steps are included. Throughput is 60,000 divided by median seconds per epoch.

| Batch | CPU ms | Baseline CUDA ms | Tiled CUDA ms | PyTorch GPU ms | Custom MiB | PyTorch GPU MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 580.093 | 151.596 | 210.572 | 673.604 | 1.294 | 1.295 |
| 64 | 402.088 | 105.953 | 125.750 | 377.129 | 1.424 | 1.423 |
| 128 | 305.561 | 78.489 | 73.272 | 211.728 | 1.683 | 1.680 |
| 256 | 256.531 | 64.767 | 59.083 | 123.332 | 2.202 | 2.192 |
| 512 | 233.530 | 58.934 | 50.512 | 75.393 | 3.239 | 3.218 |
| 1,024 | 227.724 | 54.151 | 44.003 | 59.120 | 5.313 | 6.957 |

The PyTorch comparison uses eager execution, a single CPU thread, and the highest FP32 matrix precision setting. GPU batches transfer labels as int64 for PyTorch and int32 for the custom engine. The engine updates a flat parameter vector with one fused SGD launch. The comparison includes these implementation differences. It does not measure time to a target accuracy or compare against a compiled or tuned framework.

The custom allocation is the byte count passed to the engine's sole successful `cudaMalloc`, shared by both kernel variants. Three parameter buffers consume 1,221,240 bytes. Each batch slot needs another 4,248 bytes for input, hidden and output values, gradients, loss and label. PyTorch reports peak allocated tensor memory above the pre-model baseline, after resetting peak statistics. Both figures exclude context and driver overhead. The two metrics describe different allocators. See the [individual trials](../site/public/run/benchmark.json) for timing variation.

## Kernel profile

The first layer dominates the matrix work. Baseline threads compute one output each. In the tiled kernel, 256 threads cooperate on a 32 × 32 output tile. Each thread accumulates four outputs in registers. Staging a 32 × 16 tile and a 16 × 32 tile lets the block reuse inputs. The left tile has an extra column of padding for the transposed read used in the weight gradient. Threads outside the matrix bounds supply zeros and participate in the barriers. The narrow ten-class projection keeps the simple kernel.

At batch 256, the first forward multiplication uses 32 tiled blocks versus 128 baseline blocks. More work per thread can leave fewer active warps even while reducing repeated reads. The measurements show why optimizing occupancy alone would have been misleading.

| Operation | Baseline | Tiled | Baseline occupancy | Tiled occupancy |
| --- | ---: | ---: | ---: | ---: |
| Forward, X W1 | 72.576 µs | 59.232 µs | 49.94% | 16.66% |
| Weight gradient, Xᵀ dH | 63.936 µs | 42.944 µs | 80.03% | 35.19% |

These are individual profiled launches on a deterministic synthetic batch of 256, with possible profiler replay. Use the separate epoch sweep for end-to-end performance. [Selected raw Nsight columns](nsight.csv) include all 22 launches. Rebuild the [display data](../site/public/run/profile.json) with `python -m digitlab.profile docs/nsight.csv`. The loader accepts the unfiltered raw CSV from `make profile` as well. NVIDIA documents the [profiling metrics](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) and [performance counter access](https://developer.nvidia.com/ERR_NVGPUCTRPERM).
