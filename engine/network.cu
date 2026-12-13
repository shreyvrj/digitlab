#include "network.hpp"

#include <cmath>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace dl {
namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

constexpr int threads = 256;
constexpr int blocks(int n) {
    return (n + threads - 1) / threads;
}

// C = op(A) op(B), shape [m,n] and inner dimension k.
template <bool TA, bool TB>
__global__ void gemm_naive(const float* a, const float* b, float* c, int m, int n, int k) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n)
        return;
    float sum = 0;
    for (int i = 0; i < k; ++i) {
        float av = TA ? a[i * m + row] : a[row * k + i];
        float bv = TB ? b[col * k + i] : b[i * n + col];
        sum = fmaf(av, bv, sum);
    }
    c[row * n + col] = sum;
}

// A 16x16 block accumulates a 32x32 output tile. Each thread owns four
// accumulators. For dW1, transpose the input tile in padded shared memory
// so adjacent lanes still read adjacent values from the batch.
template <bool TA>
__global__ void gemm_tiled(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float left[32][17];
    __shared__ float right[16][32];
    int x = threadIdx.x, y = threadIdx.y;
    int base_m = blockIdx.y * 32, base_n = blockIdx.x * 32;
    float sums[2][2] = {};
    for (int start = 0; start < k; start += 16) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int t = y * 16 + x + half * 256;
            int r = TA ? t % 32 : t / 16;
            int q = TA ? t / 32 : t % 16;
            int row = base_m + r, inner = start + q;
            left[r][q] = row < m && inner < k ? a[TA ? inner * m + row : row * k + inner] : 0.f;
            int col = base_n + t % 32;
            int bk = start + t / 32;
            right[t / 32][t % 32] = bk < k && col < n ? b[bk * n + col] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int v = 0; v < 2; ++v)
                    sums[u][v] = fmaf(left[y + 16 * u][i], right[i][x + 16 * v], sums[u][v]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            int row = base_m + y + 16 * u, col = base_n + x + 16 * v;
            if (row < m && col < n)
                c[row * n + col] = sums[u][v];
        }
    }
}

template <bool TA = false, bool TB = false>
void gemm(Variant variant, const float* a, const float* b, float* c, int m, int n, int k) {
    // The 10-class projection has too little work to fill a shared tile.
    dim3 block(16, 16);
    if constexpr (!TB) {
        if (variant == Variant::Tiled && n >= 32 && k >= 16) {
            gemm_tiled<TA><<<dim3((n + 31) / 32, (m + 31) / 32), block>>>(a, b, c, m, n, k);
            return;
        }
    }
    gemm_naive<TA, TB><<<dim3((n + 15) / 16, (m + 15) / 16), block>>>(a, b, c, m, n, k);
}

__global__ void bias_relu(float* h, const float* bias, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        h[i] = fmaxf(0.f, h[i] + bias[i % hidden]);
}

__global__ void relu_backward(const float* h, float* dh, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && h[i] <= 0.f)
        dh[i] = 0.f;
}

// One thread per example keeps all ten class scores in registers. Shift
// before exponentiating and fold the mean-loss scale into the gradient.
__global__ void cross_entropy(float* logits, const float* bias, const int* y, float* dz,
                              float* losses, int count) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count)
        return;
    int start = row * classes;
    float high = -CUDART_INF_F, z[classes];
#pragma unroll
    for (int j = 0; j < classes; ++j) {
        z[j] = logits[start + j] + bias[j];
        logits[start + j] = z[j];
        high = fmaxf(high, z[j]);
    }
    float denominator = 0;
#pragma unroll
    for (int j = 0; j < classes; ++j) {
        z[j] = expf(z[j] - high);
        denominator += z[j];
    }
    losses[row] = (high - logits[start + y[row]]) + logf(denominator);
#pragma unroll
    for (int j = 0; j < classes; ++j)
        dz[start + j] = (z[j] / denominator - float(j == y[row])) / count;
}

// One warp per bias, lane-strided over training examples.
__global__ void bias_grad(const float* dz, float* db, int rows, int width) {
    int j = blockIdx.x, lane = threadIdx.x;
    float sum = 0;
    for (int row = lane; row < rows; row += 32)
        sum += dz[row * width + j];
    for (int shift = 16; shift; shift >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, shift);
    if (lane == 0)
        db[j] = sum;
}

__global__ void momentum_sgd(float* weights, const float* grad, float* velocity, float lr,
                             float momentum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < parameters) {
        float v = fmaf(momentum, velocity[i], grad[i]);
        velocity[i] = v;
        weights[i] = fmaf(-lr, v, weights[i]);
    }
}
} // namespace

Network::Network(int capacity, Variant variant) : capacity_(capacity), variant_(variant) {
    if (capacity <= 0 || capacity > 65536)
        throw std::invalid_argument("Invalid batch capacity");
    constexpr size_t row_bytes =
        sizeof(float) * (inputs + 2 * hidden + 2 * classes + 1) + sizeof(int);
    bytes_ = 3 * parameters * sizeof(float) + capacity * row_bytes;
    check(cudaMalloc(&weights_, bytes_));
    grad_ = weights_ + parameters;
    velocity_ = grad_ + parameters;
    x_ = velocity_ + parameters;
    h_ = x_ + capacity * inputs;
    dh_ = h_ + capacity * hidden;
    logits_ = dh_ + capacity * hidden;
    dz_ = logits_ + capacity * classes;
    loss_ = dz_ + capacity * classes;
    y_ = reinterpret_cast<int*>(loss_ + capacity);
}

Network::~Network() {
    cudaFree(weights_);
}

void Network::reset(const float* initial) {
    check(cudaMemcpy(weights_, initial, parameters * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemset(velocity_, 0, parameters * sizeof(float)));
    rows_ = 0;
}

void Network::stage(const float* x, const int* y, int count) {
    if (count < 1 || count > capacity_)
        throw std::invalid_argument("Batch exceeds capacity or is empty");
    for (int i = 0; i < count; ++i)
        if (y[i] < 0 || y[i] >= classes)
            throw std::invalid_argument("Labels must be 0 through 9");
    check(cudaMemcpy(x_, x, count * inputs * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(y_, y, count * sizeof(int), cudaMemcpyHostToDevice));
    rows_ = count;
}

void Network::forward() {
    if (!rows_)
        throw std::logic_error("Stage a batch first");
    gemm(variant_, x_, weights_, h_, rows_, hidden, inputs);
    bias_relu<<<blocks(rows_ * hidden), threads>>>(h_, weights_ + b1, rows_ * hidden);
    gemm(variant_, h_, weights_ + w2, logits_, rows_, classes, hidden);
    cross_entropy<<<blocks(rows_), threads>>>(logits_, weights_ + b2, y_, dz_, loss_, rows_);
    check(cudaGetLastError());
}

void Network::backward() {
    gemm<true>(variant_, h_, dz_, grad_ + w2, hidden, classes, rows_);
    bias_grad<<<classes, 32>>>(dz_, grad_ + b2, rows_, classes);
    gemm<false, true>(variant_, dz_, weights_ + w2, dh_, rows_, hidden, classes);
    relu_backward<<<blocks(rows_ * hidden), threads>>>(h_, dh_, rows_ * hidden);
    gemm<true>(variant_, x_, dh_, grad_, inputs, hidden, rows_);
    bias_grad<<<hidden, 32>>>(dh_, grad_ + b1, rows_, hidden);
    check(cudaGetLastError());
}

void Network::train(float lr, float momentum) {
    if (!(lr > 0 && std::isfinite(lr) && momentum >= 0 && momentum < 1))
        throw std::invalid_argument("Expected a positive learning rate and momentum in [0, 1)");
    forward();
    backward();
    momentum_sgd<<<blocks(parameters), threads>>>(weights_, grad_, velocity_, lr, momentum);
    check(cudaGetLastError());
}

void Network::sync() const {
    check(cudaDeviceSynchronize());
}
void Network::read(float* host, const float* device, int length) const {
    check(cudaMemcpy(host, device, length * sizeof(float), cudaMemcpyDeviceToHost));
}
} // namespace dl
