#pragma once

#include <cstddef>

namespace dl {
constexpr int inputs = 784, hidden = 128, classes = 10;
// A parameter vector stores W1, b1, W2, b2 in row-major order. Activations
// multiply weights on the right, so W1 is [784,128], not [128,784].
constexpr int b1 = inputs * hidden;
constexpr int w2 = b1 + hidden;
constexpr int b2 = w2 + hidden * classes;
constexpr int parameters = b2 + classes;
enum class Variant { Naive, Tiled };

class Network {
  public:
    Network(int capacity, Variant variant);
    ~Network();
    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    void reset(const float* initial);
    void stage(const float* x, const int* y, int count);
    void forward();
    void backward();
    void train(float lr, float momentum);
    void sync() const;
    void read(float* host, const float* device, int length) const;
    int size() const { return rows_; }
    size_t bytes() const { return bytes_; }
    const float* weights() const { return weights_; }
    const float* gradients() const { return grad_; }
    const float* logits() const { return logits_; }
    const float* activations() const { return h_; }
    const float* losses() const { return loss_; }

  private:
    int capacity_, rows_ = 0;
    Variant variant_;
    size_t bytes_;
    float *weights_, *grad_, *velocity_, *x_, *h_, *dh_, *logits_, *dz_, *loss_;
    int* y_;
};
} // namespace dl
