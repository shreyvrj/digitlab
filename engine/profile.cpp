#include "network.hpp"

#include <cstdio>
#include <random>
#include <vector>

// A single deterministic step for each implementation, without Python,
// disk I/O or downloaded data in the profiler process.
int main() {
    constexpr int batch = 256;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pixel(0.f, 1.f), weight(-0.05f, 0.05f);
    std::vector<float> x(batch * dl::inputs), weights(dl::parameters);
    std::vector<int> y(batch);
    for (float& v : x)
        v = pixel(rng);
    for (float& v : weights)
        v = weight(rng);
    for (int i = 0; i < batch; ++i)
        y[i] = i % dl::classes;
    for (auto variant : {dl::Variant::Naive, dl::Variant::Tiled}) {
        dl::Network net(batch, variant);
        net.reset(weights.data());
        net.stage(x.data(), y.data(), batch);
        net.train(0.02f, 0.9f);
        net.sync();
        std::printf("%s: %zu bytes\n", variant == dl::Variant::Naive ? "naive" : "tiled",
                    net.bytes());
    }
}
