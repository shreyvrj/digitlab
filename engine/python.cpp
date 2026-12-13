#include "network.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>

namespace py = pybind11;
namespace {
using Floats = py::array_t<float, py::array::c_style>;
using Labels = py::array_t<int, py::array::c_style>;

void reset(dl::Network& net, const Floats& initial) {
    if (initial.ndim() != 1 || initial.size() != dl::parameters)
        throw py::value_error("Expected a flat parameter vector");
    net.reset(initial.data());
}

void stage(dl::Network& net, const Floats& x, const Labels& y) {
    if (x.ndim() != 2 || x.shape(1) != dl::inputs || y.ndim() != 1 || x.shape(0) != y.shape(0) ||
        x.shape(0) > 65536)
        throw py::value_error("Expected [batch,784] pixels and [batch] labels");
    net.stage(x.data(), y.data(), static_cast<int>(x.shape(0)));
}

Floats copy(const dl::Network& net, const float* ptr, const std::vector<py::ssize_t>& shape) {
    Floats out(shape);
    net.read(out.mutable_data(), ptr, static_cast<int>(out.size()));
    return out;
}
} // namespace

PYBIND11_MODULE(_digitlab, m) {
    using dl::Network;
    m.attr("inputs") = dl::inputs;
    m.attr("hidden") = dl::hidden;
    m.attr("classes") = dl::classes;
    m.attr("parameters") = dl::parameters;
    py::class_<Network>(m, "Network")
        .def(py::init([](int capacity, const Floats& initial, const std::string& variant) {
                 if (variant != "naive" && variant != "tiled")
                     throw py::value_error("Kernel must be naive or tiled");
                 auto kind = variant == "tiled" ? dl::Variant::Tiled : dl::Variant::Naive;
                 auto net = std::make_unique<Network>(capacity, kind);
                 reset(*net, initial);
                 return net;
             }),
             py::arg("capacity"), py::arg("initial").noconvert(), py::arg("variant") = "tiled")
        .def("reset", reset, py::arg("initial").noconvert())
        .def("stage", stage, py::arg("x").noconvert(), py::arg("y").noconvert())
        .def("train", &Network::train, py::arg("lr"), py::arg("momentum") = 0.0f)
        .def("sync", &Network::sync)
        .def_property_readonly("allocated_bytes", &Network::bytes)
        .def("weights", [](const Network& n) { return copy(n, n.weights(), {dl::parameters}); })
        .def("predict",
             [](Network& n) {
                 n.forward();
                 return copy(n, n.logits(), {n.size(), dl::classes});
             })
        .def("inspect", [](Network& n) {
            n.forward();
            n.backward();
            py::dict result;
            result["logits"] = copy(n, n.logits(), {n.size(), dl::classes});
            result["losses"] = copy(n, n.losses(), {n.size()});
            result["hidden"] = copy(n, n.activations(), {n.size(), dl::hidden});
            result["gradients"] = copy(n, n.gradients(), {dl::parameters});
            return result;
        });
}
