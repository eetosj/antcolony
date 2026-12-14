#include "colony/engine.hpp"
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
namespace py = pybind11;
namespace {
template <class T> using Array = py::array_t<T, py::array::c_style>;
template <class T> void check_array(const Array<T> &a, int dims) {
  if (a.ndim() != dims || a.size() > std::numeric_limits<int>::max() ||
      reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T) != 0)
    throw std::invalid_argument("Invalid array rank, size or alignment");
}

struct Batch {
  int n, b, inputs, probes;
  std::unique_ptr<colony::Engine> engine;
  Batch(const Array<int> &row, const Array<int> &pre, const Array<float> &w,
        int workers, const Array<int> &in, const Array<int> &out,
        const std::string &backend, int threads) {
    check_array(row, 1);
    check_array(pre, 1);
    check_array(w, 1);
    check_array(in, 1);
    check_array(out, 1);
    if (row.size() < 2 || pre.size() != w.size())
      throw std::invalid_argument("Malformed CSR arrays");
    n = row.size() - 1;
    b = workers;
    inputs = in.size();
    probes = out.size();
    colony::GraphView graph{n, static_cast<int>(pre.size()), row.data(),
                            pre.data(), w.data()};
    colony::Config cfg{b,
                       {in.data(), in.data() + inputs},
                       {out.data(), out.data() + probes},
                       backend,
                       threads};
    engine = std::make_unique<colony::Engine>(graph, cfg);
  }
  Array<float> step(const Array<float> &drive, int steps) {
    check_array(drive, 2);
    if (drive.shape(0) != inputs || drive.shape(1) != b)
      throw std::invalid_argument("Drive shape must be [inputs,workers]");
    Array<float> result({probes, b});
    const float *src = drive.data();
    float *dst = result.mutable_data();
    {
      py::gil_scoped_release release;
      engine->advance(src, steps, dst);
    }
    return result;
  }
  py::tuple snapshot() const {
    Array<float> result({n, b});
    auto *data = result.mutable_data();
    std::uint64_t ticks;
    {
      py::gil_scoped_release release;
      ticks = engine->snapshot(data);
    }
    return py::make_tuple(ticks, result);
  }
  void restore(const Array<float> &state, std::uint64_t ticks) {
    check_array(state, 2);
    if (state.shape(0) != n || state.shape(1) != b)
      throw std::invalid_argument("State shape must be [neurons,workers]");
    const float *src = state.data();
    py::gil_scoped_release release;
    engine->restore(src, ticks);
  }
  py::dict info() const {
    const auto &d = engine->info();
    using namespace pybind11::literals;
    return py::dict("backend"_a = d.backend, "device"_a = d.device,
                    "width"_a = d.width, "tiles"_a = d.tiles,
                    "threads"_a = d.threads, "buffer_bytes"_a = d.buffer_bytes,
                    "free_at_start"_a = d.free_at_start,
                    "free_after_setup"_a = d.free_after_setup);
  }
};
} // namespace
void bind_world(py::module_ &);
PYBIND11_MODULE(_native, m) {
  bind_world(m);
  using namespace pybind11::literals;
  m.def("cuda_available", &colony::cuda_available);
  m.attr("compiler") = __VERSION__;
#ifdef COLONY_CUDA_ENABLED
  m.attr("cuda_enabled") = true;
#else
  m.attr("cuda_enabled") = false;
#endif
  py::class_<Batch>(m, "Batch")
      .def(py::init<const Array<int> &, const Array<int> &,
                    const Array<float> &, int, const Array<int> &,
                    const Array<int> &, const std::string &, int>(),
           "indptr"_a.noconvert(), "indices"_a.noconvert(),
           "weights"_a.noconvert(), "workers"_a, "inputs"_a.noconvert(),
           "probes"_a.noconvert(), "backend"_a = "auto", "threads"_a = 0)
      .def("step", &Batch::step, "drive"_a.noconvert(), "steps"_a = 1)
      .def("snapshot", &Batch::snapshot)
      .def("restore", &Batch::restore, "state"_a.noconvert(), "ticks"_a = 0)
      .def("reset", [](Batch &self) { self.engine->reset(); })
      .def_property_readonly(
          "ticks", [](const Batch &self) { return self.engine->ticks(); })
      .def_property_readonly("info", &Batch::info);
}
