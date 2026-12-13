#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace colony {
static_assert(sizeof(int) == 4 && sizeof(float) == 4 &&
              sizeof(std::size_t) >= 8);
#ifndef COLONY_CUDA_ENABLED
bool cuda_available() noexcept { return false; }
#endif
namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}
std::vector<int> slots(int n, const std::vector<int> &rows) {
  std::vector<int> result(n, -1);
  int slot = 0;
  for (int i : rows) {
    require(i >= 0 && i < n, "Neuron index out of bounds");
    require(result[i] == -1, "Duplicate channel");
    result[i] = slot++;
  }
  return result;
}
void finite(const float *data, std::size_t count) {
  require(!count || data, "Missing input buffer");
  for (std::size_t i = 0; i < count; ++i)
    require(std::isfinite(data[i]), "Non-finite value");
}
} // namespace
Engine::Engine(GraphView g, const Config &cfg) {
  const int n = g.neurons, b = cfg.workers;
  constexpr int max_index = std::numeric_limits<int>::max();
  require(n > 0 && n <= max_index / 32 && b > 0 && b <= max_index - 64 &&
              g.pairs >= 0 && g.pairs <= max_index - 32,
          "Invalid dimensions");
  require(cfg.threads >= 0, "Negative CPU thread count");
  require(g.row && (!g.pairs || g.pre), "Missing CSR indices");
  require(g.row[0] == 0 && g.row[n] == g.pairs &&
              std::is_sorted(g.row, g.row + n + 1),
          "Invalid CSR offsets");
  for (int i = 0; i < g.pairs; ++i)
    require(g.pre[i] >= 0 && g.pre[i] < n, "Invalid presynaptic index");
  finite(g.weight, g.pairs);
  auto slot = slots(n, cfg.inputs);
  slots(n, cfg.probes);
  auto name = cfg.backend;
  if (name == "auto")
    name = cuda_available() ? "cuda" : "cpu";
  require(name == "cpu" || name == "cuda", "Backend must be auto, cuda or cpu");
  const bool gpu = name == "cuda";
  int width = 1;
  while (width < b && width < 64)
    width *= 2;
  if (!gpu)
    width = b;
  const int tiles = 1 + (b - 1) / width;
  const std::size_t padded = std::size_t(n) * width * tiles;
  require(padded <= max_index, "State exceeds 32-bit indexing limit");
  state_size_ = std::size_t(n) * b;
  input_size_ = cfg.inputs.size() * b;
  output_size_ = cfg.probes.size() * b;
  const auto topology = 2ULL * g.pairs + 2ULL * n + 1 + cfg.probes.size();
  const auto buffers =
      topology + padded * 2 + (gpu ? input_size_ + output_size_ : 0);
  info_ = {name, "", width, tiles, 0, sizeof(float) * buffers};
  if (gpu) {
#ifdef COLONY_CUDA_ENABLED
    impl_ = make_cuda(g, cfg, slot, info_);
#else
    throw std::runtime_error("CUDA disabled at build time");
#endif
  } else
    impl_ = make_cpu(g, cfg, slot, info_);
}
Engine::~Engine() = default;
std::uint64_t Engine::ticks() const {
  std::lock_guard lock(guard_);
  return ticks_;
}
void Engine::advance(const float *drive, int steps, float *observations) {
  std::lock_guard lock(guard_);
  require(steps > 0 && std::uint64_t(steps) <=
                           std::numeric_limits<std::uint64_t>::max() - ticks_,
          "Invalid step count or tick overflow");
  require(observations || !output_size_, "Missing output buffer");
  finite(drive, input_size_);
  impl_->advance(drive, steps, observations);
  ticks_ += steps;
}
std::uint64_t Engine::snapshot(float *state) const {
  std::lock_guard lock(guard_);
  require(state, "Missing snapshot buffer");
  impl_->snapshot(state);
  return ticks_;
}
void Engine::restore(const float *state, std::uint64_t ticks) {
  std::lock_guard lock(guard_);
  finite(state, state_size_);
  impl_->restore(state);
  ticks_ = ticks;
}
void Engine::reset() {
  std::lock_guard lock(guard_);
  impl_->reset();
  ticks_ = 0;
}
} // namespace colony
