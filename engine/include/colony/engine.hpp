#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace colony {
// Construction copies all buffers. row has neurons+1 elements, pre and weight
// have pairs.
struct GraphView {
  int neurons, pairs;
  const int *row, *pre;
  const float *weight;
};
struct Config {
  int workers;
  std::vector<int> inputs, probes;
  std::string backend = "auto";
  int threads = 0;
};
struct Info {
  std::string backend, device;
  int width, tiles, threads;
  std::size_t buffer_bytes, free_at_start = 0, free_after_setup = 0;
};
bool cuda_available() noexcept;
class Backend;
class Engine {
public:
  Engine(GraphView graph, const Config &config);
  ~Engine();
  const Info &info() const noexcept { return info_; }
  std::uint64_t ticks() const;
  // Row-major [input,worker] and [probe,worker]. Drive held for all steps.
  void advance(const float *drive, int steps, float *observations);
  // Row-major [neuron,worker], including only live workers.
  std::uint64_t snapshot(float *state) const;
  void restore(const float *state, std::uint64_t ticks);
  void reset();

private:
  mutable std::mutex guard_;
  std::unique_ptr<Backend> impl_;
  Info info_{};
  std::uint64_t ticks_ = 0;
  std::size_t input_size_, output_size_, state_size_;
};
} // namespace colony
