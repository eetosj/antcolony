#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <stdexcept>

namespace colony {
namespace {
class CPU final : public Backend {
  const int n, b, threads;
  std::vector<int> row, pre, slot, probes;
  std::vector<float> weight, x, y;

  // One incoming row per task. Keep accumulation in source order, vectorize
  // over workers.
  template <int B> void update(const float *drive) {
    const auto *__restrict src = x.data();
    auto *__restrict dst = y.data();
    const auto *__restrict w = weight.data();
    const auto *__restrict col = pre.data();
    const int stride = B ? B : b;
    constexpr int chunk = B ? B : 64;
#pragma omp parallel for schedule(dynamic, 128)                                \
    num_threads(threads) if (threads > 1)
    for (int i = 0; i < n; ++i) {
      for (int first = 0; first < stride; first += chunk) {
        const int count = B ? B : std::min(chunk, stride - first);
        alignas(64) float sums[chunk] = {};
        for (int p = row[i]; p < row[i + 1]; ++p) {
          const float *a = src + stride * col[p] + first;
          const float gain = w[p];
#pragma omp simd
          for (int k = 0; k < count; ++k)
            sums[k] += gain * a[k];
        }
        const int base = i * stride + first;
        const float *u =
            slot[i] < 0 ? nullptr : drive + slot[i] * stride + first;
        for (int k = 0; k < count; ++k)
          dst[base + k] =
              0.5f *
              (src[base + k] + std::tanh(0.9f * sums[k] + (u ? u[k] : 0.0f)));
      }
    }
    x.swap(y);
  }

public:
  CPU(GraphView g, const Config &cfg, const std::vector<int> &slots, Info &info)
      : n(g.neurons), b(cfg.workers),
        threads(cfg.threads ? cfg.threads : omp_get_max_threads()),
        row(g.row, g.row + n + 1), pre(g.pairs), slot(slots),
        probes(cfg.probes), weight(g.pairs), x(std::size_t(n) * b),
        y(x.size()) {
    if (g.pairs) {
      std::copy_n(g.pre, g.pairs, pre.data());
      std::copy_n(g.weight, g.pairs, weight.data());
    }
    info.threads = threads;
    info.device = "OpenMP";
  }
  void advance(const float *drive, int steps, float *out) override {
    for (int t = 0; t < steps; ++t) {
      switch (b) {
      case 1:
        update<1>(drive);
        break;
      case 2:
        update<2>(drive);
        break;
      case 4:
        update<4>(drive);
        break;
      case 8:
        update<8>(drive);
        break;
      case 16:
        update<16>(drive);
        break;
      case 32:
        update<32>(drive);
        break;
      case 50:
        update<50>(drive);
        break;
      case 64:
        update<64>(drive);
        break;
      default:
        update<0>(drive);
      }
    }
    for (int i : probes) {
      std::copy_n(x.data() + b * i, b, out);
      out += b;
    }
  }
  void snapshot(float *dst) const override {
    std::copy(x.begin(), x.end(), dst);
  }
  void restore(const float *src) override {
    std::copy_n(src, x.size(), x.begin());
  }
  void reset() override { std::fill(x.begin(), x.end(), 0.0f); }
};
} // namespace
std::unique_ptr<Backend> make_cpu(GraphView g, const Config &cfg,
                                  const std::vector<int> &slots, Info &info) {
  if (cfg.threads > omp_get_num_procs())
    throw std::invalid_argument("Thread count exceeds available processors");
  return std::make_unique<CPU>(g, cfg, slots, info);
}
} // namespace colony
