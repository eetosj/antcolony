#pragma once
#include "colony/engine.hpp"

namespace colony {
class Backend {
public:
  virtual ~Backend() = default;
  virtual void advance(const float *, int, float *) = 0;
  virtual void snapshot(float *) const = 0;
  virtual void restore(const float *) = 0;
  virtual void reset() = 0;
};
std::unique_ptr<Backend> make_cpu(GraphView, const Config &,
                                  const std::vector<int> &, Info &);
#ifdef COLONY_CUDA_ENABLED
std::unique_ptr<Backend> make_cuda(GraphView, const Config &,
                                   const std::vector<int> &, Info &);
#endif
} // namespace colony
