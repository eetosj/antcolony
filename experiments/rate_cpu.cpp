// Full CSR rate step, vectorized across independent workers. Linux and OpenMP.
#include <cmath>
#include <omp.h>

template <int B>
void update(int n, int threads, const int *row, const int *pre, const float *w,
            const float *__restrict x, const float *__restrict u,
            float *__restrict y) {
// Rows differ by two orders of magnitude in length.
#pragma omp parallel for schedule(dynamic, 128) num_threads(threads)
  for (int i = 0; i < n; ++i) {
    alignas(64) float s[B] = {};
    for (int p = row[i]; p < row[i + 1]; ++p) {
      auto a = x + B * pre[p];
      const float weight = w[p];
#pragma omp simd
      for (int b = 0; b < B; ++b)
        s[b] += a[b] * weight;
    }
    for (int b = 0; b < B; ++b) {
      int j = B * i + b;
      y[j] = 0.5f * (x[j] + std::tanh(0.9f * s[b] + u[j]));
    }
  }
}

extern "C" int rate(int n, int b, int threads, const int *row, const int *pre,
                    const float *w, const float *x, const float *u, float *y) {
  switch (b) {
  case 1:
    update<1>(n, threads, row, pre, w, x, u, y);
    break;
  case 8:
    update<8>(n, threads, row, pre, w, x, u, y);
    break;
  case 32:
    update<32>(n, threads, row, pre, w, x, u, y);
    break;
  case 50:
    update<50>(n, threads, row, pre, w, x, u, y);
    break;
  case 64:
    update<64>(n, threads, row, pre, w, x, u, y);
    break;
  default:
    return -1;
  }
  return 0;
}
