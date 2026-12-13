// Compiled by NVRTC for a single WIDTH per engine. State layout
// [tile,neuron,lane]. Stimuli and observations use compact [channel,live
// worker] storage.
__device__ __forceinline__ float stimulus(const float *u, int slot, int worker,
                                          int live) {
  return slot >= 0 && worker < live ? u[slot * live + worker] : 0.0f;
}

extern "C" __global__ void
advance(const int *__restrict__ row, const int *__restrict__ pre,
        const float *__restrict__ weight, const int *__restrict__ slot,
        const float *__restrict__ drive, const float *__restrict__ src,
        float *__restrict__ dst, int n, int live, int first) {
  const int a = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = a / 32, lane = a % 32;
  if (i >= n)
    return;
  const int end = row[i + 1];
#if WIDTH == 64
  // One warp advances two adjacent workers per lane, reusing indices and
  // weights.
  const float2 *x = reinterpret_cast<const float2 *>(src);
  float2 *y = reinterpret_cast<float2 *>(dst);
  float2 sum = make_float2(0, 0);
  for (int j = row[i]; j < end; ++j) {
    const float2 v = x[pre[j] * 32 + lane];
    const float w = weight[j];
    sum.x = fmaf(w, v.x, sum.x);
    sum.y = fmaf(w, v.y, sum.y);
  }
  const int k = first + 2 * lane, s = slot[i];
  const float2 old = x[a];
  y[a] = make_float2(
      0.5f * (old.x + tanhf(0.9f * sum.x + stimulus(drive, s, k, live))),
      0.5f * (old.y + tanhf(0.9f * sum.y + stimulus(drive, s, k + 1, live))));
#else
  // When fewer than 32 workers fit, split an incoming row over lane groups.
  const int worker = lane % WIDTH;
  float sum = 0;
  for (int j = row[i] + lane / WIDTH; j < end; j += 32 / WIDTH)
    sum = fmaf(weight[j], src[pre[j] * WIDTH + worker], sum);
#pragma unroll
  for (int stride = 16; stride >= WIDTH; stride /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, stride);
  if (lane < WIDTH) {
    const int k = i * WIDTH + worker;
    dst[k] =
        0.5f *
        (src[k] + tanhf(0.9f * sum + stimulus(drive, slot[i], worker, live)));
  }
#endif
}

extern "C" __global__ void observe(const float *x, const int *probes,
                                   float *out, int n, int live, int count) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) {
    const int w = k % live;
    out[k] = x[((w / WIDTH) * n + probes[k / live]) * WIDTH + w % WIDTH];
  }
}
