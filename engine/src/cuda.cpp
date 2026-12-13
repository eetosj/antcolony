#include "backend.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <cuda.h>
#include <nvrtc.h>
#include <stdexcept>
#include <utility>

namespace colony {
bool cuda_available() noexcept {
  int count = 0;
  return cuInit(0) == CUDA_SUCCESS &&
         cuDeviceGetCount(&count) == CUDA_SUCCESS && count > 0;
}
namespace {
void check(CUresult status) {
  if (status == CUDA_SUCCESS)
    return;
  const char *error = nullptr;
  cuGetErrorString(status, &error);
  throw std::runtime_error(std::string("CUDA driver error: ") +
                           (error ? error : "unknown"));
}
void check(nvrtcResult status) {
  if (status != NVRTC_SUCCESS)
    throw std::runtime_error(nvrtcGetErrorString(status));
}
struct Program {
  nvrtcProgram prog{};
  ~Program() {
    if (prog)
      nvrtcDestroyProgram(&prog);
  }
};
CUmodule compile(CUdevice device, int width) {
  int major, minor;
  check(cuDeviceGetAttribute(
      &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
  check(cuDeviceGetAttribute(
      &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
  std::string arch =
      "--gpu-architecture=compute_" + std::to_string(10 * major + minor);
  std::string define = "-DWIDTH=" + std::to_string(width);
  const char *options[] = {arch.c_str(), define.c_str(), "--std=c++17"};
  Program p;
  check(nvrtcCreateProgram(&p.prog, kernel_source, "kernels.cu", 0, nullptr,
                           nullptr));
  const auto status = nvrtcCompileProgram(p.prog, 3, options);
  std::size_t size;
  if (status != NVRTC_SUCCESS) {
    check(nvrtcGetProgramLogSize(p.prog, &size));
    std::string log(size, '\0');
    check(nvrtcGetProgramLog(p.prog, log.data()));
    throw std::runtime_error(std::string(nvrtcGetErrorString(status)) + " " +
                             log);
  }
  check(nvrtcGetPTXSize(p.prog, &size));
  std::vector<char> ptx(size);
  check(nvrtcGetPTX(p.prog, ptx.data()));
  CUmodule module;
  check(cuModuleLoadData(&module, ptx.data()));
  return module;
}
// A primary context lets a Python process share the GPU with other CUDA
// libraries. Restore whichever context the calling thread had, including during
// exception unwinding.
struct Current {
  explicit Current(CUcontext c) { check(cuCtxPushCurrent(c)); }
  ~Current() {
    CUcontext previous;
    cuCtxPopCurrent(&previous);
  }
};
struct Resources {
  CUdevice device{};
  CUcontext ctx{};
  CUstream stream{};
  CUmodule module{};
  std::vector<CUdeviceptr> buffers;
  Resources() {
    buffers.reserve(10);
    check(cuInit(0));
    check(cuDeviceGet(&device, 0));
    check(cuDevicePrimaryCtxRetain(&ctx, device));
  }
  ~Resources() {
    if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
      if (stream)
        cuStreamSynchronize(stream);
      for (auto ptr : buffers)
        cuMemFree(ptr);
      if (module)
        cuModuleUnload(module);
      if (stream)
        cuStreamDestroy(stream);
      CUcontext ignored;
      cuCtxPopCurrent(&ignored);
    }
    cuDevicePrimaryCtxRelease(device);
  }
  CUdeviceptr allocate(std::size_t count, const void *initial = nullptr) {
    if (!count)
      return 0;
    CUdeviceptr ptr;
    check(cuMemAlloc(&ptr, count * 4));
    buffers.push_back(ptr);
    if (initial)
      check(cuMemcpyHtoD(ptr, initial, count * 4));
    return ptr;
  }
};

class GPU final : public Backend {
  Resources r;
  int n, b, width, tiles, obs_count;
  std::size_t input_bytes, tile_bytes;
  CUdeviceptr rows, pre, weight, slot, probes, x, y, u, out;
  CUfunction step, gather;

  // Logical snapshots are compact, with no silent padding and no GPU-specific
  // strides.
  void transfer(float *dst, const float *src) const {
    Current active(r.ctx);
    for (int t = 0; t < tiles; ++t) {
      CUDA_MEMCPY2D copy{};
      copy.WidthInBytes = 4ULL * std::min(width, b - t * width);
      copy.Height = n;
      if (dst) {
        copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = x + t * tile_bytes;
        copy.srcPitch = 4ULL * width;
        copy.dstMemoryType = CU_MEMORYTYPE_HOST;
        copy.dstHost = dst + t * width;
        copy.dstPitch = 4ULL * b;
      } else {
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = src + t * width;
        copy.srcPitch = 4ULL * b;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = x + t * tile_bytes;
        copy.dstPitch = 4ULL * width;
      }
      check(cuMemcpy2DUnaligned(&copy));
    }
    check(cuStreamSynchronize(nullptr));
  }

public:
  GPU(GraphView g, const Config &cfg, const std::vector<int> &slots, Info &info)
      : n(g.neurons), b(cfg.workers), width(info.width), tiles(info.tiles),
        obs_count(cfg.probes.size() * b),
        input_bytes(cfg.inputs.size() * b * 4), tile_bytes(4ULL * n * width) {
    Current active(r.ctx);
    char name[256];
    check(cuDeviceGetName(name, sizeof(name), r.device));
    info.device = name;
    std::size_t total, available;
    check(cuMemGetInfo(&info.free_at_start, &total));
    check(cuStreamCreate(&r.stream, CU_STREAM_NON_BLOCKING));
    r.module = compile(r.device, width);
    check(cuModuleGetFunction(&step, r.module, "advance"));
    check(cuModuleGetFunction(&gather, r.module, "observe"));
    check(cuMemGetInfo(&available, &total));
    const auto reserve = (info.free_at_start + 4) / 5;
    if (available < reserve || info.buffer_bytes > available - reserve)
      throw std::runtime_error(
          "CUDA batch exceeds 80% memory budget. Reduce workers or use CPU.");
    rows = r.allocate(n + 1, g.row);
    pre = r.allocate(g.pairs, g.pre);
    weight = r.allocate(g.pairs, g.weight);
    slot = r.allocate(n, slots.data());
    probes = r.allocate(cfg.probes.size(), cfg.probes.data());
    x = r.allocate(n * width * tiles);
    y = r.allocate(n * width * tiles);
    u = r.allocate(input_bytes / 4);
    out = r.allocate(obs_count);
    check(cuMemsetD32(x, 0, n * width * tiles));
    check(cuStreamSynchronize(nullptr));
    check(cuMemGetInfo(&info.free_after_setup, &total));
    if (info.free_after_setup < reserve)
      throw std::runtime_error("GPU memory reserve breached during setup");
  }
  void advance(const float *drive, int steps, float *observations) override {
    Current active(r.ctx);
    // One warp per neuron. Wider batches benefited from larger blocks on sm_75.
    const int block = width >= 32 ? 256 : 128;
    const int blocks = 1 + (n - 1) / (block / 32);
    if (input_bytes)
      check(cuMemcpyHtoDAsync(u, drive, input_bytes, r.stream));
    for (int it = 0; it < steps; ++it) {
      for (int t = 0; t < tiles; ++t) {
        auto src = x + t * tile_bytes, dst = y + t * tile_bytes;
        int first = t * width;
        void *args[] = {&rows, &pre, &weight, &slot, &u,
                        &src,  &dst, &n,      &b,    &first};
        check(cuLaunchKernel(step, blocks, 1, 1, block, 1, 1, 0, r.stream, args,
                             nullptr));
      }
      std::swap(x, y);
    }
    if (obs_count) {
      void *args[] = {&x, &probes, &out, &n, &b, &obs_count};
      check(cuLaunchKernel(gather, 1 + (obs_count - 1) / 128, 1, 1, 128, 1, 1,
                           0, r.stream, args, nullptr));
      check(cuMemcpyDtoHAsync(observations, out, 4ULL * obs_count, r.stream));
    }
    check(cuStreamSynchronize(r.stream));
  }
  void snapshot(float *dst) const override { transfer(dst, nullptr); }
  void restore(const float *src) override { transfer(nullptr, src); }
  void reset() override {
    Current active(r.ctx);
    check(cuMemsetD32Async(x, 0, n * width * tiles, r.stream));
    check(cuStreamSynchronize(r.stream));
  }
};
} // namespace
std::unique_ptr<Backend> make_cuda(GraphView g, const Config &cfg,
                                   const std::vector<int> &slots, Info &info) {
  return std::make_unique<GPU>(g, cfg, slots, info);
}
} // namespace colony
