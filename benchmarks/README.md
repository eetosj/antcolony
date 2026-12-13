# Phase 1 measurements

**Use 32 workers for the first interactive experiment.** On this workstation the MaleCNS neural update stayed under 10 ms in all 2,000 measured steps at 32 workers. At 50 workers the same test averaged 88.5 updates per second. The physical world, sensing, learning and rendering will take additional time. The 100 Hz clock in the plan is an engineering target. A biological tick duration remains unknown.

The test machine used a GeForce GTX 1660 SUPER with 6 GiB, driver 620.85, an Intel Core i5-10400F, six OpenMP threads, GCC 16.2.1 and CPython 3.14.10. These are local results from 13 December 2026. Other machines and concurrent GPU use can change latency.

## Longer MaleCNS runs

Each row in [the detailed sample log](sustained.json) has 100 warm-up steps and 2,000 measured calls. Rates use total measured call time. The 32-worker measurement spans about 14 seconds and the 50-worker measurement about 23 seconds. The planned ten-minute complete simulation test is still open.

| Workers | Median | p95 | p99 | Longest | Updates/s | GPU buffers |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 6.96 ms | 8.41 ms | 9.00 ms | 9.72 ms | 142.8 | 237 MiB |
| 50 | 11.04 ms | 13.21 ms | 13.96 ms | 14.98 ms | 88.5 | 278 MiB |

At 32 workers the measured p95 leaves about 1.59 ms of a 10 ms budget. Complete-world latency must be measured directly. Keeping the clock independent from display refresh allows larger experiments to run offline.

## CPU, GPU and scaling

Values are **median / p95 milliseconds per population update**. The first five rows come from [300 synchronized calls after 25 warm-ups](latency.json). The larger populations use [100 calls after ten warm-ups](scale.json). Blank CPU entries indicate unmeasured configurations.

| Workers | MaleCNS CPU | MaleCNS CUDA | FlyWire CPU | FlyWire CUDA |
|---:|---:|---:|---:|---:|
| 1 | 5.35 / 5.85 | 0.97 / 1.28 | 3.43 / 5.04 | 0.77 / 1.00 |
| 8 | 7.20 / 8.81 | 2.29 / 2.74 | 4.72 / 5.31 | 1.44 / 1.79 |
| 32 | 18.10 / 21.07 | 6.09 / 7.73 | 12.03 / 13.95 | 3.69 / 4.53 |
| 50 | 30.21 / 32.73 | 10.06 / 12.52 | 20.18 / 26.10 | 6.18 / 7.20 |
| 64 | 37.27 / 43.09 | 11.73 / 13.34 | 23.89 / 28.13 | 6.23 / 7.35 |
| 128 | | 21.15 / 22.39 | | 12.80 / 14.14 |
| 1,000 | | 169.72 / 172.63 | | 104.16 / 119.33 |

At 1,000 live workers the engine used 1,024 neural columns, including 24 silent slots. Explicit GPU buffers occupied 1,499 MiB on MaleCNS and 1,204 MiB on FlyWire. Each log records observed device free memory before and after setup. These numbers exclude host arrays, driver allocations from before setup and future world data. A local 4,096-worker MaleCNS request was rejected by the GPU memory budget before state allocation.

**Method.** Each call applies a prepared sensory drive to the full graph, advances exactly one synchronous FP32 step and returns four selected readings for each worker. The timer includes Python dispatch, input validation, host/device transfers of the small input and output arrays and synchronization. It excludes graph verification, construction, stimulation generation, full-state snapshots and checkpoint writes. The input bank rotates through eight seeded bilateral drives. The reports include individual call durations, device and build identity, graph IDs, seed and CLI arguments. Use the longer sample when planning latency.

## Correctness

- [Fresh graph rebuild and validation](verification.json) took 44.35 s to import MaleCNS and 14.89 s for FlyWire from checked local inputs. Both reproduced the pinned digests. The same test also confirmed all 614,325 archived downstream spikes across 60 trials in a separate v630 spiking model with recorded sensory spikes supplied.
- All cells were compared with an independent SciPy rate calculation on both full graphs at 1, 8, 32, 50 and 65 workers. The largest single-step absolute error was 5.96 × 10⁻⁸ against the 2 × 10⁻⁵ target. The six-step maximum was 1.19 × 10⁻⁷. The 128-step test at eight workers sampled every 16 ticks and observed the same maximum.
- Duplicate states, worker reordering, zero-input silent controls and checkpoint resumption passed on both native backends. [A larger test](../tests/test_scale.py) compared all 1,000 workers against separate single-tile runs after five ticks, including a partial final tile. Every activity value matched on both graphs.
- The [recorded trial](male-trace/manifest.json) ran 50 MaleCNS workers for 128 ticks. Recomputing all recorded outputs on CUDA matched exactly. Recomputing on the CPU differed by at most 5.96 × 10⁻⁸. [Inspect the trial offline](../Colony-neural-replay.html).
- Local checks passed 100 pytest cases, native CTest and a CPU AddressSanitizer and UndefinedBehaviorSanitizer smoke test. A clean CPU-only source build passed 80 pytest cases with two GPU scale tests skipped. The remote CI workflow has not been run.

## Reproduce

From the project directory after [setup](../engine/README.md), use a fresh output directory so the recorded baselines remain intact.

```bash
source .venv/bin/activate
python -m colony benchmark --backends cpu cuda --threads 6 --workers 1 8 32 50 64 --warmup 25 --steps 300 --output .colony/new/latency.json
python -m colony benchmark --backends cuda --workers 128 1000 --warmup 10 --steps 100 --output .colony/new/scale.json
python -m colony benchmark --backends cuda --graphs male --workers 32 50 --warmup 100 --steps 2000 --output .colony/new/sustained.json
OPENBLAS_NUM_THREADS=1 python -m colony verify --backends cpu cuda --threads 6 --rebuild --spikes --download --output .colony/new/verification.json
python -m pytest -q tests experiments/tests
```
