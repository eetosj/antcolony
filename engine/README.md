# Phase 1 · Connectome engine

The native engine advances a population of independent neural states. Each worker uses the same measured fly wiring. The first experiment drives olfactory neurons and records four downstream cells. There is no physical arena in this phase.

[Open the recorded 50-worker trial](../Colony-neural-replay.html) · [Measurements](../benchmarks/README.md) · [Scientific plan](../PLAN.md) · [Data credits](../docs/evidence.md)

## Run in this workspace

Run these commands from the project root. The current Linux workspace has both graphs and a compiled GPU backend.

```bash
source .venv/bin/activate
python -m colony run --graph male --backend cuda --workers 50 --steps 128
python -m colony replay benchmarks/male-trace --backend cuda --exact --html .colony/replay.html
```

The first command after activation creates a new run under `.colony/traces/` and prints its path. To inspect that run, use its directory in place of `benchmarks/male-trace`. The second command replays the included recording from zero, checks the saved neural signals and exports an offline browser view. The viewer stays local and also works on a machine without Python or a GPU. It displays worker and tick numbers starting at one. Switch to worker 50 for the silent control.

## Build from a fresh checkout

Tested with Linux x86-64, CPython 3.14 and GCC with OpenMP. The native library uses C++17 and CMake. Python development headers and a C++ compiler must be available. The dependency files include CMake, Ninja, pybind11 and the data pipeline.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cuda.txt
python -m colony build --cuda on
python -m colony prepare male fafb --download
python -m colony run --graph male --workers 50 --backend cuda --output .colony/trial
python -m colony replay .colony/trial --backend cuda --exact --html .colony/trial.html
```

For a CPU machine use `requirements.txt`, `build --cuda off` and `--backend cpu`. The CPU also supports `--threads 6`. Use `--backend reference` for direct SciPy evaluation. Replaying a recording made with a different backend or build should omit `--exact` to allow a maximum absolute error of 0.00002.

CUDA requires a compatible NVIDIA driver, the driver library, headers and NVRTC. The pinned CUDA wheels supply the headers and runtime compiler on this machine. A toolkit under `CUDA_HOME` is another option. The build embeds the CUDA source and compiles it for the first visible GPU at engine creation. It needs no separate nvcc invocation. Use `CUDA_VISIBLE_DEVICES` to choose another device. The default `--cuda auto` detects dependencies at configure time. At runtime `--backend auto` selects the GPU when the compiled module can see one. Explicit GPU selection fails if unavailable. Kernel or allocation errors propagate to the caller.

Both graphs together need about 1.9 GiB of source tables and 618 MiB of compiled arrays. Allow additional temporary space for the joins. The imports here ran on a 16 GiB system. `prepare` uses checked local inputs under `.research/raw/` by default. Only missing tables are downloaded with `--download`. The two large graphs are excluded from the portable package.

## Verify the run

```bash
python -m pytest -q tests experiments/tests
OPENBLAS_NUM_THREADS=1 python -m colony verify --backends cpu cuda --threads 6 --rebuild --spikes --download
```

The build also runs CTest. The full command reconstructs both graphs in a temporary directory, verifies every pinned array, tests all neuron states and replays the older v630 spike archive. Omitting `--rebuild` checks prepared packages. Omitting `--spikes` skips the separate archived model. Use `--backends cpu` without a GPU. For timing commands see [the benchmark record](../benchmarks/README.md).

The [CI workflow](../.github/workflows/engine.yml) runs CPU fixtures and sanitizers. Its full GPU job uses a trusted Linux x64 runner labeled `gpu` on the default branch. Dispatch it manually with the GPU option or enable default-branch pushes with `COLONY_GPU_CI=true`. No runner registration or remote execution is part of the local setup. The 1,000-worker pytest checks require prepared full graphs and sufficient GPU memory. Local verification of both release graphs is independent of CI.

## Use from Python

```python
import numpy as np
from colony import Brain, Graph

graph = Graph("male")
left = graph.select("ORN_DM1", "L")
output = graph.select("DM1_lPN", "L")
brain = Brain(graph, workers=50, inputs=left, probes=output, backend="auto")

drive = np.zeros((len(left), 50), np.float32)
drive[:, 0] = 0.65
readings = brain.step(drive, steps=16)
assert readings[0, 0] > 0 and not readings[:, 1:].any()
brain.save(".colony/after-pulse.npz")
recovery = brain.step(np.zeros_like(drive), steps=16)
brain.load(".colony/after-pulse.npz")
assert brain.ticks == 16
```

- `Graph.select` returns execution rows. `graph.row("...")` resolves a source neuron ID. Preserve large IDs as integers or decimal strings. The `ids` array maps back to source IDs. The `order` array maps to positions in the sorted source registry.
- `Brain.step` accepts a contiguous float32 matrix shaped `[input neuron, worker]`. It converts other compatible numeric arrays. It holds the drive fixed for the requested ticks, waits for completion and returns only the final `[probe, worker]` readings. Keep the drive unchanged during the call. For time-varying input call once per tick.
- `snapshot()` returns the clock and a full host copy shaped `[neuron, worker]`. Use `restore(state, ticks)` for a controlled initialization. `reset()` clears activity and clock. `save` and `load` store the compact live columns and check graph identity, model, input and probe order, worker count and state digest. The caller owns external clocks, RNGs and future stimuli.
- The [C++ interface](include/colony/engine.hpp) accepts a validated post-by-pre CSR. Construction copies the graph buffers once per population. Calls on one engine serialize. The Python binding releases the GIL during advancement and full-state transfers.

## What the simulation computes

| Frozen graph | Neuron slots | Connected | Directed pairs | Contacts |
|---|---:|---:|---:|---:|
| MaleCNS v1.0, minimum confidence 0.5 | 166,700 | 166,483 | 25,582,938 | 124,177,617 |
| FlyWire FAFB v783, annotations v3.2.0 | 139,255 | 138,639 | 15,091,983 | 54,492,922 |

The importer sums integer contact counts by directed pair. It retains disconnected cells and all 101 MaleCNS self-pairs. A symmetric auxiliary matrix is used only for the 128-part METIS layout. Column remapping preserves summation order. The [frozen release file](../colony/releases.json) pins inputs, counts, labels, original IDs, placement, integer CSR and float weights. Packages load through read-only memory maps after SHA-256 verification.

For the throughput model `rate-fp32-v1`, each incoming contact count is divided by the row's total and assigned a presynaptic sign. GABA, histamine and glutamate are negative. Other and unknown classes are positive. These signs, gain and time constant are modeling assumptions. Every tick uses the previous state for all cells.

```text
new = 0.5 × (old + tanh(0.9 × W @ old + drive))
```

A worker owns one column. The CPU distributes rows over OpenMP threads and vectorizes across workers. CUDA keeps a single topology, two state buffers and compact channel maps on the GPU. Each warp handles one neuron. For 50 workers it processes two adjacent activity values per lane. At 1,000 workers it advances sixteen 64-column tiles against the same input snapshot before swapping state buffers. Padding is silent. The engine checks a 20% free-memory reserve during GPU setup. Full snapshots and checkpoints can still require substantial host memory.

## How to read the trial

Each side of the ORN_DM1 sensory population receives a pulse at a seeded amplitude. The left group is driven first, followed by recovery, right stimulation and final recovery. All workers except the last receive these inputs when the population has at least two workers. Recorded probes are the left and right DM1_lPN projection neurons and DNa02 descending neurons. The output folder contains a JSON manifest with exact source IDs, numerical settings, hashes and hardware plus `trace.npz` with bilateral inputs, four probe values and elapsed nanoseconds for each tick.

These are modeled deviations from baseline. A tick has no calibrated biological duration. A complete anatomical graph does not validate the assumed neural dynamics. The independent v630 test reuses archived sensory spikes and checks a different solver. Neither result establishes ant navigation. The next phase adds the physical environment, local sensing, collision handling and resource accounting.
