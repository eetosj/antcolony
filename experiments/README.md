# Feasibility laboratory

These are research probes accompanying the [implementation plan](../PLAN.md). They contain a working graph importer, rate and spike runtimes, data summaries and a short synthetic trajectory loop. They do not yet implement the colony world, social interactions, food exchange, memory training or a complete ant behavior model.

## Read the measurements offline

The saved JSON in `results/` contains the measurements. The plan and offline report need no external runtime. For the scripts, the tested Linux host used Python 3.14.10, g++ 16, OpenMP and optional NVIDIA CUDA. Use `.venv/bin/python` directly if using the prepared project directory. On a fresh checkout, start at the project root.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python -m pytest -q experiments/tests
```

The tests use small fixtures and the checked-in JSON. No CUDA, raw inputs or remote access is needed for them. The native tests need a Linux C++17 compiler with OpenMP. For GPU tests, install `experiments/requirements-gpu.txt` in the same environment. These versions describe the local benchmark environment. If later platforms require package changes, record them and repeat the numerical tests.

## Reproduce the data

Run from the root after activating the environment. The downloader accepts independent groups, validates SHA-256 for new and existing files and uses temporary files. Partial downloads with unexpected contents are rejected. Budget about 2.6 GiB of raw inputs across the four groups plus compiled matrices, environment and temporary space. Use about 10 GiB of free space and 16 GiB system memory for the full series. Run large studies one at a time.

```bash
python experiments/inputs.py male fafb ants reference
python experiments/connectome.py male fafb
python experiments/ant_data.py
python experiments/placement.py
```

The experiment scripts write new measurements to `experiments/results/` unless an alternate output is specified. Keep an archival copy before reproducing results. Input files remain local in `.research/raw/`. Compiled tables, permutations and matrices are in `.research/compiled/`. The portable package excludes them. Data terms and required credits are in [the evidence guide](../docs/evidence.md).

## CPU experiments

```bash
python experiments/spike_replay.py
python experiments/spike_transfer.py
python experiments/spike_gain.py
python experiments/lobe.py
python experiments/cpu_bench.py
python experiments/closed_cpu.py
```

- `spike_replay.py` needs only the reference input group. The implementation uses the [authors' archived trains, constants and designated sensory IDs](https://github.com/philshiu/Drosophila_brain_model/tree/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960). No downstream spike is supplied as input. The first example contains more input events than the current repository default implies. The actual trains remove this ambiguity.
- The other spiking studies require both compiled graphs and the reference group. They use distinct versions and drive populations. See [the spike design record](spike-design.md). The CPU code advances voltage analytically between arrivals, predicts the first discrete threshold crossing, invalidates a prediction on new input, and skips incoming events during refractory clamping. The solver is restricted to that model family.
- `cpu_bench.py` tests 1/6 threads and receptor reachability. `closed_cpu.py` uses the saved fitted coefficients in the trail JSON. It can run from the checked-in coefficients without a GPU. It writes the reference tracks used by `closed_gpu.py`. Use `probe.py --cpu` for a slower alternative to the GPU pulse test. This replaces the corresponding report and omits the GPU comparison.
- Files in `experiments/tests/` test instantaneous and recurrent updates against independent implementations. The saved-report checks verify internal consistency. They are separate from re-running the experiments.

## GPU experiments

Use one GPU process at a time on an otherwise idle machine. The tests used a GTX 1660 SUPER, with CUDA runtime and driver API values archived in the benchmark JSON. The low-level row-major library adapter uses private bindings in the pinned CuPy version. Replace the adapter with the public cuSPARSE interface for production.

```bash
python experiments/benchmark.py
python experiments/benchmark.py --widths 50 96 100 200 256 500 512 1000 1024 --methods row --thresholds 1 --blocks 9 --output experiments/results/scale
python experiments/probe.py
python experiments/trail.py
python experiments/robustness.py
python experiments/gpu_layout.py
python experiments/closed_gpu.py
python experiments/precision.py
python experiments/mirror.py
python experiments/population.py
```

When regenerating everything from scratch, run `closed_cpu.py` after `trail.py` to refresh CPU trajectories with the regenerated coefficients. Timing depends on compiler, clocks, desktop load and cooling. The benchmark includes warm-up and synchronization. It excludes data preparation, compilation and rendering. The motion loops additionally include concentration sampling, transfers, motor readout, integration and trajectory recording. They use one fixed artificial speed and an external motor gain.

## Results index

| Suffix or file | Quantity and interpretation |
|---|---|
| `audit`, `placement` | Raw selection, counts and signs, and reversible graph partition permutation hash. The partitioner's undirected input is for ordering only. |
| `bench-1`, `bench-5`, `scale/` | Nine-block CPU and GPU speed samples. Thresholds are applied to aggregated directed counts. The GPU measurements include a synchronization at the block boundaries. |
| `cpu`, `layout` | CPU storage-order and fresh GPU layout comparisons. Device timings are not simultaneous with CPU runs. Full one-step outputs checked against SciPy. |
| `closed-cpu`, `closed-gpu` | Fixed synthetic course. CPU includes 50 and padded 64. GPU additionally tests placement by partition. Eight sampled columns are compared to SciPy in the large-GPU checks. The recorded CPU and GPU trace comparison covers worker zero at 0.1 s intervals. |
| `population` | 120 steps with 1,000 active worker columns on the synthetic ridge. Compare one 1,024-wide cuSPARSE batch with 16 paired-kernel batches of 64 at identical inputs, retaining 24 silent slots. |
| `precision`, `mirror` | All workers and steps checked against FP32 on matched seeds. See [precision experiment design](precision-design.md). Time and trajectory criteria are separate. |
| `probe` | Direct anatomical counts, signed responses to arbitrary pulses, isolation, lesion tests and sign sensitivity. Left and right here are label conventions. |
| `trail`, `robustness` | [Synthetic course design](trail-design.md), initial control set, 10 nulls and an exploratory harder challenge. Refitting rewires is central to interpretation. |
| `spike-replay.json` | Sixty conditionally driven one-second trials and exact event-by-event comparisons at v630. |
| `spikes`, `gain`, `lobe` | Whole-brain response and sensitivity experiments. Counts exclude clamped stimuli. Group counts can include overlapping populations and must not be added together. The timings are descriptive and some CPU experiments ran concurrently. |
| `ants.json` | Control-only summaries by worker and by fragment. Movement masks, frame-based windows and sensitivity analyses are implemented in `ant_data.py`. |

For a new experiment use unique run directories and retain seeds and manifests. The present scripts favor easy review over an installed package or a production API. No new permission for redistribution of upstream datasets is implied.
