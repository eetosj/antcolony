# Phase 2 · World and replay guide

[Eight workers](../Colony-world-replay.html) · [One worker](../Colony-corridor-replay.html) · [Audit against the plan](phase2-audit.md) · [Protocol](phase2-protocol.md) · [Data and credits](evidence.md)

For a complete feeding and homing trial with the newer controller, open the [return replay](../Colony-return-replay.html) and [Phase 3 guide](phase3.md). The setup and archive commands below work across both phases.

To watch a running simulation and control its pace, see the [Phase 4A live viewer](live.md).

## Watch a run

Open either HTML file in a current browser. Download the file first if GitHub displays source. The viewer runs offline. It needs no server, Python installation or GPU. It uses WebGL 2 for the worker sprites and falls back to Canvas 2D. Click a worker or choose its ID in the inspector.

- Press Space to play or pause and use the arrow keys to step through samples. Click a chart to seek. The zoom buttons follow the selected worker. Scroll over the arena to zoom around the pointer, drag while zoomed to pan and use **Follow** to recenter.
- **Field** shows a recorded surface grid. The timestamp identifies the latest available grid. Blue intensity is proportional to `1 − exp(−2.2 × concentration)`. It saturates, so compare numbers using the antenna readings. **Traffic** draws earlier recorded movements in this clip. The orange part of the selected path indicates a nonempty crop.
- **Overview** shows speed, crop, the two pre-decision chemical readings, an individual neural probe and bounded actions. Choose a different cell to inspect its original specimen ID. Charts span the displayed clip and autoscale vertically.
- **Readout** lists the motor contributions in descending order of absolute magnitude, neural drives and receptor IDs. A motor cut removes a term before summation. **Transfers** groups consecutive recorded transactions with the same partner and direction. Select a row to jump to the earliest available sample after its onset.
- Select an intervention below the map to inspect its effect. In the corridor trial, compare removing chemical sensing at 1.20 s, restoring it at 2 s, rotating the body at 6 s, silencing all input at 8.10 s and reconnecting at 9.25 s. Rotation changes the body externally. It does not establish voluntary reversal.

The 25 s arena trial includes starting loads, seeded trails and workers placed close to inventory. A deposit into the store can come from an initial load. This recording demonstrates transactions and instrumentation. It does not demonstrate recruitment or a successful round trip.

## Run it yourself

Use the repository root on Linux with Python 3.14, a C++17 compiler, OpenMP and Python development headers. The [engine guide](../engine/README.md) lists driver, storage and CUDA requirements. On the prepared workstation, activate the existing environment with `source .venv/bin/activate`. For a new environment run the following commands first.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cuda.txt
```

For a CPU-only installation, use `requirements.txt` instead. After installing dependencies, one command builds the engine, executes the native tests, downloads any missing pinned tables, verifies their hashes, prepares the selected graph and records the trial. A second command opens the offline replay.

```bash
python -m colony world run arena --setup --output .colony/my-trial
python -m colony world replay .colony/my-trial --open
```

Use a new output directory for each run. Omit `--setup` after the engine and graph are ready. Automatic selection prefers CUDA when available. Choose explicitly with `--backend cuda` or `--backend cpu --threads 4`. For the comparison controller, `--setup` only builds the engine. A CPU-only machine can start with `fork` without any graph downloads.

| Scenario | Duration | Purpose |
|---|---:|---|
| [return](../scenarios/return.json) | 120 s | One MaleCNS worker with a neural compass, a trail gap, a bent corridor and an open end |
| [arena](../scenarios/arena.json) | 25 s | Eight private MaleCNS brains, obstacles, two sources and finite nest storage |
| [corridor](../scenarios/corridor.json) | 11 s | One MaleCNS brain, cue removal, rotation, input interruption and recovery |
| [fork](../scenarios/fork.json) and [fork-off](../scenarios/fork-off.json) | 9 s each | Matched analytical controller trials, identical trail placement, sensing enabled or disabled |
| [performance](../scenarios/performance.json) | 600 s | 32 private MaleCNS brains, full loop with recording |

A JSON path also works. To use the second specimen, copy a Phase 2 neural scenario and set `controller.graph` to `fafb`. Use `--setup` once for that graph. A neural run requires the matching [motor calibration](../scenarios/readouts/). The Phase 3 compass requires MaleCNS cell annotations. The separate comparison controller uses `world.baseline`. Changing that block cannot supply directions to a neural worker.

## Inspect a specific decision

Two [small archives](../world-results/replays/) accompany the HTML files. Inspect them with the Python dependencies installed. No neural graph is needed to read the saved data.

```bash
python -m colony world trace world-results/replays/arena --worker 3 --tick 275 --action drink
python -m colony world replay world-results/replays/corridor --html .colony/corridor.html
```

For worker 3 at 2.75 s the recorded taste drive is 0.895. The delayed drive came from boundary 273. The 32 weighted motor terms sum to 1.2821973, clipped to a drinking command of 1. The accepted intake was 0.000042798 µL for this tick. Rates are recurrent, so the readout decomposition alone cannot identify the cause of the activity. Use matched interventions for a causal comparison.

Tick zero is the initial boundary. An intervention at boundary `t` precedes decision `t+1`. Frames store that decision's current local observations, actuator and post-step pose. Probe rows contain the delayed input actually applied to the graph, selected rates and pre-clamp commands. The viewer interpolates poses only. A 100 Hz experiment usually saves poses and probes every fifth tick, plus the scenario's final tick. The default field sampling is 5 Hz with an additional first sample. All transactions are retained. For a decision at every tick set `stride` to 1 before running.

For a large recording, export a clip with `--from-tick 500 --to-tick 2500`. The exporter bounds the estimated uncompressed display data at 240 MiB. It includes preceding transactions to reconstruct inventories. It renders rounded values for display. The typed tables retain full recorded precision. Keep the output HTML outside the run directory.

## Pause, restore and fork

```bash
python -m colony world run arena --until 1100 --checkpoint --output .colony/part
python -m colony world run arena --resume .colony/part/end.npz --output .colony/rest
python -m colony world verify .colony/rest
```

Use `--checkpoint-tick 1100` for a middle snapshot during an uninterrupted run. To fork, edit only future interventions, the recording schedule or duration in a copy of the scenario. Pass the copy to `world run` with `--resume .colony/part/end.npz --fork`. A checkpoint at 1100 is before the intervention at 1100. A fork rejects changes to earlier interventions, geometry, worker order, model, graph, motor coefficients, backend or seed.

`world verify` recomputes every decision, including unsampled ticks, on the recorded backend. It compares all recorded columns, inventories, end state and summaries. It requires the appropriate engine, graph and compatible arithmetic. It excludes performance counters and timestamps. Use `world replay` without `--verify` to read a recording on different hardware. File hashes detect accidental changes. They are not digital signatures.

## How a tick works

1. The [native world](../engine/include/colony/world.hpp) senses one common snapshot. Positions are in millimetres, angles in radians with counterclockwise positive and y pointing up. Workers receive local chemical, touch, taste, nest-contact, stretch, self-motion and recent exchange observations. Global coordinates, maps, source IDs, schedules and other workers' activity stay outside the controller.
2. The [neural adapter](../colony/world/neural.py) sends two chemical channels into ORN_DM1, touch into JO-FV, taste into LB3c, crop stretch into LB1a, a local nest cue into ORN_DM2 and private tonic drive into ORN_V. These are engineering assignments. The Phase 2 adapter leaves self-motion and previous transfers unused. The [compass](../colony/world/compass.py) also uses local speed and yaw. State is private to each worker. One FP32 rate update advances the full graph at each nominal tick. These units do not establish physical spike timing.
3. The fitted decoder reads bilateral descending cells and MN9 for MaleCNS or CB0701 for FAFB. Two DM1_lPN probes are observation-only. Thrust, drinking, release, acceptance and marking are bounded to [0, 1], turn to [−1, 1]. The [comparison policy](../engine/src/comparison.cpp) is a separate analytical option.
4. The world bounds speed and turning, resolves swept disc motion and measures contact time. Current feeders retain their slots. New claims use keyed random priority. At most one transfer involving a given worker can succeed per tick. The engine tracks µL and µmol separately. Concentration in mol/L times µL gives µmol. Replacements discard remaining stock and add the new stock explicitly.
5. The surface decays and receives normalized deposits along the resolved path. The default grid has 1 mm cells and zero diffusion. Walls prevent cross-compartment sampling and deposition. The optional diffusion model uses no-flux faces. A new mark becomes observable on the next tick.
6. A bounded background queue writes Parquet chunks. After the run, [DuckDB observers](../colony/world/observers.py) reconstruct each balance and classify sampled activities. The viewer never sends actions to a running experiment.

## Archive contents

| File | Meaning |
|---|---|
| `scenario.json`, `manifest.json` | Full starting conditions, intervention schedule, graph and parameter identity, source and binary digests, hardware, precision, timing, seeds, initial and final states, file hashes |
| `frames.parquet` | Tick, worker, pose, velocity, resource state, local samples, motion constraints and six actions |
| `events.parquet` | Exact event ID, tick, type, participating IDs, volume, sugar, signal mass and segment endpoints |
| `probes.parquet`, `neurons.parquet` | Neural runs only. Join by run, tick and worker for probes. Map each activity index to its source cell ID via the neuron table |
| `fields.parquet` | Optional little-endian float32 concentration grids in y-major order, with dimensions in the manifest |
| `summary.json` | Observer estimates, accepted transactions, trips, switching, workload inequality, queue maxima and conservation checks |
| `timing_ns.npy` | Optional synchronized sampling, controller and world durations per tick. The comparison path measures the combined native step |
| `start.npz`, `middle.npz`, `end.npz` | Optional checkpoint arrays, including activity, delay queues, masks, private noise, motion history, inventories and lazy field timestamps |

## Development

The compiled viewer is included. To rebuild after changing [TypeScript](../viewer/src/) use Node with npm and run `(cd viewer && npm ci && npm run build)`. Re-export all three HTML files from the bundled archives. The last command requires Playwright for Python and Chromium. On this workstation set `export PLAYWRIGHT_BROWSERS_PATH="$PWD/.research/browsers"`.

```bash
python -m colony world replay world-results/replays/arena --html Colony-world-replay.html
python -m colony world replay world-results/replays/corridor --html Colony-corridor-replay.html
python -m colony world replay compass-results/return --html Colony-return-replay.html
python -m docs.check_world_browser --archive world-results/replays/arena --return-archive compass-results/return
```

See the [plan audit](phase2-audit.md) for reproduction commands, evidence, limitations and the next decision.
