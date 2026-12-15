# Phase 4A · Live simulation

Watch a running experiment, step through a turn, change its pace and open the full recording when the run finishes. The live viewer uses the same [simulation and archive](world.md) as the command line. It runs locally on the workstation.

## Start a session

From the repository root, follow the [installation instructions](world.md#run-it-yourself). If you already have a working environment, update it to install the WebSocket server dependency.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m colony world live arena --open
```

Add `--setup` on first use to build the engine and prepare the selected graph. The terminal prints a local URL and the output folder. Without `--open`, open the printed URL yourself. Each invocation has a new session address. By default the simulator waits at the first sampled tick, usually tick 5 or 0.05 s. Press **Space** or click **Play**.

| Scenario | What to look for |
|---|---|
| `arena` (default) | Eight workers with private MaleCNS activity. Select worker 3 and watch its crop fill at the upper feeder. |
| `return` | One worker with the [Phase 3 compass](phase3.md). Try 5× to reach the turn during feeding, then slow down. |
| `performance` | 32 workers in a shared world. Use `--until 1500` for a 15 s run instead of the full 10 minutes. |
| `fork` | An analytical comparison that needs no neural graph. Use `--setup --backend cpu` on a CPU-only machine. |

A scenario JSON path works too. This release adds observation and timing controls. It preserves the previous controllers and initial conditions. The seeded arena alone cannot show whether a colony discovers food or recruits other workers autonomously.

![A paused live run at tick 175. Worker 3 drinks at the upper feeder while its sensor readings, neural activity and crop load are visible.](live-arena.png)

## Inspect and control

- **Play and pause** affect the simulator for all connected tabs. When paused, press **→** or the step button to advance to the next preview sample. All intervening physics and neural updates still run.
- **Speed** sets a target from 0.1× to 10×. **Max** removes deliberate waits. Observed speed compares received simulation time with elapsed time in this tab. The clock keeps the scenario's fixed timestep throughout.
- **Camera** is local to your tab. Click a worker or use the selector. Zoom with + and − to track it. Use the scroll wheel over a location, then drag to pan. **Follow** recenters on the selected worker. Click the magnification number to fit the arena.
- **Field** shows the last sampled pheromone grid and its timestamp. **Traffic** shows observed movements since joining. The selected path turns orange when that worker carries food. Charts and the selected path retain up to 20 simulated seconds. The viewer breaks lines across long gaps when a tab falls behind.
- **Overview** shows the current crop, speed, antenna readings, selected neural activity and actuator outputs. Use **Readout** to inspect cell contributions. The compass appears only on compatible scenarios. A worker moving at least 2 mm/s contributes to the moving count, and one with over 0.0000001 µL in its crop contributes to the food count. Drinking and waiting come from the current observation. These counts can overlap.
- **Recording** starts automatically. Leave the process running until **Saved** appears. **Open replay** gives you the full timeline, intervention markers, transfer history and scrubbing. Use **Ctrl+C** in the terminal after saving to close the server. Interrupting an unfinished experiment discards its temporary archive.

Closing or hiding a browser tab leaves the simulation clock alone. Reopen the session URL to rejoin at the latest sample. Another tab can resume a paused run. Use the saved archive for earlier history.

## Useful commands

Use a fresh output directory for each run. The default is under `.colony/trials/`.

```bash
python -m colony world live return --open --checkpoint-tick 3600 --output .colony/live-return
# After completion and shutdown, verify and re-open the recording.
python -m colony world verify .colony/live-return
python -m colony world replay .colony/live-return --open

# Start immediately, run without pacing and close the service on completion.
python -m colony world live fork --autoplay --speed max --exit-on-finish
```

For short runs, `--until` must select a recorded tick or the scenario's last tick. `--port` selects a fixed loopback port. `--exit-on-finish` closes the service when recording completes, so open saved runs with the replay command. For large archives use `world replay --from-tick` and `--to-tick` to fit the portable viewer's display memory limit.

## Timing and fidelity

The [local server](../colony/world/live.py) binds to 127.0.0.1. It serves a random per-run URL and accepts controls only over the matching WebSocket path and origin. Anyone using that URL on the workstation can control playback. The browser has no endpoint for editing a world, reading arbitrary files or supplying actions.

The recorder previews about 20 samples per simulated second, aligned to the scenario's recording schedule. Each binary message includes times, clock status, stocks, poses, observations, neural probes when present and an eight-bit field for display. Worker sprites interpolate between successive samples. Numerical panels show a sampled decision. A tab acknowledges one message before receiving the latest available state. The recorder keeps complete scheduled samples and every transaction even when the display skips updates.

### Workstation measurement

The [paired benchmark](../benchmarks/live-32.json) used the first 1,500 ticks of the 32-worker performance scenario. A single 1360 × 940 Chromium viewport and FP32 CUDA simulation shared a GTX 1660 SUPER. The archive was written to temporary RAM-backed storage. One run per condition gives a short performance check. Longer runs and different storage may give different results.

| Condition | Wall seconds including pauses | 95th percentile step | Steps over 10 ms | WebGL frames/s |
|---|---:|---:|---:|---:|
| Headless | 10.83 | 8.77 ms | 5 | — |
| Live, Max | 11.99 | 8.27 ms | 4 | 60.0 |
| Live, 1× | 15.30 | 9.14 ms | 12 | 59.9 |

The maximum-speed run spent 0.93 s waiting, including the initial pause. Excluding that wait gives 1.36× real time, compared with 1.39× headless. Frame rate counts browser refresh intervals containing a worker draw, without counting duplicate draws within a refresh interval. Both live archives passed a full headless recomputation. Throughput leaves occasional steps over budget.

## Reproduce the checks

The [automated tests](../tests/test_live.py) cover two simultaneous clients, a stalled client, late joining, pacing changes, unaligned writer and checkpoint boundaries, endpoint validation, binary-to-archive correspondence and deterministic verification. The optional [browser checks](check_live_browser.py) and [benchmark](../experiments/live_check.py) require Playwright for Python with Chromium installed.

```bash
python -m pytest -q tests/test_live.py
python -m docs.check_live_browser
# With the prepared MaleCNS graph
python -m docs.check_live_browser --neural
# With CUDA and GPU-backed Chromium
python -m experiments.live_check --out .colony/live-32.json
```
