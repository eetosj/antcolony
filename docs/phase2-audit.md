# Phase 2 audit · 14 December 2026

**The world and observer gate passed. Neural navigation remains unresolved.** The [plan](../PLAN.md) assigns tracking and fork matching to an explicit analytical comparison. The measured graph is a separate engineering test. Do not treat either outcome as evidence of natural collective allocation.

[Watch the eight-worker world](../Colony-world-replay.html) · [Watch the corridor](../Colony-corridor-replay.html) · [Run the software](world.md) · [Read the predeclared protocol](phase2-protocol.md)

## Plan versus implementation

| Requirement | Evidence and result |
|---|---|
| Days 5–6, simultaneous snapshot | [World](../engine/src/world.cpp) and [bindings](../engine/src/world_bindings.cpp) give every worker pre-commit observations in stable ID order. [Tests](../tests/test_world.py) cover observation copies, hidden remote quality, permutation, mirrored motion, isolated workers and next-tick mark visibility. |
| Collision bins and swept bodies | [Motion solver](../engine/src/motion.cpp) uses local pairs, bounded substeps and separating planes. Fast wall and head-on tests pass. Stacked workers retain tangential motion. The packed-corner test checks separation, boundaries, checkpoint validity and an unaffected distant worker. |
| Field, decay, resolution and step size | [Physics measurements](../world-results/physics.json) and [field tests](../tests/test_world.py) cover normalized deposition, sampling, wall occlusion, no-flux diffusion, mirror and convergence. Sensor magnitudes change with resolution. |
| Days 7–8, finite crop and transactions | The native ledger tracks both volume and solute. [Independent observers](../colony/world/observers.py) reconstruct each worker, source, nest, consumption, losses and signal balance from events. Finite stock, dwell time, slot priority, replacements, mixing, peer transfers, capacity and consumption have separate tests. |
| Matched corridor and tracking | [Final screen](../world-results/screen-2/report.json) passed the frozen tracking, fork and no-chemical checks. The [analytical policy](../engine/src/comparison.cpp) is absent from the neural action path. |
| Days 9–10, real neural activity | [Port mapping](../colony/world/neural.py), [MaleCNS trial](../world-results/bridge-male.json) and [FlyWire trial](../world-results/bridge-fafb.json) include pulse responses, reversal, cue loss, silence, calibrated actions and fork choices. The closed-loop fork result fails to show reliable cue following. |
| Interventions and offline replay | [Corridor archive](../world-results/replays/corridor/) records rotation and cue interruptions. [Moving-worker controls](../world-results/perturbations.json) start from one checkpoint. [Trace tests](../tests/test_world_results.py) reconstruct the feeding example from specimen IDs, rates and coefficients. |
| Reproducibility | [Runner tests](../tests/test_world_runner.py) cover state restoration, future-only forks, identical histories, private neural state, sample clocks, masks and damaged files. The [browser checks](check_world_browser.py) cover 1× and 10× playback, six viewport sizes, both rendering paths, data agreement and zero network requests. |
| Speed and memory | Both 32-worker 10-minute runs passed the 100 Hz target on the test GTX 1660 SUPER. The 50-worker study and long-duration study budget have not been tested with this world. |

The plan's day and week numbers describe scope. They are estimates of engineering effort. The original HTML and PDF are historical snapshots.

## Physical evidence

For a two-second arc, endpoint error against a 5 ms step was 0.002691 mm at 20 ms and 0.000900 mm at 10 ms. The nominal limit was 0.3 mm. At 0.5, 1 and 2 mm grid spacing the same stroke retained 10 signal units at centroid (8, 8.25) mm. Its center concentration was 2.000, 0.625 and 0.266 respectively. All tested grids kept zero mass across a dividing wall, including with diffusion of 6 mm²/s. Concentration sensitivity limits transfer of calibrated gains to a different grid.

After 1,800 s an initial mass of 14 remained 14 with persistent signal and fell to 7 at a 1,800 s half-life. The [numerical checks](../experiments/world_physics.py) also compare 900 and 3,600 s half-lives, six marking-rate conditions and 1,200 one-slot contests. Four equally eligible identities won 279, 308, 309 and 304 times. Runs of consecutive feeding retain the slot until the current claim ends.

The crop capacity of 0.30 µL and nominal intake of 0.30/72 µL/s are modeling assumptions informed by [Sola and Josens](https://doi.org/10.1017/S0007485316000201) and the [observed drinking durations](https://doi.org/10.5281/zenodo.10894114). The duration screen tests bookkeeping and variation around an informed rate. It does not independently validate the volume or explain discovery. The relative contrast response follows a hypothesis motivated by [Perna et al.](https://doi.org/10.1371/journal.pcbi.1002592). Signal units and lifetime remain assumptions.

## Comparison results

The [protocol](phase2-protocol.md) fixed tolerances before calibration. [Development](../world-results/calibration.json) compared 37 settings on separate seeds. The overall ant targets were known. The evaluation is exploratory. The [current lock](../world-results/lock-2.json) identifies the files, seed bases and settings.

| Evaluation | Speed mm/s | Turn ° | Drinking s | Shallow on clean | Shallow on uniform | No-chemical pairs identical |
|---|---:|---:|---:|---:|---:|---:|
| [0, failed](../world-results/screen-0/report.json) | 17.104 | 21.653 | 70.303 | 562/869 | 638/967 | 0/250 |
| [1, passed](../world-results/screen-1/report.json) | 17.175 | 22.285 | 72.317 | 642/983 | 631/965 | 250/250 |
| [2, passed after solver change](../world-results/screen-2/report.json) | 19.162 | 21.851 | 74.665 | 622/974 | 632/979 | 250/250 |
| Accepted median or share | 15.031–21.038 | 19.433–23.443 | 60.125–81.25 | 57.625–73.625% | 57.625–73.625% | 250/250 |

Round 0 let defaults overwrite the intervention settings. Chemical sensing stayed enabled and workers could leave fresh marks. The labels for that round describe intended treatments only. After fixing configuration priority, round 1 retained the fitted parameters and changed all evaluation seed bases. Round 2 did the same after a contact bug surfaced in long runs. The [reverse patches](../world-results/history/) recover the earlier locked sources in a disposable copy. Apply the v2-to-v1 patch for round 1, then the screen-1-to-0 patch for round 0.

**Tracking.** All 46 identities contributed four visits. The [final run](../world-results/screen-2/tracking.json) retained 51,086 displacement windows, 41,041 moving turn pairs and 184 drinking bouts. Across-worker interquartile ranges were 16.10–21.62 mm/s, 20.63–23.61° and 63.13–85.04 s. The edge turn median was 5.83°, compared with 15.42° unrestricted. The screen tests central values only. In the [source observations](../world-results/screen-2/observations.json) the speed median was 19.95 mm/s for development donors and 14.81 for reserved donors at 0.95 confidence. Raising confidence to 0.975 reduced those to 14.29 and 10.92. The simulation misses slower donor behavior. Independent units are identities, with visits and windows nested inside them.

**Forks.** [Garnier et al., pp. 1169–1171](https://doi.org/10.1007/s00265-009-0741-6) report 126/192 shallow choices on uniformly premarked paper. The clean condition is an additional prediction. Of 1,000 trials per surface, 26 clean and 21 uniform approaches failed to produce a scored asymmetric choice. Wilson 95% intervals for the shallow fraction were 60.79–66.82% and 61.51–67.49%. Uniform mirror shares were 67.96% and 61.15%, within the allowed 10-point gap. Physical left shares on four symmetric controls ranged from 49.4% to 52.7%. [All six geometries and surface combinations](../world-results/screen-2/forks.json) preserve failures, mirrored counts and initial load splits.

**Marked corridor.** [Matched trials](../world-results/screen-2/corridor.json) chose the marked arm on 486/487 scored runs, with 13 failures. With sensing off, 243/486 went to the nominally marked arm, with 14 failures. Each of the 250 disabled pairs followed identical trajectories. The analytical response is near perfect at this strength and may be too strong for a biological model.

## Where the neural worker fails

The [calibration](../experiments/world_readout.py) fits a linear motor readout on synthetic receptor combinations, with a second stage for transient inputs. It does not train against the food-switch study. Both graphs matched 443/443 held-out synthetic turn signs above the specified magnitude. MaleCNS turn error on the transient test fell from 0.404 to 0.091 RMS. Some fitted gains are large and cancel one another. Evaluate the decoder as a whole.

Both graphs crossed the pulse-response threshold on step 6 after a one-step sensory queue. Opposite pulses reversed the response by step 9 for MaleCNS and 10 for FlyWire. After 80 zero-input steps the largest remaining absolute command was below 0.000000051 on both. These are nominal simulation delays.

The [moving-worker experiment](../experiments/world_perturbations.py) forked a MaleCNS run at 18.28 mm/s. In the next 0.8 s the intact worker progressed 13.99 mm. External rotation gave −14.27 mm. A motor cut left 0.88 mm of deceleration travel. Cutting just the two trail receptor channels changed the turn by over 0.01 on step 4, while removing the environmental cue changed it on step 5. These comparisons show that recorded activity can affect the body.

The first demonstrated failure is sustained directional control. In the longer-reach configuration MaleCNS chose the marked arm in 13/32 trials, also 13/32 with trail receptors disconnected. FlyWire chose it in 11/32 versus 15/32 disconnected. All 32 workers in each of these conditions reached food at one of the identical sources. Success at feeding therefore cannot establish a trail preference. These small exploratory samples do not distinguish oscillation, spatial sampling and missing memory as root causes. Phase 3 should separate those mechanisms on unseen single-worker corridors before attempting recruitment.

Pairing trials by random seed shows why equal totals can be misleading. The [independent recount](../tests/test_phase2_audit.py) compares each choice with the same trial after enabling the trail receptors. The other parameters were identical within pairs.

| Graph | Switched toward the mark | Switched away | Unchanged | Net gain in marked choices |
|---|---:|---:|---:|---:|
| [MaleCNS](../world-results/bridge-male.json) | 9 | 9 | 14 | 0 of 32 |
| [FlyWire](../world-results/bridge-fafb.json) | 6 | 10 | 16 | −4 of 32 |

Trail sensing changed which branch the worker chose in 18 MaleCNS trials and 16 FlyWire trials. Neither sample showed a net advantage toward the mark. The sample sizes are too small to conclude that the cue has no benefit in general.

## Sustained performance

Each run advanced 60,000 steps with 32 complete private states, 20 Hz frame and probe sampling, 5 Hz surface sampling and every transaction. Timing includes synchronized stepping and asynchronous recording through writer drain. Startup, final hashing, offline analysis and rendering are excluded. Percentiles cover individual steps. The wall-rate test includes writer stalls.

| Starting arrangement | Wall seconds | Rate | p95 ms | p99 ms | Maximum ms | Steps over 10 ms |
|---|---:|---:|---:|---:|---:|---:|
| [Clustered](../world-results/performance/male-32-clustered.json) | 377.24 | 1.59× | 6.58 | 6.83 | 30.53 | 5 |
| [Spread](../world-results/performance/male-32-spread.json) | 374.48 | 1.60× | 6.31 | 6.35 | 19.17 | 3 |

The world and sampling used under 1% of measured synchronized step time outside the neural adapter. Device-wide memory increases peaked around 6% of initially free memory at 500 ms polling. This is below the 80% target at sampled times. Polling can miss brief peaks and includes other processes. No simulation steps were dropped.

The [original crowded run](../world-results/performance/solver-1/male-32-clustered.json) passed the latency test but 73.1% of sampled worker states had thrust above 0.1 and speed below 2 mm/s outside feeding, transfers and queues. Two stacked bodies reproduced the failure. The original fallback rejected all motion when contact iterations exhausted their budget. The revised solver preserves feasible sliding. The same indicator fell to 13.36% in the neural run and from 36.89% to 5.42% in the analytical run. The longest remaining neural interval was 34 s clustered and 42.4 s spread. Some low speeds can reflect other dynamics. The test exposes unresolved congestion and steering problems.

The crowded run contained 35,647 accepted drinking ticks, 1,586 store transfers and 97 peer transfers. The spread run contained 35,642, 1,608 and 158 respectively. Both reconciled with no duplicate claims at the declared absolute and relative tolerances. The finite store and preloaded workers preclude interpreting stored sugar as autonomous return performance.

## Independent publication checks

The [audit tests](../tests/test_phase2_audit.py) recompute the tracking statistics from per-worker summaries, recount all 6,000 fork trials and check 1,000 corridor trials in 250 matched groups. They also verify the file hashes and recompute latency percentiles and missed deadlines from the 60,000 recorded steps in each of the [clustered](../world-results/performance/male-32-clustered/) and [spread](../world-results/performance/male-32-spread/) runs. The wall time and sampled GPU memory come from the original measurements.

The [archive checker](../experiments/world_audit.py) reconstructed the food carried by each worker from the initial state and ordered transfers. Across [four recordings](../world-results/archive-checks.json) it checked 3,861,100 worker ticks. Volume and sugar matched exactly at all 772,220 recorded worker positions. No wall or pair overlap exceeded 10⁻⁹ mm at those positions. Swept collision tests cover motion between saved frames. All 6,184 recorded surface grids matched the expected total signal after deposition, erasure and decay within the mass tolerance and float32 export rounding. This checks total signal only. Spatial behavior is covered by the separate field tests.

As a negative control, the audit changed a single intermediate crop measurement in a temporary copy and updated its file hash. The checker rejected the recording even though the final balance still matched.

## Local verification record

The full local suite passed **197 tests**. A clean CPU-only checkout passed 174 tests with five skipped. Both CTest cases passed in the release build and in the AddressSanitizer and UndefinedBehaviorSanitizer build. A separate CPU-only build from copied project sources passed its native checks, recorded and verified a comparison fork, rebuilt MaleCNS from cached, checksummed raw tables and recorded and verified the neural corridor. That check exercised local import without downloading the raw tables a second time. These results are local. The frozen protocol retains its original trailing blank line to preserve the SHA-256 digest recorded before calibration.

| Recorded run | Run ID | Verification |
|---|---|---|
| Eight-worker arena | `ac3df508665d14e67972ba1c` | Recomputed on CUDA. Re-export matched the portable HTML |
| One-worker corridor | `e618d90433960c8c7ff293f9` | Recomputed on CUDA. Re-export matched the portable HTML |
| Corrected crowded start | `0cc75224c66aae040bb40fad` | Recomputed all 60,000 steps. Exact frame, event, probe, field, end-state and observer agreement |
| Corrected spread start | `278a60268d42c9f2bf211df4` | Recomputed all 60,000 steps. Exact frame, event, probe, field, end-state and observer agreement |

The two small run directories ship with the project. The two large archives remain in the local `.colony/trials/` cache under `male-32-clustered` and `male-32-spread`. Their performance reports include hashes for each file. Repeating the final frozen comparison evaluation produced byte-identical result files. Repeating both neural branch experiments after the contact fix also produced identical files.

The offline browser check used Chromium at widths 320, 390, 768, 1024, 1350 and 1440 pixels. It verified a specific drinking command against the Parquet archive, final inventory totals, input silencing, transfer selection, playback rates and absence of network requests. Browser families other than Chromium remain untested.

## Reproduce the checks

Use a prepared environment as in the [world guide](world.md). New run folders must not exist. The tracking evaluation can retrieve the pinned source tables with `--download`. The timing command needs CUDA and NVIDIA telemetry.

To audit the published records without running the neural simulator, use the following commands. The archive checker also accepts the two full local run directories as additional arguments.

```bash
python -m pytest -q tests/test_phase2_audit.py
python -m experiments.world_audit world-results/replays/arena world-results/replays/corridor
```

For the full local reproduction, run the following commands.

```bash
python -m pytest -q tests experiments/tests
ctest --test-dir build --output-on-failure
python -m experiments.world_physics --out .colony/physics.json
OPENBLAS_NUM_THREADS=1 python -m experiments.world_validation evaluate --lock world-results/lock-2.json --out .colony/screen --jobs 3 --download
python -m experiments.world_perturbations --output .colony/perturbations.json
python -m experiments.world_bridge --graph male --output .colony/male.json
python -m experiments.world_bridge --graph fafb --output .colony/fafb.json
OPENBLAS_NUM_THREADS=1 python -m experiments.world_performance --graph male --workers 32 --layout clustered --archive .colony/clustered --samples .colony/gpu.csv --output .colony/performance.json
python -m colony world verify .colony/clustered
```

Use `--layout spread` with new paths for the second performance run. The [calibration sweep](../experiments/world_calibration.py), [readout fits](../scenarios/readouts/) and [scenario generator](../experiments/world_scenarios.py) are independent of the frozen screen. Keep original results and advance the protocol seeds if parameters change.

No trained homing policy, route planner, fixed task labels or broadcast demand score was added. The single-worker memory, recruitment, 50-worker study and scale decision in stages 3–6 remain future work.
