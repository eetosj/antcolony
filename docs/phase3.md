# Phase 3 · One worker brings food home

[Watch the trip](../Colony-return-replay.html) · [Acceptance criteria](phase3-protocol.md) · [Final results](../compass-results/screen-1/report.json) · [Earlier attempt](../compass-results/screen-0/report.json) · [Data credits](evidence.md)

A worker starts at an empty nest with an empty crop, follows a premarked route, drinks and turns back. In the final evaluation it deposited at least 0.15 µL within two minutes in **32 of 32 previously unseen corridors**. Disabling the private travel trace reduced this to **17 of 32**. The open ends explain the entire difference. A wall just beyond the food was enough to elicit a return in all 16 closed corridors even with the trace disabled.

This passes the [single-worker stage of the plan](../PLAN.md#implementation-roadmap). The study tests a hybrid of measured fly wiring and engineered dynamics in a simulated ant body. It leaves open how well the strategy generalizes outside short, narrow, marked corridors. Each trial has one worker. Discovery, recruitment, replenishment and allocation remain separate experiments.

## Inspect the trip

Open the downloaded HTML file locally. Choose **First drink**, **Peak turn while drinking** or **First unload**. The green arrow is the first circular harmonic of the recorded EPG population. The ring groups the same 46 cells into 16 sectors. The orange arrow is the direction of the extra input applied to FC2 cells. Both angles use a private starting phase. Neither identifies a position on the map. **Inactive** means the amplitude is at most 0.05.

The [example](../scenarios/return.json) uses development seed 97012, a bend, a trail gap and an open end. It is separate from the 32 trials. Actions run every 10 ms. Frames and neural samples are saved every 50 ms, the grid every second and transactions at their actual ticks. The shortcuts below refer to recorded samples.

| Sample | Tick | What to inspect |
|---|---:|---|
| First drink | 265 | The drinking command is 0.130. Intake has begun and the FC2 drive is inactive. |
| Peak turn while drinking | 5515 | The turn command reaches 0.517. The crop holds 0.219 µL. Heading is +178.2° and FC2 drive is −174.8°, about 7° apart across the wrap. |
| First unload | 6715 | The release sum of 1.199 is clipped to 1. The nest receives 0.0005 µL on this tick. |

The full recording ends with 0.25479 µL and 0.24885 µmol of sugar in the nest. Use **Readout** to inspect the weighted terms for an action and **Transfers** to check actual amounts. Commands express intent. The world independently enforces contact time, available supply and capacity.

With the [Python dependencies](world.md#run-it-yourself) installed, these commands read the bundled [recording](../compass-results/return/) without downloading a connectome or running the simulator.

```bash
source .venv/bin/activate
python -m colony world replay compass-results/return --html .colony/return.html --open
python -m colony world trace compass-results/return --worker 0 --tick 265 --action drink
python -m colony world trace compass-results/return --worker 0 --tick 5515 --action turn
python -m colony world trace compass-results/return --worker 0 --tick 6715 --action release
python -m pytest -q tests/test_compass_results.py
```

The [trace reader](../colony/world/trace.py) checks the sum of all 44 readout terms against the stored pre-clamp value and the final actuator. It separates nine delayed receptor channels from 115 internal inputs. These terms explain the calculation at one tick. The interventions below test the effect of removing a signal.

## What supplies the direction

The [adapter](../colony/world/compass.py) runs the full MaleCNS v1.0 FP32 rate model at 100 Hz, with 166,700 neuron slots, 166,483 connected cells and 25,582,938 directed pairs. The weights derive from measured synapse counts, inferred signs and normalization. Each worker has its own activity, delays, noise and slow traces. The immutable wiring is shared. The Phase 2 controller is still available by omitting the adapter name. The new selector is `"adapter": "male-compass-v2"` with `"kind": "neural"` and `"graph": "male"`.

[Fly central complex anatomy](https://pmc.ncbi.nlm.nih.gov/articles/PMC9477501/), [experiments on travel direction](https://www.nature.com/articles/s41586-021-04067-0) and [convergence of EPG and FC2 inputs onto PFL3](https://pubmed.ncbi.nlm.nih.gov/38326612/) motivate the cell groups. The following dynamics, projections, gains and ant sensory assignments are engineering choices. Anatomical connectivity alone did not produce the behavior.

1. **Heading.** Assign the annotated left and right bridge groups angles of ±(index − 0.75) × 45°. Average duplicate neurons within a sector. A private 46-cell trace carries the first harmonic between ticks. Add a small contribution from previous EPG activity, rotate by sensed yaw times 0.01 s, normalize and project back to the cells. This imposes persistence. The rotating-light assay also supplies an egocentric bearing. No light, compass north or nest bearing is supplied in the corridors.
2. **Travel.** Each hDeltaB trace decays by exp(−0.01/900) per step and accumulates its previous cell rate times nonnegative forward speed times 0.01 s. Speed serves as a proxy for optic flow. Local nest input attenuates these traces by up to 15% each tick. A fixed projection trained on synthetic headings converts the traces into an opposing direction across 45 FC2 cells. The projection infers displacement from the worker's history. Errors in motion or heading therefore accumulate.
3. **Feeding.** A graded estimate of crop stretch from GNG359 weakens taste and trail input as the crop fills and increases the gain on the FC2 drive. A slower stretch trace maintains sensitivity to nest contact through unloading. Sustained bilateral pressure with little motion amplifies private fluctuations in the tonic input. It supplies no escape direction.
4. **Steering.** Each of 24 PFL3 cells receives an added product of its previous EPG and FC2 inputs. Both projections use that cell's measured signed input pairs, normalized separately. The product and the extra EPG and FC2 inputs are explicit model assumptions. The ordinary full graph still updates every tick. A fitted linear decoder reads the resulting activity and bounds thrust, turn, drink and release. Acceptance and marking are zero in this model.

The worker receives only [local observations](../colony/world/neural.py) and private history. Coordinates, source and nest locations, wall geometry, branch labels and scoring stay in the world and observer code. The only interventions in the example place trail segments at time zero. There is no prescribed turn, timer for leaving the feeder, route planner or role switch.

The [calibration](../experiments/compass_fit.py) used 64 synthetic headings, 1,024 random sensory and angular combinations for fitting and 256 for checking. Target commands encode chosen responses to chemical differences, touch, taste, nest contact, tonic activity and relative heading. Root mean squared errors on the four active synthetic outputs were 0.024, 0.040, 0.048 and 0.010 respectively. [Saved coefficients](../scenarios/readouts/compass.json) include the graph identity and port ordering. This fit measures agreement with the designed targets. It provides no estimate of real ant accuracy.

## Results against the protocol

The [frozen protocol](phase3-protocol.md) specifies the cutoffs. The [evaluation program](../experiments/compass_validation.py) checks the source, calibration and protocol hashes before and after the run. The [offline tests](../tests/test_compass_results.py) check those hashes and independently decode headings, classify exits from recorded poses and sum transactions. Passing the screen supports these specific engineering goals.

| Test | Final observation | Criterion |
|---|---|---|
| [Weak and strong trail pulses](../compass-results/screen-1/pulses.json) | Correct signs by 40 ms. Reversal in 60 ms. Opposed turn difference 0.0000025 after 300 ms without the cue. | Reverse within 250 ms and settle below 0.02 within 500 ms |
| Receptor removal | Paired difference below 0.00000004 with the trail still present. Largest remaining command after receptor silence 0.00019. | Finite and bounded outputs, silence residual below 0.01 |
| [Rotating cue and darkness](../compass-results/screen-1/darkness.json) | Median error 0.68° under the cue and 0.94° over seven seconds of dark motion. Removing yaw increased dark error to 123.28°. | Both intact errors below 15° and impaired dark tracking without yaw |
| Dark hold and conflict | Maximum drift 0.027° over 75 s at rest. Worst error 0.38° two seconds after restoring a cue shifted by 90°. | Below 15° each |
| [Marked junction](../compass-results/screen-1/branches.json) | 32/32 left and 32/32 right. With both trail receptors disabled, changing the mark gave identical trajectories in all 32 pairs. | At least 48/64 overall, two thirds per side and all 32 cut pairs identical |
| [Food return](../compass-results/screen-1/intact.json) | 16/16 straight and 16/16 bent. Median time to deliver half a crop 70.40 s, range 68.55–72.62 s. | At least 24/32 overall and 10/16 in each geometry before 120 s |

The [open-loop assay](../experiments/compass_probes.py) uses two mirrored movements with matched yaw cuts. On movements ending about 48.37 mm from the start, the neural displacement errors were 1.37 and 1.34 mm. A conventional observer integrating the same noisy signals was more accurate at 0.17 and 0.18 mm. That observer never provided commands. Two examples give limited evidence about robustness to noise or longer paths.

### Paired return trials

The [generator](../experiments/compass_scenarios.py) rotates a two-segment corridor with each segment 18–30 mm long. Width varies from 4.8 to 7.2 mm. Bent paths turn 14–36° in either direction. Half have a 4–8 mm trail gap. Sixteen have a wall 4.5 mm past the feeder and sixteen open onto an empty arena. Starting angle, lateral offset, concentration and the physical speed limit vary. All four conditions use the same 32 worlds and worker identities. A worker starts at the nest facing roughly outward. Every trial runs for 12,000 ticks with ordinary drinking and storage rates.

| Paired condition | Closed end | Open end | All | Interpretation |
|---|---:|---:|---:|---|
| [Intact](../compass-results/screen-1/intact.json) | 16/16 | 16/16 | 32/32 | All drank, left food and deposited at least half the 0.30 µL capacity |
| [Travel trace removed](../compass-results/screen-1/travel.json) | 16/16 | 1/16 | 17/32 | All drank. Open trials 9–15 and 24–31 missed the threshold, using zero-based indices. |
| [Taste removed](../compass-results/screen-1/taste.json) | 0/16 | 0/16 | 0/32 | No intake |
| [Nest input removed](../compass-results/screen-1/nest.json) | 0/16 | 0/16 | 0/32 | All drank. None deposited food. |

The scorer checks supply, volume and sugar, including any activity after the first delivery. Time to success is the first tick with cumulative deposits of 0.15 µL. Later trips add no successes. The intact workers sometimes pressed against walls, including after unloading. With speed below 0.1 mm/s and thrust above 0.1, the median cumulative time was 0.955 s per trial and the longest uninterrupted interval was 2.45 s. Longer colony experiments will need to measure repeated departures and congestion.

### Restart during a meal

At tick 3600, the [checkpoint](../compass-results/return/middle.npz) contains the private neural state, recent activity, delay queue, masks, filtered noise, slow memory and world state. [Restarting the example](../compass-results/return-controls.json) reproduced the final state and ledger as well as all remaining 1,680 frame rows, 1,680 probe rows, 7,679 events and 84 grid samples. Comparison ignores run and event identifiers assigned on re-recording.

The [same restart](../experiments/return_check.py) also isolates four changes made during feeding. The table shows signed net rotation between the first resumed step and leaving the feeder and storage by 76 seconds. Each switch removes one modeled mechanism. A circuit switch leaves the measured graph intact.

| Switch disabled | Rotation | Peak absolute turn command at food | Stored volume |
|---|---:|---:|---:|
| None | +165.0° | 0.517 | 0.255 µL |
| Travel trace | −4.1° | 0.034 | 0 |
| FC2 goal input | −4.1° | 0.034 | 0 |
| PFL3 input product | +0.9° | 0.036 | 0 |
| EPG persistence input | +2.6° | 0.123 | 0 |

This comparison tests one initial state. It supports dependence on the added drives in this example. It cannot establish that the biological cell classes are necessary for homing.

## Evaluation history and performance

- In the [development pilot](../compass-results/pilot.json), all 12 workers returned with or without travel memory. The feeder wall provided a turn cue. Before evaluating unseen seeds, the protocol kept the wall in half the trials and removed it in the others.
- The [first lock](../compass-results/lock-0.json) used seed base 3,100,001. It yielded 32/32 intact successes and 20/32 without the trace, including 4/16 open ends. During audit I found that the speed setting affected only the analytical controller. The first run therefore did **not** test the intended physical speed variation. A separate odd-batch permutation check found command differences up to 2.8 × 10⁻¹⁶ from the order of floating-point addition. The [original outputs](../compass-results/screen-0/) and [reverse patch](../compass-results/round-1-to-0.patch) preserve this attempt. Tests reconstruct it in a temporary directory.
- The [second lock](../compass-results/lock-1.json) used a fresh base of 3,200,001, junction seeds 3,201,001–3,201,032 and corridor seeds 3,202,001–3,202,032. Physical speed limits now range from 34.50 to 48.55 mm/s. Intact workers reached peaks of 15.12–21.02 mm/s. Small adapter reductions now follow the same order per worker. The [live tests](../tests/test_compass.py) check actual actuator speeds, exact permutation, isolated histories, intervention masks, restored state and agreement with a SciPy reference.

On an Intel Core i5-10400F and NVIDIA GTX 1660 SUPER, 100 Hz corresponds to a 10 ms real-time budget. The clock always advances 10 simulated milliseconds per tick.

| Workload | Simulated duration | Wall time | Real-time factor | 95th / 99th percentile step | Steps over 10 ms |
|---|---:|---:|---:|---:|---:|
| [One worker with recording](../compass-results/return/manifest.json) | 120 s | 15.17 s | 7.91× | 1.43 / 1.53 ms | 2 of 12,000 |
| [32 independent intact worlds](../compass-results/screen-1/intact.json) | 120 s each | 85.07 s | 1.41× | 7.76 / 8.16 ms | 0 of 12,000 |

The first run includes asynchronous recording and excludes final serialization. The longest step was 14.47 ms. The batch shares one graph, steps 32 independent physical worlds and measures sensing, inference, movement and frame collection before offline scoring and disk writes. All four final batches stayed below 10 ms per step. The earlier intact batch had one miss. These are throughput measurements on this machine. A 32-worker colony sharing a field and food would be a different workload.

## Record and reproduce

Use the repository root and the [installation instructions](world.md#run-it-yourself). Keep outputs in fresh directories. The first command with `--setup` builds the engine, downloads missing pinned data and prepares MaleCNS. Omit that option on a prepared workstation. CPU execution is available with `--backend cpu --threads 4` and takes longer.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python -m colony world run return --setup --output .colony/first-return --checkpoint-tick 3600
python -m colony world replay .colony/first-return --verify --open
python -m experiments.return_check .colony/first-return --out .colony/recheck.json
```

To explore a paired failure, export corridor 9 and run both conditions. This reruns the same world, seed and worker ID. Changing the batch width can change floating-point reduction order. Use the original tables for the exact batched trajectories.

```bash
for condition in intact travel; do
  path=".colony/corridor-9-$condition"
  python -m experiments.return_trial 9 --condition "$condition" --out "$path.json"
  python -m colony world run "$path.json" --output "$path"
  python -m colony world replay "$path" --open
done
```

The [exporter](../experiments/return_trial.py) accepts indices 0–31 and conditions `intact`, `travel`, `taste` and `nest`. In separate local CUDA runs of corridor 9 the intact worker delivered 0.25516 µL and the travel cut delivered zero. To apply a selective intervention to a custom scenario, add an entry like the following to `interventions`. Boundary 3600 affects decision 3601.

```json
{"tick": 3600, "kind": "circuit", "channels": ["travel"], "enabled": false}
```

Circuit names are `yaw`, `compass`, `travel`, `goal` and `coincidence`. Removing `travel` clears the trace. Disabling `goal` suppresses its FC2 projection while the trace continues to update. The original `receptors` and `motor` switches are available independently.

To recompute the calibration separately, verify the archived trip on a compatible CUDA backend and repeat the final evaluation, use the commands below. Evaluation reads the frozen calibration. Writing a separate fit leaves that file unchanged.

```bash
python -m experiments.compass_fit --backend cuda --output .colony/recomputed.json
python -m colony world verify compass-results/return
python -m experiments.return_check compass-results/return --out .colony/archive-controls.json
python -m experiments.compass_validation evaluate --backend cuda \
  --lock compass-results/lock-1.json --out .colony/validation-1
python -m pytest -q tests experiments/tests
```

The [results directory](../compass-results/screen-1/) holds per-tick transactions and contact flags, 10 Hz poses and crop samples, step times, raw compass and junction arrays, per-condition scores and a report with hashes. Repeating the same lock checks reproducibility. After tuning a model against these results, freeze a new round with unused seeds before making another claim about unseen trials.
