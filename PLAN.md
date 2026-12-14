# A connectome for every worker

Research and implementation plan · 13 December 2026

## Build a colony of 50 first

**Use the measured wiring of an adult fruit fly in each worker. Test the resulting colony against a single ant species, the Argentine ant, *Linepithema humile*.** Give each worker private neural activity, memory and body state. Let the colony allocate effort through local observations, travel time, chemical marking and encounters.

Start with [Janelia MaleCNS v1.0](https://male-cns.janelia.org/download/). Its open license and brain-to-nerve-cord coverage make it the strongest engineering choice. Keep [Princeton-linked FlyWire v783](https://zenodo.org/records/10676866) as a second implementation check. No suitable public, frozen whole-ant wiring release was verified. The product should say **fly-wired agents with ant-inspired behavior**. It cannot claim to emulate an individual ant's brain.

### First decision

Build a headless C++ and CUDA engine, with Python for the data pipeline and experiments. Start with a sparse recurrent neural network built from all recorded neuron pairs. Maintain a spiking model as a separate check on the mechanisms. Separate simulation time from display speed.

### What the feasibility work established

- Both graphs were downloaded, checked and executed locally. A 32-worker synthetic steering task ran through the complete graphs. Rewired graphs could also solve it after calibration. A visually convincing route is weak evidence on its own.
- A separate solver matched 614,325 downstream spikes in 60 archived model trials when supplied with the original sensory spikes. The same equations transferred poorly to some newer circuits.
- At 100 nominal updates per second the GPU ran 32 workers faster than real time in a short steering test. A short 1,000-worker movement test projects to about 55 hours for three simulated hours, before social interactions.

**Recommendation** — Start with a staged prototype. Make the first scientific milestone a reproducible 50-worker food-choice experiment. Scale after the neural and behavioral checks pass. The experiments here establish feasibility and expose risks. The full colony is still to be built.

## The recommended stack

**Choose a native simulation core with a Python research interface.** On this NVIDIA workstation the large recurring operation is sparse matrix multiplication across many independent brains. Compiling that operation, sharing topology and keeping data in place matter more than the language chosen for experiment scripts.

| Layer | Selection | Responsibility |
|---|---|---|
| Data | Python 3.14, Apache Arrow, DuckDB, SciPy | Stream tables, audit and remap IDs, build integer CSR, compare numerical results with an independent CPU calculation. |
| Simulation | C++17, CMake, OpenMP, pybind11 | Fixed-step world, vectorized CPU brain, event queues, spatial bins, conservation checks, checkpoint and replay. Release the Python GIL during runs. |
| GPU | CUDA C++, cuSPARSE, CuPy during prototyping | Keep weights, states and traces resident. Autotune row-major sparse multiplication versus fused kernels. Port the winning path to the public CUDA API. |
| Inference and fitting | NumPy, SciPy, optional PyTorch in an isolated environment | Fit low-dimensional readouts and type gains offline. Use automatic differentiation only if a gradient and memory check passes. |
| Storage and analysis | Parquet, DuckDB, JSON manifests, binary checkpoints | Query trial outcomes and selected signals, retain exact state for resumption. Avoid writing every neural step. |
| Viewer | TypeScript, Vite, WebGL2 instancing | Render a 2D replay, trails and selected workers. For live inspection, stream small snapshots through a local service. Keep the physics clock independent. |
| Verification | pytest, CTest, CPU sanitizers, Nsight Systems and Compute | Small fixtures and graph replay, transfer timing, memory peaks, hardware-specific regression budgets. |

**Alternatives.** Keep [Brian2](https://brian2.readthedocs.io/en/stable/user/running.html) for reference semantics. Benchmark [GeNN](https://genn-team.github.io/) or NEST GPU if the accepted neural dynamics require many spikes. Reserve [NeuroMechFly v2](https://doi.org/10.1038/s41592-024-02497-y) for one-worker motor tests. No physics engine, browser renderer or Python loop over individual neurons is needed in the core.

## Capacity planning for real experiments

The fastest layout tested across batch sizes used 128 graph partitions computed once with [METIS](https://documen.tician.de/pymetis/functionality.html), with type grouping inside each partition. Partitioning used a symmetric auxiliary graph only to place rows. The simulation retained every directed edge and its original summation order. The reordering took about ten seconds for MaleCNS.

| Active / allocated columns | MaleCNS update | FlyWire update | MaleCNS 600-step motion | FlyWire 600-step motion |
|---|---:|---:|---:|---:|
| 8 / 8 | 2.62 ms | 1.66 ms | 1.67 s | 1.06 s |
| 32 / 32 | 6.99 ms | 4.22 ms | 4.23 s | 2.57 s |
| 50 / 64 | 13.07 ms | 7.90 ms | 7.93 s | 4.79 s |
| 128 / 128 | 26.70 ms | 15.53 ms | — | — |
| 1,024 / 1,024 | 218.62 ms | 127.53 ms | — | — |

These GPU trials use paired inputs, FP32 activity and weights, a fused kernel to 128 columns and row-major cuSPARSE at 1,024. Updates are medians after warm-up. A dash marks an isolated update test. The 1,024-column test allows a projection for 1,000 workers with 24 unused lanes.

### What the runtime buys

Multiply population step milliseconds by updates per second and simulated hours, then divide by 1,000 for wall hours. Multiply by replicates. This excludes the world, training, observation and loading. At a hypothetical 100 Hz, 27 one-hour 50-worker tests cost about **35.3 GPU-hours** on MaleCNS. A three-hour 1,000-worker trial costs **65.6 GPU-hours**. Repeating all 29 fragments would cost about 1,902 GPU-hours even before controls.

### A faster schedule at 1,000 workers

I also measured 120 full-precision steps with 1,000 active workers sensing and moving independently. On MaleCNS, 16 sequential batches of 64 took 21.87 seconds, versus 26.47 seconds in one 1,024-column batch. FlyWire took 13.48 versus 14.88 seconds. The paired kernel and batch size changed together. The maximum position difference was below 0.00006 mm over this short run.

The faster schedule projects to **54.7 hours on MaleCNS or 33.7 on FlyWire** for three simulated hours, before social interactions. Use this schedule for the next benchmark. Freeze the shared world until every batch has advanced. These two projections use different kernels from the neural-only figures above.

Use the workstation for individual tests, 8–32 interactive workers and single 50-worker runs. Batch jobs can run slower than wall time. Rent or add hardware only after benchmarking one representative sustained run on the candidate device. Distribute independent replicates first. A shared world split across GPUs requires synchronized field and contact updates.

## Speed versus numerical accuracy

For the proposed 50-worker study I tested four ways of storing and reading activity, keeping all 25.58 million directed MaleCNS pairs. Each GPU thread in the paired kernel computes two workers. Fifty columns were active, fourteen silent. All trials covered six nominal seconds of steering on the existing synthetic ridge.

| Variant | Median wall time | Worst p95 step | Worst drift |
|---|---:|---:|---:|
| Paired FP32 reference | 7.40 s | 13.75 ms | Reference |
| Half-precision state | 5.39 s | 10.18 ms | 0.1662 mm |
| FP32 state, half-precision reads | 5.85 s | 11.27 ms | 0.0411 mm |
| Above plus rounding error feedback | 6.24 s | 11.80 ms | 0.0010 mm |

Half-precision storage was tested on three seeds. The follow-up compared full precision, compressed reads and error feedback on those seeds plus three new ones. Drift is the maximum Euclidean position difference over **all** workers and ticks relative to matched full precision. All reached the short task's success criterion. Half-precision state failed the predeclared 0.1 mm position tolerance.

### Choose by use case

**Scientific runs.** Use paired FP32 as the default at 50. It produced the same positions as the single-worker-per-lane FP32 implementation in the three matched trials. Keep the high-precision reference available for comparison.

**Interactive preview.** Keep private state and motor decoding at FP32. Cache scaled half-precision presynaptic values for the repeated reads. This ran faster than real time on average, with little margin for world interaction. Its maximum one-step neural error of 0.000027 exceeded the strict FP32 tolerance. Error feedback further reduced the position drift at some cost.

Before accepting a faster mode, compare competing routes, slow traces, sign-sensitive turns, lesion effects and final allocation across unseen seeds. A tiny difference in early movement can decide which trail recruits the next worker.


## Performance measured on this workstation

Linux, Intel i5-10400F, six physical cores, 16 GiB system memory and a GTX 1660 SUPER with nominal 6 GiB. Numbers below are wall milliseconds per population update. Each step reads the entire selected graph. The original matrix benchmarks used synchronized blocks after warm-up, a float32 state and one SciPy reference step.

| Full MaleCNS | 8 workers | 32 workers | 64 workers |
|---|---:|---:|---:|
| SciPy reference | 101.02 | 400.19 | 749.27 |
| C++ OpenMP, ID order | 12.56 | 56.76 | 128.16 |
| C++ OpenMP, grouped by type | 7.96 | 23.46 | 52.18 |
| GPU, column-major library path | 53.21 | 313.70 | 628.31 |
| GPU, row-major library path | 18.37 | 21.21 | 23.97 |
| GPU, fused update | 9.48 | 16.60 | 28.63 |

Changing CPU layout alone gave a 2.4-fold improvement at 32 workers. The column-major GPU call was almost 19 times slower than the fused update there. At 64 the row-major library call beat the original fused kernel. Select from timed candidates by batch size. Initial CPU and GPU campaigns ran separately, so small differences merit a paired retest.

### Closed-loop latency

A separate six-core CPU test included the same field sampling, readout and motion for 600 steps. No worker interactions, collisions, rendering or learning were included. This is a more realistic software budget than a kernel alone.

| Live workers | MaleCNS median / p95 | FlyWire median / p95 |
|---|---:|---:|
| 8 | 8.19 / 8.71 ms | 5.51 / 5.93 ms |
| 32 | 22.67 / 24.42 ms | 14.31 / 15.85 ms |
| 50 | 39.18 / 39.90 ms | 26.16 / 27.13 ms |

At 50 workers the CPU needed 23.51 seconds for six nominal seconds of MaleCNS motion. Padding to 64 took 29.42 seconds. Check padding empirically on each device.


## A practical performance budget

**Target one real-time 32-worker demonstration at 100 nominal Hz on the current GPU.** The full FP32 short motion test measured a 6.89 ms median and 8.11 ms p95. That gives less than 2 ms of p95 headroom for missing work. This is a target to verify, not a guarantee of biological timing.

| Budget | Proposed acceptance test |
|---|---|
| Real-time demo | Run 10 minutes with all 32 workers, sensing, collisions, deposits, decoding and telemetry. Require at least 1× wall rate and p95 step time at most 10 ms. Log p99 and the longest stall. |
| First study | Run 50 workers with full graph and 100 nominal updates/s. Target at most two hours per simulated hour, with live viewing optional. Measure both exploration and dense recruitment. |
| Memory | Stay under 80% of device memory available at launch, including temporary and library allocations. Reject or reduce the batch before out-of-memory failure. |
| Correctness | Single-step FP32 maximum error at most 0.00002 versus CPU reference. Test recurrence, silent columns, saved-state restoration, cumulative drift and aggregate equivalence separately. |

### Cost of private state

For N neurons, E directed pairs and B padded worker slots, a float32 CSR costs `8E + 4(N+1)` bytes. Each activity, scratch, input or trace plane adds `4NB` bytes. With three planes the full MaleCNS test used approximately 2.1 GiB at 1,024 columns, before additional learned state and runtime overhead.

One private float per MaleCNS pair for 1,000 workers would consume about 95.3 GiB. One float per observed Kenyon-to-output pair instead costs about 234 MiB. Eligibility traces cost extra. Recording a full 1,000-worker activation plane at 100 Hz would generate roughly 66.7 GB per second. Stream selected events and sampled probes. Checkpoint only at controlled boundaries.


## How to keep the runtime fast

### Preserve the graph and improve memory access first

Store one read-only count graph on disk. Build a post-by-pre CSR for rate updates and an outgoing CSR for spikes. Load only the one required for that run. Use int32 device offsets after checking range. Keep a reversible mapping to exact 64-bit specimen IDs. Store dense state in neuron-major, worker-contiguous order. One GPU warp can read adjacent workers for the same presynaptic neuron.

Reorder both axes consistently, including inputs, readouts, plastic indices and recorded probes. Preserve the order of summation inside rows when testing layout. Keep a SciPy oracle and a small scalar implementation. Test numerical errors over long trajectories as well as a single step.

### Move less data

- Allocate state and scratch space once. Put observation encoding, recurrence, motor decoding and compact traces on the GPU. Use a sparse stimulus scatter or fuse it into the update. A dense stimulus array is convenient in the pilot.
- Begin with a CPU world using spatial bins, local neighbor lists and lazy per-cell trail decay. Transfer only sensory and actuator vectors. If synchronized transfers or world updates exceed 10% of frame time, profile a device-resident world. Recompute the field less often only after convergence tests.
- Profile kernel launch overhead before adding CUDA Graphs. Profile long rows before splitting them. Check for memory stalls and divergent work. Use deterministic reductions for reference runs and test any faster reduction statistically.
- Give the viewer 10–20 snapshots per simulated second and interpolate at display refresh. Drop stale viewer frames, never simulation steps. Write event records and selected neural traces asynchronously with backpressure.

### False economies

Starting from DM1, directed reachability covers 25,582,196 of 25,582,938 MaleCNS pairs. A static reachable-only graph saves almost nothing. A cutoff of five contacts removes about 76% of pairs and 28% of contacts. That is a different network. Keep it as a labeled ablation only. Require long-run behavioral parity before considering mixed precision.

## The first experiment to reproduce

**At minute 60, how many feeding workers are at the richer source?** This question tests the complete path from neural sensing to a colony-level outcome without demanding a large arena or thousands of agents.

[Reid, Latty and Beekman (2012)](https://doi.org/10.1016/j.anbehav.2012.09.036) reported a food-discrimination test with 27 groups of 50 workers, without brood or queens. The ants had been food deprived for three days. A Y-maze offered 1 M and 0.33 M sucrose. Sides alternated between groups. The reported share at the richer feeder after one hour was **77% of feeding ants**.

### Replication contract

1. Instantiate 50 separate brains. Set an initially hungry internal state as an assumption. Use equal apparatus lengths and capacity, and an unmarked surface. Record all uncertain geometry. The more detailed marking apparatus in the same paper belongs to a separate experiment.
2. Run an hour from access. Count active feeders at 60 minutes. Compute rich divided by total feeding. Report both the pooled fraction and the mean of nonempty group fractions, with denominators. Keep empty groups in the failure report.
3. Run equal-quality, mirrored, trail-disabled and contact-disabled controls. Log discoveries, feeding durations, branch traffic, first returns, recruitment and delivered sugar. A longer stay alone can inflate the headline fraction.
4. Freeze parameters before comparing to 77%. A proposed first screening band is 67–87%, with equal-quality pooled share 40–60% under balanced sides. Require at least 90% nonempty trials. These are engineering tolerances. The paper's aggregate does not supply a confidence interval for our model.

**What would change the decision?** If the rule-based baseline matches several patterns but the brain model needs global food coordinates, a prescribed return turn or an external route policy, stop scaling. Repair the sensory and motor interfaces first.

## Choosing the brain data

| Candidate | What the software gets | Decision |
|---|---|---|
| [MaleCNS v1.0](https://doi.org/10.1016/j.cell.2026.08.015) | Adult male fly, brain and ventral nerve cord, identified sensory, descending and motor neurons | Primary graph. Explicit [CC BY 4.0](https://male-cns.janelia.org/download/) terms. Good for tracing commands through the body. |
| [FlyWire v783](https://doi.org/10.1038/s41586-024-07558-y) | Adult female fly brain, extensive cell typing and published model comparisons | Faster secondary graph. Use for replication and sensitivity. No complete cord. |
| [CRANTb](https://social-evolution-and-behavior.github.io/crantpy/datasets.html) | A project reconstructing a clonal raider ant's brain | Closest species match found. Documentation still says no static release. [Access tools](https://flyconnectome.github.io/tools/index.html) do not establish open data rights. |
| [BANC](https://doi.org/10.1038/s41586-026-10735-w) | Adult female fly brain and cord, with varying reconstruction status | Independent motor-circuit comparison. Pin the reconstruction and synapse version together. |
| [Larval fly](https://doi.org/10.1126/science.add9330) | 3,016 brain neurons, much cheaper to simulate | Useful for development on small hardware. Different life stage and body. |

### Why a fly can help

A [comparative preprint](https://doi.org/10.64898/2026.07.26.740564) reports conserved heading motifs across bees, ants and flies. This motivates testing shared computations. A fly has no established equivalent here for Argentine ant trail recruitment. A male fly and a female ant worker also differ in sex, morphology, social ecology and sensory repertoire. Label those transfers as hypotheses throughout the interface.

An [ant brain template](https://doi.org/10.1016/j.cub.2025.11.018) and [gene-expression atlas](https://doi.org/10.1038/s41559-022-01784-1) help with anatomy and cell identity. Neither supplies the required synaptic graph. Admit a future ant release when public terms, stable IDs, edge counts, coverage and a reproducible download are verified. Test clonal raider behavior separately. Its [ecology](https://doi.org/10.1146/annurev-ento-012326-114544) differs from Argentine ant foraging.

## What was actually imported

The local audit reads versioned files, verifies SHA-256, preserves integer IDs, selects the neuron universe and joins both endpoints. It then sums all regional entries for each directed pair in integer arithmetic. Counts here describe these exact imports.

| Quantity | MaleCNS v1.0 | FlyWire v783 |
|---|---:|---:|
| Neuron slots per worker | 166,700 | 139,255 |
| With at least one incident connection | 166,483 | 138,639 |
| Distinct directed pairs | 25,582,938 | 15,091,983 |
| Summed synaptic counts | 124,177,617 | 54,492,922 |
| Self-connected pairs | 101 | 0 |
| Shared matrix in MiB | 195.82 | 115.67 |
| Pairs with at least five contacts | 6,242,118 | 2,700,513 |

### Read the totals correctly

**MaleCNS.** The 211,577 annotation rows include entries outside the neuron selection. Follow the [paper's](https://doi.org/10.1016/j.cell.2026.08.015) superclass criterion. Selecting only “Traced” gives 165,122 rows instead. The full incident count agrees with the paper. At five contacts this import gives 165,836 incident cells versus 165,536 in the text. Leave that difference open and use all pairs by default.

**FlyWire.** Left-join [v3.2.0 labels](https://github.com/flyconnectome/flywire_annotations/releases/tag/v3.2.0) onto the 139,255 source IDs. Fourteen lack a label row. Seven label IDs are outside the graph. The 16,847,997 regional rows become 15,091,983 directed pairs. A second signed v783 table reproduced every absolute pair count, yet 186,441 pair signs differed from a simple top-transmitter rule.

**Release discipline.** Save the raw count matrix separately from model weights. Retain isolated neurons, self-edges, uncertainty and provenance. Never pass the long FlyWire IDs through floating point or JavaScript numbers. Use decimal strings at the UI boundary. Keep inputs separate pending review of the [record](https://zenodo.org/records/10676866), [broader terms](https://flywire.ai/guidelines) and label rights.


## One nervous system per worker

The worker's neural network must sit in the causal path between sensing and action. The renderer and experimenter may inspect the entire world. The worker may inspect only its own sensory input, internal state and previous activity.

### The data boundary

- **Shared and immutable** — one specimen's ID map, cell classes, synaptic counts, topology and fitted type parameters. Every worker runs the entire selected graph. This makes one measured wiring diagram reusable across many independent brains.
- **Private** — activity, adaptation, optional synaptic traces, random stream, crop load, energy, pose, velocity, contact history and sensory delays. Two workers never share learned state. Randomize state within documented bounds, keeping the recorded anatomy fixed.
- **Observable locally** — left and right chemical samples, food taste on contact, touch, nearby light or landmark bearings, body rotation and self-motion cues, crop stretch and effects of local unloading. A reward signal may reflect a worker's own intake or transfer.
- **Hidden** — global pose, nest vector, obstacle map, source index, unsensed quality, future changes, total colony demand, role labels, best path and all other workers' neural state.

### A clocked exchange

1. Read the same world snapshot for every worker. Transform antenna offsets by body pose in the world engine. Encode samples into named sensory cells.
2. Advance all private neural states. Decode a small, fixed list of neural outputs into forward effort, yaw, feeding, release and marking propensity.
3. Integrate tentative motion, resolve collisions and resource conflicts, and collect deposits and transfers. Apply a simultaneous commit so index order cannot give the first worker privileged information.
4. Update physical fields and sample telemetry. New marks become visible at the next sensing boundary. Checkpoint with random stream counters, clock and pending events.

**Proof of independence** — duplicate the sensory history, permute worker columns, and intervene on exactly one worker in an isolated world. Identical histories should produce matching states. Other workers can react to an intervention only through a permitted physical change.

## How to get from odor to action

This is a candidate interface specification. A cell label identifies a place to test a signal. It does not specify the gain, physiological sign or natural firing pattern.

| Function | Proposed interface and test |
|---|---|
| Smell | Drive left and right ORN_DM1 groups separately. MaleCNS has 35 and 39. Check DM1 projection neurons, timing and side reversals. [Fly attraction](https://doi.org/10.1038/nature07983) and [lateralization](https://doi.org/10.1038/nature11747) motivate this probe. Map ant trail and food odors to separate candidate ensembles later. |
| Taste and feeding | Start with LB3c, LB3a and LB1a–d for putative sugar, water and bitter input. Inspect both MN9 cells as proboscis motor proxies. Only physical food contact permits intake. A motor spike alone creates no food. |
| Heading | Test 46 EPG cells, PEN, PEG and Δ7 populations against rotating cues and darkness. Establish anatomical angular order from compartment annotations. [Central complex evidence](https://doi.org/10.7554/eLife.66039) motivates a persistent heading signal. |
| Travel and goals | Test PFNd, PFNv and hΔB during sideways motion. Compare FC2 and PFL responses to a goal offset. [Travel direction](https://doi.org/10.1038/s41586-021-04067-0) alone cannot store the distance home. |
| Movement | Probe PFL3, DNa02, DNg13 and the 381 candidate leg motor neurons. Check sign by intervention, turning and left–right reflection. Review [steering](https://doi.org/10.1038/s41586-024-07039-2) and [walking control](https://doi.org/10.1016/j.cell.2024.08.033). |
| Recruitment | No ant gland is identified in the fly data. Test a bounded, memoryless marking output from a small documented set of motor or modulatory neurons. Record it as an engineered interface. A direct quality-to-deposit rule is a comparison model only. |

**Version trap** — The historical [example](https://github.com/philshiu/Drosophila_brain_model) stimulates 21 IDs. In v783, one is absent and only nine are now LB3c. Five are LB3d. Use historical IDs for replay and [current modality labels](https://github.com/flyconnectome/flywire_annotations/releases/tag/v3.2.0) for new tests.

## Two models with different jobs

### Fast graph recurrence

For each directed count from cell j to i, the test weight is the presynaptic sign times that count divided by total incoming count to i, with a denominator floor of one. Use compressed sparse rows with postsynaptic targets as rows, and a dense array with contiguous worker columns.

`X_next = 0.5 X + 0.5 tanh(0.9 W X + U)`

Here X is signed activity relative to a baseline. U contains only external inputs. The stress test treats GABA, histamine and glutamate as negative and the rest as positive. This is a reproducible speed test. Receptor-specific effects, cotransmission, electrical coupling and delayed modulation are uncertain. Keep a confidence table and test alternative signs.

**A mathematical limit matters.** The absolute row sums of W are at most one. For the same future drive, the maximum difference between two private states is at most 95% of the previous difference after each step. This network eventually forgets heading and goals. Do not ship it unchanged as the navigation model.

### Candidate for sustained behavior

Preserve every measured edge. Add type-specific time constants, resting activity, gain, adaptation and bounded compartment-specific modulation. Allow calibrated recurrent gain in the heading circuit so persistent activity becomes possible. Check drift, spontaneous firing, saturation and perturbation recovery. Do not fix failure by injecting a correct home vector.

Use a separate leaky integrate-and-fire model for time-resolved circuit checks. Compare pulse response, latency, sign, recovery and losses after a specific intervention. [Connectivity alone underdetermines dynamics](https://doi.org/10.1038/s41593-025-02080-4). A high-throughput rate model earns a biological interpretation only after independent tests.

**Clock choice** — The trials used a nominal 10 ms rate step. Fit physical time constants first. Compare 5, 10 and 20 ms integration and explicitly test whether coarser sensing changes outcomes. If it does, accept slower simulated time.

## A strong software check and a failed transfer

The independent C++ solver reproduced **614,325 of 614,325 downstream spikes**, with zero extras, across two archived stimulus conditions and 30 one-second trials each. It used the original 21 sensory spike trains, the signed v630 graph and published model constants. All other cell identities and 0.1 ms spike times were predicted.

| Archived example | Sensory spikes supplied | Downstream matches | Median CPU time per trial |
|---|---:|---:|---:|
| Lower input | 62,359 | 226,714 | 22.87 ms |
| Higher input | 123,955 | 387,611 | 42.39 ms |

This is conditional replay of [Shiu et al.'s computer model](https://doi.org/10.1038/s41586-024-07763-9). It does not validate the sensory generator or reproduce an animal's recordings. The implementation analytically advances resting periods between events, preserving the threshold grid, 1.8 ms delay and 2.2 ms refractory period.

### Why the spiking engine stays separate

Under new artificial drive, a second of FlyWire v783 activity took about 23 ms for 100 Hz sugar input but 2.50 seconds for unilateral 200 Hz DM1 input. MaleCNS took about 3.05 and 7.87 seconds respectively. These are single-worker CPU medians for different populations. Silent-network speed cannot be extrapolated to a navigating colony.

Two odor classes activated nearly identical Kenyon cell sets in the unadjusted spiking models. Their mean pairwise Jaccard overlap was 1.00 for MaleCNS and about 0.98 for FlyWire. A targeted attenuation of positive local antennal-lobe outputs reduced overlap, but substantial late activity remained in MaleCNS.

**Decision** — Keep replay as a regression test. Treat persistent post-odor firing as an unresolved model issue. Compare the [published BANC hypothesis](https://arxiv.org/abs/2610.33881) across graphs, with measured odor tuning, spontaneous activity and held-out stimuli. Do not tune a gain solely to make simulation cheaper.

## Following a trail is too easy a test

The pilot placed 32 workers near an existing sinusoidal odor ridge. Each sampled two points in front of its body and moved at 17.7 mm/s for six nominal seconds. Only the simulator could see the ridge equation. Workers did not communicate, create the trail or find food.

A ridge regression learned a linear readout of eight descending cells using 64 synthetic pairs of concentrations. Its teaching signal was normalized left–right contrast. It saw no trajectories. A separate set of 64 pairs checked static response. Success required at least 80% of samples within 4 mm of the ridge and 80% forward progress.

| Controller | MaleCNS successes | FlyWire successes |
|---|---:|---:|
| Local contrast directly | 32 / 32 | 32 / 32 |
| Sensory input disconnected | 0 / 32 | 0 / 32 |
| Uncalibrated DNa02 difference with fitted gain | 0 / 32 | 0 / 32 |
| Calibrated neural readout | 32 / 32 | 32 / 32 |
| Rewired graph, original readout | 0 / 32 | 0 / 32 |
| Rewired graph, refitted readout | 32 / 32 | 32 / 32 |

The null shuffles partners within sign and count classes. It preserves weighted sums and edge multiplicity before parallel edges merge. All ten refitted rewires per graph passed both courses with all 32 starts, including an unfamiliar ridge with 5% relative output noise.

**Interpretation** — Breaking a fitted decoder shows it depends on its inputs. An equally trained scrambled graph solving the same task shows the task does not establish special value for the recorded wiring. The fitted MaleCNS readout also used very large gains. Fixed absolute noise of just 0.000001 model units raised expected static error from 0.067 to 0.668.

Move next to cue loss, delayed choice, learned reversal and targeted lesions. Require equal training budgets and independent transfer tests.


## How collective paths should form

Use continuous positions in millimetres and angles in radians. A worker samples recent chemical history, follows or leaves a local gradient, responds to touch and can learn. A productive short route can gain more returning markers per minute. This is how distance can matter without being given to the brain.

### Chemical field

Start with a nonnegative surface field on a 1 mm grid. Deposit along the swept path, weighted by a normalized footprint. Use a mass per marking event and event probability `1 − exp(−rate × dt)`. If calibration gives marks per millimetre, use distance in place of time. This prevents a frame-rate change from doubling the trail.

`P_next = decay(P) + sum(new deposits)`

Implement exponential decay using half-life h with factor `2^(−dt/h)`. Compare no decay and 30-minute decay scenarios, then bracket the sensitivity. [Perna et al.](https://doi.org/10.1371/journal.pcbi.1002592) inferred fields from past traffic. The true deposit amount, receptor sensitivity and lifetime are confounded. Fix a signal unit before fitting. Separate persistent exploration and short-lived recruitment only if one field fails a held-out test.

Use zero diffusion for the first surface model. Walls block interpolation and deposition across compartments. For an optional spreading field, implement conservative no-flux boundary faces and substep until `D × dt / dx² ≤ 1/4` for a 2D explicit five-point stencil. Test grid sizes of 0.5, 1 and 2 mm. Treat airborne food odor as a separate field.

### Movement and controls

For the analytical baseline, yaw follows `(L − R) / (k + L + R)` with a finite gain, persistence and correlated turning noise. The neural worker receives L and R separately. Clamp acceleration and yaw, integrate swept body motion and resolve contacts locally. Allow pauses, reversals and trail loss. Measure natural straight-ahead bias at clean forks. Shortest-path solvers belong only in the offline scorer.

## How workers remember and return

**A symmetric stripe of pheromone has no arrow.** A worker on it cannot infer the nest direction from its intensity alone. A hidden lookup of the shortest route back would solve the central scientific problem outside the worker.

### Build orientation in stages

1. **First corridor.** Permit a turn at a food contact through the neural response to taste and crop filling. Test turning and heading persistence on a narrow unbranched path. Do not flip the heading by 180 degrees in code.
2. **Local compass.** Supply body rotation, optic flow and a noisy egocentric landmark or sky cue. The worker receives a bearing it could sense. Remove it in darkness. Test a localized EPG activity peak that follows cue rotation and moves with self-motion when the cue disappears.
3. **Home estimate.** Compare an explicit noisy displacement integrator as a baseline with a neural hypothesis. On the measured graph, accumulate movement-dependent activity in a candidate set of recurrent or slow cellular traces, convert the return goal to steering through the central complex and reset from local nest cues. Reject any implementation that reads the true nest offset.
4. **Experience.** Use familiar views and previously rewarded smells to supplement the home estimate. Test displacement away from the trail, rotated landmarks, misleading scent, rewarded-side reversal and novel layouts. Predict the search center and its uncertainty.

### Constrained learning

The primary graph contains **61,210** observed Kenyon-cell to mushroom-body-output-cell pairs. Give only a selected, anatomically supported subset private plastic changes. Maintain a decaying eligibility trace from presynaptic activity and postsynaptic context. Modulate bounded weight changes by compartment-specific reinforcement. Preserve the edge mask and tested sign constraints.

[Fly learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC4674068/) and [ant visual navigation](https://pubmed.ncbi.nlm.nih.gov/32707069/) motivate this experiment. They do not specify a complete appetitive learning law. Compare no learning, paired reinforcement, unpaired reinforcement and targeted plasticity removal. Require memory to survive a blank interval and remain private to the trained worker.

## Resources, labor and negative feedback

Treat allocation as three observables. **Who occupies the feeders, how workers spend time, and how much sugar reaches the nest** can give different answers.

### A conserved ledger

Keep volume and sugar amount in each crop and inventory. With volume in microlitres and concentration in mol/L, their product gives micromoles of sucrose. On accepted contact, debit the feeder and credit the crop once. Mixed loads retain total solute and volume. At unloading, debit the sender before crediting a recipient or store. Log consumption separately. For inexhaustible feeders, record refills as external inputs.

`initial + added = sources + crops + stored + consumed + lost`

Use integer accounting units or track rounding explicitly. Fail on negative balances, double transfers or unexplained mass. Limit intake by free capacity, contact time, available slots, remaining stock and neural feeding command. Reconcile simultaneous claims fairly with per-event random keys independent of iteration order.

### A local feedback loop

Loaded workers can return, mark and encounter nestmates. Compare fixed unloading time with local, capacity-limited exchange. When nearby receivers are full, slow unloading may reduce departures. This transfer hypothesis comes from [Camponotus work](https://doi.org/10.7554/eLife.31730). Test it separately from [Argentine ant feeding behavior](https://doi.org/10.1017/S0007485316000201). Never broadcast a hunger score to the colony.

Record scouting, trail use, feeding, loaded return, transfer and inactivity as observer classifications after the fact. Estimate worker-seconds per state, trip distributions, switching, inequality of workload, delivered sugar per worker-hour, recruitment latency, waste and queue length. Fixed roles would prejudge the answer.

**Perturbations** — Exhaust a source, alter its quality without moving it, add a more profitable route, remove markers, restrict access or vary receiver capacity. Compare time to switch, delivered sugar lost during adjustment, recovery and hysteresis. Add brood care or construction only after food flows balance and task-specific observations exist.

## Calibration from real ant observations

I processed untreated control data from two independent study designs. These measurements set plausible starting ranges. They are exploratory summaries using the filters below. They do not supply a fit to either the Y-maze or changing-feeder experiments.

### Movement

The [archived trajectories and metadata](https://doi.org/10.5281/zenodo.10894114) cover 46 control ants, four donor IDs and 184 recorded visits in the selected subset. One track was missing. Using 0.4-second windows, a 0.95 tracking-confidence threshold, approximate planar calibration, and exclusions for gaps, jumps and edge or feeder proximity retained 31,173 of 169,292 candidate windows.

| Statistic | Median across ants | Middle half |
|---|---:|---:|
| Within-ant median displacement speed | 17.68 mm/s | 15.03–21.04 |
| Absolute direction change during movement | 21.18° | 19.43–23.44° |
| Within-ant median drinking duration | 72.0 s | 60.13–81.25 |

For turns require at least 4 mm displacement in each adjacent window. Tightening confidence to 0.975 lowered the speed summary to 13.24 mm/s. Fit a distribution and repeat with alternative filters. The confidence filter changes which behavior is visible.

### Colony activity

A [different control dataset](https://doi.org/10.5281/zenodo.12073128) yielded nine colony fragments and 129,310 paired observations. Median combined feeder occupancy across fragment averages was 21.3 in minutes 10–20, 45.2 in minutes 50–60 and 3.7 in minutes 220–230. The median absolute manual comparison difference was one ant over 180 comparisons. Keep a sensitivity run excluding fragment F because of a recorded disturbance.

Hold out whole donor groups or fragments, keeping repeated visits together. The number of video windows is not the independent sample size. Use this time series to test rise and decline. Do not fit one universal clock for every apparatus.

## A ladder of behavioral tests

Fit only upstream mechanisms before moving to the next level. Preserve the original apparatus, sampling frequency and denominators. A model can reproduce a colony average for the wrong reason.

| Test | Perturbation and observation | Failure signal |
|---|---|---|
| Individual motion | Measure displacement and turning every 0.4 s, at edges and away from them. Compare [relative trail contrast](https://doi.org/10.1371/journal.pcbi.1002592) at different absolute strengths. | Instantaneous perfect turns, constant speed everywhere or no loss of a faint trail. |
| Mirrored fork | Compare 30° and 120° branches. [Garnier et al., pp. 1169–1171](https://doi.org/10.1007/s00265-009-0741-6) observed 126 versus 66 choices on uniformly premarked paper. Run the clean surface as an additional prediction. See the [Phase 2 correction](docs/phase2-protocol.md). | Side bias that survives reflection, or no geometric preference. |
| Double bridge | Test equal branches, unequal branches and introduction of a [late shortcut](https://doi.org/10.1007/BF00462870). Record trajectories and asymmetry across seeds. | One fixed side always wins or every worker finds a new shortcut immediately. |
| Recruitment | In a separate [100-worker marking study](https://doi.org/10.1016/j.anbehav.2012.09.036), time starts at first discovery. Score entry and exit of a 5 cm window. | A timer hard-codes early and late behavior. |
| Congestion | Vary bridge width, density and feeding slots separately. Compare [flux, speed and occupancy](https://doi.org/10.7554/eLife.48945). | A contact solver creates artificial gridlock or permits bodies to pass through each other. |
| Detour | Block a well-used route. Vary prior maze exposure and group size as in [Reid et al.](https://doi.org/10.1242/jeb.048173). | Route resets, remote knowledge of blockage, or no exploration after failure. |

In the marking study's first 20 minutes, nestbound U-turns were 57/177 on the rich arm and 15/92 on the poorer arm. Later they were 96/687 and 17/194. Count same-end exits consistently. Compare marking likelihood and the number of marks including non-markers. Gaster contacts are a proxy. The desired change must emerge without a stage switch in the controller.

## The large experiment to earn

[Latty et al. (2017)](https://doi.org/10.1242/jeb.144238) provide a demanding joint test of navigation, labor allocation and changing trail networks. About 1,000 ants per fragment had three hours to follow a moving advantage. Brood and queens were present. The first 50-worker model cannot be assumed to reproduce that colony state.

### Recreate the observation process

Use a circular arena 750 mm across with central nest access. Put three feeders 300 mm from the nest, separated by about 520 mm in the sparse condition or 100 mm in the cluster. Use 120° spacing for the sparse case. For the cluster, adjacent 100 mm chords are a working approximation pending geometry verification. Run sensitivity to that interpretation.

Randomly assign one 1 M feeder and two 0.5 M feeders. Change quality at 60 and 120 minutes so each location is rich once. Keep trails and private memories. Sample every 10 minutes and score each hour just before a change. The study used 15 clustered and 14 sparse fragments.

| Published pattern | Model observation |
|---|---|
| Rich share above one third each hour in both layouts | Feeding ants at rich source divided by total feeding at the three sources |
| Mean combined feeder counts 55.3, 39.4, 36.6 | Total occupancy, independent of relative share |
| Mean total trails 4.2, 2.4, 1.8 | Complete plus partial trails rooted at the nest |
| 1.3 versus 0.83 trails and 1.5 versus 0.9 routes | Rich versus lower quality, allowing routes through another feeder |

Composite 20 occupancy snapshots at 30-second intervals over each final ten minutes. Dilate the ant silhouettes by about 4 mm, find connected components and score branches blind to quality. Inspect original silhouettes for widths. A heatmap of the latent chemical field is a different observable.

The [Dryad record](https://doi.org/10.5061/dryad.t21kq) was located but its workbook required authenticated access here. The numbers above are published summaries. Defer raw-data confidence intervals and exact time-course fits until the workbook can be verified.


## Fit mechanisms before scaling

### Training order

1. **Calibrate the interface.** Establish sensory range, delay, saturation and adaptation. Test suppression and laterality with held-out stimuli. Fit a small regularized linear readout only to independently specified motor measurements or clearly labeled synthetic targets. Record its input neurons and coefficients.
2. **Fit dynamics.** Use type-shared gains and time constants. Constrain sign hypotheses and fit sparse responses, recovery and multiple interventions jointly. Use short windows and a CPU reference. Validate any approximate gradients numerically. A [fly visual-system model](https://doi.org/10.1038/s41586-024-07939-3) provides precedent for this strategy in a different circuit.
3. **Fit individual behavior.** Use a limited design of experiments over sensor reach, angular persistence, reaction delay and mark probability. Optimize robust distances to speed, turns, pauses and observed marking curves. Compare retained parameter sets, including degeneracies such as release amount versus sensitivity.
4. **Freeze before collective evaluation.** Reserve the 50-worker endpoint, delayed shortcut and changing-quality study for evaluation. Log every look at the holdout. After tuning on a failure, retire that test to development and obtain fresh validation.

### What would support an anatomical claim?

Compare identical observations and action bounds for a local analytical rule, a compact recurrent controller, the intact graph, frozen-readout rewires, equally retrained rewires and a no-feedback motor replay. Match rewires for degree, strength, sign and, in a stricter family, brain region. Include selective and size-matched random lesions.

Prespecify a small set of primary outcomes and a minimum meaningful difference. Require a reproducible advantage on unfamiliar scenarios and selective predicted changes after perturbations. If equally trained rewires do just as well, the simulator still uses real anatomy. Report the lack of evidence that this anatomy explains the success.

Use independent colony seeds as evaluation units, paired across interventions. Start with ten pilot seeds to estimate variation, then set the confirmatory sample size from precision and power. Bootstrap colonies or donor groups, never individual frames. Report failure probability, effect sizes and intervals as well as medians.

## Software components and reproducibility

| Component | Contract and acceptance check |
|---|---|
| Importer | Emit immutable ID arrays, exact integer CSR, cell metadata, release identifiers, checksums and data terms. Reject duplicate keys, overflow, unknown schemas, missing endpoints outside the declared selection and unexpected count changes. |
| Brain runtime | Accept only a typed sensory batch and private state. Return a bounded actuator batch, new state and optional probes. Support lesion masks, fixed graph permutations and a reference backend. |
| World engine | Own geometry, sensory sampling, body dynamics, collision resolution, local encounters, pheromone and accounting. Treat world truth as inaccessible to the controller. |
| Experiment runner | Load a versioned scenario, seed and intervention schedule. Run without the UI, pause, restore, fork a control run and export a complete manifest. |
| Observer and viewer | Derive roles and measures after execution. Show the recorded worker, its two sampled concentrations, selected cell activity, actions, crop and loaded path. Toggle inferred trails separately from the hidden simulated field. |

### Files per run

A manifest contains graph and layout hashes, git revision or source archive digest, parameter file hash, backend, hardware, precision, timestep, random keys, intervention schedule and output hashes. Keep paths relative and reject a checkpoint from a different graph or ordering.

Store event rows keyed by run, tick, worker and event ID, with typed details for transfers, contacts, decisions and intervention history. Frame records contain pose, speed, crop, action and optional sensory samples. Probe rows join original neuron IDs to activity at selected ticks. Persist checkpoints including both slow and fast state, pending delay queues, field decay times and learning traces.

**Release gates** — One silent input remains silent in the zero-baseline test. Duplicate columns and permuted workers agree. A resumed run matches uninterrupted execution under deterministic settings. Food and signal accounting reconcile. No agent can read an unobserved feeder switch. A tenfold change in viewer speed leaves simulation outputs unchanged.


## Implementation roadmap

These estimates assume one experienced simulation engineer working full-time, with periodic review by someone familiar with insect neurobiology. They describe engineering effort. Experimental work can fail and require redesign. Scheduled compute is additional.

| Stage | Effort | Deliverable and release gate |
|---|---:|---|
| 1. Data and runtime | 1–2 weeks | Clean rebuild of both graphs. Freeze manifests. Run isolation, replay and CPU/GPU parity tests in continuous integration. |
| 2. World and observers | 2–3 weeks | Fixed-step 2D world, resource ledger and explicit comparison controller. Match tracking summaries and clean-fork behavior within predeclared tolerances. |
| 3. One worker | 3–5 weeks | Stable sensory responses, selective interventions, heading retention, local feeding and return in unseen corridors. No hidden path or role controller. |
| 4. Recruitment | 2–4 weeks | Eight then 32 workers. Discover, mark, recruit, deliver and abandon depleted food. Pass equal-side, mirror, disconnected-input and blockage tests. |
| 5. First study | 2–3 weeks | Freeze the 50-worker study, then measure outcomes, resource balance, latency and variation across seeds. Publish failures along with successful runs. |
| 6. Scale decision | 2–4 weeks | Compare scientific value and cost at 128 and 1,000 workers. Run a short stress test before committing to a full switching study. |

Allow **10–17 engineer-weeks** through the first study, before additional validation and scale-up. A full multi-hour scientific campaign can take longer. The first useful deliverable is a single worker whose activity can be inspected and whose turning or feeding changes in the predicted direction after an intervention.

### Stop or redirect

If calibrated dynamics cannot handle a gap in odor, prioritize single-worker memory. If controls solve every test, retain the empirical graph but narrow biological claims. If compute is the only blocker, reduce the number of simultaneous replicates, speed up execution or accept slower simulated time. Changing the anatomy or clock silently would invalidate comparisons.

## First ten engineering days

| Days | Work and evidence to keep |
|---|---|
| 1–2 | Turn the importer and placement code into a graph package. Pin ID maps and versioned metadata. Run a clean build and reproduce exact counts and the v630 archived spike replay. |
| 3–4 | Port the tested rate backend to a C++ library with a Python binding. Make CPU, CUDA and small reference updates interchangeable. Add 1, 8, 32, 50 and padded tests. Record a trace on the target hardware. |
| 5–6 | Implement the world snapshot, collision bins, contact solver, swept deposition and local samples. Test mirrored arenas, no diffusion through walls, step-size convergence, index-order independence and field decay. |
| 7–8 | Add finite crop, measured intake and transfer bookkeeping. Implement a baseline corridor with two identical side conditions, plus a no-chemical control. Keep the comparison controller outside the neural path. |
| 9–10 | Connect a single real graph to local sensors and named outputs. Record raw and calibrated readouts, measured delays, cue loss, forced reversals and zero-input recovery. Save an inspectable replay and decide which mechanism fails first. |

### Definition of a useful build

One command from a clean environment should recreate the fixed trial and a provenance manifest. A second command should open an offline replay with worker trajectories, selected neural signals, local field samples, transfer history and a timeline of interventions. A reviewer must be able to trace a single turn or feeding action to the recorded input cells, activity and decoded command.

The accompanying **evidence guide** gives the study-by-study rationale, data credits, access limits and simulator references. The **experiment package** contains the actual audit, solver, benchmarks, controls and saved measurements. Neither is a production simulator. Start by reproducing the recorded results before extending the behavioral model.
