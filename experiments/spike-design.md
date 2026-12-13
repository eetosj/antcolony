# Conditional spike replay

This test was specified after inspecting the graph, reference file schemas, aggregate spike counts, neuron IDs and published parameters, and before simulating those files. We already know that the 21 stimulated channels averaged 98.98 Hz in one example and about 197 Hz in the other, and that mean MN9 activity was about 67 and 93 Hz. The current repository default for stimulation is 150 Hz. Use archived input spikes and never assume the default generated the archived files.

## Question

Can an inexpensive, event-based implementation predict the timing of the **remaining** spikes of a published computer model when given only its wiring, fixed equations and the times of the 21 designated sugar afferents? Conditional replay gives the original model's sensory output to a different engine. It does not test whether an insect would produce these spikes or which sensory spikes a walking worker would generate.

## Protocol

- Use the Shiu and Spiller example notebook's stimulus set and MN9 ID, the v630 cell table, signed connectivity, and both one-second examples from [this revision](https://github.com/philshiu/Drosophila_brain_model/tree/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960). Compare all 30 trials per file. Do not mix v783 identifiers into the replay.
- Force only the indicated sensory spikes. From rest, predict all other spikes by analytic leaky integrate-and-fire evolution, checking thresholds on the 0.1 ms grid. Use the repository time constants, reset and refractory rule, strict threshold, delay and synaptic increment. No fitting. Compare equality of exact (trial, cell, tick) tuples excluding stimuli, count errors and MN9 response. Report the first mismatch if present. Inspect differences before attributing them to rounding.
- To test the solver independently, simulate small, randomized signed circuits with a direct fixed-step NumPy implementation, including mixed simultaneous events, delayed feedback and repeated inputs.
- Time the CPU computation separately from file I/O and compilation. Collect edge visits and cell activity to explain workload. An unusually sparse sensory-evoked replay is not a benchmark for continuously active brains. Test scaling under richer input before selecting the runtime.
- Use the bundled v783 separately to check version changes in cell selections and signs. Any transfer to MaleCNS is exploratory and requires remapping and independent validation. No exact equivalence across versions is expected.

## Transfer and workload exploration

For a distinct exploratory test, map MaleCNS consensus transmitters as in the rate stress test. For FAFB use Shiu and Spiller's signed v783 table only if the absolute connectivity matches the audited counts exactly after ID remapping. Check differences from signing the top label. Use current annotations for populations and confirm MN9 identity against the published example or matched type. These are new stimulation sets. Never fill a missing ID by numeric proximity.

Start at rest, clamp only the chosen group to independent Bernoulli trains on the 0.1 ms grid. Test sugar (LB3c), water (LB3a), proposed bitter (LB1a to LB1d), combinations, single-glomerulus DM1, left/right broad olfactory drive, direct PFL3 and mixed sensory workloads. Select modest and strong artificial drive levels to probe availability and computational load. Uniform stimulation across heterogeneous receptors is an engineering stress test. Broad drive may activate incompatible circuits simultaneously. Opposite sides use the same ordinal pseudorandom sequences. Combined groups retain the same first-channel sugar stimuli as the sugar-only trials.

Report MN9, descending and leg pool activity where present, total firing, timing, edge visits and per-unit-time costs. Use five repeated trials for single modalities and three shorter trials for broad drive. Include silent conditions. A positive motor signal is a reason to run more discriminative experiments. Zero observable responses or overactivation are valuable. Do not select signs or omit adverse conditions to improve an apparent success rate. If the spiking transfer fails, keep it apart from software parity on the original archive.

## Exploratory gain sweep

The full-duration MaleCNS pilot already showed extensive spiking during sugar and bitter drive before this follow-up was planned. The stronger sugar drive increased total activity without a corresponding increase in median pooled MN9 counts. Inspect how sensitive that conclusion is to per-contact efficacy and whether a transient stimulus produces a long tail.

Freeze the contact graph. Apply 100 ms of independent spike trains followed by 300 ms of silence. Compare 100 and 200 Hz LB3c, 200 Hz LB1a–d, LB3a and DM1, paired sugar and bitter, and 20 Hz unilateral broad odor. Use three seeds disjoint from the initial test. Scale the signed single-contact increment by the same seven factors for all pathways and both graphs, 0.35, 0.42, 0.50, 0.595, 0.707, 0.84 and 1. Record readout counts in the first 200 ms, total activity, activity in the last 100 ms and CPU cost. Treat high late activity as something to investigate. This simple test cannot distinguish a stable attractor from model instability or a maintained stimulus memory. These work points are engineering hypotheses, not physiological estimates. Do not select a winning value and report the same trials as validation.

## Circuit sensitivity after the pulse experiment

In both reconstructions DM1 stimulation produced late spikes even at the lowest global gain. A BANC preprint by [Minnick et al.](https://arxiv.org/html/2610.33881v1) suggests the cholinergic local neuron to projection neuron loop in the antennal lobe. Check the transfer of that proposal, holding the rest of the graph fixed. Repeat the 100 ms pulse and 300 ms gap on DM1 and VA2 with three more stimulus seeds. Compare native, 15% effective weight and deletion of the ALLN to ALPN connections with cholinergic presynaptic labels. Include a broader exploratory control where *all* positive-signed ALLN outputs onto ALPN are scaled to 15%, because transmitter identity is uncertain. Also test reducing positive ALLN outputs onto both ALLN and ALPN to the same level. Keep all other contacts and parameters. This last test locates a potential source of re-excitation. It is not a physiological estimate.

For each condition, measure the fraction of Kenyon cells spiking during the first 200 ms, the Jaccard overlap across stimulus identities, spikes at 300–400 ms, and motor responses. Stimulation is bilateral and identical within a glomerular class in nominal rate, with independently drawn spike times. Record changes in synaptic mass and class membership. Matching one study's number in a different graph is neither expected nor a sufficient test of transfer.
