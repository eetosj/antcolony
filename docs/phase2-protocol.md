# Phase 2 evaluation protocol

Frozen on 14 December 2026 before running the new comparison controller. This is a software acceptance test on published, already inspected aggregate data. The held-out simulations test generalization across random seeds and donor groups. They cannot establish that an ant brain uses the same mechanism.

## Physical contract

Time runs at a fixed 0.01 s per tick, with positions in millimetres and angles in radians. A worker sees a local observation and its own private history. Its actuator request is bounded. Positions, stocks, wall maps, source labels, remote quality switches and route choices stay outside the controller. Sense the same snapshot for all workers. Integrate and resolve motion, food and signals with stable worker IDs and keyed random draws. No newly made mark or transfer may affect another decision on that tick.

Check order invariance, lateral reflection, wall occlusion, nonnegative signal and food accounting, rejected invalid states, finite food, slot contention, mixtures, capacity, consumption, refills, unloading, local contact, barriers, fast movement and exact deterministic resume. Compare 0.5, 1 and 2 mm cells, persistent and 1,800 s half-life signals, and half steps. Test both direct concentration and a path-inferred display. The default field has zero diffusion. Check conservation and absence of leakage with optional diffusion enabled. Tolerate at most 1e-8 relative mass discrepancy with an absolute floor of 1e-9 in recorded units. Test a smooth prescribed path for 2 s at 0.02, 0.01 and 0.005 s. Endpoint error at 0.01 s must be below 0.3 mm against the fine path and no worse than the coarse path, allowing 1e-8 mm numerical slack. Resolution comparisons measure integrated trail mass, centroid and sensing separately.

## Tracking targets

Use the [Galante et al. control data](https://doi.org/10.5281/zenodo.10894114) and the existing Phase 1 tracker. Keep visits together. Donors 2 and 16 are development data. Donors 9 and 34 are reserved for a final descriptive comparison. All four contributed to the previously published project aggregates. The development fit may use the known overall targets. Do not select parameters using the reserved donor summaries. Report stricter and looser tracking confidence sensitivity.

Use 0.4 s nonoverlapping displacement windows, exclude windows within 5 mm of the edges or 10 mm of the reward, require two adjacent displacements of at least 4 mm for the unsigned turn and keep per-worker medians. Match the 297 × 210 mm sheet and a 30 Hz observation clock by time interpolation. Simulated poses have no confidence cut. In separate drinking trials, start with an empty crop at a stocked source, allow demand-limited feeding and measure actual intake duration. Use independent worker rate variation. These are conditional movement and drinking tests. Discovery, travel to food and choice are separate outcomes.

For the final screen use 46 independent simulated identities and four visits each. Report windows retained, speed, unsigned turning, drinking duration, quartiles and tails. Require the median across worker medians to fall within the observed middle half for all three quantities.

| Statistic | Lower | Observed median | Upper |
|---|---:|---:|---:|
| Speed in mm/s | 15.03121 | 17.68091 | 21.03841 |
| Unsigned turn in degrees | 19.43282 | 21.18403 | 23.44336 |
| Drinking duration in seconds | 60.125 | 72 | 81.25 |

Require a nonzero interquartile range across workers for each measure and at least 40 workers with valid observations for every outcome. Show unrestricted motion, drinking and edge statistics separately. Tail and donor differences remain diagnostics even when the central screen passes.

## Junctions and chemical controls

**Correction to the original plan.** [Garnier et al. 2009, pp. 1169–1171](https://doi.org/10.1007/s00265-009-0741-6) used uniformly premarked paper, including at the asymmetric fork. The reported initial preference is 126 of 192 choices for the 30° turn over the 120° turn. A clean fork is an additional model prediction. Fresh marks and directional cues are disabled in both comparisons.

Simulate independent approaches along a 5 mm wide gallery, with an observer-only decision zone, no target coordinate, no branch policy and mirrored placement. Use 1,000 trials per surface and geometry, equally divided between reflections. Include 30°/120°, symmetric 30° and symmetric 60° forks. Randomize approach offset and orientation, balance initially fed and unfed workers, allow reversals, report all failures and score only the first exit after entry into the decision zone. An upstream exit or timeout counts as a failure. The gallery width and decision zone are apparatus approximations. This is an aggregate behavioral screen.

- Require at least 90% scored trials, with at least 85% scored in either reflection.
- Uniformly marked and clean asymmetric forks must each have a shallow-turn fraction within 0.08 of 126/192. The absolute difference between reflected shallow-turn fractions must be at most 0.10.
- Require pooled physical left shares between 0.42 and 0.58 for symmetric forks. Use Wilson intervals for the simulated binomial summaries and keep mirror counts separate.
- Run a separate equal-quality corridor with reflected left and right marking and a matched no-chemical control. Show paired trajectories and branch counts. Without pheromone the analytical choices should not depend on which side would have been marked. Check normalized contrast over multiple strengths, including trail loss. This control is distinct from the Phase 5 food study.

## Separation and replication

Use seeds below 1,000,000 for development. Freeze the final parameters and code digest before using evaluation seed 2,410,001 for tracking and 2,420,001 for forks, with disjoint streams by trial. Reserve 2,430,001 for corridor controls. If a failed gate leads to retuning, retain the first results and advance every seed by 100,000 for the next screen. Report every evaluation. Bootstrap independent identities rather than windows. Do not tune against endpoints of the later recruitment and food-choice studies.

The comparison controller is an explicitly labeled analytical baseline. Exercise the real connectome on a separate local closed-loop trial. Store the observation, neural activity, actuator, bounded pose change and resource transactions. A calibrated engineering readout alone cannot establish biological navigation. Record time spent, speed distributions and failures independently of the visualization. Use the existing 32-worker performance budget as an additional measurement. Report any missed target, including the 10 ms p95 budget, separately from the behavioral gates.

