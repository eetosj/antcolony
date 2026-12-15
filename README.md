# A connectome for every worker

**Phase 4A adds a [live viewer](docs/live.md).** Watch eight workers in the same arena, click an ant to inspect its neural activity and follow food into the nest. The browser controls simulation speed and the recorder saves the experiment for offline replay.

On a [prepared workstation](docs/world.md#run-it-yourself), run the following command and press Space in the browser. Existing installations need the new `websockets` dependency from `requirements.txt`.

```bash
.venv/bin/python -m colony world live arena --open
```

Use `return` for one worker with a neural compass, `performance` for 32 workers or `fork` for a quick CPU demonstration without any graph downloads. The eight-worker arena starts with experimental trails and loads. Autonomous discovery and recruitment remain open.

**[Watch an ant return with food](Colony-return-replay.html)**. Download the HTML file and open it in a browser. The replay works offline. Press Space to play or select **Peak turn while drinking**. Compare the green heading signal with the orange goal signal, then jump to **First unload** to see food enter the nest.

Phase 3 adds a neural compass and a private memory of travel. In [32 unseen, premarked corridors](docs/phase3.md), single workers delivered at least half a crop in 32 trials with memory and 17 with memory disabled. All 15 failures were in open-ended corridors. The worker runs a full fly connectome with engineered sensory inputs, memory and readout. Collective recruitment remains a later experiment.

To record a new trip on the prepared workstation, use a fresh output directory. See the [setup instructions](docs/world.md#run-it-yourself) for a new installation and the [Phase 3 guide](docs/phase3.md) for action traces, controls and timings.

```bash
.venv/bin/python -m colony world run return --output .colony/first-return --checkpoint-tick 3600
.venv/bin/python -m colony world replay .colony/first-return --open
```

Phase 2 introduced the [physical world](docs/world.md), [eight-worker replay](Colony-world-replay.html), [sensory intervention replay](Colony-corridor-replay.html) and [baseline audit](docs/phase2-audit.md). The earlier scenarios retain their original controllers. Phase 1 introduced the [50-worker neural pulse replay](Colony-neural-replay.html), [engine guide](engine/README.md) and [benchmark record](benchmarks/README.md).

The [original research report](Colony-plan.html) and [27-page PDF](Colony-plan.pdf) preserve the earlier proposal. The [current plan](PLAN.md) and [evaluation protocol](docs/phase2-protocol.md) correct one research detail. Garnier and colleagues uniformly premarked the fork surface. The clean fork is an additional model prediction.

## Decision

Use the adult MaleCNS v1.0 fly connectome in a headless C++17 and CUDA runtime. Use Python for imports, fitting and analysis, and TypeScript with WebGL2 for a separate replay viewer. Share a read-only graph across workers, each with its own neural and behavioral state. Use FlyWire to check transfer. Use Argentine ants for behavioral targets.

On the test GTX 1660 SUPER, the [Phase 3 return](compass-results/return/manifest.json) ran 120 simulated seconds at 100 Hz in 15.17 wall seconds including background recording. Two of 12,000 steps exceeded 10 ms. With the earlier Phase 2 controller, the [32-worker crowded start](world-results/performance/male-32-clustered.json) ran 600 simulated seconds in 377.2 wall seconds. The full loop included sensing, FP32 neural updates, collisions, deposits, transfers and asynchronous recording. The 95th percentile step took 6.58 ms. [Starting spread out](world-results/performance/male-32-spread.json) took 374.5 wall seconds.

No released whole-ant wiring diagram suitable for this build was verified. Fly connectivity is measured. The receptor mapping, motor readout, rate dynamics, body and environmental parameters are modeling choices.

## Find the evidence

- [Study guide, data rights and credit](docs/evidence.md) connects each biological mechanism with its source and transfer limits.
- [Laboratory guide](experiments/README.md) contains exact commands, dependencies, input groups and a results index. [Saved JSON](experiments/results/) needs no downloads.
- [Trail diagnostic](experiments/trail-design.md), [spiking replay](experiments/spike-design.md) and [precision checks](experiments/precision-design.md) describe design decisions, controls and experimental limits.

## Verify the package

From the project directory on a prepared system run `.venv/bin/python -m pytest -q tests experiments/tests`. The CPU fixtures work without a GPU. Tests requiring prepared graphs or a GPU skip when unavailable. Large raw inputs and compiled graphs are local caches, excluded from portable distribution.

The report source is in `docs/`. To rebuild use Python 3.14 with Markdown-it-py 4.3.0 and WeasyPrint 70.0, system fonts Adwaita Sans and Noto Serif, and run `python docs/build.py` from the root. The HTML embeds all styles, script and summary data. Only opening external citations needs an internet connection.

For an optional offline UI test, install the Playwright Python package and its Chromium runtime, then run `python docs/check_browser.py`. The current workspace already has the browser under `.research/browsers`. Point the environment variable `PLAYWRIGHT_BROWSERS_PATH` there when using that copy.
