# A connectome for every worker

**Phase 2 adds the physical world and observers.** Open the [eight-worker replay](Colony-world-replay.html) or the [one-worker corridor replay](Colony-corridor-replay.html) in a browser. Download the HTML first if your code host shows its source. Both files work offline. Select a worker, press Space to play, then use Readout to inspect an action or Transfers to follow the food.

The [world guide](docs/world.md) covers setup, experiments, controls and saved data. The [plan audit](docs/phase2-audit.md) distinguishes the passing analytical comparison from the neural navigation problem. Each neural worker runs a complete fly connectome with its own activity. The neural workers still struggle to follow a marked branch reliably.

On the prepared workstation, create a new trial and open a replay from this directory. Use a fresh output directory for each run.

```bash
.venv/bin/python -m colony world run arena --output .colony/my-trial
.venv/bin/python -m colony world replay .colony/my-trial --open
```

Phase 1 introduced the [offline 50-worker neural pulse replay](Colony-neural-replay.html), [engine guide](engine/README.md) and [benchmark record](benchmarks/README.md).

The [original research report](Colony-plan.html) and [27-page PDF](Colony-plan.pdf) preserve the earlier proposal. The [current plan](PLAN.md) and [evaluation protocol](docs/phase2-protocol.md) correct one research detail. Garnier and colleagues uniformly premarked the fork surface. The clean fork is an additional model prediction.

## Decision

Use the adult MaleCNS v1.0 fly connectome in a headless C++17 and CUDA runtime. Use Python for imports, fitting and analysis, and TypeScript with WebGL2 for a separate replay viewer. Share a read-only graph across workers, each with its own neural and behavioral state. Use FlyWire to check transfer. Use Argentine ants for behavioral targets.

On the test GTX 1660 SUPER, the [32-worker crowded start](world-results/performance/male-32-clustered.json) ran 600 simulated seconds at 100 Hz in 377.2 wall seconds. The full loop included sensing, FP32 neural updates, collisions, deposits, transfers and asynchronous recording. The 95th percentile step took 6.58 ms. [Starting spread out](world-results/performance/male-32-spread.json) took 374.5 wall seconds. These are engineering measurements. Recruitment and allocation studies remain later stages.

No released whole-ant wiring diagram suitable for this build was verified. Fly connectivity is measured. The receptor mapping, motor readout, rate dynamics, body and environmental parameters are modeling choices.

## Find the evidence

- [Study guide, data rights and credit](docs/evidence.md) connects each biological mechanism with its source and transfer limits.
- [Laboratory guide](experiments/README.md) contains exact commands, dependencies, input groups and a results index. [Saved JSON](experiments/results/) needs no downloads.
- [Trail diagnostic](experiments/trail-design.md), [spiking replay](experiments/spike-design.md) and [precision checks](experiments/precision-design.md) describe design decisions, controls and experimental limits.

## Verify the package

From the project directory on a prepared system run `.venv/bin/python -m pytest -q tests experiments/tests`. The CPU fixtures work without a GPU. Tests requiring prepared graphs or a GPU skip when unavailable. Large raw inputs and compiled graphs are local caches, excluded from portable distribution.

The report source is in `docs/`. To rebuild use Python 3.14 with Markdown-it-py 4.3.0 and WeasyPrint 70.0, system fonts Adwaita Sans and Noto Serif, and run `python docs/build.py` from the root. The HTML embeds all styles, script and summary data. Only opening external citations needs an internet connection.

For an optional offline UI test, install the Playwright Python package and its Chromium runtime, then run `python docs/check_browser.py`. The current workspace already has the browser under `.research/browsers`. Point the environment variable `PLAYWRIGHT_BROWSERS_PATH` there when using that copy.
