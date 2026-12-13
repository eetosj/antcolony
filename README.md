# A connectome for every worker

**Phase 1 is implemented.** The C++17 and CUDA engine runs complete, measured fly connectomes with a private neural state per worker. Use the [offline 50-worker replay](Colony-neural-replay.html) to inspect the first trial, change workers and compare the silent control. The [engine guide](engine/README.md) covers installation and the Python API. The [benchmark record](benchmarks/README.md) covers latency, scale and accuracy.

On the prepared workstation, run a new trial from this directory.

```bash
.venv/bin/python -m colony run --graph male --backend cuda --workers 50 --steps 128
```

The [original research report](Colony-plan.html) has a runtime calculator, evidence guide and primary research. The [27-page PDF](Colony-plan.pdf) contains the implementation plan and scientific tests. [Editable Markdown](PLAN.md) is the source of the plan. These documents describe the research prototypes before the native build.

## Decision

Use the adult MaleCNS v1.0 fly connectome in a headless C++17 and CUDA runtime. Use Python for imports, fitting and analysis, and TypeScript with WebGL2 for a separate replay viewer. Share a read-only graph across workers, each with its own neural and behavioral state. Use FlyWire to check transfer. Use Argentine ants for behavioral targets.

On the test GTX 1660 SUPER, 32 independent full-graph MaleCNS workers advanced through six seconds of a synthetic trail in 4.23 seconds. At 50 workers the standard paired full-precision path took about 7.4 seconds. The reduced-precision read cache kept full-precision private states and took 5.85 seconds. These are short local steering trials. They do not measure food exchange, collisions, learning or pheromone-based recruitment.

The code already imports real data, checks neural responses, advances worker states and measures local movement. The collective world and validation experiments are **planned**. No released whole-ant wiring diagram suitable for this build was verified. The biological limits and control results matter as much as the speed results.

## Find the evidence

- [Study guide, data rights and credit](docs/evidence.md) connects each biological mechanism with its source and transfer limits.
- [Laboratory guide](experiments/README.md) contains exact commands, dependencies, input groups and a results index. [Saved JSON](experiments/results/) needs no downloads.
- [Trail diagnostic](experiments/trail-design.md), [spiking replay](experiments/spike-design.md) and [precision checks](experiments/precision-design.md) describe design decisions, controls and experimental limits.

## Verify the package

From the project directory on a prepared system run `.venv/bin/python -m pytest -q experiments/tests`. The tests use small circuits and saved outputs. They work without a GPU. Refer to the laboratory guide for fresh installations. Large raw inputs and compiled graphs are local caches, excluded from portable distribution.

The report source is in `docs/`. To rebuild use Python 3.14 with Markdown-it-py 4.3.0 and WeasyPrint 70.0, system fonts Adwaita Sans and Noto Serif, and run `python docs/build.py` from the root. The HTML embeds all styles, script and summary data. Only opening external citations needs an internet connection.

For an optional offline UI test, install the Playwright Python package and its Chromium runtime, then run `python docs/check_browser.py`. The current workspace already has the browser under `.research/browsers`. Point the environment variable `PLAYWRIGHT_BROWSERS_PATH` there when using that copy.
