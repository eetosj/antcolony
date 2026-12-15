"""Paired headless and live recording benchmark on one CUDA workstation.

Requires the Playwright Python package and Chromium. Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from colony.protocols import write_json
from colony.world.archive import inspect, verify

# Count display intervals containing at least one actual WebGL worker draw.
# Do not credit duplicate redraws within one refresh, or empty animation callbacks.
MONITOR = """
const prototype = WebGL2RenderingContext.prototype
const draw = prototype.drawArraysInstanced
let changed=false
prototype.drawArraysInstanced=function(...args){
    changed=true
    return draw.apply(this,args)
}
window.paints=[]
function sample(now) {
    if (changed && document.body?.dataset.state === 'Running') paints.push(now)
    changed=false
    requestAnimationFrame(sample)
}
requestAnimationFrame(sample)
"""


def measure(path):
    m, _ = inspect(path)
    ns = np.load(path / "timing_ns.npy", allow_pickle=False).sum(axis=1)
    perf = m["performance"]
    return dict(
        run=m["run"],
        steps=m["stop"],
        workers=len(m["initial"]),
        on_time=int((ns <= 10_000_000).sum()),
        p95_ms=float(np.percentile(ns, 95) / 1e6),
        max_ms=float(ns.max() / 1e6),
        gpu=m["provenance"]["gpu"],
        wall_s=perf["wall_s"],
        wall_rate=perf["wall_rate"],
        pacing_and_pause_s=perf.get("live", {}).get("pacing_and_pause_s", 0),
    )


def compare(root, scenario, ticks):
    command = [sys.executable, "-m", "colony", "world"]
    flags = [scenario, "--backend", "cuda", "--until", str(ticks), "--output"]
    paths = [root / name for name in ("headless", "unlimited", "paced")]
    subprocess.run([*command, "run", *flags, paths[0]], check=True)
    results = {"scenario": scenario, "headless": measure(paths[0])}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=["--enable-gpu", "--use-angle=gl"])
        results["chromium"] = browser.version
        for path, speed in zip(paths[1:], ("max", "1"), strict=True):
            proc = subprocess.Popen(
                [*command, "live", *flags, path, "--speed", speed],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                proc.stdout.readline()
                url = proc.stdout.readline().strip().removeprefix("Live viewer at ")
                page = browser.new_page(viewport={"width": 1360, "height": 940})
                page.add_init_script(MONITOR)
                page.goto(url)
                page.wait_for_selector("body[data-state=Paused][data-ready=true]")
                renderer = page.evaluate("""() => {
                    const gl=document.getElementById('ants').getContext('webgl2')
                    return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)
                }""")
                page.click("#play")
                page.wait_for_selector("body[data-state=Saved]", timeout=30000 + ticks * 40)
                stamps = page.evaluate("window.paints")
                page.close()
            finally:
                proc.terminate()
                proc.wait(timeout=10)
            r = measure(path)
            if len(stamps) < 2:
                raise RuntimeError("Too few WebGL frames. Increase --ticks.")
            r.update(
                renderer=renderer,
                frames=len(stamps),
                drawn_fps=1000 * (len(stamps) - 1) / (stamps[-1] - stamps[0]),
                p95_frame_gap_ms=float(np.percentile(np.diff(stamps), 95)),
                # Includes all simulation, delivery and recording work except
                # deliberate waiting by the simulation thread.
                unpaced_rate=0.01 * ticks / (r["wall_s"] - r["pacing_and_pause_s"]),
            )
            results[path.name] = r
        browser.close()
    for path in paths[1:]:
        if verify(path) != results["headless"]["run"]:
            raise ValueError("Mismatched paired run")
    results["verified"] = True
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--scenario", choices=["arena", "performance", "return"], default="performance"
    )
    cli.add_argument("--ticks", type=int, default=1500)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = compare(Path(tmp), args.scenario, args.ticks)
        print(json.dumps(report, indent=2))
        write_json(args.out, report)
