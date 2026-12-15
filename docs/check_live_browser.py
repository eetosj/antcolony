"""Launch a real local run and exercise the live controls from two Chromium tabs."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from colony.world.archive import inspect, verify
from colony.world.trace import trace


def tick(page):
    return int(page.locator("#frameLabel").inner_text()[5:].replace(",", ""))


def wait_state(page, expected):
    page.wait_for_selector(f'body[data-ready=true][data-state="{expected}"]', timeout=20000)


def check(pw, scenario, out, *, webgl, screenshots=None):
    target = dict(arena=2500, fork=900, **{"return": 750})[scenario]
    args = [
        sys.executable,
        "-m",
        "colony",
        "world",
        "live",
        scenario,
        "--until",
        str(target),
        "--output",
        str(out),
        "--checkpoint-tick",
        "111",
    ]
    flags = (
        ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if webgl else ["--disable-webgl"]
    )
    browser = pw.chromium.launch(headless=True, args=flags)
    process = subprocess.Popen(args, stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout is not None
        first = process.stdout.readline()
        url = process.stdout.readline().strip().removeprefix("Live viewer at ")
        assert url.startswith("http://127.0.0.1:"), (first, url)
        errors = []

        def connect(width):
            p = browser.new_page(viewport={"width": width, "height": 940})
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            p.goto(url)
            wait_state(p, "Paused")
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            return p

        page = connect(1360)
        mobile = connect(320)
        assert tick(page) == tick(mobile) == 5
        assert ("WebGL 2" if webgl else "Canvas 2D") in page.locator("#renderer").inner_text()
        assert page.locator("#compass").is_visible() == (scenario == "return")
        assert page.locator("#neuronPanel").is_visible() == (scenario != "fork")
        assert not page.locator("#seek").is_visible()
        page.click("#next")
        expect(mobile.locator("#frameLabel")).to_have_text("Tick 10")
        expect(page.locator("#frameLabel")).to_have_text("Tick 10")
        assert tick(page) == 10
        if scenario == "arena":
            page.select_option("#worker", "3")
            assert mobile.locator("#worker").input_value() == "0"
        page.click("#in")
        board = page.locator("#ants").bounding_box()
        x, y = board["x"] + board["width"] / 2, board["y"] + board["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 75, y + 34, steps=4)
        page.mouse.up()
        assert page.locator("#follow").get_attribute("aria-pressed") == "false"
        page.click("#follow")
        assert page.locator("#follow").get_attribute("aria-pressed") == "true"
        page.click("#fit")
        page.click("#traffic")
        page.click("#field")
        page.click("#play")
        wait_state(mobile, "Running")
        page.evaluate("""() => {
            window.framesSeen=[];
            const sample = t => {framesSeen.push(t); if(framesSeen.length<180)requestAnimationFrame(sample)}
            requestAnimationFrame(sample)
        }""")
        page.wait_for_timeout(1450)
        mobile.click("#play")
        wait_state(page, "Paused")
        page.wait_for_timeout(120)
        paused = tick(page)
        assert paused == tick(mobile) and 10 < paused < target
        stamps = page.evaluate("window.framesSeen")
        hz = (len(stamps) - 1) * 1000 / (stamps[-1] - stamps[0])
        if screenshots:
            page.screenshot(path=screenshots / f"{scenario}-desktop.png", full_page=True)
        if scenario != "fork":
            crop = float(page.locator("#cropVal").inner_text())
            page.click('[data-tab="readout"]')
            assert page.locator("#terms>div").count() > 0
            page.click('[data-tab="overview"]')
        mobile.reload()
        wait_state(mobile, "Paused")
        assert tick(mobile) == tick(page) == paused
        page.select_option("#speed", "max")
        expect(mobile.locator("#speed")).to_have_value("max")
        page.click("#play")
        wait_state(mobile, "Saved")
        wait_state(page, "Saved")
        assert tick(mobile) == tick(page) == target
        assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if screenshots:
            mobile.screenshot(path=screenshots / f"{scenario}-mobile.png", full_page=True)
        with page.expect_popup() as popup:
            page.click("#replayLink")
        replay = popup.value
        replay.wait_for_selector("body[data-ready=true]")
        assert replay.locator("#seek").is_visible()
        assert not replay.locator("#liveState").is_visible()
        m, _ = inspect(out)
        assert json.loads(replay.locator("#record").text_content())["run"] == m["run"]
        assert not errors, errors
        if scenario != "fork":
            worker = 3 if scenario == "arena" else 0
            actual = trace(out, paused, worker)["state_after_step"]["volume"]
            assert abs(crop - actual) < 0.00006
        print(
            f"OK {scenario} · {target} ticks · {hz:.1f} Chromium animation callbacks/s", flush=True
        )
    finally:
        browser.close()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        process.wait(timeout=10)
    assert process.returncode == 0
    assert verify(out) == m["run"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--neural", action="store_true", help="Also test the prepared MaleCNS graph")
    cli.add_argument("--screenshots", type=Path)
    opt = cli.parse_args()
    if opt.screenshots:
        opt.screenshots.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        for name in ["fork", "arena", "return"] if opt.neural else ["fork"]:
            check(pw, name, Path(tmp) / name, webgl=name != "fork", screenshots=opt.screenshots)
