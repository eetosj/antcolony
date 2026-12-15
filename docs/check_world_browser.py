"""Exercise both offline renderers. Optionally compare the dashboard against a run archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def move(page, index):
    page.locator("#seek").evaluate("(e,i)=>{e.value=i; e.dispatchEvent(new Event('input'))}", index)


def check(pw, width, height, webgl, html, output, archive):
    args = (
        ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if webgl else ["--disable-webgl"]
    )
    browser = pw.chromium.launch(headless=True, args=args)
    page = browser.new_page(viewport={"width": width, "height": height})
    errors = []
    requests = []
    page.on("pageerror", lambda e: errors.append(str(e.stack)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on(
        "request", lambda req: requests.append(req.url) if not req.url.startswith("file:") else None
    )
    page.goto(html.resolve().as_uri())
    page.wait_for_selector("body[data-ready=true]", timeout=8000)
    assert ("WebGL 2" if webgl else "Canvas 2D") in page.locator("#renderer").inner_text()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    m = json.loads(page.locator("#record").text_content())
    assert page.locator("#title").inner_text() == m["title"]
    assert page.locator("#worker option").count() == len(m["world"]["workers"])
    assert int(page.locator("#seek").get_attribute("max")) == len(m["ticks"]) - 1
    assert page.locator("#readout").is_hidden()
    page.click("#about")
    assert m["run"] in page.locator("#info").inner_text()
    page.click("#close")
    page.click("#traffic")
    assert page.locator("#layerText").inner_text() == "Past traffic"
    page.click("#none")
    assert page.locator("#layerLegend").is_hidden()
    page.click("#field")
    page.click("#path")
    assert page.locator("#loadedLegend").is_hidden()
    page.click("#path")
    page.click("#in")
    assert page.locator("#fit").inner_text() == "2×"
    page.click("#fit")
    assert page.locator("#fit").inner_text() == "1×"
    page.click("#next")
    assert page.locator("#seek").input_value() == "1"
    page.click("#prev")
    assert page.locator("#seek").input_value() == "0"
    if m["ports"]:
        assert page.locator("#probe option").count() == len(m["ports"]["probes"])
        page.select_option("#probe", "1")
        assert m["ports"]["probes"][1]["id"] in page.locator("#probeId").inner_text()
        page.select_option("#probe", "2")
    is_population = len(m["world"]["workers"]) > 1
    has_compass = bool(m["ports"] and "wedge_basis" in m["ports"])
    assert page.locator("#compass").is_visible() == has_compass
    if has_compass:
        from colony.world.trace import trace

        for label, action in [
            ("First drink", "drink"),
            ("Peak turn", "turn"),
            ("First unload", "release"),
        ]:
            page.locator("#changes button").filter(has_text=label).click()
            tick = m["ticks"][int(page.locator("#seek").input_value())]
            if archive:
                item = trace(archive, tick, 0, action)
                assert item["run"] == m["run"] and abs(item["command"]) > 0.01
                phase = item["compass"]
                for display, key in [("compassPhase", "epg"), ("goalPhase", "fc2_drive")]:
                    angle = phase[key]["degrees"]
                    expected = f"{angle:.0f}°" if angle is not None else "Inactive"
                    assert page.locator("#" + display).inner_text() == expected
                if action == "turn":
                    assert phase["fc2_drive"]["degrees"] is not None
            page.locator('[data-tab="readout"]').click()
            page.select_option("#action", str(m["actions"].index(action)))
            assert page.locator("#terms>div").count() == len(m["coefficients"])
            assert page.locator("#drives>div").count() == len(m["ports"]["channels"])
            if archive:
                assert (
                    item["contributions"][0]["id"] in page.locator("#terms>div").first.inner_text()
                )
            page.locator('[data-tab="overview"]').click()
        page.locator('[data-tab="transfers"]').click()
        assert page.locator("#history button").count() >= 2
        page.locator('[data-tab="overview"]').click()
    elif is_population:
        page.select_option("#worker", "3")
        # At this sample the fourth worker is ingesting from the upper feeder.
        move(page, m["ticks"].index(275))
        if archive:
            from colony.world.trace import trace

            item = trace(archive, 275, 3, "drink")
            assert item["run"] == m["run"]
            assert (
                abs(
                    float(page.locator("#cropVal").inner_text())
                    - item["state_after_step"]["volume"]
                )
                < 5.1e-5
            )
            for index, k in enumerate(m["actions"]):
                v = float(page.locator("#actions output").nth(index).inner_text())
                assert abs(v - item["actuators"][k]) < 0.00051
            for side in "lr":
                v = float(page.locator("#" + side).inner_text().split()[1])
                assert abs(v - item["observations_before_step"]["trail_" + side]) < 0.00051
        page.locator('[data-tab="readout"]').click()
        page.select_option("#action", "2")
        assert page.locator("#terms>div").count() == len(m["coefficients"])
        assert "Drink" in page.locator("#decode").inner_text()
        if archive:
            assert item["contributions"][0]["id"] in page.locator("#terms>div").first.inner_text()
        page.locator('[data-tab="transfers"]').click()
        assert "Feeder 2" in page.locator("#history").inner_text()
        page.locator("#history button").first.click()
        page.locator('[data-tab="overview"]').click()
        page.select_option("#worker", "0")
    else:
        page.locator("#changes button").filter(has_text="External rotation").click()
        assert m["ticks"][int(page.locator("#seek").input_value())] == 605
        page.locator("#changes button").filter(has_text="Silence every input").click()
        page.locator('[data-tab="readout"]').click()
        assert page.locator("#drives>div").count() == 9
        assert all(
            float(v) == 0 for v in page.locator("#drives div span:last-child").all_text_contents()
        )
        page.locator('[data-tab="overview"]').click()
    key = len(m["ticks"]) // 3

    # Compare sampled readouts at the very same frame before and after each playback rate.
    def sample():
        move(page, key)
        return page.locator("#overview, #resources, #clock").all_inner_texts()

    before = sample()
    for speed in ("1", "10"):
        page.select_option("#speed", speed)
        page.click("#play")
        page.wait_for_function("i=>+document.getElementById('seek').value>i", arg=key, timeout=4000)
        if page.locator("#play").get_attribute("aria-label") == "Pause":
            page.click("#play")
        assert sample() == before
    move(page, len(m["ticks"]) - 1)
    if (is_population or has_compass) and archive:
        manifest = json.loads((archive / "manifest.json").read_text())
        balances = [manifest["ledger"]["stored"], *manifest["ledger"]["stocks"]]
        for j, (volume, sugar) in enumerate(balances):
            actual = page.locator("#resources output").nth(j).inner_text()
            assert actual == f"{volume:.3f} µL · {sugar:.3f} µmol", (actual, volume, sugar)
    if has_compass:
        page.locator("#changes button").filter(has_text="Peak turn").click()
    else:
        move(page, len(m["ticks"]) // 6)
    page.select_option("#speed", "1")
    if output:
        output.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=output / (html.stem + f"-{width}.png"), full_page=True)
    assert not errors, errors
    assert not requests, requests
    print(f"OK {width} {html.name} {'WebGL' if webgl else '2D'}", flush=True)
    browser.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, help="Recorded two-feeder run")
    cli.add_argument("--return-archive", type=Path, help="Recorded single-worker return")
    cli.add_argument("--screenshots", type=Path)
    opt = cli.parse_args()
    with sync_playwright() as pw:
        for name, sizes in [
            (
                "world",
                [(1440, 1000, True), (1024, 768, False), (390, 844, True), (320, 820, False)],
            ),
            ("corridor", [(1350, 930, True), (768, 1024, False)]),
            (
                "return",
                [(1440, 1000, True), (1024, 768, False), (390, 844, True), (320, 820, False)],
            ),
        ]:
            for w, h, gl in sizes:
                check(
                    pw,
                    w,
                    h,
                    gl,
                    Path("Colony-" + name + "-replay.html"),
                    opt.screenshots,
                    opt.return_archive if name == "return" else opt.archive,
                )
