"""Optional browser regression check. Run from the project root after docs/build.py."""

from pathlib import Path

from playwright.sync_api import sync_playwright

base = Path.cwd()
uri = (base / "Colony-plan.html").as_uri()
out = base / ".research" / "review"
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--disable-gpu"])
    for w, h in [(1350, 930), (390, 834), (768, 1024), (320, 820)]:
        page = browser.new_page(viewport={"width": w, "height": h})
        errors = []
        page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
        page.on(
            "console", lambda m, errors=errors: errors.append(m.text) if m.type == "error" else None
        )
        page.goto(uri)
        assert page.locator("main article[id]").count() == 26
        page.wait_for_timeout(100)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
        assert page.locator("#single").inner_text() == "1.31 h"
        if w < 981:
            page.locator("summary").click()
        page.locator(".calc-link").click()
        page.wait_for_timeout(90)
        page.screenshot(path=out / ("calc-" + str(w) + ".png"))
        page.locator('[data-preset="50,100,60,27"]').click()
        assert page.locator("#total").inner_text() == "35.29 h", page.locator("#total").inner_text()
        page.locator('[data-preset="1000,100,180,1"]').click()
        assert page.locator("#total").inner_text() == "65.59 h"
        assert "54.68 h" in page.locator("#motion").inner_text()
        page.locator("#dataset").select_option("fafb")
        assert page.locator("#single").inner_text() == "38.26 h"
        page.locator("#hz").fill("0")
        assert page.locator("#single").inner_text() == "—"
        page.locator("#hz").fill("50")
        assert page.locator("#single").inner_text() == "19.13 h"
        page.locator("#stat").select_option("p90_ms")
        assert page.locator("#single").inner_text() == "19.43 h"
        page.locator('[data-preset="32,100,10,1"]').click()
        for ds in ("male", "fafb"):
            page.locator("#dataset").select_option(ds)
            for width in (8, 32, 50, 64, 128, 1000, 1024):
                page.locator("#workers").select_option(str(width))
                assert "NaN" not in page.locator("output").inner_text()
                assert "undefined" not in page.locator("output").inner_text()
        print(w, page.locator("#single").inner_text(), page.locator("#speed").inner_text(), errors)
        assert not errors
        assert page.evaluate(
            """[...document.querySelectorAll('a[href^="#"]')].every(e=>!!document.querySelector(e.hash))"""
        )
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=out / ("top-" + str(w) + ".png"))
        page.close()
    browser.close()
