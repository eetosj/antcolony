"""Build the portable research report from Markdown and the measured JSON."""

import json
import math
import statistics
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from weasyprint import HTML

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "experiments" / "results"
md = MarkdownIt("commonmark", {"html": False}).enable("table")


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def render(text):
    return (
        md.render(text)
        .replace("<table>", '<div class="tablebox"><table>')
        .replace("</table>", "</table></div>")
    )


def picture(body, height, desc):
    return f'<div class="chart"><svg viewBox="0 0 720 {height}" width="720" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(desc)}">{body}</svg></div>'


def track():
    record = read("male-trail")["trail"]

    def coords(x, y):
        return 16 + (x - 72) * 6.37, 80 - y * 6.37

    def points(xy):
        return " ".join("{:.2f},{:.2f}".format(*coords(x, y)) for x, y in xy)

    path = points([(x / 5, 6 * math.sin(2 * math.pi * x / 500)) for x in range(365, 900)])
    parts = ['<g stroke="#2e4c4e" stroke-width="1">']
    for x in range(20, 720, 40):
        parts.append(f'<path d="M{x} 8v226"/>')
    for y in range(40, 240, 40):
        parts.append(f'<path d="M10 {y}h700"/>')
    parts.append("</g>")
    parts.append(
        f'<polyline points="{path}" stroke="#2c5e56" stroke-width="48" stroke-linecap="round" fill="none"/>'
    )
    for key, color, label, lx in [
        ("disconnected", "#ffa576", "Sensory input disconnected", 360),
        ("calibrated", "#99efba", "Calibrated neural readout", 20),
    ]:
        xy = record[key]["worker_0_xy_every_0.1s"]
        parts.append(
            f'<polyline points="{points(xy)}" fill="none" stroke="{color}" stroke-width="3.5"/>'
        )
        for x, y in xy[::10]:
            x, y = coords(x, y)
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="5.6" fill="{color}" stroke="#0f3032" stroke-width="1.8"/>'
            )
        parts.append(
            f'<line x1="{lx}" x2="{lx + 31}" y1="263" y2="263" stroke="{color}" stroke-width="4"/><text x="{lx + 43}" y="269" fill="#ecf4ef" font-size="17">{label}</text>'
        )
    return picture(
        "".join(parts),
        280,
        "Measured trajectory of worker zero over a synthetic ridge, with and without sensory input.",
    )


def cover():
    return f"""<section class="cover" id="start">
<div class="mark">Computational biology <b>13 Dec 2026</b></div>
<h1>A connectome<br>for every worker</h1>
<p class="deck">An implementation plan for high-performance colony simulation using real insect wiring, local sensing and decentralized resource allocation.</p>
{track()}
<p class="caption">One worker over six simulated seconds. The green band follows a synthetic scent trail. Dots mark one-second intervals. Both runs started together with the same movement noise.</p>
<div class="numbers">
<div><b>166,700</b><span>neuron slots per worker</span></div>
<div><b>25.58 M</b><span>directed pairs shared</span></div>
<div><b>50</b><span>workers in the first study</span></div>
</div></section>"""


def plot_ants():
    points = read("ants")["counts"]["bins"]

    def xy(i, q):
        return 57 + i * 625 / (len(points) - 1), 139 - points[i]["total"][q] * 1.57

    def line(q, flip=False):
        seq = range(len(points))
        if flip:
            seq = reversed(seq)
        return " ".join("{:.1f},{:.1f}".format(*xy(i, q)) for i in seq)

    parts = []
    for y in (0, 25, 50, 75):
        v = 139 - y * 1.57
        parts.append(
            f'<path d="M50 {v}H695" stroke="#bccfca"/><text x="12" y="{v + 5}" font-size="15" fill="#2c5550">{y}</text>'
        )
    parts.append(
        f'<polygon points="{line("p25")} {line("p75", True)}" fill="#c6e2d6" fill-opacity="0.84"/><polyline points="{line("median")}" stroke="#006a56" stroke-width="3" fill="none"/>'
    )
    for i, rec in enumerate(points):
        x, y = xy(i, "median")
        parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#006a56"/>')
        if i % 4 == 0 or i == len(points) - 1:
            parts.append(
                f'<text x="{x}" y="162" text-anchor="middle" fill="#244943" font-size="14">{rec["start_min"]}</text>'
            )
    return (
        picture(
            "".join(parts),
            172,
            "Median combined feeder occupancy across nine control fragments with interquartile band.",
        )
        + '<p class="caption">Feeding ants by start minute of each 10-minute bin. The line shows the median across fragments and the shaded area shows the middle half.</p>'
    )


def perf_bars():
    parts = []
    for i, (ident, title, color) in enumerate(
        [("male", "MaleCNS", "#05695a"), ("fafb", "FlyWire", "#b14c2b")]
    ):
        r = next(
            t for t in read(ident + "-closed-gpu") if t["layout"] == "parts" and t["width"] == 32
        )
        y = 12 + i * 37
        parts.append(f'<text x="0" y="{y + 17}" fill="#173636" font-size="16">{title}</text>')
        for k, opacity in [(2, 0.32), (0, 1)]:
            parts.append(
                f'<rect x="113" y="{y}" width="{r["p50_p90_p95_p99_ms"][k] * 47}" height="22" fill="{color}" opacity="{opacity}"/>'
            )
        parts.append(
            f'<text x="{123 + r["p50_p90_p95_p99_ms"][2] * 47}" y="{y + 17}" fill="#173636" font-size="15">{r["p50_p90_p95_p99_ms"][2]:.2f}</text>'
        )
    parts.append(
        '<path d="M583 2V82" stroke="#172f31" stroke-dasharray="4 3"/><text x="595" y="46" font-size="15" fill="#173636">10 ms budget</text>'
    )
    return (
        picture(
            "".join(parts),
            88,
            "Measured 32-worker latency in milliseconds compared to a ten millisecond target.",
        )
        + '<p class="caption">GPU latency at 32 workers with sensing and movement. The darker bar shows the median. The label marks the 95th percentile in milliseconds.</p>'
    )


def article_mark(i):
    return next(
        t
        for k, t in [
            (1, "Decision"),
            (2, "Technical strategy"),
            (8, "Benchmark and data"),
            (11, "Neural model"),
            (16, "Colony behavior"),
            (20, "Validation"),
            (23, "Delivery"),
        ][::-1]
        if i >= k
    )


def main():
    raw = (ROOT / "PLAN.md").read_text()
    chapters = raw.split("\n## ")[1:]
    body = [cover()]
    toc = [
        '<article class="toc"><div class="mark">Reader’s guide <b>Contents</b></div><h2>Where to start</h2>'
    ]
    nav = []
    prev = ""
    for i, section in enumerate(chapters, 1):
        title, content = section.split("\n", 1)
        title = escape(title)
        group = article_mark(i)
        if group != prev:
            toc.append("<h3>" + group + "</h3>")
            prev = group
        toc.append(f'<a href="#p{i}"><span>{title}</span><b>{i + 2}</b></a>')
        nav.append(f'<a href="#p{i}"><span>{i:02}</span>{title}</a>')
        size = "compact" if i in (2, 3, 5, 9, 10, 12, 15, 19, 20, 24) else ""
        extra = {1: perf_bars, 19: plot_ants}.get(i, lambda: "")()
        body.append(
            f'<article class="{size}" id="p{i}"><div class="mark">{group}<b>{i:02} / {len(chapters)}</b></div><h2>{title}</h2>{render(content)}{extra}</article>'
        )
        if i == 3:
            body.append((HERE / "calculator.html").read_text())
    toc.append("</article>")
    body.insert(1, "".join(toc))
    nav.append('<a href="#evidence"><span>+</span>Evidence and source credits</a>')
    evidence = (HERE / "evidence.md").read_text()
    body.append(
        f'<article id="evidence"><div class="mark">Appendix</div><h2>Evidence and source credits</h2>{render(evidence.split(chr(10), 1)[1])}</article>'
    )
    data = {}
    for d in ["male", "fafb"]:
        graph = read(d + "-audit")["all"]
        gpu = {
            r["workers"]: r["elapsed_s"] / 600
            for r in read(d + "-closed-gpu")
            if "workers" in r and r["layout"] == "parts"
        }
        cpu = {
            r["n"]: r["elapsed_s"] / 600 for r in read(d + "-closed-cpu") if r["width"] == r["n"]
        }
        gpu[50] = statistics.median(r["elapsed_s"] for r in read(d + "-mirror")[0]["trials"]) / 600
        gpu[1000] = read(d + "-population")[1]["elapsed_s"] / 120
        data[d] = {
            "gpu": gpu,
            "cpu": cpu,
            "csr": graph["csr_bytes_32bit"],
            "neurons": graph["neuron_slots"],
            "rows": [
                {k: t[k] for k in ["width", "method", "median_ms", "p90_ms"]}
                for t in read(d + "-closed-gpu")
                if t["layout"] == "parts"
            ],
        }
    script = (HERE / "report.js").read_text().replace("__MEASUREMENTS__", json.dumps(data))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A connectome for every worker</title><style>{(HERE / "style.css").read_text()}</style></head>
<body><div id="shell"><aside><details open><summary>Research plan</summary><a class="calc-link" href="#calculator">Runtime calculator</a><nav>{"".join(nav)}</nav></details></aside>
<main>{"".join(body)}</main></div><script>{script}</script></body></html>"""
    (ROOT / "Colony-plan.html").write_text(page)
    document = HTML(string=page, base_url=str(ROOT)).render()
    if len(document.pages) != len(chapters) + 2 or not all(
        f"p{i}" in document.pages[i + 1].anchors for i in range(1, len(chapters) + 1)
    ):
        raise ValueError(
            "Check print fonts and layout before publishing. The contents page needs one section per page."
        )
    document.write_pdf(ROOT / "Colony-plan.pdf")
    print(len(document.pages), "pages")
    for idx, pg in enumerate(document.pages, 1):
        ids = [k for k in pg.anchors if k.startswith("p")]
        print(idx, ids[:2], end="  ")
    print()


if __name__ == "__main__":
    main()
