"""Export one held-out condition to a normal world scenario for inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from colony.graphs import ROOT
from colony.protocols import write_json
from colony.world.compass import ADAPTER
from colony.world.runner import make_scenario
from experiments.compass_scenarios import STEPS, trial
from experiments.compass_validation import CONDITIONS, N

SCREEN = ROOT / "compass-results" / "screen-1"


def scenario(index, condition):
    if not 0 <= index < N or condition not in CONDITIONS:
        raise ValueError("Invalid trial index or intervention")
    base = json.loads((SCREEN / "frozen.json").read_text())["seed"] + 2000
    world, changes, _ = trial(base + index, index)
    result = json.loads((SCREEN / (condition + ".json")).read_text())["trials"][index]
    if world.id != result["world"] or result["worker"] != world.workers[0].id:
        raise ValueError("Arena no longer matches the held-out trial")
    if condition != "intact":
        changes.append(
            dict(
                tick=0,
                kind="circuit" if condition == "travel" else "receptors",
                enabled=False,
                channels=[condition],
                label=f"Disable {condition}",
            )
        )
    return make_scenario(
        f"Corridor {index} · {condition}",
        world,
        STEPS,
        description="A single-worker rerun of one held-out condition. Timing and floating-point reduction order can differ from batched evaluation.",
        controller=dict(kind="neural", graph="male", adapter=ADAPTER),
        interventions=changes,
        stride=5,
        field_stride=100,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=int, choices=range(N))
    cli.add_argument("--condition", choices=CONDITIONS, default="intact")
    cli.add_argument("--out", type=Path, required=True)
    opt = cli.parse_args()
    if opt.out.exists():
        cli.error("Use a new scenario path")
    write_json(opt.out, scenario(opt.index, opt.condition))
