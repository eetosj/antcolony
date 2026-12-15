"""Versioned fixed-step experiments. Scheduling and observing never choose movements."""

from __future__ import annotations

import collections
import json
import operator
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .compass import CIRCUITS, Compass
from .model import (
    EVENT,
    FRAME,
    KINDS,
    SCHEMA,
    WORLD_MODEL,
    World,
    fingerprint,
    json_bytes,
    read_checkpoint,
    write_checkpoint,
)
from .neural import CHANNELS, Neural

EVENT_NAMES = (*KINDS, "receptors", "motor", "circuit")
NEURAL = {"receptors", "motor", "circuit"}
OPERATIONS = {
    "stroke": {"start", "end", "mass"},
    "clear": set(),
    "rotate": {"worker", "radians"},
    "consume": {"volume"},
    "chemical": {"enabled"},
    "replace": {"source", "volume", "concentration"},
    "refill": {"source", "volume", "concentration"},
    "receptors": {"enabled"},
    "motor": {"enabled"},
    "circuit": {"enabled"},
}
SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"


def load_scenario(name):
    path = Path(name)
    if not path.is_file():
        path = SCENARIOS / (str(name) + ".json")
    return json.loads(path.read_text())


def positive(value):
    if isinstance(value, bool) or operator.index(value) < 1:
        raise ValueError("Expected a positive integer")
    return int(value)


def make_scenario(
    title,
    world,
    steps,
    *,
    description="",
    controller=None,
    interventions=(),
    stride=5,
    field_stride=20,
):
    spec = world.spec()
    return dict(
        schema=SCHEMA,
        title=title,
        description=description,
        world=spec,
        controller=controller or {"kind": "comparison"},
        steps=steps,
        stride=stride,
        field_stride=field_stride,
        interventions=list(interventions),
    )


def validate_schedule(schedule, steps, ids, feeders, controller):
    result = []
    for order, row in enumerate(schedule):
        action = dict(row)
        kind = action.pop("kind")
        tick = operator.index(action.pop("tick"))
        if tick < 0 or tick >= steps or kind not in OPERATIONS:
            raise ValueError("Unknown intervention or tick out of range")
        label = action.pop("label", kind)
        keys = set(action)
        if kind in NEURAL:
            keys.discard("channels")
            if controller is None:
                raise ValueError("Neural intervention requires neural controller")
            if kind == "circuit":
                if not isinstance(controller, Compass):
                    raise ValueError("Circuit interventions require the compass adapter")
                names = CIRCUITS
            elif kind == "receptors":
                names = CHANNELS
            else:
                names = controller.ports.labels[: controller.ports.nmotor]
            if "channels" in action:
                requested = action["channels"]
                if (
                    not isinstance(requested, list)
                    or not requested
                    or not set(requested) <= set(names)
                ):
                    raise ValueError("Unknown lesion channel")
        if keys != OPERATIONS[kind]:
            raise ValueError(f"Incorrect fields for {kind}")
        if "enabled" in keys and type(action["enabled"]) is not bool:
            raise ValueError("Switches must be booleans")
        if "source" in keys and action["source"] not in feeders:
            raise ValueError("Unknown source")
        if "worker" in keys and action["worker"] not in ids:
            raise ValueError("Unknown worker")
        if any(action.get(k, 0) < 0 for k in ("mass", "volume", "concentration")):
            raise ValueError("Negative quantity")
        result.append(dict(tick=tick, kind=kind, label=str(label), **action))
    return sorted(result, key=lambda r: r["tick"])


@dataclass
class Block:
    start: int
    stop: int
    frames: np.ndarray
    events: np.ndarray
    fields: list
    neural: dict
    timing: np.ndarray


class Experiment:
    def __init__(self, scenario, *, backend=None, threads=0):
        desc = json.loads(json_bytes(scenario))
        if desc.pop("schema") != SCHEMA:
            raise ValueError("Unsupported scenario schema")
        self.title = str(desc.pop("title"))
        self.description = str(desc.pop("description", ""))
        self.steps = positive(desc.pop("steps"))
        self.stride = positive(desc.pop("stride", 5))
        self.field_stride = positive(desc.pop("field_stride", self.stride))
        if self.stride > self.steps or self.steps >= 2**52:
            raise ValueError("Scenario duration or stride is out of bounds")
        spec = desc.pop("world")
        if spec.pop("model", WORLD_MODEL) != WORLD_MODEL:
            raise ValueError("Unknown world model")
        self.world = World(**spec)
        self.ids = tuple(w.id for w in self.world.workers)
        self.controller = desc.pop("controller")
        kind = self.controller.get("kind")
        self.neural = None
        if kind == "neural":
            options = dict(self.controller)
            options.pop("kind")
            graph = options.pop("graph")
            if set(options) - {"noise", "delay", "adapter"}:
                raise ValueError("Unknown neural parameters")
            adapter = options.pop("adapter", Neural.adapter)
            if adapter not in (Neural.adapter, Compass.adapter):
                raise ValueError("Unknown neural adapter")
            network = Compass if adapter == Compass.adapter else Neural
            self.neural = network(
                graph,
                self.ids,
                self.world.dt,
                backend=backend or "auto",
                threads=threads,
                seed=self.world.physics["seed"],
                **options,
            )
        elif kind != "comparison" or len(self.controller) != 1:
            raise ValueError("Expected comparison or neural controller")
        self.schedule = validate_schedule(
            desc.pop("interventions", []),
            self.steps,
            self.ids,
            [s.id for s in self.world.feeders],
            self.neural,
        )
        if desc:
            raise ValueError(f"Unknown scenario keys {list(desc)}")
        self._by_tick = collections.defaultdict(list)
        for event in self.schedule:
            self._by_tick[event["tick"]].append(event)
        self.spec = make_scenario(
            self.title,
            self.world,
            self.steps,
            description=self.description,
            controller=self.controller,
            interventions=self.schedule,
            stride=self.stride,
            field_stride=self.field_stride,
        )
        self.id = fingerprint(self.spec)

    @property
    def ticks(self):
        return self.world.ticks

    def _boundary(self, t, log):
        for event in self._by_tick.get(t, ()):
            kind = event["kind"]
            args = {k: v for k, v in event.items() if k not in ("label", "kind", "tick")}
            if kind in NEURAL:
                self.neural.intervene(kind, **args)
                row = np.zeros((1, len(EVENT)))
                row[0, :4] = [t, EVENT_NAMES.index(kind), -1, -1]
                log.append(row)
            else:
                log.append(self.world.intervene(kind, **args))

    def advance(self, steps, *, profile=False, fields=True):
        """Advance without skipping unsampled ticks. Start/stop are state boundaries."""
        start = self.ticks
        end = start + positive(steps)
        if end > self.steps:
            raise ValueError("Advance would exceed scenario duration")
        frames, logs, history = [], [], []
        neural_data = {"input": [], "activity": [], "preclamp": []}
        timings = np.empty((steps if profile else 0, 3), np.int64)
        w = self.world
        for t in range(start, end):
            if profile:
                before = time.perf_counter_ns()
            if t in self._by_tick:
                self._boundary(t, logs)
            sample = (t + 1) % self.stride == 0 or t + 1 == self.steps
            if self.neural is None:
                result = w.comparison(1, stride=int(sample))
                if profile:
                    middle = after = before
            else:
                observed = w.observe()
                if profile:
                    middle = time.perf_counter_ns()
                u, x, y, z = self.neural.advance(observed)
                if profile:
                    after = time.perf_counter_ns()
                result = w.step(u, sample=sample)
                if sample:
                    neural_data["input"].append(x)
                    neural_data["activity"].append(y)
                    neural_data["preclamp"].append(z)
            if sample:
                frames.append(result.frames[0])
            if len(result.events):
                logs.append(result.events)
            if fields and ((t + 1) % self.field_stride == 0 or t + 1 == self.steps or t == 0):
                history.append((t + 1, w.field().astype(np.float32)))
            if profile:
                timings[t - start] = (
                    middle - before,
                    after - middle,
                    time.perf_counter_ns() - after,
                )
        if w.ticks != end or (self.neural and self.neural.brain.ticks != end):
            raise RuntimeError("World and neural clocks diverged")
        return Block(
            start,
            end,
            np.stack(frames) if frames else np.empty((0, w.n, len(FRAME))),
            np.concatenate(logs) if logs else np.empty((0, len(EVENT))),
            history,
            {k: np.stack(v) for k, v in neural_data.items() if v},
            timings,
        )

    def metadata(self):
        if not self.neural:
            return dict(
                kind="comparison",
                backend="cpp",
                graph=None,
                precision="float64",
                policy="local analytical comparison",
                world_id=self.world.id,
            )
        n = self.neural
        return dict(
            kind="neural",
            backend=n.brain.info["backend"],
            runtime=n.brain.info,
            graph=n.graph.manifest,
            world_id=self.world.id,
            layout=n.graph.manifest["sha256"]["order"],
            precision="float32 neural state, float64 actuator decoding and world",
            ports=n.ports.manifest(),
            calibration=n.calibration,
            controller_id=n.identity,
            noise=n.noise,
            delay=n.delay,
        )

    def save(self, path):
        world = self.world.snapshot()
        arrays = {k: world.pop(k) for k in ("times", "mass")}
        controller = None
        if self.neural:
            controller, data = self.neural.snapshot()
            arrays.update(data)
        meta = dict(world=world, neural=controller, scenario=self.spec, scenario_id=self.id)
        write_checkpoint(path, meta, arrays)

    def load(self, path, *, fork=False):
        """Restore matching state. A fork may change only future interventions and sampling."""
        meta, arrays = read_checkpoint(path)
        if meta["scenario_id"] != fingerprint(meta["scenario"]):
            raise ValueError("Inconsistent scenario in checkpoint")
        saved = meta["world"]
        t = saved["tick"]
        if not 0 <= t <= self.steps or (not fork and meta["scenario_id"] != self.id):
            raise ValueError("Checkpoint scenario mismatch")
        if fork:

            def history(events):
                return [e for e in events if e["tick"] < t]

            if history(meta["scenario"]["interventions"]) != history(self.schedule):
                raise ValueError("Cannot change a past intervention")
        if saved["world_id"] != self.world.id or bool(self.neural) != (meta["neural"] is not None):
            raise ValueError("Checkpoint world or policy mismatch")
        if self.neural and (
            meta["neural"]["tick"] != t or meta["neural"]["identity"] != self.neural.identity
        ):
            raise ValueError("Checkpoint backend, graph, neural state or clock mismatch")
        state = {**saved, "times": arrays.pop("times"), "mass": arrays.pop("mass")}
        # Validate geometry, ordering and mass on a separate world before changing live state.
        spec = self.world.spec()
        spec.pop("model")
        candidate = World(**spec)
        candidate.restore(state)
        if self.neural:
            self.neural.restore(meta["neural"], arrays)
        self.world = candidate
