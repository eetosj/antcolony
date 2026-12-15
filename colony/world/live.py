"""Loopback viewer for one fixed-step experiment with a lossless archive.

The simulation thread publishes an immutable latest sample. Each socket is
served independently and the browser acknowledges before receiving another.
"""

from __future__ import annotations

import contextlib
import enum
import secrets
import shlex
import struct
import threading
import time
import webbrowser

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from .archive import record
from .runner import Block
from .viewer import encode, metadata, render_html

# Two sample times in ticks, requested wall rate (0 = unlimited), state, sample number.
HEADER = struct.Struct("<dddII")
SPEEDS = {"0.1": 0.1, "0.5": 0.5, "1": 1, "2": 2, "5": 5, "10": 10, "max": 0}


class State(enum.IntEnum):
    PAUSED = 0
    PLAYING = 1
    SAVING = 2
    COMPLETE = 3


def combine(parts):
    """Keep normal-sized Parquet row groups even when previewing every 50 ms."""
    if len(parts) == 1:
        return parts[0]
    return Block(
        parts[0].start,
        parts[-1].stop,
        np.concatenate([p.frames for p in parts]),
        np.concatenate([p.events for p in parts]),
        [sample for p in parts for sample in p.fields],
        {
            k: np.concatenate([p.neural[k] for p in parts if k in p.neural])
            for k in next((p.neural for p in parts if p.neural), {})
        },
        np.concatenate([p.timing for p in parts]),
    )


class Session:
    def __init__(self, *, speed="1", autoplay=False):
        self.lock = threading.Condition()
        self.speed = SPEEDS[speed]
        self.state = State.PLAYING if autoplay else State.PAUSED
        self.step = False
        self.advancing = False
        self.deadline = None
        self.waited = 0.0
        self.count = 0
        self.tick = 0
        self.plane_tick = 0
        self.plane = b""
        self.latest = None
        self.version = 0
        self.ready = threading.Event()
        self.closed = threading.Event()
        self.on_ready = None

    def begin(self, manifest, spec):
        if manifest["start"] or not manifest["fields_enabled"]:
            raise ValueError("Live viewing requires a new run with surface recording")
        self.end = manifest["stop"]
        self.dt = manifest["dt"]
        stride = spec["stride"]
        if self.end != spec["steps"] and self.end % stride:
            raise ValueError(f"Live --until must be a multiple of {stride} or the last tick")
        self.interval = stride * max(1, round(0.05 / self.dt / stride))
        self.meta = metadata(manifest, spec, self.end)
        self.meta.update(fieldTicks=[], interval=self.interval)

    def command(self, message):
        with self.lock:
            if self.state >= State.SAVING:
                return
            if message == "play":
                self.state = State.PLAYING
                self.step = False
            elif message in {"pause", "step"}:
                self.state = State.PAUSED
                self.step = message == "step"
            elif message.startswith("speed ") and message[6:] in SPEEDS:
                self.speed = SPEEDS[message[6:]]
            else:
                raise ValueError("Invalid live control")
            self.deadline = None
            self.version += 1
            self.lock.notify_all()

    def _pace(self, target):
        if not self.count:
            return
        start = time.monotonic()
        with self.lock:
            while True:
                if self.state == State.PAUSED:
                    if self.step:
                        self.step = False
                        break
                    self.lock.wait()
                    continue
                if not self.speed:
                    break
                now = time.monotonic()
                if self.deadline is None:
                    self.deadline = now
                due = self.deadline + (target - self.tick) * self.dt / self.speed
                if due <= now:
                    # Bound catch-up after an overload. No logical steps are discarded.
                    self.deadline = max(due, now - 0.05)
                    break
                self.lock.wait(due - now)
            self.advancing = True
        self.waited += time.monotonic() - start

    def advance(self, exp, stop, **options):
        parts = []
        while exp.ticks < stop:
            target = min(self.end, self.tick + self.interval)
            if exp.ticks == self.tick:
                self._pace(target)
            part = exp.advance(min(stop, target) - exp.ticks, **options)
            parts.append(part)
            if part.fields:
                self.plane_tick, field = part.fields[-1]
                self.plane = np.rint(-255 * np.expm1(-2.2 * field)).astype(np.uint8).tobytes()
            if exp.ticks == target:
                self._publish(part, exp.world.ledger(verify=False))
        return combine(parts)

    def _publish(self, part, ledger):
        # Keep each sample self-contained so a late joiner or a slow browser
        # can skip directly to it without replaying transactions.
        stock = np.asarray([ledger["stored"], *ledger["stocks"]], dtype="<f8")
        columns = [part.frames[-1, :, 2:]]
        columns.extend(
            part.neural[k][-1] for k in ("input", "activity", "preclamp") if k in part.neural
        )
        values = np.concatenate(columns, axis=1, dtype="<f4")
        payload = stock.tobytes() + values.tobytes() + self.plane
        with self.lock:
            self.tick = part.stop
            self.advancing = False
            self.count += 1
            self.latest = (self.tick, self.plane_tick, self.count, payload)
            if self.tick == self.end:
                self.state = State.SAVING
            self.version += 1
        if not self.ready.is_set():
            self.ready.set()
            if self.on_ready:
                self.on_ready()

    def stats(self):
        return dict(
            samples=self.count,
            interval_ticks=self.interval,
            pacing_and_pause_s=self.waited,
            wall_includes_pauses=True,
        )

    def complete(self):
        with self.lock:
            self.state = State.COMPLETE
            self.version += 1

    def packet(self, previous):
        with self.lock:
            if self.latest is None or self.version == previous:
                return previous, None
            # A pause takes effect at a sample boundary. Avoid announcing a
            # stopped clock while the last group of ticks is still executing.
            if self.state == State.PAUSED and (self.advancing or self.step):
                return previous, None
            tick, field, count, payload = self.latest
            version = self.version
            head = HEADER.pack(tick, field, self.speed, self.state, count)
        return version, head + payload

    def client(self, socket):
        version = -1
        acknowledged = True
        sent = 0.0
        try:
            while not self.closed.is_set():
                now = time.monotonic()
                if acknowledged and now - sent >= 1 / 60:
                    version, packet = self.packet(version)
                    if packet:
                        socket.send(packet)
                        acknowledged = False
                        sent = now
                try:
                    message = socket.recv(timeout=0.005 if self.state == State.PLAYING else 0.05)
                except TimeoutError:
                    continue
                if message == "next":
                    acknowledged = True
                elif isinstance(message, str):
                    self.command(message)
                else:
                    raise ValueError("Expected text command")
            socket.close(1000, "saved" if self.state == State.COMPLETE else "stopped")
        except ValueError:
            socket.close(1008, "Invalid command")
        except ConnectionClosed:
            pass


@contextlib.contextmanager
def local_server(session, folder, port=0):
    """Serve a single tokenized page, socket and completed replay on loopback."""
    if not 0 <= port <= 65535:
        raise ValueError("Choose a port from 0 to 65535")
    path = "/" + secrets.token_urlsafe(24) + "/"
    replay = None
    exporting = threading.Lock()

    def http(socket, request):
        nonlocal replay
        if request.headers.get_all("Host") != [host]:
            return socket.respond(403, "Invalid host")
        if request.path == path + "stream":
            if request.headers.get_all("Origin") != [origin]:
                return socket.respond(403, "Local viewer only")
            return None
        if request.path == path:
            if not session.ready.wait(3):
                return socket.respond(503, "Preparing simulation")
            page = render_html(session.meta, {}, websocket="ws://" + host)
        elif request.path == path + "replay" and session.state == State.COMPLETE:
            with exporting:
                if replay is None:
                    try:
                        replay = render_html(*encode(folder))
                    except ValueError as exc:
                        return socket.respond(422, str(exc))
            page = replay
        elif request.path == "/favicon.ico":
            return socket.respond(204, "")
        else:
            return socket.respond(404, "Unknown session")
        response = socket.respond(200, page)
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = "text/html; charset=utf-8"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    with serve(
        session.client,
        "127.0.0.1",
        port,
        process_request=http,
        compression=None,
        max_size=64,
        max_queue=4,
        close_timeout=1,
    ) as server:
        host = f"127.0.0.1:{server.socket.getsockname()[1]}"
        origin = "http://" + host
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield origin + path
        finally:
            session.closed.set()
    thread.join(timeout=2)


def launch(exp, folder, args):
    session = Session(speed=args.speed, autoplay=args.autoplay)
    try:
        with local_server(session, folder, args.port) as url:

            def announce():
                print(f"Live viewer at {url}", flush=True)
                if args.open:
                    webbrowser.open(url)

            session.on_ready = announce
            print(f"Recording to {folder} · finish the run to save it", flush=True)
            result = record(
                exp, folder, until=args.until, checkpoint_tick=args.checkpoint_tick, live=session
            )
            session.complete()
            print(f"Saved {result['run']} at {folder}", flush=True)
            print(f"python -m colony world replay {shlex.quote(str(folder))} --open", flush=True)
            if not args.exit_on_finish:
                print(
                    "Replay available in the viewer. Press Ctrl+C to close the server.", flush=True
                )
                session.closed.wait()
    except KeyboardInterrupt:
        if session.state != State.COMPLETE:
            raise SystemExit("Stopped before completion. No recording was published.") from None
