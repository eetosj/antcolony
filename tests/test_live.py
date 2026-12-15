"""Live controls may change the wall clock, never the scientific record."""

import base64
import gzip
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.sync.client import connect

from colony.graphs import GRAPH_DIR
from colony.world.archive import record, verify
from colony.world.live import HEADER, Session, State, local_server
from colony.world.runner import Experiment, load_scenario
from colony.world.viewer import encode


def trial(steps=137, stride=5, name="fork"):
    # Keep one initial stroke. End off the sampling grid to exercise the final tick.
    spec = load_scenario(name)
    spec["steps"] = steps
    spec["stride"] = stride
    spec["interventions"] = [s for s in spec["interventions"] if s["tick"] < steps]
    return spec


def client(url, origin=None):
    return connect(
        url.replace("http://", "ws://") + "stream",
        origin=origin or url.rsplit("/", 2)[0],
        proxy=None,
        open_timeout=3,
        close_timeout=1,
    )


def receive(socket, predicate):
    for _ in range(50):
        frame = socket.recv(timeout=3)
        head = HEADER.unpack_from(frame)
        if predicate(*head):
            return head
        socket.send("next")
    pytest.fail("No matching snapshot")


def test_two_tabs_pacing_backpressure_and_late_join(tmp_path):
    session = Session()
    out = tmp_path / "live"
    spec = trial()
    with local_server(session, out) as url, ThreadPoolExecutor(1) as pool:
        task = pool.submit(
            record, Experiment(spec), out, live=session, chunk=19, checkpoint_tick=37
        )
        try:
            assert session.ready.wait(5)
            with urlopen(url, timeout=3) as response:
                html = response.read()
                assert b'data-live="true"' in html and b"connect-src ws://127.0.0.1:" in html
            with client(url) as slow, client(url) as control:
                assert HEADER.unpack_from(slow.recv(3)) == (5, 1, 1, State.PAUSED, 1)
                assert HEADER.unpack_from(control.recv(3))[0] == 5
                control.send("step")
                control.send("next")
                assert receive(control, lambda t, *_: t == 10)[3] == State.PAUSED
                control.send("speed 0.5")
                control.send("play")
                control.send("next")
                receive(
                    control,
                    lambda t, _, speed, status, _n: (
                        speed == 0.5 and status == State.PLAYING and t >= 15
                    ),
                )
                control.send("pause")
                control.send("next")
                stopped = receive(control, lambda t, f, s, status, n: status == State.PAUSED)
                assert 15 <= stopped[0] < spec["steps"]
                # Disconnect mid-run. Other clients can still take control.
                control.close()
                with client(url) as new:
                    assert HEADER.unpack_from(new.recv(3)) == stopped
                    new.send("speed max")
                    new.send("play")
                    manifest = task.result(timeout=5)
                    session.complete()
                # No acknowledgements throughout the trial. A single request gets
                # the completed frame, without having to drain a queue of old poses.
                slow.send("next")
                head = HEADER.unpack_from(slow.recv(3))
                assert head == (137, 137, 0, State.COMPLETE, 28)
            with urlopen(url + "replay", timeout=5) as response:
                body = response.read()
                assert b"<body data-live" not in body and b'id="data-frames"' in body
        finally:
            session.command("speed max")
            session.command("play")
    assert manifest["performance"]["live"]["samples"] == 28
    assert manifest["checkpoint_tick"] == 37
    assert verify(out) == manifest["run"]


def test_local_access_and_control_validation(tmp_path):
    session = Session(autoplay=True, speed="max")
    out = tmp_path / "test"
    with local_server(session, out) as url:
        with pytest.raises(InvalidStatus) as error:
            client(url, "https://outside.invalid")
        assert error.value.response.status_code == 403
        for address in (url + "replay", url + "manifest.json", url.rsplit("/", 2)[0] + "/"):
            with pytest.raises(HTTPError) as response:
                urlopen(address, timeout=3)
            assert response.value.code == 404
        with client(url) as tab:
            tab.send("speed -1")
            with pytest.raises(ConnectionClosedError) as closed:
                tab.recv(timeout=3)
            assert closed.value.rcvd.code == 1008
        assert session.state == State.PLAYING and session.speed == 0
    with pytest.raises(ValueError, match="multiple"):
        record(Experiment(trial()), out, until=23, live=session)
    assert not out.exists()


class Capture(Session):
    def __init__(self):
        super().__init__(autoplay=True, speed="max")
        self.packets = []

    def _publish(self, part, ledger):
        super()._publish(part, ledger)
        self.packets.append(self.packet(-1)[1])


@pytest.mark.parametrize("name,stride,chunk", [("fork", 1, 3), ("fork", 7, 20), ("return", 5, 11)])
def test_binary_snapshots_match_archive(tmp_path, name, stride, chunk):
    if name == "return" and not (GRAPH_DIR / "male" / "manifest.json").exists():
        pytest.skip("Prepare the MaleCNS graph for neural snapshot parity")
    session = Capture()
    path = tmp_path / name
    spec = trial(steps=47, stride=stride, name=name)
    m = record(Experiment(spec), path, live=session, chunk=chunk, checkpoint_tick=17)
    assert verify(path) == m["run"]
    meta, blobs = encode(path)

    def data(name, dtype):
        return np.frombuffer(gzip.decompress(base64.b64decode(blobs[name])), dtype=dtype)

    n = len(spec["world"]["workers"])
    frames = data("frames", "<f4").reshape(len(meta["ticks"]), n, -1)
    grids = data("field", "u1").reshape(len(meta["fieldTicks"]), -1)
    offset = HEADER.size + 16 * (1 + len(spec["world"]["feeders"]))
    for index, packet in enumerate(session.packets):
        t, f, speed, state, number = HEADER.unpack_from(packet)
        assert speed == 0 and number == index + 1
        assert state == (State.SAVING if t == spec["steps"] else State.PLAYING)
        assert t == min(spec["steps"], session.interval * number)
        expected = frames[meta["ticks"].index(t)]
        assert packet[offset : offset + expected.nbytes] == expected.tobytes()
        assert packet[offset + expected.nbytes :] == grids[meta["fieldTicks"].index(f)].tobytes()
    ledger = m["ledger"]
    assert (
        session.packets[-1][HEADER.size : offset]
        == np.array([ledger["stored"], *ledger["stocks"]], dtype="<f8").tobytes()
    )
