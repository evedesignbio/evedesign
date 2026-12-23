"""Failure paths of evedesign.remote: partial writes, lost sessions, timeouts, locks, validation."""

import io
import json
import os
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("msgpack")

from evedesign.remote import codec, open_built, open_model, protocol, session  # noqa: E402
from evedesign.remote import api, build, cli, launchers, provenance, transport, worker  # noqa: E402
from evedesign.remote.config import Infra, Target  # noqa: E402
from evedesign.remote.protocol import SessionLost  # noqa: E402
from evedesign.remote.transport import DevicePool, StdioTransport, Transport  # noqa: E402
from evedesign.system import Protein, System  # noqa: E402

from .test_local import LOCAL, InProcessTransport, _modal, local  # noqa: E402, F401

MW = {"class": "evedesign.restraints.physicochemical:MolecularWeightRestraint",
      "args": {"lower_bound": 1, "upper_bound": 2}}
GIBBS = {"class": "evedesign.samplers.gibbs:GibbsSampler", "args": {"num_sweeps": 1, "seed": 1},
         "models": {"scorers": [MW]}}


def _command(**kwargs) -> Target:
    return Target(name="p", launcher="command", command=(sys.executable, "-m", "evedesign.remote.worker"), **kwargs)


def _system(sequence="MKTAYIAKQR"):
    return System([Protein(rep=sequence, id="A")])


def _gone(pid: int, within: float = 5) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except FileNotFoundError:
            return True
        time.sleep(0.05)
    return False


# --- framing and transport ---------------------------------------------------------

def test_partial_writes_are_completed():
    class Trickle(io.BytesIO):
        def write(self, data):
            return super().write(bytes(data[:7]))

    stream = Trickle()
    protocol.write_frame(stream, {"blob": b"x" * 1000})
    stream.seek(0)
    assert protocol.read_frame(stream) == {"blob": b"x" * 1000}


def test_a_stream_that_takes_nothing_does_not_hang():
    with pytest.raises(BrokenPipeError):
        protocol.write_all(types.SimpleNamespace(write=lambda data: 0, flush=lambda: None), b"x")


class Scripted(Transport):
    def __init__(self, reply):
        super().__init__("scripted")
        self.reply, self.kills = reply, []

    def _send(self, data):
        pass

    def _receive(self):
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply

    def _terminate(self, kill=False):
        self.kills.append(kill)


@pytest.mark.parametrize("reply", [EOFError("gone"), protocol.FrameTooLarge("big"),
                                   {"id": 99, "type": "result", "value": None}])
def test_a_lost_session_stops_the_worker_once(reply):
    t = Scripted(reply)
    with pytest.raises(SessionLost):
        t.request("ping")
    t.close()
    t.close()
    assert t.kills == [True]
    with pytest.raises(SessionLost, match="already closed"):
        t.request("ping")


@pytest.mark.skipif(not os.path.exists("/proc"), reason="needs /proc")
def test_an_oversize_reply_leaves_no_worker_behind(monkeypatch):
    m = open_built(_command(), MW, _system())
    pid = m._transport._proc.pid
    with monkeypatch.context() as patch:
        patch.setattr(protocol, "MAX_FRAME", 200)
        with pytest.raises(SessionLost):
            m.fetch_serialized()
    m.close()
    assert _gone(pid)


def test_sending_is_covered_by_the_timeout():
    t = StdioTransport([sys.executable, "-c", "import time; time.sleep(60)"], "deaf")
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        t.request("call", timeout=1, blob=b"x" * (4 << 20))
    assert time.monotonic() - started < 10 and t._proc.wait(timeout=5) != 0


@pytest.mark.skipif(not os.path.exists("/proc"), reason="needs /proc")
def test_killing_a_wrapper_kills_what_it_started(tmp_path):
    pid_file = tmp_path / "pid"
    child = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    t = StdioTransport(["sh", "-c", f'"{sys.executable}" -c "{child}"; true'], "wrapper")
    deadline = time.monotonic() + 10
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    t._terminate(kill=True)
    assert _gone(int(pid_file.read_text()))


def test_a_worker_that_will_not_exit_is_killed_like_after_a_timeout(monkeypatch):
    ran = []
    t = StdioTransport([sys.executable, "-c", "pass"], "stuck", kill_argv=["stop-container"])
    t._proc.wait()
    waits = iter([subprocess.TimeoutExpired("x", 30), 0])

    def wait(timeout=None):
        outcome = next(waits)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(t._proc, "wait", wait)
    monkeypatch.setattr(transport.subprocess, "run", lambda argv, **kwargs: ran.append(argv))
    t._terminate()
    assert ran == [["stop-container"]] and next(waits, "both waits used") == "both waits used"


def test_close_waits_for_a_ping_and_the_ping_thread_ends():
    class Slow(Scripted):
        def _receive(self):
            return {"id": self.sent, "type": "result", "value": None}

        def _send(self, data):
            self.sent = codec.loads(data[4:])["id"]

    t = Slow(None)
    t._lock.acquire()  # as the ping thread does while it pings
    threading.Timer(0.3, t._lock.release).start()
    t.close()
    assert t.kills == [False]

    before = threading.active_count()
    t = Slow(None)
    t.keep_alive(300)
    t.close()
    deadline = time.monotonic() + 2
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.02)
    assert threading.active_count() == before


def test_an_interrupted_close_still_stops_the_worker():
    t = Scripted(KeyboardInterrupt())
    t.keep_alive(300)
    with pytest.raises(KeyboardInterrupt):
        t.close()
    assert t.kills == [True] and t._closed and t._stopped.is_set() and not t._lock.locked()


def test_an_interrupt_while_waiting_for_the_exit_kills_the_process(monkeypatch):
    t = StdioTransport([sys.executable, "-c", "import time; time.sleep(60)"], "slow")

    def interrupted(timeout=None):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(t._proc, "wait", interrupted)
        with pytest.raises(KeyboardInterrupt):
            t._terminate()
    assert t._proc.wait(timeout=5) != 0


# --- worker ------------------------------------------------------------------------

def test_the_lease_is_renewed_before_the_worker_counts_as_idle(monkeypatch):
    busy_at_touch = []
    monkeypatch.setattr(worker.Session, "touch", lambda self: busy_at_touch.append(getattr(self, "busy", False)))
    request = protocol.encode({"id": 1, "type": "call", "method": "close", "kwargs": {}})
    worker.serve(io.BytesIO(request), io.BytesIO())
    assert busy_at_touch[-1] is True


def test_an_expired_worker_exits_even_if_the_container_cannot_be_ended(monkeypatch):
    codes = []
    monkeypatch.setenv(protocol.END_CONTAINER, "1")

    def refuse(pid, sig):
        raise PermissionError("not yours")

    monkeypatch.setattr(os, "kill", refuse)
    monkeypatch.setattr(os, "_exit", codes.append)
    worker._expire(1)
    assert codes == [0]


def test_a_raised_frame_limit_reaches_the_worker(monkeypatch):
    monkeypatch.delenv("EVEDESIGN_REMOTE_MAX_FRAME_MB", raising=False)
    monkeypatch.setattr(protocol, "MAX_FRAME", 1)
    worker.Session().op_limits(5 << 20)
    assert protocol.MAX_FRAME == 5 << 20
    monkeypatch.setenv("EVEDESIGN_REMOTE_MAX_FRAME_MB", "1")  # the worker's own setting wins
    worker.Session().op_limits(9 << 20)
    assert protocol.MAX_FRAME == 5 << 20


def test_a_build_is_recorded_with_its_build_args(local):
    with open_model(LOCAL, MW) as m:
        m.build(_system())
        assert m.provenance["models"][-1]["build_args"] == {}


def test_a_stored_sampler_is_refused_for_another_system(local):
    with open_built(LOCAL, GIBBS, _system()) as sampler:
        blob = sampler.fetch_serialized()[-1]
    with open_built(LOCAL, {"serialized": blob}, _system()) as same:
        assert same.system == _system()
    with pytest.raises(protocol.RemoteError, match="does not agree"):
        open_built(LOCAL, {"serialized": blob}, _system("GGGGGGGGGGGG"))


# --- codec -------------------------------------------------------------------------

@pytest.mark.parametrize("value", [np.str_(""), np.bytes_(b"")])
def test_empty_numpy_strings_cross(value):
    back = codec.loads(codec.dumps(value))
    assert type(back) is type(value) and back == value


def test_structured_arrays_holding_objects_are_refused_on_the_sending_side():
    array = np.array([(1, "a")], dtype=[("i", "i4"), ("o", "O")])
    for value in (array, array[0]):
        with pytest.raises(codec.CodecError, match="object fields"):
            codec.dumps(value)


# --- config, locks and launchers ---------------------------------------------------

@pytest.mark.parametrize("values", [
    {"image": "i", "mounts": "/w:/m:ro"}, {"launcher": "command", "command": "python -m x"},
    {"image": "i", "mounts": ["/w:/m:ro,Z"]}, {"image": "i", "mounts": ["/w:/m:r0"]},
    {"image": "i", "mounts": ["/w"]}, {"image": "i", "env": {"X": 1}}, {"image": "i", "env": "X=1"},
    {"image": "i", "cpus": -1}, {"image": "i", "cpus": True},
    {"launcher": "modal", "image": "i@sha256:a", "secrets": "huggingface"},
    {"launcher": "modal", "image": "i@sha256:a", "timeout": 0},
    {"launcher": "modal", "image": "i@sha256:a", "volumes": ["x"]},
    {"launcher": "modal", "image": "i@sha256:a", "allow_tags": "yes"},
])
def test_bad_settings_are_refused_when_read(values):
    with pytest.raises(ValueError):
        Infra().resolve(values)


@pytest.mark.parametrize("wrap", ["evedesign.model:system_subset_model",
                                  *([{"factory": "a:b", "args": bad}] for bad in (False, 0, "", []))])
def test_a_malformed_wrap_is_refused(wrap):
    with pytest.raises(TypeError, match="wrap"):
        open_model("docker:img", {"class": "a.b:C", "wrap": wrap})


def test_a_locked_sif_must_not_have_changed(tmp_path):
    sif = tmp_path / "m.sif"
    sif.write_bytes(b"one")
    infra = Infra.from_dict({"targets": {"a": {"launcher": "apptainer", "image": str(sif)}}})
    provenance.write_lock(infra, ["a"], tmp_path / "infra.lock")
    locked = infra.with_lock(tmp_path / "infra.lock")
    record = provenance.pin(locked.resolve("a"))
    assert record["pinned_image"] == str(sif) and record["from_lock"]
    sif.write_bytes(b"two")
    with pytest.raises(LookupError, match="not the file in the lock"):
        provenance.pin(locked.resolve("a"))
    changed = provenance.compare_build_environment(
        {"launcher": record}, {"launcher": {**record, "sha256": "other"}})
    assert any("sha256" in issue for issue in changed)


def test_lock_lists_command_targets_as_not_pinned(tmp_path, capsys):
    infra = tmp_path / "infra.json"
    infra.write_text(json.dumps({"targets": {"c": {"launcher": "command", "command": ["true"]}}}))
    assert cli.main(["lock", "--infra", str(infra), "-o", str(tmp_path / "l.lock")]) == 0
    assert "not pinned" in capsys.readouterr().out


def test_check_reports_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "launch", lambda target, image: InProcessTransport())
    monkeypatch.setattr(provenance, "collect_cuda", lambda: {"cuda_available": "asked"})
    monkeypatch.setattr(provenance, "pin", lambda target: {"pinned_image": "img"})
    assert api.probe(LOCAL)["environment"]["cuda_available"] == "asked"


def test_container_environment(monkeypatch):
    target = Target(name="t", image="img", env=(("HF_TOKEN", "secret"), ("PATH", "/x")), gpus="none",
                    mounts=("~/w:/models",))
    argv = launchers.container_argv(target, "img")
    assert {"USER=evedesign", "LOGNAME=evedesign", "PATH=/x", "HF_TOKEN"} <= set(argv)
    assert f"type=bind,source={os.path.expanduser('~/w')},target=/models" in argv
    seen = {}
    monkeypatch.setattr(launchers, "StdioTransport", lambda argv, description, env=None, kill_argv=None: seen.update(env))
    launchers.get("docker").start(target, "img")
    assert seen["HF_TOKEN"] == "secret" and seen["PATH"] != "/x"  # the CLI keeps its own PATH


def test_docker_pins_the_digest_of_the_named_repository(monkeypatch):
    info = {"Id": "sha256:1", "RepoDigests": ["mirror.local/org/m@sha256:a", "ghcr.io/org/m@sha256:b"]}
    monkeypatch.setattr(launchers.subprocess, "run",
                        lambda *args, **kwargs: types.SimpleNamespace(returncode=0, stdout=json.dumps(info)))
    record = launchers.get("docker").pin(Target(name="t", image="ghcr.io/org/m:1"))
    assert record["pinned_image"] == "ghcr.io/org/m@sha256:b"


# --- GPUs --------------------------------------------------------------------------

def test_unused_tickets_are_reused_in_any_order(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    pool = DevicePool()
    first, second = pool.take(), pool.take()
    pool.give_back(first)  # not the most recent one
    assert pool.take() == first and pool.take() == second + 1


def test_a_failed_listing_of_gpus_is_not_remembered(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(transport, "_has_nvidia", lambda: True)
    replies = iter([(9, "NVIDIA-SMI has failed"), (0, "GPU 0: x\nGPU 1: y\n")])

    def run(*args, **kwargs):
        code, out = next(replies)
        return types.SimpleNamespace(returncode=code, stdout=out, stderr="")

    monkeypatch.setattr(transport.subprocess, "run", run)
    pool = DevicePool()
    assert pool.devices() == [] and pool.devices() == ["0", "1"] and pool.devices() == ["0", "1"]


def test_a_failed_open_frees_its_gpu(local, monkeypatch):
    monkeypatch.setattr(transport, "POOL", DevicePool())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(protocol.RemoteError):
        open_model(LOCAL, {**MW, "args": {"nope": 1}})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")  # the in-process worker hid them
    assert transport.POOL.take() == 0


def test_apptainer_leaves_nv_off_without_a_gpu(monkeypatch):
    monkeypatch.setattr(transport, "_has_nvidia", lambda: True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    seen = []
    monkeypatch.setattr(launchers, "StdioTransport", lambda argv, description, env=None: seen.extend(argv))
    launchers.get("apptainer").start(Target(name="a", launcher="apptainer", image="x.sif"), "x.sif")
    assert "--nv" not in seen


# --- sessions, Modal, small things -------------------------------------------------

def test_open_all_refuses_a_bad_entry_before_starting_any(monkeypatch):
    started = []
    monkeypatch.setattr(api, "launch", lambda target, image: started.append(target))
    s = session(seed=1)
    with pytest.raises(ValueError, match="open_built"):
        s.open_all([(LOCAL, MW), (LOCAL, GIBBS)])
    with pytest.raises(ValueError, match="open_built"):
        s.open_model(LOCAL, GIBBS)
    with pytest.raises(KeyError, match="typo"):
        s.open_all([(LOCAL, MW), ("typo", MW)])
    assert started == [] and s._counts == {}


def test_modal_env_and_logs(monkeypatch):
    ModalTransport, target, _, calls = _modal(monkeypatch, env={"OMP_NUM_THREADS": "7"})
    t = ModalTransport(target, target.image)
    secrets = calls["sandboxes"][-1].kwargs["secrets"]
    assert calls["sandboxes"][-1].kwargs["idle_timeout"] == 600  # if interrupted before the worker starts
    merged = {}
    for secret in secrets:
        if secret.kind == "dict":
            merged.update(secret.value)
    assert merged["OMP_NUM_THREADS"] == "7" and merged["MKL_NUM_THREADS"] == "1"

    captured = io.StringIO()  # has no .buffer, like Jupyter's stderr
    monkeypatch.setattr(sys, "stderr", captured)
    t._proc = types.SimpleNamespace(stderr=iter([b"caf\xc3", b"\xa9\n\xc3"]))
    t._forward_stderr()
    assert captured.getvalue() == "café\n\ufffd"  # the last character was cut off
    t.close()


def test_a_broken_model_card_is_ignored(tmp_path, monkeypatch):
    card = tmp_path / "README.md"
    monkeypatch.setattr(build, "CARD_PATH", card)
    for text in ("---\nkey: [\n---\n", "---\nkey: x\n", "---\n- a\n---\n"):
        card.write_text(text)
        assert build.read_card() is None


def test_nvidia_errors_are_not_recorded_as_gpus(monkeypatch):
    monkeypatch.setattr(provenance.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(provenance.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=9, stdout="NVIDIA-SMI has failed"))
    assert provenance.collect_environment()["gpus"] == []


def test_build_apptainer_finds_models_by_their_recipe(tmp_path, monkeypatch):
    (tmp_path / "zoo" / "m").mkdir(parents=True)
    (tmp_path / "zoo" / "m" / "Singularity.def").write_text("")
    ran = []
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd: ran.append(cmd) or types.SimpleNamespace(returncode=0))
    assert cli.main(["build", str(tmp_path / "zoo"), "--apptainer", "--sif-dir", str(tmp_path / "out")]) == 0
    assert len(ran) == 1 and (tmp_path / "out").is_dir()
