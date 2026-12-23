"""
Connections to workers, and this host's GPUs and CPUs.

A Transport carries frames to one worker: subclasses implement _send, _receive
and _terminate. StdioTransport is a child process whose stdin/stdout carry them
(every built-in launcher but Modal). How a worker is started is a launcher's
business (launchers.py).
"""

import heapq
import itertools
import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any

from loguru import logger

from . import protocol
from .config import Target


_DEFAULT = object()
PING_GRACE = 5  # seconds close() waits for a ping in flight before stopping the worker instead


class Transport:
    """A connection to one worker. Thread-safe: one request in flight at a time."""

    # seconds one call may take (the target's call_timeout); None waits for ever
    call_timeout: float | None = None

    def __init__(self, description: str) -> None:
        self.description = description
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._closed = False
        self._calling = False  # a request (not a ping) holds the lock
        self._stopped = threading.Event()  # wakes the ping thread
        self._teardown = threading.Lock()
        self._terminated = False

    # subclasses implement these three; _terminate(kill=True) must not wait for the worker
    def _send(self, data: bytes) -> None: ...
    def _receive(self) -> dict[str, Any]: ...
    def _terminate(self, kill: bool = False) -> None: ...

    def _stop(self, kill: bool) -> None:
        """Mark the session closed and tear the worker down, once."""
        self._closed = True
        self._stopped.set()
        with self._teardown:
            if self._terminated:
                return
            self._terminated = True
        self._terminate(kill=kill)

    def _within(self, deadline: float | None, op: str, timeout: float | None, func):
        """func(), giving up at `deadline` (time.monotonic()): the worker is then stopped, since a
        stream cannot be resynchronised mid-frame."""
        if deadline is None:
            return func()
        outcome: dict[str, Any] = {}

        def run() -> None:
            try:
                outcome["value"] = func()
            except BaseException as exc:  # noqa: BLE001 -- re-raised in the caller
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            self._stop(kill=True)
            raise TimeoutError(f"{self.description}: {op} took longer than {timeout:g}s; the worker was stopped")
        if "error" in outcome:
            raise outcome["error"]
        return outcome["value"]

    def _exchange(self, op: str, timeout: float | None, kwargs: dict, status_callback=None) -> Any:
        """One call and its reply; the caller holds the lock. Status messages the worker sends
        while the call runs go to status_callback."""
        msg_id = next(self._ids)
        message = {"id": msg_id, "type": "call", "method": op, "kwargs": kwargs}
        if status_callback is not None:
            message["status"] = True
        # encoded first: a call too large to send fails here and leaves the session usable
        data = protocol.encode(message)
        label = kwargs.get("method", op)
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            self._within(deadline, label, timeout, lambda: self._send(data))
            reply = self._within(deadline, label, timeout, self._receive)
            while reply.get("type") == "status":
                if reply.get("id") == msg_id:
                    _report(status_callback, reply, self.description)
                reply = self._within(deadline, label, timeout, self._receive)
        except TimeoutError:
            raise
        except ValueError as exc:
            # a pipe closed under us by close() in another thread; any other ValueError is a reply
            # that does not decode, which leaves the stream in step and the session usable
            if not self._closed:
                raise
            raise protocol.SessionLost(f"{self.description}: closed during a call") from exc
        except (EOFError, BrokenPipeError, OSError) as exc:
            self._stop(kill=True)
            raise protocol.SessionLost(f"{self.description}: worker went away ({exc})") from exc
        if reply.get("id") != msg_id:
            self._stop(kill=True)
            raise protocol.SessionLost(f"{self.description}: out-of-order reply {reply.get('id')} != {msg_id}")
        if reply["type"] == "error":
            raise protocol.RemoteError(reply["error_type"], reply["message"], reply.get("traceback", ""))
        return reply["value"]

    def request(self, op: str, /, *, timeout: Any = _DEFAULT, status_callback=None, **kwargs: Any) -> Any:
        """Send one call and wait for its reply, for at most `timeout` seconds
        (default: call_timeout)."""
        if timeout is _DEFAULT:
            timeout = self.call_timeout
        with self._lock:
            if self._closed:  # checked under the lock: another thread may just have closed
                raise protocol.SessionLost(f"{self.description}: session already closed")
            self._calling = True
            try:
                return self._exchange(op, timeout, kwargs, status_callback)
            finally:
                self._calling = False

    def keep_alive(self, lease: float | None) -> None:
        """Ping the worker every lease/3 seconds while no call runs, so its lease does not run out."""
        if lease:
            threading.Thread(target=self._ping, args=(lease / 3,), daemon=True).start()

    def _ping(self, every: float) -> None:
        while not self._stopped.wait(every):
            if not self._lock.acquire(blocking=False):
                continue  # a call is running: the worker knows it is in use
            try:
                if not self._closed:
                    self._exchange("ping", 30, {})
            except Exception:  # noqa: BLE001 -- a lost worker shows on the next call
                pass
            finally:
                self._lock.release()

    def close(self) -> None:
        """Idempotent; cleanup paths call it more than once. Never waits for a call running in
        another thread: that worker is stopped, and the call ends with SessionLost."""
        if self._closed:
            self._stop(kill=True)  # a no-op if already torn down
            return
        held = graceful = False
        try:
            # a ping holds the lock only briefly, and is waited for; a running call is not
            held = self._lock.acquire(blocking=False) or (
                not self._calling and self._lock.acquire(timeout=PING_GRACE))
            if held:
                if not self._closed:
                    try:
                        self._exchange("close", 30 if self.call_timeout is None else min(30, self.call_timeout), {})
                    except Exception:  # noqa: BLE001 -- closing a dead worker is fine
                        pass
                graceful = True
        finally:  # also on Ctrl-C: nothing would stop the worker later, and pings would keep it alive
            self._closed = True
            if held:
                self._lock.release()
            self._stop(kill=not graceful)


def _report(status_callback, message: dict, description: str) -> None:
    try:
        status_callback(message["status"], message.get("progress"), message.get("message"))
    except Exception as exc:  # noqa: BLE001 -- the stream must still be read to the reply
        logger.warning(f"{description}: status_callback raised {exc!r}")


class StdioTransport(Transport):
    """
    A child process. `kill_argv`, if given, is run when the worker must be stopped at
    once (a timeout): e.g. `docker kill <name>`, since killing the docker client alone
    leaves a busy container running.
    """

    def __init__(self, argv: list[str], description: str, env: dict[str, str] | None = None,
                 kill_argv: list[str] | None = None) -> None:
        super().__init__(description)
        self.argv = argv
        self._kill_argv = kill_argv
        self._ready = False
        self._proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, env=env, bufsize=0,
        )

    def _send(self, data: bytes) -> None:
        protocol.write_all(self._proc.stdin, data)

    def _receive(self) -> dict[str, Any]:
        if not self._ready:
            protocol.read_ready(self._proc.stdout, self.description)
            self._ready = True
        return protocol.read_frame(self._proc.stdout)

    def _kill(self) -> None:
        """Stop the worker at once, with any processes a wrapper (`uv run`, a shell, srun) started
        on this host: killing the wrapper alone would leave them running."""
        if self._kill_argv:
            try:
                subprocess.run(self._kill_argv, capture_output=True, timeout=60, check=False)
            except (OSError, subprocess.TimeoutExpired):  # killing the client below still ends the stream
                pass
        # listed only now: stopping the container takes a while, and a pid may be reused
        children = _descendants(self._proc.pid) if self._proc.poll() is None else []
        self._proc.kill()
        for pid in children:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:  # already gone
                pass

    def _terminate(self, kill: bool = False) -> None:
        if kill:
            self._kill()
        for stream in (self._proc.stdin, self._proc.stdout):
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self._proc.wait(timeout=30)
        except subprocess.TimeoutExpired:  # did not exit after `close`: stop it, and reap it
            self._kill()
            try:
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                logger.warning(f"{self.description}: worker process {self._proc.pid} did not die")
        except BaseException:  # Ctrl-C while waiting: do not leave it running
            self._kill()
            raise


def _descendants(pid: int) -> list[int]:
    """Processes started (transitively) by pid; [] where `ps` cannot tell."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, timeout=10)
        pairs = [tuple(map(int, line.split())) for line in out.stdout.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []
    children: dict[int, list[int]] = {}
    for child, parent in pairs:
        children.setdefault(parent, []).append(child)
    found, todo = [], [pid]
    while todo:
        new = children.get(todo.pop(), [])
        found += new
        todo += new
    return found


# ---------------------------------------------------------------------------
# GPUs and CPUs on this host
# ---------------------------------------------------------------------------

def _has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


class DevicePool:
    """
    The GPUs this process may use: CUDA_VISIBLE_DEVICES if a scheduler set it,
    else every GPU on the host. Each GPU model takes the next one, round-robin,
    so two models in one job land on two devices instead of both on cuda:0.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next = 0
        self._returned: list[int] = []  # tickets handed back unused, to be taken first
        self._host: list[str] | None = None  # the host's GPUs, once nvidia-smi has listed them

    def devices(self) -> list[str]:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            return [d for d in visible.split(",") if d.strip()]
        if not _has_nvidia():
            return []
        if self._host is None:
            try:
                out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60)
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.warning(f"could not list GPUs ({exc})")
                return []
            if out.returncode != 0:  # not cached: a later call may succeed
                logger.warning(f"could not list GPUs: {(out.stderr or out.stdout).strip()}")
                return []
            self._host = [str(i) for i, line in enumerate(
                line for line in out.stdout.splitlines() if line.startswith("GPU"))]
        return list(self._host)

    def take(self) -> int | None:
        """A ticket for the next device (its position is ticket % len(devices())), or None."""
        if not self.devices():
            return None
        with self._lock:
            if self._returned:
                return heapq.heappop(self._returned)
            self._next += 1
            return self._next - 1

    def give_back(self, ticket: int) -> None:
        """Return an unused ticket: the next model that takes one gets it."""
        with self._lock:
            heapq.heappush(self._returned, ticket)


POOL = DevicePool()


@dataclass(frozen=True)
class Devices:
    """
    CUDA_VISIBLE_DEVICES offered to a worker before it constructs its model: `gpu`
    for a model that can use a GPU, `cpu` for one that cannot. None leaves
    visibility as launched; "" hides all GPUs. The worker picks one, so the
    orchestrator need not know the model's class.
    """

    gpu: str | None
    cpu: str | None
    ticket: int | None = None

    def as_message(self) -> dict:
        return {"gpu": self.gpu, "cpu": self.cpu}


def offer_devices(target: Target) -> Devices:
    if target.is_network or not isinstance(target.gpus, str):
        return Devices(None, None)  # remote: its own GPUs; a device list is as launched
    if target.gpus == "none":
        return Devices("", "")
    devices = POOL.devices()  # listed once, so the ticket is placed in the list it was taken for
    ticket = POOL.take() if devices else None
    if ticket is None:
        return Devices(None, "")
    position = ticket % len(devices)
    # docker/podman renumber the GPUs they pass in from 0; apptainer and plain
    # processes see host numbering
    gpu = str(position) if target.launcher_impl.renumbers_gpus else devices[position]
    return Devices(gpu, "", ticket)


def settle_devices(devices: Devices, applied: str | None) -> None:
    """After the worker chose: a GPU slot the model did not take goes back to the pool."""
    if devices.ticket is not None and applied != devices.gpu:
        POOL.give_back(devices.ticket)


THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def thread_env(cpus: float | None) -> dict[str, str]:
    """Thread counts for numeric libraries (torch reads OMP_NUM_THREADS); {} without a limit."""
    if cpus is None:
        return {}
    return dict.fromkeys(THREAD_VARIABLES, str(max(1, int(cpus))))


def launch(target: Target, pinned_image: str | None) -> Transport:
    transport = target.launcher_impl.start(target, pinned_image or target.image)
    transport.call_timeout = target.call_timeout
    return transport
