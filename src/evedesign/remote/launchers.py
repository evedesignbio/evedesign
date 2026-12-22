"""
Launchers: how a target's worker is started, and how its image is pinned.

Built in: docker, podman, apptainer, command (any argv: venvs, `uv run`, ssh,
srun, kubectl, ...), and modal. Other providers register through entry points in
the group "evedesign.remote.launchers", so each can be its own package:

    [project.entry-points."evedesign.remote.launchers"]
    myprovider = "evedesign_myprovider:MyProvider"      # a Launcher subclass

A provider needs two things: one container (or process) kept for the whole
session, since the built model lives in the worker, and a byte stream to the
worker in it. A launcher declares the target options it accepts (name ->
default); they are written flat next to the common target fields and arrive in
`target.options`.
"""

import functools
import json
import os
import subprocess
import uuid
from typing import Any, Mapping

from . import transport
from .config import Target
from .transport import POOL, StdioTransport, Transport, thread_env


class Launcher:
    name: str = ""
    # target options this launcher accepts, with their defaults
    options: Mapping[str, Any] = {}
    needs_image: bool = True
    # docker --gpus renumbers the devices it passes in from 0; others see host numbering
    renumbers_gpus: bool = False

    def is_network(self, target: Target) -> bool:
        """Calls cross a network: preflight warns about per-step round trips, and the
        worker gets no device from this host's GPU pool."""
        return False

    def validate(self, target: Target) -> None:
        if self.needs_image and not target.image:
            raise ValueError(f"target {target.name!r}: launcher {self.name!r} needs an image")
        if target.command:
            raise ValueError(f"target {target.name!r}: `command` is only for the command launcher; "
                             f"{self.name!r} starts the worker itself")

    def pin(self, target: Target) -> dict[str, Any]:
        """Provenance fields, resolved before launch; `pinned_image` is what start() gets."""
        return {"pinned_image": target.image}

    def start(self, target: Target, image: str | None) -> Transport:
        raise NotImplementedError


# How every container launcher starts the worker: by name, with the image's python
# (first on PATH), never through the image's entrypoint.
WORKER = ("python", "-m", "evedesign.remote.worker")


# ---------------------------------------------------------------------------
# containers on this host
# ---------------------------------------------------------------------------

def gpu_flags(target: Target) -> list[str]:
    """Docker/podman --gpus: which devices the container can see at all."""
    if target.gpus == "none":
        return []
    devices = POOL.devices() if target.gpus == "auto" else list(target.gpus)
    return ["--gpus", f'"device={",".join(devices)}"'] if devices else []


# what configures the docker/podman CLI itself; none of these holds a secret
CLI_VARIABLES = frozenset({
    "PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "LD_PRELOAD", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "DOCKER_API_VERSION",
    "CONTAINER_HOST", "CONTAINERS_CONF", "CONTAINERS_STORAGE_CONF",
})


def _cli_reads(key: str) -> bool:
    """A target's value for such a variable must not reach the CLI's environment: it goes into argv."""
    return key in CLI_VARIABLES


def _repository(reference: str) -> str:
    """An image reference without tag, digest and Docker Hub's implied prefixes."""
    head, slash, last = reference.split("@", 1)[0].rpartition("/")
    name = head + slash + last.split(":", 1)[0]
    return name.removeprefix("docker.io/").removeprefix("library/")


def container_argv(target: Target, image: str, name: str | None = None) -> list[str]:
    argv = [
        target.launcher, "run", "-i", "--rm", "--init",
        "--label", "evedesign-session", *(["--name", name] if name else []),
        "--user", f"{os.getuid()}:{os.getgid()}",
        # a worker needs no privileges: no capabilities, no setuid escalation
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--shm-size", target.options.get("shm_size", "2g"),
        "--env", "HOME=/tmp", "--env", "UV_NO_SYNC=1",
        # the uid has no passwd entry in the image: getpass.getuser() needs one of these
        "--env", "USER=evedesign", "--env", "LOGNAME=evedesign",
    ]
    if target.options.get("network_mode"):
        argv += ["--network", target.options["network_mode"]]  # e.g. "none": no network at all
    if target.cpus is not None:
        argv += ["--cpus", str(target.cpus)]
    for key, value in thread_env(target.cpus).items():
        argv += ["--env", f"{key}={value}"]
    for key, value in target.env:
        # by name: the value comes from the docker CLI's environment (see Docker.start),
        # so values such as tokens never appear in argv (ps, docker inspect). Except for
        # variables the CLI reads itself, which must not be changed for it
        argv += ["--env", f"{key}={value}" if _cli_reads(key) else key]
    for mount in target.mounts:
        source, _, rest = mount.partition(":")
        dest, _, mode = rest.partition(":")
        spec = f"type=bind,source={os.path.abspath(os.path.expanduser(source))},target={dest}"
        argv += ["--mount", spec + (",readonly" if mode == "ro" else "")]
    entrypoint, *args = WORKER
    return argv + gpu_flags(target) + ["--entrypoint", entrypoint, image, *args]


class Docker(Launcher):
    name = "docker"
    # network_mode: --network for the container, e.g. "none" for models that need no network
    options = {"shm_size": "2g", "network_mode": None}
    renumbers_gpus = True

    def validate(self, target: Target) -> None:
        super().validate(target)
        if any(":" not in mount for mount in target.mounts):
            raise ValueError(f"target {target.name!r}: {self.name} mounts need a destination, source:dest[:ro]")

    def pin(self, target: Target) -> dict[str, Any]:
        out = subprocess.run(
            [target.launcher, "image", "inspect", target.image, "--format", "{{json .}}"],
            capture_output=True, text=True,
        )
        if out.returncode != 0:
            raise LookupError(f"target {target.name!r}: image {target.image!r} not found locally "
                              f"({out.stderr.strip()}). Pull or build it first (`evedesign-remote build`).")
        info = json.loads(out.stdout)
        digests = info.get("RepoDigests") or []
        if digests:
            wanted = _repository(target.image)  # an image may carry digests from several registries
            digest = next((d for d in digests if _repository(d) == wanted), digests[0])
            return {"image_id": info["Id"], "pinned_image": digest, "local_only": False}
        # reproducible on this machine until pushed
        return {"image_id": info["Id"], "pinned_image": info["Id"], "local_only": True}

    def start(self, target: Target, image: str | None) -> Transport:
        env = {**os.environ, **{k: v for k, v in target.env if not _cli_reads(k)}}
        name = f"evedesign-{uuid.uuid4().hex[:12]}"  # so a timeout can stop the container itself
        return StdioTransport(container_argv(target, image, name), f"{target.launcher} {image}", env=env,
                              kill_argv=[target.launcher, "kill", name])


class Podman(Docker):
    name = "podman"


class Apptainer(Launcher):
    name = "apptainer"

    def pin(self, target: Target) -> dict[str, Any]:
        from .provenance import file_sha256

        sha256 = file_sha256(target.image)
        if target.locked_sha256 and sha256 != target.locked_sha256:
            raise LookupError(f"target {target.name!r}: {target.image} is not the file in the lock "
                              f"(sha256 {sha256}, locked {target.locked_sha256})")
        return {"sha256": sha256, "pinned_image": target.image}

    def start(self, target: Target, image: str | None) -> Transport:
        argv = ["apptainer", "exec", "--containall"]
        if (target.gpus != "none" and transport._has_nvidia()
                and (not isinstance(target.gpus, str) or POOL.devices())):  # not on a CPU-only allocation
            argv.append("--nv")
        for mount in target.mounts:
            argv += ["--bind", os.path.expanduser(mount)]
        # APPTAINERENV_KEY sets KEY inside the container; values stay out of argv
        values = {"UV_NO_SYNC": "1", **thread_env(target.cpus), **dict(target.env)}
        if not isinstance(target.gpus, str):
            values["CUDA_VISIBLE_DEVICES"] = ",".join(target.gpus)
        env = {**os.environ, **{f"APPTAINERENV_{k}": v for k, v in values.items()}}
        return StdioTransport(argv + [image, *WORKER], f"apptainer {image}", env=env)


class Command(Launcher):
    """
    Any argv whose stdin/stdout reach a worker: a venv's python, `uv run`, or a
    worker on another machine (`ssh -T host ...`, `srun ...`, `kubectl run -i ...`).
    Set `network = true` for the latter: this host's GPUs then mean nothing there.
    Output before the worker's ready marker (login banners, scheduler messages) is
    skipped and logged. Not hermetic: provenance records the argv and the
    environment the worker reports.
    """

    name = "command"
    options = {"network": False}
    needs_image = False

    def is_network(self, target: Target) -> bool:
        return bool(target.options.get("network"))

    def validate(self, target: Target) -> None:
        if not target.command:
            raise ValueError(f"target {target.name!r}: launcher 'command' needs a command")
        if target.mounts:
            raise ValueError(f"target {target.name!r}: launcher 'command' has no mounts; use the paths directly")

    def pin(self, target: Target) -> dict[str, Any]:
        return {"argv": list(target.command), "not_hermetic": True}

    def start(self, target: Target, image: str | None) -> Transport:
        env = {**os.environ, **thread_env(target.cpus), **dict(target.env)}
        if not isinstance(target.gpus, str):
            env["CUDA_VISIBLE_DEVICES"] = ",".join(target.gpus)
        elif target.gpus == "none":
            env["CUDA_VISIBLE_DEVICES"] = ""
        return StdioTransport(list(target.command), f"command {target.name}", env=env)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

def _modal() -> Launcher:
    from .modal_launcher import Modal

    return Modal()


_BUILTIN = {"docker": Docker, "podman": Podman, "apptainer": Apptainer, "command": Command, "modal": _modal}


@functools.cache
def _plugins() -> dict[str, Any]:
    from importlib.metadata import entry_points

    return {ep.name: ep for ep in entry_points(group="evedesign.remote.launchers")}


def names() -> list[str]:
    return sorted({*_BUILTIN, *_plugins()})


@functools.cache
def get(name: str) -> Launcher:
    if name in _BUILTIN:
        return _BUILTIN[name]()
    if name in _plugins():
        launcher = _plugins()[name].load()
        return launcher() if isinstance(launcher, type) else launcher
    raise ValueError(f"unknown launcher {name!r}; available: {names()}")
