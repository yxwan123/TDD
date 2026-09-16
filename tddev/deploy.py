"""Deployment: framework detection, isolated app lifecycle, health checks.

Every app gets an OS-assigned free port and its own process group. The harness
only ever kills its own process group, and verifies at health-check time that
the process it started is still the one serving.
"""
from __future__ import annotations

from collections.abc import Callable

import json
import atexit
import logging
import os
import signal
import socket
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("tddev.deploy")

_NO_PROXY_ENV = {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}


class DeployError(Exception):
    """App could not be started. .report carries the agent-facing explanation."""

    def __init__(self, report: str):
        super().__init__(report)
        self.report = report


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def detect(project_dir: Path) -> dict:
    """Return {command, port_env} for the project. Static HTML gets http.server."""
    pkg = project_dir / "package.json"
    if pkg.exists():
        try:
            data = json.loads(pkg.read_text())
        except json.JSONDecodeError:
            data = {}
        scripts = data.get("scripts", {})
        if "start" in scripts:
            return {"command": ["npm", "start"], "needs_npm": True}
        if "dev" in scripts:
            return {"command": ["npm", "run", "dev"], "needs_npm": True}
        for entry in ("server.js", "index.js", "app.js", "main.js"):
            if (project_dir / entry).exists():
                return {"command": ["node", entry], "needs_npm": True}
        return {"command": ["node", "server.js"], "needs_npm": True}
    if list(project_dir.glob("*.html")):
        return {"command": ["python3", "-m", "http.server"], "static": True}
    raise DeployError("No package.json and no .html files found at the project root.")


@dataclass
class App:
    url: str
    port: int
    proc: subprocess.Popen
    project_dir: Path

    def alive(self) -> bool:
        return self.proc.poll() is None

    def healthy(self, timeout: float = 5.0) -> bool:
        if not self.alive():
            return False
        try:
            req = urllib.request.Request(self.url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout):
                return True
        except Exception:  # noqa: BLE001
            return False

    def stop(self) -> None:
        if self in _LIVE:
            _LIVE.remove(self)
        if self.alive():
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass


# apps this process started, so a killed run does not orphan them (App is a mutable
# dataclass and therefore unhashable — a list keeps identity semantics)
_LIVE: list = []


def stop_all() -> None:
    """Stop every app this process started. Apps run in their OWN session (so that
    killing a dev agent's process group cannot take the app with it), which means
    nothing reaps them if the runner dies — five app trees survived two interrupted
    pilots. Idempotent."""
    for app in list(_LIVE):
        try:
            app.stop()
        except Exception:  # noqa: BLE001 — teardown must not raise
            if app in _LIVE:
                _LIVE.remove(app)


def install_teardown(also: Callable[[], None] | None = None) -> None:
    """Run `stop_all` (plus an optional extra hook) on normal exit and on SIGTERM/SIGINT.

    SIGTERM's default action terminates the process outright, so without a handler
    neither atexit nor any `finally` runs — which is why `pkill` left both apps and
    lock files behind. Safe to call more than once; must be called from the main thread.
    """
    def _teardown(*_args) -> None:
        stop_all()
        if also:
            also()

    atexit.register(_teardown)
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.getsignal(sig)

        def _handler(signum, frame, _prev=previous):
            _teardown()
            if callable(_prev) and _prev not in (signal.SIG_IGN, signal.SIG_DFL):
                _prev(signum, frame)
            raise SystemExit(128 + signum)

        signal.signal(sig, _handler)


def start(project_dir: Path, timeout: float = 30.0) -> App:
    """Start the app on a fresh OS-assigned port; raise DeployError with the
    process output if it dies or never opens the port."""
    project_dir = project_dir.resolve()
    spec = detect(project_dir)
    if spec.get("needs_npm") and (project_dir / "package.json").exists() \
            and not (project_dir / "node_modules").exists():
        r = subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=project_dir,
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise DeployError(f"npm install failed:\n{(r.stderr or r.stdout)[-2000:]}")

    port = free_port()
    cmd = spec["command"] + (["--bind", "127.0.0.1", str(port)] if spec.get("static") else [])
    env = {**os.environ, **_NO_PROXY_ENV, "PORT": str(port)}
    logfile = project_dir / ".server.log"
    with open(logfile, "w") as lf:
        proc = subprocess.Popen(cmd, cwd=project_dir, stdout=lf, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
    app = App(url=f"http://127.0.0.1:{port}", port=port, proc=proc, project_dir=project_dir)
    _LIVE.append(app)

    deadline = time.time() + timeout
    while time.time() < deadline:
        if not app.alive():
            raise DeployError(
                f"Dev server exited prematurely (rc={proc.returncode}). Output:\n"
                f"{logfile.read_text()[-2000:]}")
        if app.healthy(timeout=1.0):
            log.debug("app up: %s (%s)", app.url, " ".join(cmd))
            return app
        time.sleep(0.5)
    app.stop()
    raise DeployError(
        f"Server never became reachable on port {port} within {timeout:.0f}s. Output:\n"
        f"{logfile.read_text()[-2000:]}")
