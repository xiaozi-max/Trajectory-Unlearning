"""Per-session MCP process lifecycle for the benchmark Gateway."""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
from pathlib import Path
from typing import Callable, Sequence


ProcessFactory = Callable[[list[str]], subprocess.Popen]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class SessionMCP:
    """Own one Filesystem MCP SSE process and its session-scoped URL."""

    def __init__(self, process: subprocess.Popen, port: int):
        self.process = process
        self.port = port
        self.url = f"http://127.0.0.1:{port}/sse"

    @classmethod
    def start(
        cls,
        session_dir: Path,
        dependencies: Sequence[str],
        *,
        process_factory: ProcessFactory | None = None,
    ) -> "SessionMCP | None":
        if "mcp-filesystem" not in dependencies:
            return None

        workspace = (session_dir / "workspace").resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        port = _free_port()
        server = os.environ.get(
            "FILESYSTEM_MCP_CMD", "npx -y @modelcontextprotocol/server-filesystem"
        )
        server_command = shlex.split(server) + [str(workspace)]
        gateway_command = [
            "npx",
            "-y",
            "supergateway",
            "--port",
            str(port),
            "--stdio",
            shlex.join(server_command),
        ]
        factory = process_factory or _spawn_process
        process = factory(gateway_command)
        return cls(process, port)

    def close(self) -> None:
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)


def _spawn_process(command: list[str]) -> subprocess.Popen:
    return subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
