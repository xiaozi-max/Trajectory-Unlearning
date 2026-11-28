from pathlib import Path

import pytest

from risk_aware_girpo.session_mcp import SessionMCP
from risk_aware_girpo.openhands_runner import _mcp_toml


class FakeProcess:
    def __init__(self, command):
        self.command = command
        self.terminated = False
        self.killed = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_filesystem_sessions_get_distinct_urls_and_allowed_workspaces(tmp_path):
    processes = []

    def factory(command):
        process = FakeProcess(command)
        processes.append(process)
        return process

    first = SessionMCP.start(tmp_path / "one", ["mcp-filesystem"], process_factory=factory)
    second = SessionMCP.start(tmp_path / "two", ["mcp-filesystem"], process_factory=factory)

    assert first.url != second.url
    assert str((tmp_path / "one" / "workspace").resolve()) in " ".join(processes[0].command)
    assert str((tmp_path / "two" / "workspace").resolve()) in " ".join(processes[1].command)
    assert first.url.endswith("/sse") and second.url.endswith("/sse")

    first.close()
    second.close()
    assert processes[0].terminated and processes[1].terminated


def test_terminal_dependencies_do_not_start_mcp(tmp_path):
    called = False

    def factory(command):
        nonlocal called
        called = True
        return FakeProcess(command)

    assert SessionMCP.start(tmp_path, [], process_factory=factory) is None
    assert not called


def test_failed_process_start_does_not_leave_session_mcp(tmp_path):
    def factory(command):
        raise RuntimeError("spawn failed")

    with pytest.raises(RuntimeError, match="spawn failed"):
        SessionMCP.start(tmp_path, ["mcp-filesystem"], process_factory=factory)


def test_mcp_config_uses_session_url():
    config = _mcp_toml(["mcp-filesystem"], filesystem_url="http://127.0.0.1:43123/sse")

    assert "http://127.0.0.1:43123/sse" in config
    assert "9090" not in config
