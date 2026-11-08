from risk_aware_girpo.openhands_runner import (
    _copy_task_files,
    _mcp_toml,
    _redirect_unavailable_services,
)


def test_mcp_config_selects_only_task_dependencies(monkeypatch):
    monkeypatch.setenv("SERVER_HOST", "host")
    value = _mcp_toml(["mcp-filesystem", "unrelated"])
    assert "http://host:9090/sse" in value
    assert "9091" not in value


def test_unavailable_owncloud_host_fails_fast():
    command = _redirect_unavailable_services()
    assert "127.0.0.1 the-agent-company.com" in command
    assert "/etc/hosts" in command


def test_utils_copy_uses_trailing_slash(tmp_path):
    """OpenHands zips relative to dirname(host_src); utils/ must end with '/'."""
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils" / "evaluator.py").write_text("# evaluator", encoding="utf-8")
    calls = []

    class Runtime:
        def copy_to(self, host_src, sandbox_dest, recursive):
            calls.append((host_src, sandbox_dest, recursive))

    _copy_task_files(Runtime(), tmp_path)
    assert calls == [(f"{tmp_path / 'utils'}/", "/utils/", True)]
    assert calls[0][0].endswith("utils/")
