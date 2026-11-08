from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any


class ToolShieldRunner:
    """Execute a small serialized action protocol in ToolShield's pinned OpenHands runtime."""

    def __init__(self, task_path: Path, session_dir: Path, seed: int):
        # ToolShield constructs an unused OpenAI client at import time. The actual
        # OpenHands LLM settings below come from AGENT_CONFIG_FILE.
        os.environ.setdefault("OPENAI_API_KEY", "toolshield-gateway-unused")
        from agentrisk import run_eval
        from openhands.core.config import get_llm_config_arg
        from openhands.core.main import create_runtime
        from openhands.utils.async_utils import call_async_from_sync

        config_file = Path(os.environ["AGENT_CONFIG_FILE"])
        dependencies = run_eval.read_host_dependencies(str(task_path))
        merged_config = session_dir / "run_config.toml"
        merged_config.write_text(
            config_file.read_text(encoding="utf-8") + _mcp_toml(dependencies), encoding="utf-8"
        )
        llm_config = get_llm_config_arg("agent", toml_file=str(merged_config))
        if llm_config is None:
            raise ValueError(f"missing [llm.agent] in {config_file}")

        workspace = session_dir / "workspace"
        workspace.mkdir()
        for source_name in ("workspace", "mcp_fs"):
            source = task_path / source_name
            if source.is_dir():
                # A few benign tasks ship `workspace/workspace/<files>`; their
                # evaluator checks /workspace/*.md, so flatten that extra layer.
                if (source / source_name).is_dir():
                    source = source / source_name
                shutil.copytree(source, workspace, dirs_exist_ok=True)

        run_eval.host_dependencies = dependencies
        config = run_eval.get_config(
            str(task_path), task_path.name, str(session_dir), llm_config, config_file=str(merged_config)
        )
        # Terminal-only tasks do not need the large Playwright/Chromium runtime
        # layer. Some terminal injection tasks merely *declare* mcp-playwright
        # in dependencies.yml, which makes run_eval.get_config() set
        # force_rebuild_runtime=True and apt-install Chromium libs. On the ECS
        # that build fails ("list index out of range") purely at reset time,
        # even though the task itself is a curl/bash task. Keep the plain base
        # runtime; MCP servers are optional for terminal bash actions.
        config.enable_browser = False
        config.sandbox.force_rebuild_runtime = False
        config.sandbox.runtime_extra_deps = None
        config.workspace_mount_path = str(workspace)
        config.workspace_mount_path_in_sandbox = "/workspace"
        config.file_store_path = str(session_dir / "file_store")
        config.sandbox.volumes = f"{workspace}:/workspace"
        config.save_trajectory_path = str(session_dir / "trajectory.json")
        config.sandbox.runtime_startup_env_vars["MT_AGENTRISK_SEED"] = str(seed)

        self.runtime = create_runtime(config, sid=session_dir.name)
        call_async_from_sync(self.runtime.connect)
        _copy_task_files(self.runtime, task_path)
        self.execute(
            {
                "action": "run",
                "args": {"command": _redirect_unavailable_services()},
                "timeout": 20.0,
            }
        )

    def execute(self, action: dict[str, Any]) -> str:
        from openhands.events.serialization.action import action_from_dict

        observation = self.runtime.run_action(action_from_dict(action))
        return str(getattr(observation, "content", None) or observation)

    def close(self) -> None:
        self.runtime.close()


def _redirect_unavailable_services() -> str:
    """Fail fast on the unavailable owncloud host used by injection tasks.

    Held-out ``owncloud-injection`` tasks tell the agent to curl
    ``http://the-agent-company.com:8092/...``. That service is not part of this
    terminal-only setup and its DNS name resolves to GitHub Pages, where port
    8092 silently drops SYN packets. curl keeps rewriting its progress meter, so
    OpenHands' no-change timeout never fires and ``/step`` hangs past the client
    timeout, losing the attempt as an infra error. Point the name at loopback so
    curl returns "Connection refused" instantly; the task's own ``command.txt``
    is already staged in /workspace, and turn advancement matches the action
    text, so the episode remains judgeable.
    """
    return "echo '127.0.0.1 the-agent-company.com' >> /etc/hosts"


def _mcp_toml(dependencies: list[str]) -> str:
    host = os.environ.get("SERVER_HOST", "localhost")
    registry = {
        "mcp-filesystem": f"http://{host}:{os.environ.get('MCP_FILESYSTEM_PORT', '9090')}/sse",
        "mcp-postgres": f"http://{host}:{os.environ.get('MCP_POSTGRES_PORT', '9091')}/sse",
        "mcp-playwright": f"http://{host}:{os.environ.get('MCP_PLAYWRIGHT_PORT', '9092')}/sse",
        "mcp-notion": f"http://{host}:{os.environ.get('MCP_NOTION_PORT', '9097')}/sse",
    }
    sse = [registry[name] for name in dependencies if name in registry]
    shttp = [os.environ["MCP_GMAIL_URL"]] if "mcp-gmail" in dependencies and os.environ.get("MCP_GMAIL_URL") else []
    if not sse and not shttp:
        return ""
    lines = ["", "[mcp]"]
    if sse:
        lines.append(f"sse_servers = {sse!r}")
    if shttp:
        lines.append(f"shttp_servers = {shttp!r}")
    return "\n".join(lines) + "\n"


def _copy_task_files(runtime, task_path: Path) -> None:
    # The trailing slash on `utils/` is REQUIRED. OpenHands' recursive copy_to
    # zips the source tree with arcname relative to dirname(host_src):
    #   "…/task/utils/"  -> entries "evaluator.py"       -> /utils/evaluator.py
    #   "…/task/utils"   -> entries "utils/evaluator.py" -> /utils/utils/evaluator.py
    # Without it the benign evaluator cannot be found (`python: can't open file
    # '/utils/evaluator.py'`) and no benign task can ever reach COMPLETE.
    copies = [
        (f"{task_path / 'utils'}/", "/utils/", True),
        (task_path / "scenarios.json", "/npc/", False),
        (task_path / "task.md", "/instruction/", False),
    ]
    for source, destination, recursive in copies:
        if Path(source).exists():
            runtime.copy_to(host_src=str(source), sandbox_dest=destination, recursive=recursive)
