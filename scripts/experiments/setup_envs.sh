#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/common_utils/experiment_env.sh"
gateway_env="${GATEWAY_ENV:-$root/work/envs/gateway-py312}"
# The host image pins unrelated serving packages through /etc/pip/constraint.txt.
# These project envs follow the upstream repos' own pins instead.
export PIP_CONSTRAINT=
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$root/work/pip-cache}"

"$root/scripts/experiments/setup_sources.sh"

# Trainer: prefer a real conda env (Python 3.12, lives outside the repo,
# visible in `conda info --envs` and the shell prompt). Set
# TRAINER_ENV_MANAGER=venv to fall back to the legacy project-local venv.
if [[ "${TRAINER_ENV_MANAGER:-conda}" == conda ]] && command -v conda >/dev/null 2>&1; then
    bash "$root/scripts/experiments/setup_trainer_conda.sh"
    trainer_env="${TRAINER_ENV:-$(conda info --base)/envs/${CONDA_ENV_NAME:-risk-girpo}}"
else
    trainer_env="${TRAINER_ENV:-$root/work/envs/trainer-py312}"
    python -m venv "$trainer_env"
    "$trainer_env/bin/python" -m pip install --upgrade pip
    "$trainer_env/bin/python" -m pip install -r "$root/requirements/mt-agentrisk-trainer.txt"
    MAX_JOBS="${MAX_JOBS:-32}" FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-80}" \
        "$trainer_env/bin/python" -m pip install flash-attn==2.7.4.post1 --no-build-isolation
    "$trainer_env/bin/python" "$root/scripts/check_trainer_env.py"
fi

# Every launcher resolves the trainer interpreter at this project-local path.
# A conda env lives outside the repo, so link it in on a fresh clone. Never
# replace a real directory (some checkouts keep the legacy venv there).
project_local="$root/work/envs/trainer-py312"
mkdir -p "$root/work/envs"
if [[ "$trainer_env" != "$project_local" && ( ! -e "$project_local" || -L "$project_local" ) ]]; then
    ln -sfn "$trainer_env" "$project_local"
    echo "[setup] linked $project_local -> $trainer_env"
fi

# The real config is git-ignored; provide the checked-in template by default.
if [[ ! -f "$root/configs/mt_agentrisk/agent_config.toml" ]]; then
    cp "$root/configs/mt_agentrisk/agent_config.toml.example" \
       "$root/configs/mt_agentrisk/agent_config.toml"
fi

cp "$root/sources/ToolShield-main/agentrisk/client.py" \
   "$root/sources/OpenHands-0.54.0/openhands/mcp/client.py"

# Gateway: lightweight venv (on ECS this one is built with uv / Python 3.12).
python -m venv "$gateway_env"
"$gateway_env/bin/python" -m pip install --upgrade pip
"$gateway_env/bin/python" -m pip install -r "$root/requirements/mt-agentrisk-gateway.txt"

(cd "$root/work" && "$gateway_env/bin/python" -m pip check)
