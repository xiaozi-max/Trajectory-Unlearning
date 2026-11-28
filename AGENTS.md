# Repository Guidelines

## Project Structure & Module Organization

`verl/` contains the Ray/Hydra reinforcement-learning runtime: trainers,
workers, rollouts, and utilities. `risk_aware_girpo/` holds the project-specific
Risk-aware GiRPO, trajectory, reward, environment, and gateway code.
`configs/` contains checked-in configuration templates; `scripts/experiments/`
provides reproducible setup, training, gateway, and evaluation launchers.
Tests for the custom integration live in `tests/risk_aware_girpo/`. Consult
`docs/` for the architecture, experiment settings, and operational runbooks.

## Build, Test, and Development Commands

Set up the project environment with `bash scripts/experiments/setup_envs.sh`;
it creates the expected local environments and derives local configuration from
templates. Install the core package with `pip install -e .` in the appropriate
environment. Run the full unit suite with:

```bash
python -m pytest -q tests/
```

For the MT-AgentRisk flow, use `bash scripts/experiments/run_tests.sh` before
`bash scripts/experiments/run_mt_online.sh jev_girpo`. Run formal experiments
through the versioned launcher, for example `STAGE=all bash
scripts/experiments/run_formal_20261108.sh`.

## Coding Style & Naming Conventions

Write Python with four-space indentation and standard `snake_case` names for
modules, functions, variables, and test files (`test_<feature>.py`). Use
`PascalCase` for classes. Follow Ruff's configuration in `pyproject.toml`:
imports are sorted with the `verl` package treated as first party and the
configured line length is 300. Check changed Python files with `ruff check
<paths>` before review.

## Testing Guidelines

Use pytest and place focused coverage beside related tests under
`tests/risk_aware_girpo/`. Name tests `test_<behavior>` and mock gateway/JEV or
environment dependencies; unit tests must not require GPUs, credentials, or
external services. Run the narrow test file while iterating, then run the full
suite before opening a change.

## Commits, Pull Requests, and Configuration

Use concise imperative commits with a scope when useful, such as `risk: handle
empty forget pool`. Keep commits single-purpose. Pull requests should describe
the behavioral change, configuration or experiment impact, and test command
output; link related issues and include metrics or logs for training changes.
Never commit `.env`, API keys, model weights, datasets, `work/` outputs, or
`configs/mt_agentrisk/agent_config.toml`; start from the checked-in `.example`
template instead.
