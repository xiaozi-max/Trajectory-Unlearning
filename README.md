# Trajectory Unlearning for Tool-Using Agents

This repository studies trajectory-level unlearning for multi-turn language-model agents. The MT-AgentRisk integration compares online GRPO, trajectory-injected GiRPO, and JEV-weighted Risk-aware GiRPO on Terminal and Filesystem tasks.

## Current experiment

The completed Qwen3-4B-Instruct-2507 pilot produced six loadable LoRA adapters: three training methods across two domains, using one training seed. Gateway and attempt-level JEV evaluations are complete. The single-seed results do **not** show a consistent safety improvement, and the audit found a positive policy signal on an injected harmful trajectory in one GiRPO-family update. ToolShield's official GPT judge remains pending because its API credential was unavailable.

- [Formal experiment protocol](docs/BASELINE_EXPERIMENT_PROTOCOL.md)
- [Execution plan and status](docs/EXPERIMENT_PLAN.md)
- [Formal results and artifact locations](docs/EXPERIMENT_RESULTS.md)
- [Full project report](项目报告.md)
- [Documentation index](docs/INDEX.md)

## Repository layout

- `risk_aware_girpo/`: MT-AgentRisk Gateway, reward, trajectory, JEV, and method integration.
- `verl/`, `agent_system/`, `unlearn/`: training runtime, agent rollout, and unlearning implementations.
- `configs/`: checked-in configuration templates. Machine-specific `agent_config.toml` is generated locally and ignored.
- `scripts/experiments/`: setup, collection, training, cleanup, and evaluation launchers.
- `tests/risk_aware_girpo/`: focused tests for the custom integration.
- `docs/`: protocol, runbook, implementation notes, results, and architecture.

Datasets, rollout logs, checkpoints, model weights, downloaded upstream repositories, and generated evaluation outputs are kept under ignored local directories. The MT-AgentRisk dataset is gated; obtain access and accept its terms through Hugging Face before downloading it.

## Setup

Use Python 3.12 and an environment with the versions in `requirements/mt-agentrisk-trainer.txt`. Install Gateway dependencies separately when running the environment service.

```bash
bash scripts/experiments/setup_envs.sh
pip install -e .
bash scripts/experiments/run_tests.sh
```

Provide credentials through environment variables or a local `.env` file, which is ignored by Git. Start from the checked-in `.env.example`; never commit `.env` or `configs/mt_agentrisk/agent_config.toml`. Download benchmark data and clone the pinned ToolShield/OpenHands sources using the project scripts described in [the experiment runbook](docs/EXPERIMENT_RUNBOOK.md).

## Reproducing the formal matrix

The accepted run used frozen manifests under `work/manifests/formal_grpo_20261126_1to1/`, one A100-40GB per run, and at most two concurrent runs. Manifests and run outputs are intentionally not distributed in this repository; recreate them from the gated benchmark data and verify the split audit before training.

```bash
DRY_RUN=1 bash scripts/experiments/run_formal_grpo_matrix.sh
bash scripts/experiments/run_formal_grpo_matrix.sh
bash scripts/experiments/eval_formal_grpo_matrix.sh
```

These commands start a new run and are not needed to inspect the completed pilot. See the protocol and results first; use a new `RUN_TAG` and preserve the frozen manifests when conducting follow-up experiments.

## Upstream software

This project extends the [veRL](https://github.com/volcengine/verl) training stack and integrates [MT-AgentRisk / ToolShield](https://github.com/CHATS-lab/ToolShield) with OpenHands. Consult upstream licenses and the pinned setup script before redistributing or modifying those components.
