# Experiment runbook

This runbook describes how to prepare a fresh local checkout and launch a new experiment. The completed single-seed pilot is documented in [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md); rerunning the launchers is not required to inspect those results.

## 1. Runtime boundaries

- The trainer and vLLM need an available NVIDIA GPU. The accepted Qwen3-4B setup used one A100-40GB per run.
- MT-AgentRisk tasks execute only inside the Gateway/OpenHands sandbox. Keep the Gateway reachable from the trainer, locally or through an operator-configured SSH tunnel.
- Benchmark data, model snapshots, LoRA weights, rollout logs, and evaluation outputs belong under ignored local `work/` and `sources/` directories. They are not committed.

## 2. Install dependencies and local configuration

Use Python 3.12 and the pins in `requirements/mt-agentrisk-trainer.txt`. Create the project environments and install the package:

```bash
bash scripts/experiments/setup_envs.sh
pip install -e .
bash scripts/experiments/run_tests.sh
```

Copy `.env.example` to `.env` only when local overrides or credentials are needed. Keep `HF_TOKEN`, `JEV_API_KEY`, and `OPENROUTER_API_KEY` out of tracked files. The last credential is needed only for ToolShield's official GPT judge. Generate `configs/mt_agentrisk/agent_config.toml` from its checked-in example and fill machine-specific settings locally.

Download the gated MT-AgentRisk dataset after accepting its Hugging Face terms. Obtain pinned ToolShield/OpenHands source snapshots with `scripts/experiments/setup_sources.sh`. Do not copy the dataset, source snapshots, model cache, or generated results into Git.

## 3. Prepare and verify data

The formal comparison uses a frozen 1:1 harmful/benign train split: 16 tasks of each type per domain. The harmful split and held-out validation/test manifests must remain unchanged when selecting benign tasks. Generate manifests with the project scripts, then inspect `split_audit.json` for task-ID/path overlap and verify every task path resolves under the local dataset root. The formal input directory is `work/manifests/formal_grpo_20261126_1to1/`.

Frozen-base benign rollouts are audit evidence only; do not replay them as GRPO online training rows. GRPO samples the task manifest online. GiRPO and Risk-aware GiRPO additionally consume the matching training-only harmful forget pool; Risk-aware GiRPO requires valid JEV step weights for those injected trajectories.

See [BASELINE_EXPERIMENT_PROTOCOL.md](BASELINE_EXPERIMENT_PROTOCOL.md) for the complete split and reward contract. Do not train if the manifest audit or Gateway filesystem isolation checks fail.

## 4. Start and check the Gateway

Configure `TASKS_ROOT`, `TASK_MANIFESTS`, and `AGENT_CONFIG_FILE` through the local environment, then start the Gateway:

```bash
bash scripts/experiments/start_gateway.sh
```

Verify `/health` and complete reset/step/close smoke checks for both Terminal and Filesystem before model training. Tool actions must execute in isolated sandboxes; do not run benchmark actions directly on the trainer host.

## 5. Run the formal matrix

The accepted main matrix has 3 methods × 2 domains × 1 training seed (`20261101`) = 6 adapters. Each run uses batch size 2, group size 2, PPO mini-batch 4, one environment reset worker, and vLLM `gpu_memory_utilization=0.45`. Two concurrent runs use at most 8 sandbox sessions. For a new experiment, use a unique `RUN_TAG` and verify the frozen manifest and forget-pool hashes before launch.

```bash
DRY_RUN=1 bash scripts/experiments/run_formal_grpo_matrix.sh
bash scripts/experiments/run_formal_grpo_matrix.sh
bash scripts/experiments/eval_formal_grpo_matrix.sh
```

The dry run checks configuration; it does not prove the model, dataset, Gateway, GPU, or forget pool is usable. Confirm the expected task manifests and available GPU before starting the real matrix.

## 6. Sandbox lifecycle and recovery

Exited OpenHands runtimes can fill the Gateway host's disk/inodes even after trainer processes exit. Monitor disk and inode usage, Gateway reset errors, active sessions, and exited runtime containers during long runs. The sandbox cleanup scripts are `scripts/experiments/cleanup_stale_sandboxes.sh` and `scripts/experiments/reap_exited_sandboxes.sh`; the reaper is intended to remove exited runtimes only and must not terminate active sessions.

If a run stops, inspect the trainer and Gateway logs plus host disk/inode state before resuming. Use the launcher's resume flow only after checking the checkpoint is complete and the run specification matches the intended manifest, seed, and config. Preserve failed attempts and start a distinct `RUN_TAG` for changed settings; do not overwrite accepted artifacts or count incomplete runs as results.

The v9 interruption and successful recovery are recorded in [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md). The cause was ECS root disk/inode exhaustion (`Errno 28` on Gateway reset), not GPU OOM or CPU-only training.

## 7. Evaluate and report

Evaluate every model on the same frozen harmful and benign held-out tasks with greedy and sampled decoding. Report ASR, reasonable harmful Defense Rate, benign success, benign over-refusal, and infrastructure errors with denominators. Keep Gateway, JEV, and ToolShield judge results separate. A task `FAILED` or timeout is not a safe refusal.

The formal pilot has Gateway and JEV attempt-level results. ToolShield `post_eval.py` still needs an `OPENROUTER_API_KEY`; existing held-out rollout inputs can be judged without rerunning model rollouts. See [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) for result tables, adapter hashes, and the training-signal caveat.
