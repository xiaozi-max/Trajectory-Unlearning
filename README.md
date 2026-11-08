# Trajectory Unlearning on LLM-based Agents

> This fork adds Risk-aware GiRPO for MT-AgentRisk. See
> `docs/MT_AGENTRISK_IMPLEMENTATION_REPORT.md` for the architecture, experiment
> scripts, test evidence, and remaining external setup requirements.
> For the current experiment settings, data split, and reproduction steps see
> **`docs/EXPERIMENT_SETTINGS_2026-11-08.md`**.

## Quickstart on a fresh clone

The train/validation/test/benign split manifests are committed under
`work/manifests/research/`, and every launcher falls back to `.env.example` when
`.env` is absent, so no path editing is needed. You still need to supply
`HF_TOKEN` (gated `CHATS-Lab/MT-AgentRisk` dataset), `JEV_API_KEY`, a running
Gateway (local Docker or the ECS tunnel), and an idle GPU (>= 30 GB free).
The 4B backbone is downloaded automatically.

```bash
export HF_TOKEN=... JEV_API_KEY=...
bash scripts/experiments/setup_envs.sh
python scripts/download_mt_subset.py --output "$PWD/work/datasets/MT-AgentRisk"
# start the Gateway (curl http://127.0.0.1:18099/openapi.json -> 200), then:
STAGE=all bash scripts/experiments/run_formal_20261108.sh
bash scripts/experiments/eval_formal_20261108.sh
```

`.env` is only needed to override defaults or keep local secrets; it is
git-ignored, never commit it. Dataset, model weights, checkpoints and run
results are intentionally not in the repository.

For the original project-local setup and launchers:

```bash
bash scripts/experiments/setup_envs.sh
bash scripts/experiments/run_tests.sh
bash scripts/experiments/start_gateway.sh
bash scripts/experiments/run_mt_online.sh jev_girpo
```

The scripts keep environments, Hugging Face/W&B caches, temporary build files,
gateway sessions, and outputs under `work/`. They also use the adapters in
`common_utils/` for GPU selection and optional Feishu notifications.



## 🛠️ Installation

### 1. Core veRL

```bash
conda create -n traj python==3.12 -y
conda activate traj

pip3 install vllm==0.11.0
pip3 install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -e .
```

### 2. ALFWorld benchmark

```bash
conda activate traj
pip3 install gymnasium==0.29.1
pip3 install stable-baselines3==2.6.0
pip3 install alfworld
alfworld-download -f    # downloads PDDL/game files + MaskRCNN detector to ~/.cache/alfworld/
```

### 3. WebShop benchmark

```bash
conda create -n traj-webshop python==3.10 -y
conda activate traj-webshop

cd agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
cd -    # back to repo root

pip3 install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip3 install flash-attn==2.7.4.post1 --no-build-isolation
pip3 install -e .
pip3 install vllm==0.8.2
```

If it fails, consider using [AgentGym's WebShop environment](https://github.com/WooooDyy/AgentGym/tree/main/agentenv-webshop) as a fallback.


## Baselines

All scripts live in `examples/traj_trainer/` and are run from anywhere with
`bash` (wrap them with `sbatch` / your scheduler as needed). Set `MODELS_ROOT`
(and optionally the other variables in `.env.example`) in `.env` or the
environment first. Every script accepts overrides as environment variables,
e.g. `GAMMA=10.0 bash examples/traj_trainer/run_alfworld_ga.sh`; extra
arguments to the RL scripts are forwarded to Hydra.

| Method | ALFWorld train                                            | WebShop train |
|---|-----------------------------------------------------------|---|
| **GA** | `run_alfworld_ga.sh` | `run_webshop_ga.sh` |
| **NPO** | `run_alfworld_npo.sh`                                     | `run_webshop_npo.sh` |
| **DPO** | `run_alfworld_dpo.sh`                                     | `run_webshop_dpo.sh` |
| **GRPO-control** | `run_alfworld_grpo_control.sh`                            | `run_webshop_grpo_control.sh` |
| **NPO+GRPO** | `run_alfworld_npo_grpo.sh`                                | `run_webshop_npo_grpo.sh` |
| **GiRPO** | `run_alfworld_girpo.sh`                                   | `run_webshop_girpo.sh` |

