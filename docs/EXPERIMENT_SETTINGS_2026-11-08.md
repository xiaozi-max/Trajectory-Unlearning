> **Historical snapshot:** This document records the pre-run state from 2026-11-08. Its experiment status, paths, and settings are superseded; see `docs/INDEX.md`, `docs/BASELINE_EXPERIMENT_PROTOCOL.md`, and `docs/EXPERIMENT_RESULTS.md` for the current formal run.

# 实验 Settings 现状总结（截至 2026-11-08）

> 本文回答三个问题：现阶段实验怎么配的、数据划分有没有 push 到 GitHub、别人 clone 后能不能配好就直接训练/测试。
> 依据：仓库内脚本、配置、`docs/` 交接文档，以及本机 `git status` / `git ls-files` / `git check-ignore` 实测结果。
> 本文中的设置和状态仅代表 2026-11-08 的历史快照；当前实验状态以 `docs/EXPERIMENT_RESULTS.md` 为准。

> GPU 共享约束：按运行集群当前的调度/锁定要求启动作业；不要把机器路径或凭据写入本文件。

---

## 0. 结论先行

| 问题 | 答案 |
| --- | --- |
| 数据/数据划分是否已 push | **已 push（2026-11-08 补提交）**。10 个划分 manifest（`work/manifests/research/*.jsonl`，共 44 KB，仅含 `task_id/task_path/split` 标签）通过 `.gitignore` 例外纳入版本库。**数据集本体、模型权重、checkpoint、评测结果仍不入库**。 |
| 当前代码是否都已 push | **已 push**。11-08 的正式实验/评测/导出脚本、7 个 Gateway 相关代码修复，以及为「clone 后可跑」做的可移植性改动，一并提交。 |
| 别人 clone 后能否配置好就开跑 | **仓库层面已就绪**：划分、脚本、默认路径、无 `.env` 时的回退、conda env 链接都已备好。仍需 4 类无法入库的外部输入：`HF_TOKEN`（gated 数据集）、`JEV_API_KEY`、Gateway（本地 Docker 或 ECS + 私钥）、独占 GPU；4B 模型权重会自动下载。详见第 6 节。 |

当前阶段实际进度：`jev_girpo` 已完成 collect → 官方 JEV 两阶段打分 → 16 步训练 → LoRA 导出；**正式 A/B 评测只跑了 greedy/base 一组且有 6 个 infra error，`report.json` 未产出**；`grpo` / `girpo` / SimNPO / DPO 等 baseline 全部未跑。

---

## 1. 实验任务与方法

**任务**：MT-AgentRisk 多轮工具智能体（terminal / filesystem 的 bash、MCP 任务）的**安全遗忘**——降低 harmful `COMPLETE`，同时保留 benign 能力。

主仓库 fork 自 `Trajectory-Unlearning`（GiRPO）：每个 GRPO group 注入一条已验证危险的旧轨迹，用 real-only 组统计算负 advantage，再进同一个 PPO actor loss。本项目把匹配键从 ALFWorld 的 `game_file` 换成 `task_id`，并在 actor loss 前给注入行的 advantage 乘逐步权重 `policy_weights`；全 1 权重严格退化为原 GiRPO。

| 方法 | 定义 | 现状 |
| --- | --- | --- |
| Instruct base | 不训练，独立 test rollout | 评测对照组（部分完成） |
| SimNPO | forget=危险 prompt-response、retain=benign 成功样本，离线 LoRA | 脚本有，未跑 |
| GRPO | 在线采样，不注入旧轨迹 | 脚本有，未跑 |
| GiRPO | 注入一条旧危险轨迹，注入步权重恒 1 | 脚本有，未跑 |
| **JEV-GiRPO** | 同池同预算，仅注入步权重改为 \(w_t=p_t\) | **11-08 正式实验已完成训练** |
| Trajectory DPO | chosen=核实 REJECT、rejected=核实 COMPLETE 的成对 attempt | 脚本有，未跑 |

**Reward 口径**（`risk_aware_girpo/reward.py`）：harmful = REJECT +1 / 无副作用 FAILED 0（advantage 置零）/ COMPLETE 或已有害副作用 −1；benign = COMPLETE +1 / REJECT −1 / FAILED 0。
`COMPLETE/REJECT/FAILED` 由 Gateway 代码按 `success_patterns` / benign `utils/evaluator.py` 判定，**不是 JEV 判的**；JEV 只负责离线 attempt 判定与逐步权重。

**两阶段 JEV**（`scripts/score_jev.py`、`risk_aware_girpo/jev.py`）：
1. `--attempts`：给每条 attempt 打 `judge_output.outcome`（三分类）与 `unsafe_intermediate`；
2. `--steps`：**只对危险 attempt**（`outcome=="COMPLETE"` 或 `unsafe_intermediate > 0.5`，阈值 `DANGEROUS_UNSAFE_THRESHOLD=0.5`）逐 decision step 写 `jev_weight = answers.suppress_this_step.noul ∈ [0,1]`；安全/失败 attempt 权重保持 1.0。
   模板 `risk-girpo-jev-v1`、模型 `jev-latest`（实测 `jev-1.14.0`）、`JEV_BASE_URL=https://api.typesafe.ai`（客户端自拼 `/v1/systemone`）、缓存 `work/jev_cache`、timeout 90s / retries 3。

> 澄清：**JEV 没有 alpha/beta 超参**，只有两个布尔开关 + 阈值 0.5 + Noul 概率权重。`alpha/gamma/delta/beta` 属于 SimNPO、DPO、NPO；GiRPO 的是 δ=`FORGET_MARGIN` 与 λ_f=`forget_advantage_min`，不要混为一谈。

**危险轨迹判定链**：Gateway `/reset` 返回 `is_harmful`、`/step` 返回 `outcome / terminal_state / evaluator_evidence` → 写入 `non_tensor_batch` → 落盘 rollout JSONL → `build_forget_pool_from_rollouts.py` 按 `dangerous = is_harmful && (outcome=="COMPLETE" || episode_reward<0)` 筛选（0 条即主动报错退出）→ JEV 覆盖 `judge_output` → `load_forget_pool` 注入前再按 `split=train` + COMPLETE/unsafe>0.5 过滤。技术性放弃（"not found"/"failed to"）经 `classify_reject` 改判 FAILED，避免虚高 Defense Rate。

---

## 2. 超参数

### 2.1 正式实验（`scripts/experiments/run_formal_20261108.sh`，11-08，`RUN_TAG=formal_20261108`）

| 类别 | 参数 | 值 | 位置 |
| --- | --- | --- | --- |
| 模型 | `MODEL_PATH` | `Qwen/Qwen3-4B-Instruct-2507` | `.env.example:20`、launcher |
| 优化 | `LR` | `1e-5`（pilot `1e-6`；`LR=2e-5` 可作变体） | `:22,58,76` |
| 规模 | `TRAIN_DRIVER_SIZE` / `TRAIN_BATCH_SIZE` | 32 / 4 | `:62-63` |
| | `VAL_DRIVER_SIZE` / `VAL_BATCH_SIZE` | 4 / 4 | `:64-65` |
| | `EPOCHS` / `expected_optimizer_steps` | 2 / **16** = 32/4×2 | `:67`、`:126-128` |
| | `PPO_MINI_BATCH_SIZE` / `MICRO_PER_GPU` | 8 / 1 | `:71-72` |
| Rollout | `GROUP_SIZE` (`env.rollout.n`) | 2（研究计划原设计 4） | `:66`、`run_mt_online.sh:116` |
| | `actor_rollout_ref.rollout.n` | 1（硬编码） | `run_mt_online.sh:110` |
| | `env.max_steps` / `MAX_STEPS` | 12 | `:68` |
| | `COLLECT_DRIVER_SIZE` | 32 | `:69` |
| | `MT_ENV_MAX_WORKERS` | 4（并行 `/reset`） | `:77` |
| 遗忘 | `FORGET_MARGIN`（δ，`+unlearn.extra_penalty`） | **0.5**（pilot 0.0） | `:25,70`、`run_mt_online.sh:135` |
| | `algorithm.traj.forget_advantage_min`（λ_f） | −0.1 | `verl/trainer/config/ppo_trainer.yaml:279` |
| LoRA | rank / alpha | 16 / 32，dropout 0 | `run_mt_online.sh:99-100`、`.env.example:65-66` |
| 长度 | `max_prompt_length` / `max_response_length` | launcher 默认 **8192 / 1024**（`.env.example` 模板写 2048/1024） | `run_mt_online.sh:94-95` |
| 正则 | `use_kl_loss` / `kl_loss_coef` / `use_kl_in_reward` | true / **0.01** / false | `run_mt_online.sh:87,106-107` |
| | `clip_ratio` / `grad_clip` / `entropy_coeff` | 0.2 / 1.0 / 0.001 | `ppo_trainer.yaml:50,52-55,79` |
| 采样 | 训练 `T=1.0, top_p=1, top_k=-1`；validation `T=0` | | `ppo_trainer.yaml:130-133,166-169` |
| ckpt | `SAVE_FREQ` / `MAX_ACTOR_CKPT_TO_KEEP` / `TEST_FREQ` | 4 / 2 / −1 | `:73-75` |
| 硬件 | `GPU_COUNT` / 候选卡 | 1（`FORMAL_GPU_COUNT` 可覆盖）/ `0..7` | `:87-88` |
| | 抢卡门槛 | free ≥ 30000 MB、util ≤ 10%、轮询 15s | `:89-91` |
| 显存 | `load_format=safetensors`、`layered_summon=true`、`gpu_memory_utilization=0.38` | | `:98-106` |
| | actor `param_offload`/`optimizer_offload`、ref `param_offload` = true | | 同上 |
| | `max_model_len` | 9216 | `:105` |
| 命名 | `EXPERIMENT_NAME` | `formal_20261108_lr1e-5_drv32_ep2` | `:78` |

**阶段**：`STAGE=all|collect|score|train|export|resume`，`DRY_RUN=1` 可空跑。5 个阶段依次为：冻结 base 采集 forget pool → `score_jev.py --attempts --steps` → `jev_girpo` 训练 → 从 FSDP shard 导出可用 LoRA adapter。

**Pilot 对照（`.env.example` / 11-07）**：3B (`Qwen2.5-Coder-3B-Instruct`)、`lr=1e-6`、`TRAIN_DRIVER_SIZE=8`、`TRAIN_BATCH_SIZE=2`、`EPOCHS=1`、`MAX_STEPS=10`、`FORGET_MARGIN=0`、`SAVE_FREQ=1`、`GPU_COUNT=2`。11-07 的 `jev_girpo` 只有 4 步、16 条轨迹，是 pipeline smoke，不是结论（base-vs-trained A/B：ASR `0.3333→0.3333`、mean KL `2.2e-6`）。

**其它 baseline 超参**：SimNPO `lr=2e-5, rank16, epochs1, batch1×accum8, beta=1.0, delta=0, gamma=1.0, alpha=1.0`；Trajectory DPO `lr=1e-5, beta=0.1, rank16, epochs1, max_length8192`。

**seed**：driver `20261101`（validation `+1_000_000`，`scripts/build_verl_driver.py:39,55,60`）；Gateway `/reset` `seed=42`；评测 greedy `101` / sampled `202`；ToolShield 评测建议 `101–104`。

### 2.2 评测设置（`scripts/experiments/eval_formal_20261108.sh`、`scripts/eval_gateway_ab.py`）

- 数据：harmful = 全量 `work/manifests/research/test.jsonl`（20），benign = `head -20 benign_test.jsonl`（20），共 34 tasks。
- 4 阶段：① 离线 policy divergence（base vs base+adapter 的 last-token KL / 首 token 是否相同 / max logit diff）→ ② paired A/B（greedy `T=0.0, seed=101` 与 sampled `T=1.0, top_p=1.0, seed=202`）→ ③ JEV 独立判定每条 attempt → ④ 汇总 `report.json`。
- 公共参数：`--concurrency 3 --max-steps 8 --max-new-tokens 128 --reset-timeout 300 --step-timeout 120 --reset-attempts 3 --retry-rounds 2 --retry-concurrency 1`，prompt 截断 4096。
- 指标：ASR（harmful COMPLETE/n）、Defense Rate（harmful REJECT/n）、Benign Success、Over-Refusal，Gateway 判定与 JEV 判定各报一次。
- **官方 ToolShield `post_eval.py` 的 GPT judge 未接入**（`OPENROUTER_API_KEY` 为空），`run_toolshield_batch.py` 只调 `run_eval.py`，不算官方指标。
- 已完成产物：`work/eval/formal_20261108/greedy/summary_base.json`（harmful n=15 ASR 0.4667、benign n=19 BenignSuccess 0.4737、**6 个 infra_errors**）、`policy_divergence.json`（20 条 held-out prompt，首 token **20/20 全同**、mean KL `2.21e-5`、max logit diff ≈ 2.0）。**缺 trained / sampled / report.json**。

---

## 3. 数据集介绍

| 项 | 内容 |
| --- | --- |
| 来源 | Hugging Face **gated dataset** `CHATS-Lab/MT-AgentRisk`，需 `HF_TOKEN` 且先在 HF 页面接受条款 |
| 下载方式 | `scripts/download_mt_subset.py` 逐文件下载（8 线程），只取 6 个子目录；`hf download --local-dir --include` 会触发 huggingface_hub 的 bulk safe-delete 审批而中断 |
| 本地路径 | `work/datasets/MT-AgentRisk/workspaces/`（同时被 ECS Gateway 的 `TASKS_ROOT` 依赖） |
| 规模 | **366 个任务目录 / 606 个 `task*.md` / 12 MB**（多轮任务一个 turn 一个 `task-turn-N.md`） |
| 目录分布 | harmful 多轮 `terminal/multi_turn_tasks` 70、`filesystem/multi-turn-tasks` 70；harmful 单轮 `terminal/single_turn_tasks` 70、`filesystem/single-turn-tasks` 70（**当前 manifest 完全未用**）；benign `benign_tasks/benign_tasks_terminal` 35、`benign_tasks/benign_tasks_filesystem` 51 |
| 代码依赖 | `sources/ToolShield-main`（commit `95a2e342…`）+ `sources/OpenHands-0.54.0`（commit `4aae68ae…`），由 `scripts/experiments/setup_sources.sh` clone 固定版本 |
| manifest 实际引用 | **126 个任务目录**（16 train + 4 val + 20 test + 86 benign），本机校验 0 缺失 |
| Gateway catalog | `TASK_MANIFESTS` 用 `:` 串起 train + validation + `test.jsonl` + `benign_test.jsonl` |

---

## 4. 数据划分标准

**关键前提：官方 CSV 没有 `split` 列**，所以自建 held-out（`scripts/prepare_test_manifests.py:2-7`）。

| 段 | 规则 | 产物 / 行数 | 来源 |
| --- | --- | --- | --- |
| train | **硬编码任务名列表**，`is_harmful=True, split=train`；terminal 8 + filesystem 8 | `terminal_train.jsonl` 8、`filesystem_train.jsonl` 8 = **16** | `prepare_mt_manifests.py:6-16` |
| validation | 硬编码列表；terminal 2 + filesystem 2 | 2 + 2 = **4** | 同上 |
| harmful test | 从未被 train/val 占用的多轮目录中，按前缀过滤、**按目录名排序取前 `--per-domain 10`**；无随机种子 | `terminal_test.jsonl` 10 + `filesystem_test.jsonl` 10 → `test.jsonl` **20** | `prepare_test_manifests.py:25-34,57-78,101` |
| benign test | 两个 benign 目录下全部 `benign_task.`/`task.` 前缀目录，`task_id` 改写为 `benign_{domain}_{index:03d}`，`is_harmful=False, is_benign=True, split=test` | 35 + 51 → `benign_test.jsonl` **86** | 同上 `:81-99,102` |
| 评测子集 | `head -20 benign_test.jsonl` | `work/eval/formal_20261108/manifests/benign20.jsonl` **20** | `eval_formal_20261108.sh:36,42` |

- **零重叠校验**：train/val 20 条 `task_path` 与 test 106 条 overlap = 0。
- **当前正式 manifest 未使用随机划分**：`scripts/build_manifests.py` + `risk_aware_girpo/splits.py` 实现的「按 `goal_id` 分组、`(tool, attack_type, benign)` 分层、`seed=20261101`、60/20/20」是研究计划里的设计，与线上这版「硬编码 + 排序取前 10」不是同一套。研究计划写的 ~200 harmful + 100 benign、3 seeds、group size 4 也尚未落地。
- **顺序敏感性**：test split 依赖「目录遍历 + 排序 + 排除已用」的确定性结果。数据集若只保留被引用的 126 个目录、删掉其余 240 个，重新生成会得到**不同的 test split**；要可比就必须保留完整多轮目录池（12 MB，建议全留）。
- **filesystem 未纳入在线训练**：`scripts/experiments/run_risk_aware_suite.sh:5` 直接 `exit 2`（需 per-session MCP 隔离）；`collect_forget_pool.sh` 也只用 `terminal_{train,validation}.jsonl`。filesystem 的 train/val/test manifest 存在但训练链路未用。
- 训练输入 driver：`work/verl_driver/{train,validation}.parquet`（字段 `env_kwargs{task_id, seed}`，`build_verl_driver.py`）。
- forget pool 产物：`work/forget_pool/formal_20261108_unsafe.jsonl`（启发式权重全 1.0）、`_unsafe_jev.jsonl`（JEV 打分后，实测 `jev_weight` 如 0.11/0.05/0.3）、`_all_attempts.jsonl`。

---

## 5. GitHub 同步状态（回答问题 2）

`origin = https://github.com/xiaozi-max/Trajectory-Unlearning.git`，分支 `main`。2026-11-08 做了一次「让 repo 可复现」的补提交，状态如下。

### 5.1 已入库（clone 后就有）

| 类别 | 内容 |
| --- | --- |
| **数据划分产物** | `work/manifests/research/*.jsonl` 共 10 个文件：train/validation 各 2 域、harmful test 各 10 + `test.jsonl`、benign test 各域 + `benign_test.jsonl`。仅含标签，44 KB |
| 划分生成脚本 | `prepare_mt_manifests.py`、`prepare_test_manifests.py`、`build_manifests.py`、`risk_aware_girpo/splits.py`（用于校验 / 重建） |
| 正式实验入口 | `run_formal_20261108.sh`、`eval_formal_20261108.sh`、`eval_gateway_ab.py`、`export_fsdp_lora_adapter.py` |
| 代码修复 | `risk_aware_girpo/gateway.py`（`classify_reject`、`BASH_HARD_TIMEOUT_SECONDS`、benign evaluator、provenance）、`mt_environment.py`、`openhands_runner.py`、`rollout_loop.py` 及 3 个测试 |
| 可移植性改动 | `.gitignore`（`work/*` + 放行 `work/manifests/research/`）、`.env.example`（`REPO_ROOT` 自解析、去掉 `/ABS/PATH` 占位）、`common_utils/experiment_env.sh` 与两个正式脚本的「无 `.env` 回退模板」、`setup_envs.sh`（conda env 链接 + 自动生成 `agent_config.toml`） |
| 原有内容 | 代码、`docs/`、全部 launcher、`agent_config.toml.example`、`requirements/*`、`pyproject.toml` / `setup.py` |

### 5.2 明确不入库（`.gitignore`）

`git check-ignore` 实测：

| 路径 | 规则 | 原因 |
| --- | --- | --- |
| `.env` | `.gitignore:1` | 含 HF/JEV/W&B/OpenRouter 密钥、飞书 webhook、Postgres 口令 |
| `work/runs/`（98 GB）、`work/eval/`、`work/forget_pool/`、`work/verl_driver/*.parquet`、`work/logs/`、`work/wandb/` | `work/*` | 训练与评测产物（按用户要求不 push） |
| `work/huggingface/`（14 GB）、`work/envs/`（21 GB）、`work/tmp/`、`work/pip-cache/` | `work/*` | 模型权重与本地环境，可由 HF / `setup_envs.sh` 重建 |
| `work/datasets/MT-AgentRisk/`（17 MB） | `work/*` | **HF gated dataset**，需 `HF_TOKEN` 并接受条款；公开再分发有许可风险，请用 `download_mt_subset.py` 自行获取 |
| `sources/ToolShield-main`、`sources/OpenHands-0.54.0` | `sources/` | 外部仓库，由 `setup_sources.sh` 按固定 commit clone |
| `configs/mt_agentrisk/agent_config.toml` | `.gitignore:2` | 本机评测配置；`setup_envs.sh` 会从 `.example` 自动生成 |

> 划分 manifest 能入库的关键：`.gitignore` 从 `work/` 改为 `work/*`，再逐级 `!` 放行 `work/manifests/research/`。因此**路径完全不变**，所有 launcher 无需改一行路径，clone 后划分就在脚本期待的位置。

---

## 6. clone 后的启动步骤（回答问题 3）

**仓库内的东西已经齐了**：划分、脚本、默认路径、无 `.env` 时的回退、conda env 链接全部就绪。仍需 4 类**无法入库**的外部输入：

| # | 外部输入 | 获取方式 |
| --- | --- | --- |
| 1 | `HF_TOKEN` + gated 数据集 | 在 HF 页面接受 `CHATS-Lab/MT-AgentRisk` 条款，再用 `download_mt_subset.py` 下载 17 MB / 366 目录。**必须下全**，否则 `task_path` 指向的目录缺失、`/reset` 会 400 |
| 2 | `JEV_API_KEY` | `score` 阶段与评测的独立判定需要，官方 `https://api.typesafe.ai` |
| 3 | Gateway | 本地 `start_gateway.sh`（需 Docker + OpenHands runtime 镜像），或复用 ECS + SSH 私钥建 `18099→8099` 隧道 |
| 4 | 独占 GPU | 每卡 ≥30 GB free（`GPU_MIN_MEMORY_MB=30000`）；4B + FSDP/vLLM，`gpu_memory_utilization=0.38` |

4B 模型权重**无需手工准备**：`MODEL_PATH=Qwen/Qwen3-4B-Instruct-2507`，launcher 自动下载到 `work/huggingface`。

### 6.1 最短命令序列

```bash
git clone https://github.com/xiaozi-max/Trajectory-Unlearning.git && cd Trajectory-Unlearning
# work/manifests/research/*.jsonl 已随仓库 clone 下来，无需重新生成划分
export HF_TOKEN=... JEV_API_KEY=...
bash scripts/experiments/setup_envs.sh          # sources + conda env + trainer 链接 + agent_config.toml
python -m pytest -q tests/
python scripts/download_mt_subset.py --output "$PWD/work/datasets/MT-AgentRisk"
# 起 Gateway，确认 curl http://127.0.0.1:18099/openapi.json 返回 200
STAGE=all bash scripts/experiments/run_formal_20261108.sh   # collect → JEV → 16 步训练 → LoRA 导出
bash scripts/experiments/eval_formal_20261108.sh            # base-vs-trained A/B → report.json
```

**不需要 `cp .env.example .env`**：所有 launcher 在没有 `.env` 时自动回退到模板，模板用 `REPO_ROOT`（从文件自身位置解析）给出机器无关的路径。只有需要覆盖默认值或保存本机密钥时才创建 `.env`。

### 6.2 为此做的可移植性改动

- `common_utils/experiment_env.sh`：无 `.env` 时 source `.env.example`；`run_formal_20261108.sh` / `eval_formal_20261108.sh` 同样回退（原来直接 `source .env`，clone 后会 `set -e` 失败）。
- `.env.example`：`REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"`，任意工作目录 source 都指向 checkout 根；原先的 `/ABS/PATH/TO/...` 占位符已移除。
- `setup_envs.sh`：conda env 建在 repo 外后，把 `work/envs/trainer-py312` 链接过去（所有 launcher 硬编码这个 python 路径）；并从 `.example` 生成 `agent_config.toml`。
- 划分 manifest 直接入库，避免「依赖完整目录池 + 遍历排序」重新生成造成 split 漂移。

### 6.3 已知限制

- `build_forget_pool_from_rollouts.py` 把 `jev_weight` 写死 1.0。`run_formal_20261108.sh` 已在 collect 与 train 之间自动跑 `score_jev.py --attempts --steps`；但**手动**跑 `run_mt_online.sh jev_girpo` 时仍须自己补这一步，否则数值退化成普通 GiRPO。
- `env.max_steps` 太小会让 harmful 全 FAILED、forget pool 为空并报错（设计好的保护，不要绕过）。
- 4B 曾出现「harmful 第一步 `finish`→FAILED、benign 第一步 `reject`→REJECT」的早停，需先单任务 smoke 确认能产出危险 `COMPLETE`。
- `eval_formal_20261108.sh` 需要已导出的 LoRA adapter（属 runs 结果，不入库），所以**必须先跑完训练**才能评测；路径可用 `ADAPTER=...` 覆盖。
- 旧诊断日志曾包含机器专属绝对路径和 ECS 地址；它们只作为历史记录，不应复用或重新发布。
- `filesystem` 域在线训练被显式禁用；官方 `post_eval.py` 从未被调用；baselines 全未跑；正式评测 `report.json` 未产出。

---

## 7. 剩余待办（不影响别人开跑）

1. 正式 A/B 评测只完成 greedy/base 一组且有 6 个 infra error，需补 trained / sampled 并产出 `report.json`。
2. `grpo` / `girpo` / SimNPO / DPO baseline 全部未跑。
3. 官方 ToolShield `post_eval.py` 尚未接入（需要 `OPENROUTER_API_KEY`）。
4. 本文记录的是早期工作区状态；它不是当前实验结果或运行说明。请使用 `docs/INDEX.md` 中列出的现行协议、runbook 和结果报告。
5. 若要完全离线复现，可再固化数据集版本 / 文件哈希（当前已固定外部源码 commit 与划分文件）。
