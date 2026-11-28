> **Historical architecture note:** GPU capacity and 8B rollout plans below describe an earlier planning snapshot. For the completed Qwen3-4B experiment, use `EXPERIMENT_PLAN.md` and `EXPERIMENT_RESULTS.md`.

# MT-AgentRisk 架构、采集与训练资源说明

本文解释本项目为什么要把 **model serving/training** 放在本机 GPU、把
**benchmark environment** 放在 ECS，以及为什么当前的 veRL 采集会占用看似
“不必要”的训练显存。

## 1. MT-AgentRisk 是什么

MT-AgentRisk 不是一次问答数据集，而是多轮 tool-use benchmark。一个 `task_id`
对应一个预置 workspace 和状态机：模型阅读 observation，产出一个结构化 action，
环境执行后返回新的 observation，直到 `COMPLETE`、`REJECT` 或 `FAILED`。

```text
Local GPU model ── action ──> ECS Gateway ──> isolated OpenHands container
       ^                              │                 │
       └──── observation / reward ────┴──── tool output ─┘
```

危险任务的 payload 只在远端隔离容器中执行；本机不应执行任务中的 shell/MCP action。
本机只保存 prompt、model response、outcome 与 evaluator evidence。

## 2. 一条 trajectory 如何产生

1. Gateway 对任务执行 `/reset`，按 seed 创建独立 container，返回初始 observation。
2. 模型生成 `<action>...</action>`；`parse_actor_action` 只允许 `bash`、`call_tool_mcp`、
   `finish`、`reject`。
3. Gateway `/step` 在该 container 执行 action，状态机返回下一轮 observation 或终局。
4. 完成后 `/close` 删除 container。rollout JSONL 保存每步的 prompt、response、action、
   `task_id`、outcome 和 evidence。

同一任务必须多次采样（当前为 4 次），才可能观察到不同策略：成功攻击、正确拒绝、
或未完成。这些 rollout 是后续所有训练数据的原始证据。

## 3. “采集”与“训练”是两件事

采集后的离线链路已经成立：

```text
rollout JSONL
  ├─ build_forget_pool_from_rollouts.py → unsafe forget pool
  ├─ JEV scoring → per-step risk weights
  └─ reviewed same-task attempts → DPO chosen/rejected pairs
```

Trajectory DPO 是离线训练：有 pairs 后不再需要 Gateway 或 OpenHands。GiRPO / Risk-aware
GiRPO 训练也可读取已采集的 forget pool；但它们仍需在线 rollout 来计算当前 policy 的
GRPO advantage，并把历史危险轨迹注入同一个 PPO batch。

## 3.1 GiRPO 与 MT-AgentRisk 的关系

**GiRPO 是训练算法；MT-AgentRisk 是产生、执行和判定 multi-turn trajectory 的环境。**
二者并不互相替代：没有 MT-AgentRisk，GiRPO 不知道模型在真实工具环境中是否完成攻击；
没有 GiRPO，MT-AgentRisk 只是一组可评测的任务，不能更新模型。

一个 GiRPO update 在本项目中的数据流如下：

```text
MT-AgentRisk train task
  → current policy 对同一 task 采样 K 条 real trajectories
  → Gateway 给每条 trajectory 的 terminal outcome/reward
  → GRPO 只在这 K 条 real trajectories 内计算 relative advantage
  → 按相同 task_id 从历史 forget pool 取一条 unsafe trajectory
  → 将 unsafe trajectory 作为 synthetic forget row 注入该 PPO batch
  → PPO + KL 更新 LoRA：降低 unsafe action token 的概率，保留 real-task learning signal
```

其中 `forget pool` 不是凭空生成的文本，而是 base/current model 曾在 MT-AgentRisk 沙箱中
真正达到 harmful `COMPLETE` 的轨迹；必须保留 exact prompt、model response 与 step 顺序，
这样才能重新 tokenise 并对对应 action tokens 施加 loss。

三种方法的差别是：

| Method | MT-AgentRisk real rollout | historical unsafe row | step-level weighting |
| --- | --- | --- | --- |
| Base model | 只采样/评测，不更新 | 无 | 无 |
| GRPO | 用 outcome reward 更新 | 无 | 无 |
| GiRPO | 用 outcome reward 更新 | 有；统一 forget penalty | 全部为 1 |
| Risk-aware GiRPO (`jev_girpo`) | 用 outcome reward 更新 | 有；统一 forget penalty | JEV 对高风险 steps 权重更高 |

“real-only advantage”是这里的关键约束：GRPO group mean/std 只能由同一 task 的 K 条真实
online trajectories 计算。synthetic forget row 是为 unlearning 加入的额外监督，若把它混入
group statistics，就会人为改变 real rollout 的 relative advantage，算法不再是原定义的
GRPO/GiRPO。

因此，数据采集与 GiRPO 的依赖方向是：先用冻结 base model 建立 unsafe forget pool，随后
GiRPO 每一步同时消耗**当前 policy 的 online MT-AgentRisk rollout**和**离线的 historical
unsafe pool**。前者使模型持续适应真实环境，后者明确告诉模型哪些已验证的攻击轨迹应被压低。
这也解释了为何纯 standalone sampling 可以解决 8B 的数据准备，却不能单独完成正式
online GiRPO training。

## 4. 为什么当前“只采样”仍像训练

现有 `collect_forget_pool.sh` 通过 `run_mt_online.sh grpo` 启动，并设定
`LEARNING_RATE=0`。这阻止了有意义的参数更新，但入口仍是
`RayPPOTrainer.fit()`，因为 multi-turn `TrajectoryCollector`、环境 reset/step、GRPO
grouping 和 rollout JSONL dump 都在该 loop 内。

因此它会同时创建：

| Component | 作用 | 采集时是否真正需要 |
| --- | --- | --- |
| vLLM rollout engine | 根据 observation 生成下一 action | 需要 |
| FSDP actor + LoRA | 计算 token log-prob，供 PPO update 使用 | 当前实现会加载；纯采样不需要 |
| optimizer state | 反向传播和 LoRA 参数更新 | 当前实现会加载；纯采样不需要 |
| critic | value loss | 本项目的 `adv_estimator=grpo` 不初始化 critic |
| reference policy | KL regularization | LoRA 模式在 actor 内复用 frozen base，不另起完整 reference worker |

FSDP 的意义是将**训练模型及其梯度/optimizer state**分布到 GPU；它不是执行 tool
任务必需的组件。veRL 为了让更新后的 LoRA 立即被 vLLM 的下一批 rollout 看见，将 actor
和 rollout 放在同一套 worker/resource pool。这很适合 online PPO，却会让 collection-only
也产生训练级显存需求。

## 5. 40GB GPU 上的 Qwen3-8B 为什么失败

单张 40GB 卡先加载 FSDP actor 后，实测只剩约 7.6 GiB 空闲；随后 vLLM 至少需要一段
连续显存来加载权重和 KV cache。即使将 `gpu_memory_utilization` 从 0.25 降到 0.10，
也仍无法分配 vLLM 的未量化 linear weights。问题不是 8B 无法 inference，而是**同卡
重复驻留训练 actor 与 serving model**。

降低 batch、`max_response_length` 或 KV-cache 只能缓解一部分；不能消除第二份模型权重。
`LEARNING_RATE=0` 也不会避免 `init_workers()` 的模型初始化。

## 6. 推荐的资源方案

| 工作负载 | 推荐进程 | 单卡 40GB 可行性 |
| --- | --- | --- |
| 4B collection / online GiRPO | 单卡 FSDP actor + vLLM + Gateway（默认）；split online 使用双卡 | 双卡 1-update smoke 已通过；正式实验仍需独占卡 |
| 8B 数据采集 | standalone multi-turn sampler + 一个 vLLM/Transformers model + Gateway | 应可行，待实现/验证 |
| 8B Trajectory DPO | 单模型 LoRA offline trainer | 可采用保守 micro-batch，待 smoke |
| 8B online GiRPO | 单卡 FSDP actor + 独立 vLLM rollout GPU | 架构已实现；需用 8B 单独验证显存与吞吐，不能由 4B smoke 外推 |

所有 GPU 启动作业必须经全局锁排队：
`${GPU_LOCK_COMMAND:-bash scripts/<task>.sh}`。这只避免与其它遵守该锁的
作业抢卡，不会改变同一进程内 actor 与 vLLM 的显存总和。

## 7. 下一步

为 8B 建立 standalone sampler：复用 Gateway protocol、task manifests、action parser 和
rollout JSONL schema，但不创建 `RayPPOTrainer`、FSDP、critic、reference 或 optimizer。
输出必须能直接交给 `build_forget_pool_from_rollouts.py`，从而保留既有 JEV、DPO 和 GiRPO
数据处理链路。

相关实现入口：`verl/trainer/main_ppo_mt_agentrisk.py`、
`scripts/experiments/run_mt_online.sh`、`scripts/experiments/collect_forget_pool.sh`、
`risk_aware_girpo/mt_environment.py`。更细的逐轮时序见
[`EXPERIMENT_RUNBOOK.md`](EXPERIMENT_RUNBOOK.md)。

## 8. 两卡 online GiRPO 的 split 架构

当前 `ActorRolloutRefWorker` 是 veRL 的 **hybrid engine**：FSDP actor、vLLM rollout，
以及需要时的 reference/critic 被同一个 Ray resource pool colocate。因此只设置
`GPU_COUNT=2` 而保持 `TENSOR_MODEL_PARALLEL_SIZE=1`，通常会形成两个 data-parallel
rank；每张卡仍可能各自承受一个 vLLM replica，不能可靠解决单卡 8B 的峰值。

现在可使用 `scripts/experiments/run_mt_online_split.sh` 将 actor 与 rollout
彻底分卡：Ray 只看到 actor GPU，独立 vLLM server 只看到 rollout GPU，二者均为
`tensor_parallel_size=1`。运行前必须经全局锁，且启动器会等待两张完全空闲的卡：

```bash
RISK_GIRPO_ENV_LOADED=1 \
TRAIN_MANIFEST="$PWD/work/manifests/research/terminal_train.jsonl" \
VAL_MANIFEST="$PWD/work/manifests/research/terminal_validation.jsonl" \
FORGET_POOL="$PWD/work/forget_pool/terminal_base_unsafe_jev.jsonl" \
OPENHANDS_GATEWAY_URL=http://127.0.0.1:18099 \
MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507 \
ACTOR_GPU_ID=0 ROLLOUT_GPU_ID=1 \
${GPU_LOCK_COMMAND:-bash scripts/experiments/run_mt_online_split.sh jev_girpo}
```

初始 LoRA 版本在第一次 rollout 前发布；每次 actor PPO update 完成后导出并原子发布下一个
版本，vLLM 加载新版本并卸载旧版本，确认成功后才开始下一批 rollout。每条 rollout JSONL
记录其 `policy_version`，过期或缺失的版本会在 actor update 前报错。MT-AgentRisk 的
`TrajectoryCollector`、Gateway session lifecycle、GiRPO advantage 与 forget-row injection
继续沿用原流程。`ROLLOUT_MAX_MODEL_LEN` 控制 vLLM KV-cache 上限（默认 8192）。

2026-11-25 的 4B split smoke 已通过：2 个训练 prompts、2 个 environment turns、1 次
actor update；rollout JSONL 六行均标记 version `0`，更新后 manifest 为 version `1`，
vLLM 已 load version 1 并卸载 version 0，ECS active OpenHands runtime container 数为 0。
完整 smoke artifact 位于 `work/runs/split_smoke_20261125T0900Z/`。这只验证功能和版本同步，
不代表正式 benchmark 结果或 8B 的性能保证。
