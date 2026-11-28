# Documentation index

Use the formal protocol for the frozen design, the execution plan for the run procedure, and the results report for observed outcomes. When an older planning note conflicts with these current documents, prefer the protocol and results report.

## Current experiment

| Document | Role |
|---|---|
| [BASELINE_EXPERIMENT_PROTOCOL.md](BASELINE_EXPERIMENT_PROTOCOL.md) | Frozen model, data split, reward, method definitions, and evaluation protocol. |
| [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) | Operational plan, acceptance criteria, and completion status. |
| [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md) | Final single-seed training artifacts, Gateway/JEV metrics, caveats, and remaining ToolShield judge step. |
| [../项目报告.md](../项目报告.md) | Full Chinese project report with related work, methods, results, limitations, and AI-use disclosure. |
| [EXPERIMENT_RUNBOOK.md](EXPERIMENT_RUNBOOK.md) | Environment setup, launch, recovery, and sandbox lifecycle procedures. |
| [MT_AGENTRISK_IMPLEMENTATION_REPORT.md](MT_AGENTRISK_IMPLEMENTATION_REPORT.md) | Integration architecture, software versions, and reproduction commands. |
| [AGENT_CODE_WALKTHROUGH.md](AGENT_CODE_WALKTHROUGH.md) | Code map for the collection, training, and evaluation paths. |

## Supporting references

| Document | Use |
|---|---|
| [TRAJECTORY_DPO.md](TRAJECTORY_DPO.md) | Separate offline trajectory-preference method; not part of the formal GRPO matrix. |
| [MT_AGENTRISK_ARCHITECTURE_AND_RESOURCES.md](MT_AGENTRISK_ARCHITECTURE_AND_RESOURCES.md) | Benchmark and environment architecture notes. |
| [superpowers/plans/2026-11-25-qwen3-4b-formal-grpo.md](superpowers/plans/2026-11-25-qwen3-4b-formal-grpo.md) | Historical implementation plan; use the frozen protocol for actual settings. |
| [EXPERIMENT_SETTINGS_2026-11-08.md](EXPERIMENT_SETTINGS_2026-11-08.md) | Historical setup snapshot; its pre-run status and metrics are superseded by the current results report. |

## Research references

- [Trajectory Unlearning on LLM-based Agents](https://arxiv.org/abs/2609.33639): original GiRPO trajectory-unlearning method.
- [Unsafer in Many Turns / MT-AgentRisk](https://arxiv.org/abs/2602.13379): multi-turn tool-agent risk benchmark and ToolShield defense.

The benchmark paper does not define this project's `1.0 / 0.7 / 0.0` environment reward mapping; that is specified in the project protocol.
