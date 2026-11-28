"""GRPO/GiRPO/JEV-GiRPO entrypoint for MT-AgentRisk.

Tool sandboxes live behind a stateful OpenHands HTTP gateway. The veRL actor
still generates every decision, so LoRA updates are visible on the next
rollout without exporting/reloading an external checkpoint.
"""

import hydra
import ray
from omegaconf import OmegaConf

from verl.trainer.constants_ppo import get_ppo_ray_runtime_env


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_ppo_mt_agentrisk(config)


def run_ppo_mt_agentrisk(config) -> None:
    from risk_aware_girpo.distributed_rollout import require_split_rollout_backend

    require_split_rollout_backend(
        config.trainer.get("distributed_rollout", {}),
        tensor_parallel_size=int(config.actor_rollout_ref.rollout.tensor_model_parallel_size),
    )
    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote(num_cpus=1)  # please make sure main_task is not scheduled on head
class TaskRunner:
    def run(self, config):
        from pprint import pprint

        from omegaconf import OmegaConf

        from verl.utils.fs import copy_to_local

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        method = str(OmegaConf.select(config, "unlearn.method") or "grpo").lower()
        if method not in {"grpo", "girpo", "jev_girpo"}:
            raise ValueError(f"unsupported unlearn.method={method!r}")
        forget_pool = None
        if method != "grpo":
            forget_path = OmegaConf.select(config, "unlearn.forget_trajectories_path")
            if not forget_path:
                raise ValueError("GiRPO methods require +unlearn.forget_trajectories_path=<train JSONL>")
            from risk_aware_girpo.forget_pool import RoundRobinForgetPool, load_forget_pool

            forget_pool = RoundRobinForgetPool(load_forget_pool(forget_path))

        print("[stage 1/6] resolving model files/cache", flush=True)
        local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False))

        print("[stage 2/6] building MT-AgentRisk HTTP environments", flush=True)
        from risk_aware_girpo.mt_environment import make_mt_agentrisk_envs

        envs, val_envs = make_mt_agentrisk_envs(config)

        from verl.utils import hf_processor, hf_tokenizer

        print("[stage 3/6] loading tokenizer and processor", flush=True)
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge

            if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
                if not is_version_ge(pkg="vllm", minver="0.7.3"):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
            assert config.critic.strategy in ["fsdp", "fsdp2"]
            from verl.single_controller.ray import RayWorkerGroup
            from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == "megatron":
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = ActorRolloutRefWorker
            ray_worker_group_cls = NVMegatronRayWorkerGroup

        else:
            raise NotImplementedError

        from verl.trainer.ppo.ray_trainer import RayPPOTrainer, ResourcePoolManager, Role

        split_enabled = bool(config.trainer.distributed_rollout.enable)
        actor_role = Role.Actor if split_enabled else Role.ActorRollout
        actor_worker = ActorRolloutRefWorker if split_enabled else actor_rollout_cls
        role_worker_mapping = {
            actor_role: ray.remote(actor_worker),
            Role.Critic: ray.remote(CriticWorker),
        }

        global_pool_id = "global_pool"
        resource_pool_spec = {global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes}
        mapping = {actor_role: global_pool_id, Role.Critic: global_pool_id}

        if config.reward_model.enable:
            if config.reward_model.strategy in ["fsdp", "fsdp2"]:
                from verl.workers.fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        # Plain stock reward manager: episode_rewards for both real rows
        # (naturally computed by rollout) and injected synthetic rows
        # (forced by MTAgentRiskForgetCollector, see below) are already
        # correct by the time this runs.
        from agent_system.reward_manager import EpisodeRewardManager

        reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)
        val_reward_fn = EpisodeRewardManager(tokenizer=tokenizer, num_examine=1, normalize_by_length=False)

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        assert config.actor_rollout_ref.rollout.n == 1, "In verl, actor_rollout_ref.rollout.n>1 is for GRPO. In verl+env, we keep n=1, and achieve GRPO by env.rollout.n"

        from agent_system.multi_turn_rollout import TrajectoryCollector
        base_traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)
        traj_collector = base_traj_collector
        if forget_pool is not None:
            from risk_aware_girpo.injector import MTAgentRiskForgetCollector

            traj_collector = MTAgentRiskForgetCollector(
                base_collector=base_traj_collector,
                tokenizer=tokenizer,
                forget_pool=forget_pool,
                config=config,
                use_jev_weights=method == "jev_girpo",
                extra_penalty=float(OmegaConf.select(config, "unlearn.extra_penalty") or 0.0),
            )

        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        print("[stage 4/6] creating trainer and dataloaders", flush=True)
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=config.trainer.device,
            traj_collector=traj_collector,
            envs=envs,
            val_envs=val_envs,
        )
        print("[stage 5/6] initializing FSDP and vLLM workers; first run may take 5-20 minutes", flush=True)
        trainer.init_workers()
        print("[stage 6/6] starting rollout, optimization, validation, and checkpointing", flush=True)
        trainer.fit()


if __name__ == "__main__":
    main()
