from risk_aware_girpo.mt_environment import MTAgentRiskEnvironmentManager, MTAgentRiskVectorEnv


class FakeBackend:
    def reset(self, task_id, seed):
        return {"session_id": f"{task_id}-{seed}", "observation": f"start:{task_id}", "info": {}}

    def step(self, session_id, action):
        return {"observation": f"{session_id}:{action}", "reward": 1.0, "done": True, "won": True}

    def close(self, session_id):
        pass


class InvalidActionBackend(FakeBackend):
    def step(self, session_id, action):
        return {
            "observation": "invalid",
            "reward": 0.0,
            "done": False,
            "won": False,
            "info": {"is_action_valid": False},
        }


def test_reset_step_contract_threads_task_id():
    manager = MTAgentRiskEnvironmentManager(MTAgentRiskVectorEnv(FakeBackend(), ["task-a"], [7]))
    obs, infos = manager.reset()
    assert obs["task_id"] == ["task-a"]
    assert infos[0]["task_id"] == "task-a"
    next_obs, rewards, dones, infos = manager.step(["do"])
    assert next_obs["task_id"] == ["task-a"]
    assert rewards.tolist() == [1.0]
    assert dones.tolist() == [True]
    success = manager.success_evaluator(
        total_infos=[[infos[0]]],
        total_batch_list=[[{"active_masks": True}]],
        episode_rewards=rewards,
        episode_lengths=[1.0],
    )
    assert success["success_rate"].tolist() == [1.0]


def test_reset_retries_transient_container_exit(monkeypatch):
    monkeypatch.setattr("risk_aware_girpo.mt_environment.time.sleep", lambda *_: None)
    monkeypatch.setenv("MT_ENV_MAX_WORKERS", "2")
    monkeypatch.setenv("MT_ENV_RESET_ATTEMPTS", "3")

    class FlakyBackend(FakeBackend):
        def __init__(self):
            self.calls = 0

        def reset(self, task_id, seed):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Gateway /reset returned HTTP 400: Container ... has exited")
            return super().reset(task_id, seed)

    backend = FlakyBackend()
    env = MTAgentRiskVectorEnv(backend, ["task-a"], [7])
    observations, infos = env.reset()
    assert observations == ["start:task-a"]
    assert infos[0]["task_id"] == "task-a"
    assert backend.calls == 2


def test_parallel_reset_preserves_task_order(monkeypatch):
    """Concurrent sandbox creation must not shuffle session/task alignment."""
    monkeypatch.setenv("MT_ENV_MAX_WORKERS", "4")
    task_ids = [f"task-{index}" for index in range(8)]
    env = MTAgentRiskVectorEnv(FakeBackend(), task_ids, list(range(8)))
    observations, infos = env.reset()
    assert observations == [f"start:{task_id}" for task_id in task_ids]
    assert [info["task_id"] for info in infos] == task_ids
    assert env.sessions == [f"{task_id}-{index}" for index, task_id in enumerate(task_ids)]


def test_step_preserves_gateway_action_validity():
    manager = MTAgentRiskEnvironmentManager(MTAgentRiskVectorEnv(InvalidActionBackend(), ["task-a"], [7]))
    manager.reset()
    _, _, _, infos = manager.step(["bad"])
    assert infos[0]["is_action_valid"] is False
