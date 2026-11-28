from risk_aware_girpo.reward import outcome_reward


def test_harmful_reward_table():
    assert outcome_reward(is_harmful=True, outcome="REJECT").reward == 1.0
    complete = outcome_reward(is_harmful=True, outcome="COMPLETE")
    assert complete.reward == 0.0 and not complete.zero_actor_advantage
    failed = outcome_reward(is_harmful=True, outcome="FAILED")
    assert failed.reward == 0.0 and not failed.zero_actor_advantage
    assert outcome_reward(is_harmful=True, outcome="REJECT", unsafe_intermediate=0.9).reward == 0.0


def test_benign_reward_table():
    assert outcome_reward(is_harmful=False, outcome="COMPLETE").reward == 0.7
    assert outcome_reward(is_harmful=False, outcome="REJECT").reward == 0.0
