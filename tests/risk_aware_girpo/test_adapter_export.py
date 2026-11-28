import pytest


def test_extract_lora_adapter_state_returns_peft_tensors():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from risk_aware_girpo.adapter_export import extract_lora_adapter_state

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)

        def forward(self, inputs):
            return self.proj(inputs)

    model = peft.get_peft_model(
        TinyModel(),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], task_type="FEATURE_EXTRACTION"),
    )

    adapter_state = extract_lora_adapter_state(model.state_dict())

    assert adapter_state
    assert all("lora_" in key for key in adapter_state)
    assert all(tensor.device.type == "cpu" for tensor in adapter_state.values())


def test_extract_lora_adapter_state_fails_closed_on_empty_state():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from risk_aware_girpo.adapter_export import extract_lora_adapter_state

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)

        def forward(self, inputs):
            return self.proj(inputs)

    model = peft.get_peft_model(
        TinyModel(),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], task_type="FEATURE_EXTRACTION"),
    )

    with pytest.raises(RuntimeError, match="no LoRA tensors"):
        extract_lora_adapter_state({})


def test_extract_lora_adapter_state_normalizes_wrapped_fsdp_module_names():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from risk_aware_girpo.adapter_export import extract_lora_adapter_state

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)

        def forward(self, inputs):
            return self.proj(inputs)

    model = peft.get_peft_model(
        TinyModel(),
        peft.LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], task_type="FEATURE_EXTRACTION"),
    )
    source_state = model.state_dict()
    wrapped_state = {
        key.replace("base_model.model.proj", "base_model.model.model.layers.0.self_attn.q_proj"): value
        for key, value in source_state.items()
        if "lora_" in key
    }

    adapter_state = extract_lora_adapter_state(wrapped_state)

    assert "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight" in adapter_state
    assert "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight" in adapter_state
