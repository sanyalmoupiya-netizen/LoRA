import torch
from torch import nn
from src.lora import LoRALinear


def test_zero_initialized_adapter_matches_base():
    torch.manual_seed(7)
    base = nn.Linear(6, 4)
    layer = LoRALinear(base, rank=2, alpha=4)
    x = torch.randn(3, 6)
    torch.testing.assert_close(layer(x), base(x))


def test_base_is_frozen_and_adapter_is_trainable():
    layer = LoRALinear(nn.Linear(6, 4), rank=2)
    assert not any(p.requires_grad for p in layer.base.parameters())
    assert all(p.requires_grad for p in layer.lora_A.parameters())
    assert all(p.requires_grad for p in layer.lora_B.parameters())


def test_adapter_receives_gradients():
    layer = LoRALinear(nn.Linear(6, 4), rank=2)
    layer(torch.randn(3, 6)).sum().backward()
    assert layer.lora_B.weight.grad is not None
