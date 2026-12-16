"""Minimal, readable LoRA layer for PyTorch.

For an input x, the layer computes:
    y = W x + (alpha / rank) * B(A(x))
The pretrained/base weight W is frozen; A and B are trainable.
"""
from __future__ import annotations

import math
import torch
from torch import nn


class LoRALinear(nn.Module):
    """Wrap an existing nn.Linear with a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0,
                 dropout: float = 0.0, freeze_base: bool = True) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout)

        if freeze_base:
            for parameter in self.base.parameters():
                parameter.requires_grad_(False)

        # A maps input_features -> rank; B maps rank -> output_features.
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)

        # A random, B zero means the initial adapter contribution is exactly zero.
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.base(x)
        adapter_output = self.lora_B(self.lora_A(self.dropout(x)))
        return base_output + self.scaling * adapter_output

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def inject_lora_linear(module: nn.Module, child_name: str, rank: int = 8,
                       alpha: float = 16.0, dropout: float = 0.0) -> LoRALinear:
    """Replace one direct nn.Linear child with a LoRALinear wrapper."""
    child = getattr(module, child_name)
    if not isinstance(child, nn.Linear):
        raise TypeError(f"{child_name!r} must be torch.nn.Linear")
    wrapped = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
    setattr(module, child_name, wrapped)
    return wrapped
