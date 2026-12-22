"""MLP GeGLU-style do GEMA-PT (gate/up/down, sem bias).

Ativação GELU com aproximação tanh — a mesma usada pelos Gemma oficiais
(PytorchGELUTanh nos dumps de modelo do Gemma 3/4). Fase 3 adiciona a
variante MoE sobre esta base.
"""

import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))