"""RMSNorm (Zhang & Sennrich, 2019) — usada como pré/pós-norm e QK-Norm.

Cálculo em fp32 mesmo sob AMP bf16 (estabilidade numérica), saída no dtype
de entrada. Sem bias/média centralizada, ao contrário do LayerNorm clássico.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(dtype) * self.weight