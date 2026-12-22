"""Atenção GQA com QK-Norm e máscaras locais/globais — estilo Gemma 3/4.

- Grouped-Query Attention (GQA): `num_kv_heads` grupos de K/V compartilhados
  entre os heads de query;
- QK-Norm: RMSNorm por head em q/k antes do RoPE (substitui o soft-capping
  do Gemma 2, seguindo Henry et al. 2020 / relatório Gemma 3);
- Camadas LOCAIS: máscara causal + sliding window (`sliding_window`);
- Camadas GLOBAIS: máscara causal pura; com `reuse_keys_as_values`, o valor
  é a própria key pós-RoPE (sem v_proj) — reduz o KV-cache (~37,5% no Gemma 4).

Ordem adotada: projeção → reshape em heads → QK-Norm → RoPE → softmax(QK^T)V.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.norm import RMSNorm


def build_causal_mask(seq_len: int, device) -> torch.Tensor:
    """Máscara bool [T,T]: True = permitido (apenas posições <= i)."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def build_sliding_window_mask(seq_len: int, window: int, device) -> torch.Tensor:
    """Causal + janela deslizante: permite j em [i-window+1, i]."""
    idx = torch.arange(seq_len, device=device)
    diff = idx[:, None] - idx[None, :]  # i - j
    return (diff >= 0) & (diff < window)


class Attention(nn.Module):
    def __init__(self, cfg, is_global: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_global = is_global
        d_model = cfg.hidden_size

        self.q_proj = nn.Linear(d_model, cfg.q_out_dim, bias=False)
        self.k_proj = nn.Linear(d_model, cfg.kv_dim, bias=False)
        # Globais com reuso key→value dispensam projeção de valor.
        if is_global and cfg.reuse_keys_as_values:
            self.v_proj = None
        else:
            self.v_proj = nn.Linear(d_model, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.q_out_dim, d_model, bias=False)

        # QK-Norm por head (head_dim).
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)

    def _reshape_heads(self, t: torch.Tensor, n_heads: int) -> torch.Tensor:
        b, s, _ = t.shape
        return t.view(b, s, n_heads, self.cfg.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        rope,
        positions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x [B,T,H]; rope/mask já escolhidos pelo decoder conforme o tipo da camada."""
        b, s, _ = x.shape
        q = self._reshape_heads(self.q_proj(x), self.cfg.num_q_heads)
        k = self._reshape_heads(self.k_proj(x), self.cfg.num_kv_heads)

        # QK-Norm (por head_dim) antes do RoPE.
        q = self.q_norm(q)
        k = self.k_norm(k)

        # RoPE (global: p-RoPE parcial; local: completo).
        q, k = rope.apply_qk(q, k, positions)

        if self.v_proj is not None:
            v = self._reshape_heads(self.v_proj(x), self.cfg.num_kv_heads)
        else:  # reuse_keys_as_values (camadas globais): values = keys pós-RoPE
            v = k

        # GQA: expande grupos de KV para casar com os heads de query.
        groups = self.cfg.num_q_heads // self.cfg.num_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, s, self.cfg.q_out_dim)
        return self.o_proj(out)