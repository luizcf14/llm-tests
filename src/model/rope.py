"""RoPE e p-RoPE (rotary position embeddings) do GEMA-PT.

Estilo Gemma 3/4:
- Camadas LOCAIS: RoPE completo (fração 1.0 das dims rotacionadas), base 10k;
- Camadas GLOBAIS: p-RoPE parcial (apenas uma fração `p` das dims é rotacionada,
  o restante passa inalterado — melhora extrapolação de contexto longo e permite
  compressões de KV-cache), base alta (1M).

Convenção de rotação: "rotate_half" (divide ao meio e aplica [[-x2, x1]]),
compatível com HF/Gemma. Tabelas cos/sin são cacheadas por comprimento.
"""

import torch
import torch.nn as nn


def _build_inv_freq(rotary_dim: int, base: float, device: str) -> torch.Tensor:
    """Frequências inversas 1/(base^(2i/rotary_dim)) para i em [0, rotary_dim/2)."""
    half = rotary_dim // 2
    exp = torch.arange(0, half, dtype=torch.float32, device=device) * (2.0 / rotary_dim)
    return 1.0 / (base**exp)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[[...,-x2, x1]] no último dim — metade da dimensão rotacionada."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Aplica RoPE (completo ou parcial via `rotary_frac`) a q/k [B, H, T, D].

    `positions`: LongTensor [T] com as posições da sequência (0..T-1 no treino;
    na inferência incremental será o offset do KV-cache).
    """

    def __init__(self, head_dim: int, base: float, rotary_frac: float = 1.0) -> None:
        super().__init__()
        if not 0 < rotary_frac <= 1.0:
            raise ValueError("rotary_frac deve estar em (0, 1]")
        self.head_dim = head_dim
        self.base = base
        # Dims efetivamente rotacionadas (par obrigatório); o resto é pass-through.
        full_pairs = head_dim // 2
        pairs = max(1, int(full_pairs * rotary_frac))
        if pairs == full_pairs:
            self.rotary_dim = head_dim
        else:
            # Garante par e mantém ao menos um par rotacionado.
            self.rotary_dim = min(head_dim - (head_dim % 2), pairs * 2)
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _tables(self, seq_len: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._cache.get(seq_len)
        if cached is None:
            inv_freq = _build_inv_freq(self.rotary_dim, self.base, device)
            pos = torch.arange(seq_len, dtype=torch.float32, device=device)
            angles = pos[:, None] * inv_freq[None, :]  # [T, rotary_dim/2]
            cached = (torch.cos(angles), torch.sin(angles))
            self._cache[seq_len] = cached
        return cached

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [B, H, T, D]; positions: LongTensor [T]. Retorna x rotacionado."""
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"head_dim esperado {self.head_dim}, veio {x.shape[-1]}")
        cos_t, sin_t = self._tables(int(positions.shape[0]), x.device)
        # Posições arbitrárias (inferência): recomputa ângulos sob demanda.
        if not torch.equal(positions, torch.arange(positions.shape[0], device=positions.device)):
            inv_freq = _build_inv_freq(self.rotary_dim, self.base, str(x.device))
            angles = positions.float()[:, None] * inv_freq[None, :]
            cos_t, sin_t = torch.cos(angles), torch.sin(angles)

        rd = self.rotary_dim
        x_rot, x_pass = x[..., :rd], x[..., rd:]
        # Layout rotate_half (Gemma/HF): cos/sin [T, rd/2] duplicados p/ [T, rd].
        cos_full = torch.cat((cos_t, cos_t), dim=-1).unsqueeze(0).unsqueeze(0)  # [1,1,T,rd]
        sin_full = torch.cat((sin_t, sin_t), dim=-1).unsqueeze(0).unsqueeze(0)
        rotated = x_rot * cos_full + rotate_half(x_rot) * sin_full
        return torch.cat((rotated, x_pass), dim=-1).to(x.dtype)

    def apply_qk(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.apply(q, positions), self.apply(k, positions)


def make_rotary_embeddings(cfg) -> tuple[RotaryEmbedding, RotaryEmbedding]:
    """Instâncias (global, local) a partir do ModelConfig — estilo Gemma 3/4."""
    global_rope = RotaryEmbedding(
        head_dim=cfg.head_dim, base=float(cfg.rope_base_global), rotary_frac=cfg.p_rope_p
    )
    local_rope = RotaryEmbedding(head_dim=cfg.head_dim, base=float(cfg.rope_base_local))
    return global_rope, local_rope