"""Bloco Mamba-3 (Selective SSM com discretização trapezoidal, estado complexo e MIMO).

Implementa os três pilares do Mamba-3 em PyTorch puro (portável em CPU/GPU/Windows):
1. Discretização exponencial-trapezoidal com fator λ_t ∈ (0, 1) dependente da entrada
   (recorrência de 3 termos usando t e t-1, dispensando a Conv1d separada);
2. Atualização de estado em valores complexos via rotações 2D cumulativas
   dependentes da entrada (data-dependent RoPE sobre B_t e C_t, equivalente exato
   a autovalores complexos α_t · exp(i · Δ_t · θ_t));
3. Formulação MIMO (Multi-Input, Multi-Output) de rank R por cabeça, aumentando
   a intensidade aritmética sem aumentar o tamanho do estado ou a latência O(1).

Mantém a mesma interface de `MambaBlock`: `forward(x)`, `init_state(...)`, `step(...)`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.mambabyte.config import MambaByteConfig
from src.mambabyte.ssm import RMSNorm


@torch.compiler.disable
def _cumsum_dim1(x: torch.Tensor) -> torch.Tensor:
    """Evita bug do SplitScan(OUTER) no TorchInductor para cumsum em dim=1."""
    return torch.cumsum(x, dim=1)


def _apply_2d_rotation(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Aplica rotação 2D por pares no eixo de estado N.

    x:      [..., N, R] (N par)
    angles: [..., N//2]
    """
    cos = torch.cos(angles).unsqueeze(-1)
    sin = torch.sin(angles).unsqueeze(-1)
    x_even = x[..., 0::2, :]
    x_odd = x[..., 1::2, :]
    y_even = x_even * cos - x_odd * sin
    y_odd = x_even * sin + x_odd * cos
    return torch.stack((y_even, y_odd), dim=-2).flatten(-3, -2)


def _parallel_scan_mamba3_chunk(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hillis-Steele parallel prefix scan para h_t = a_t * h_{t-1} + b_t.

    a: [B, C, H, 1, 1] (decaimento real escalar por cabeça)
    b: [B, C, H, N, P] (injeção trapezoidal rotacionada)
    """
    chunk_len = a.shape[1]
    stride = 1
    while stride < chunk_len:
        a_prev = a[:, :-stride]
        b_prev = b[:, :-stride]
        a_cur = a[:, stride:]
        b_cur = b[:, stride:]
        a = torch.cat([a[:, :stride], a_cur * a_prev], dim=1)
        b = torch.cat([b[:, :stride], a_cur * b_prev + b_cur], dim=1)
        stride *= 2
    return a, b


class Mamba3Block(nn.Module):
    """Bloco residual Mamba-3 (Trapezoidal + Estado Complexo + MIMO)."""

    def __init__(self, cfg: MambaByteConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_inner = cfg.d_inner
        self.headdim = cfg.headdim
        if self.d_inner % self.headdim != 0:
            raise ValueError(
                f"d_inner ({self.d_inner}) deve ser divisível por headdim ({self.headdim})"
            )
        self.n_heads = self.d_inner // self.headdim
        self.d_state = cfg.d_state
        if self.d_state % 2 != 0:
            raise ValueError("Mamba-3 requer d_state par (pares complexos de rotação)")
        self.mimo_rank = cfg.mimo_rank
        self.chunk_size = 32

        self.norm = RMSNorm(self.d_model, eps=cfg.rms_norm_eps)

        # Projeção de entrada: gera x [E], z [E] (gate) e parâmetros dinâmicos por cabeça:
        #   dt [H], lam [H] (peso trapezoidal), theta [H * N/2] (frequência complexa),
        #   B [H * N * R], C [H * N * R].
        self.half_state = self.d_state // 2
        self.param_dims = (
            self.d_inner,                                      # x
            self.d_inner,                                      # z (gate)
            self.n_heads,                                      # dt_raw
            self.n_heads,                                      # lam_raw (trapezoidal)
            self.n_heads * self.half_state,                    # theta (fase complexa)
            self.n_heads * self.d_state * self.mimo_rank,      # B (MIMO)
            self.n_heads * self.d_state * self.mimo_rank,      # C (MIMO)
        )
        self.in_proj = nn.Linear(self.d_model, sum(self.param_dims), bias=False)

        # Projeções MIMO por cabeça: expande canal escalar P -> (P, R) na entrada
        # e combina (P, R) -> P na saída.
        self.x_mimo = nn.Parameter(
            torch.ones(self.n_heads, self.headdim, self.mimo_rank) / math.sqrt(self.mimo_rank)
        )
        self.y_mimo = nn.Parameter(
            torch.ones(self.n_heads, self.headdim, self.mimo_rank) / math.sqrt(self.mimo_rank)
        )

        # QK/BC-Norm para estabilidade numérica em sequências longas.
        self.b_norm = RMSNorm(self.d_state, eps=cfg.rms_norm_eps)
        self.c_norm = RMSNorm(self.d_state, eps=cfg.rms_norm_eps)

        # Parâmetros SSM por cabeça: A_log (decaimento real), dt_bias e skip D.
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, self.n_heads)))
        self.dt_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        self._init_dt_bias(cfg.dt_min, cfg.dt_max)

        self.out_norm = RMSNorm(self.d_inner, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def _init_dt_bias(self, dt_min: float, dt_max: float) -> None:
        dt = torch.exp(
            torch.rand(self.n_heads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_softplus = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_bias.copy_(inv_softplus)

    def _unpack_projections(self, h: torch.Tensor):
        """Projeta h [..., d_model] nos tensores do Mamba-3."""
        x, z, dt_raw, lam_raw, theta, B_raw, C_raw = torch.split(
            self.in_proj(h), self.param_dims, dim=-1
        )
        lead = h.shape[:-1]
        x = x.view(*lead, self.n_heads, self.headdim)
        dt = F.softplus(dt_raw.float() + self.dt_bias.float())          # [..., H]
        lam = torch.sigmoid(lam_raw.float())                             # [..., H] em (0, 1)
        theta = theta.float().view(*lead, self.n_heads, self.half_state) # [..., H, N/2]

        # Normaliza B e C no eixo de estado N antes do rearranjo para [..., H, N, R].
        B = B_raw.view(*lead, self.n_heads, self.mimo_rank, self.d_state)
        B = self.b_norm(B).transpose(-1, -2).float()                     # [..., H, N, R]
        C = C_raw.view(*lead, self.n_heads, self.mimo_rank, self.d_state)
        C = self.c_norm(C).transpose(-1, -2).float()                     # [..., H, N, R]
        return x, z, dt, lam, theta, B, C

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        """x_in: [B, T, d_model] -> [B, T, d_model]."""
        orig_dtype = x_in.dtype
        bsz, seq_len, _ = x_in.shape
        residual = x_in

        h_in = self.norm(x_in)
        x, z, dt, lam, theta, B, C = self._unpack_projections(h_in)

        # Decaimento real por passo: α_t = exp(-exp(A_log) * Δ_t) ∈ (0, 1)
        A = -torch.exp(self.A_log.float())                               # [H]
        alpha = torch.exp(dt * A)                                        # [B, T, H]

        # Fase cumulativa complexa: φ_t = Σ_{j<=t} Δ_j · θ_j
        phase = _cumsum_dim1(dt.unsqueeze(-1) * theta)                   # [B, T, H, N/2]
        B_rot = _apply_2d_rotation(B, -phase)                            # [B, T, H, N, R]
        C_rot = _apply_2d_rotation(C, -phase)                            # [B, T, H, N, R]

        # Entrada MIMO: X_mimo [B, T, H, P, R] e injeção U_t = B_rot @ X_mimo^T [B, T, H, N, P]
        x_f = x.float()
        x_mimo = x_f.unsqueeze(-1) * self.x_mimo.float()                 # [B, T, H, P, R]
        U = torch.einsum("bthnr,bthpr->bthnp", B_rot, x_mimo)            # [B, T, H, N, P]

        # Discretização exponencial-trapezoidal (3 termos):
        # b_t = (1 - λ_t) · Δ_t · α_t · U_{t-1} + λ_t · Δ_t · U_t
        U_prev = F.pad(U[:, :-1], (0, 0, 0, 0, 0, 0, 1, 0))              # U_{-1} = 0
        dt_5 = dt.unsqueeze(-1).unsqueeze(-1)
        lam_5 = lam.unsqueeze(-1).unsqueeze(-1)
        alpha_5 = alpha.unsqueeze(-1).unsqueeze(-1)
        b_trap = (1.0 - lam_5) * dt_5 * alpha_5 * U_prev + lam_5 * dt_5 * U

        # Parallel prefix scan por blocos (chunked)
        h_state = torch.zeros(
            bsz, self.n_heads, self.d_state, self.headdim, device=x_in.device, dtype=torch.float32
        )
        ys: list[torch.Tensor] = []
        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            a_c = alpha_5[:, start:end]                                  # [B, C, H, 1, 1]
            b_c = b_trap[:, start:end]                                   # [B, C, H, N, P]
            a_pre, b_pre = _parallel_scan_mamba3_chunk(a_c, b_c)
            h_c = a_pre * h_state.unsqueeze(1) + b_pre                   # [B, C, H, N, P]
            h_state = h_c[:, -1]

            # Leitura MIMO: Y_mimo [B, C, H, P, R] -> projeção y_mimo -> [B, C, H, P]
            y_mimo_c = torch.einsum("bchnp,bchnr->bchpr", h_c, C_rot[:, start:end])
            y_c = (y_mimo_c * self.y_mimo.float()).sum(dim=-1)
            ys.append(y_c)

        y = torch.cat(ys, dim=1) + x_f * self.D.float().view(1, 1, self.n_heads, 1)
        y = y.reshape(bsz, seq_len, self.d_inner).to(orig_dtype)
        y = self.out_norm(y * F.silu(z))
        return residual + self.out_proj(y)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Aloca (ssm_state, prev_u_state, phase_state) zerados para inferência O(1)."""
        ssm_state = torch.zeros(
            batch_size, self.n_heads, self.d_state, self.headdim, device=device, dtype=torch.float32
        )
        prev_u_state = torch.zeros_like(ssm_state)
        phase_state = torch.zeros(
            batch_size, self.n_heads, self.half_state, device=device, dtype=torch.float32
        )
        return ssm_state, prev_u_state, phase_state

    def step(
        self,
        x_t: torch.Tensor,
        ssm_state: torch.Tensor,
        prev_u_state: torch.Tensor,
        phase_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Passo incremental O(1) para um único byte x_t [B, d_model]."""
        orig_dtype = x_t.dtype
        residual = x_t

        h_in = self.norm(x_t)
        x, z, dt, lam, theta, B, C = self._unpack_projections(h_in)

        A = -torch.exp(self.A_log.float())                               # [H]
        alpha = torch.exp(dt * A)                                        # [B, H]

        # Atualiza fase cumulativa φ_t = φ_{t-1} + Δ_t · θ_t
        phase_state = phase_state + dt.unsqueeze(-1) * theta             # [B, H, N/2]
        B_rot = _apply_2d_rotation(B, -phase_state)                      # [B, H, N, R]
        C_rot = _apply_2d_rotation(C, -phase_state)                      # [B, H, N, R]

        x_f = x.float()
        x_mimo = x_f.unsqueeze(-1) * self.x_mimo.float()                 # [B, H, P, R]
        U_t = torch.einsum("bhnr,bhpr->bhnp", B_rot, x_mimo)             # [B, H, N, P]

        dt_4 = dt.unsqueeze(-1).unsqueeze(-1)
        lam_4 = lam.unsqueeze(-1).unsqueeze(-1)
        alpha_4 = alpha.unsqueeze(-1).unsqueeze(-1)

        ssm_state = (
            alpha_4 * ssm_state
            + (1.0 - lam_4) * dt_4 * alpha_4 * prev_u_state
            + lam_4 * dt_4 * U_t
        )

        y_mimo_t = torch.einsum("bhnp,bhnr->bhpr", ssm_state, C_rot)     # [B, H, P, R]
        y_t = (y_mimo_t * self.y_mimo.float()).sum(dim=-1)               # [B, H, P]
        y_t = y_t + x_f * self.D.float().view(1, self.n_heads, 1)
        y_t = y_t.reshape(x_t.shape[0], self.d_inner).to(orig_dtype)
        y_t = self.out_norm(y_t * F.silu(z))
        return residual + self.out_proj(y_t), ssm_state, U_t, phase_state
