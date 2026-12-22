"""Blocos Selective State Space (Mamba / S6) em PyTorch puro + caminho rápido opcional.

Implementação independente (sem importar src/model/):
- RMSNorm em fp32 para estabilidade sob AMP bf16;
- MambaBlock com Conv1d causal depthwise + Selective Scan dependente da entrada
  (Δ, B, C calculados por byte);
- Suporte a inferência incremental O(1) em memória via `step(x_t, conv_state, ssm_state)`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.mambabyte.config import MambaByteConfig

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _FAST_SCAN
except Exception:
    _FAST_SCAN = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(dtype) * self.weight


def _parallel_scan_chunk(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hillis-Steele parallel prefix scan para h_t = a_t * h_{t-1} + b_t em [B, C, E, N]."""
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


def selective_scan_chunked(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Selective Scan (S6) vetorizado por blocos em PyTorch puro.

    Reduz o loop Python de T passos para T // chunk_size blocos, usando prefix
    scan paralelo dentro de cada bloco (O(log C) ops vetorizadas na GPU).
    """
    orig_dtype = u.dtype
    bsz, seq_len, d_inner = u.shape
    d_state = A.shape[1]

    u_f = u.float()
    delta_f = delta.float()
    A_f = A.float()
    B_f = B.float()
    C_f = C.float()
    D_f = D.float()

    h = torch.zeros(bsz, d_inner, d_state, device=u.device, dtype=torch.float32)
    ys: list[torch.Tensor] = []

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        u_c = u_f[:, start:end]
        dt_c = delta_f[:, start:end]
        B_c = B_f[:, start:end]
        C_c = C_f[:, start:end]

        a_c = torch.exp(dt_c.unsqueeze(-1) * A_f)                          # [B, C, E, N]
        b_c = dt_c.unsqueeze(-1) * B_c.unsqueeze(2) * u_c.unsqueeze(-1)    # [B, C, E, N]

        a_pre, b_pre = _parallel_scan_chunk(a_c, b_c)
        h_c = a_pre * h.unsqueeze(1) + b_pre                               # [B, C, E, N]
        h = h_c[:, -1]

        y_c = (h_c * C_c.unsqueeze(2)).sum(dim=-1)                         # [B, C, E]
        ys.append(y_c)

    y = torch.cat(ys, dim=1) + u_f * D_f
    return y.to(orig_dtype)


def selective_scan_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
) -> torch.Tensor:
    """Selective Scan (S6) em PyTorch puro (portável em CPU/GPU/Windows).

    Formas:
        u, delta: [B, T, E]
        A:        [E, N] (negativo, via -exp(A_log))
        B, C:     [B, T, N]
        D:        [E]
    Retorna:
        y:        [B, T, E] no dtype de `u`.
    """
    orig_dtype = u.dtype
    bsz, seq_len, d_inner = u.shape
    d_state = A.shape[1]

    u_f = u.float()
    delta_f = delta.float()
    A_f = A.float()
    B_f = B.float()
    C_f = C.float()
    D_f = D.float()

    # Discretização ZOH: A_bar = exp(Δ·A), B_bar·u = Δ·B·u
    delta_A = torch.exp(delta_f.unsqueeze(-1) * A_f)                   # [B, T, E, N]
    delta_B_u = delta_f.unsqueeze(-1) * B_f.unsqueeze(2) * u_f.unsqueeze(-1)  # [B, T, E, N]

    h = torch.zeros(bsz, d_inner, d_state, device=u.device, dtype=torch.float32)
    ys: list[torch.Tensor] = []
    for t in range(seq_len):
        h = delta_A[:, t] * h + delta_B_u[:, t]
        y_t = (h * C_f[:, t].unsqueeze(1)).sum(dim=-1)                 # [B, E]
        ys.append(y_t)

    y = torch.stack(ys, dim=1) + u_f * D_f
    return y.to(orig_dtype)


class MambaBlock(nn.Module):
    """Bloco residual Mamba: x + out_proj(SSM(SiLU(Conv1d(x_branch))) * SiLU(z_branch))."""

    def __init__(self, cfg: MambaByteConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_inner = cfg.d_inner
        self.d_state = cfg.d_state
        self.d_conv = cfg.d_conv
        self.dt_rank = int(cfg.dt_rank)

        self.norm = RMSNorm(self.d_model, eps=cfg.rms_norm_eps)
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)

        # Convolução causal 1D depthwise (1 filtro por canal interno).
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
            bias=True,
        )

        # Projeções seletivas dependentes da entrada: gera (dt_raw, B, C).
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Inicialização HiPPO-like de A_log e bias de dt_proj (padrão Mamba).
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self._init_dt_proj(cfg.dt_min, cfg.dt_max)

    def _init_dt_proj(self, dt_min: float, dt_max: float) -> None:
        dt_init_std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_softplus = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_softplus)

    def _ssm(self, u: torch.Tensor) -> torch.Tensor:
        """Aplica projeções seletivas + Selective Scan sobre u [B, T, E]."""
        x_dbl = self.x_proj(u)
        dt_raw, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw))  # [B, T, E]
        A = -torch.exp(self.A_log.float())        # [E, N]

        if self.cfg.use_fast_path and _FAST_SCAN is not None and u.is_cuda:
            y = _FAST_SCAN(
                u.transpose(1, 2).contiguous(),
                delta.transpose(1, 2).contiguous(),
                A,
                B.transpose(1, 2).contiguous(),
                C.transpose(1, 2).contiguous(),
                self.D.float(),
            )
            return y.transpose(1, 2).to(u.dtype)

        return selective_scan_chunked(u, delta, A, B, C, self.D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d_model] -> [B, T, d_model]."""
        residual = x
        h = self.norm(x)
        xz = self.in_proj(h)
        u, z = xz.chunk(2, dim=-1)                # cada um [B, T, E]

        # Conv1d causal: aplica padding à esquerda e corta o excesso à direita.
        seq_len = u.shape[1]
        u = self.conv1d(u.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        u = F.silu(u)

        y = self._ssm(u)
        y = y * F.silu(z)
        return residual + self.out_proj(y)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aloca (conv_state [B, E, d_conv], ssm_state [B, E, N]) zerados para inferência."""
        conv_state = torch.zeros(batch_size, self.d_inner, self.d_conv, device=device, dtype=dtype)
        ssm_state = torch.zeros(
            batch_size, self.d_inner, self.d_state, device=device, dtype=torch.float32
        )
        return conv_state, ssm_state

    def step(
        self,
        x_t: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Passo incremental O(1) para um único byte x_t [B, d_model]."""
        residual = x_t
        h = self.norm(x_t)
        u_t, z_t = self.in_proj(h).chunk(2, dim=-1)  # [B, E]

        # Atualiza janela deslizante da convolução causal sem mutar in-place.
        conv_state = torch.roll(conv_state, shifts=-1, dims=-1)
        conv_state = conv_state.clone()
        conv_state[:, :, -1] = u_t

        w = self.conv1d.weight.squeeze(1)            # [E, d_conv]
        u_conv = (conv_state * w).sum(dim=-1) + self.conv1d.bias
        u_conv = F.silu(u_conv)

        # Passo único do Selective Scan em fp32.
        x_dbl = self.x_proj(u_conv)
        dt_raw, B_t, C_t = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta_t = F.softplus(self.dt_proj(dt_raw)).float()     # [B, E]
        A = -torch.exp(self.A_log.float())                     # [E, N]
        dA = torch.exp(delta_t.unsqueeze(-1) * A)              # [B, E, N]
        dBu = delta_t.unsqueeze(-1) * B_t.float().unsqueeze(1) * u_conv.float().unsqueeze(-1)

        ssm_state = dA * ssm_state + dBu
        y_t = (ssm_state * C_t.float().unsqueeze(1)).sum(dim=-1) + u_conv.float() * self.D.float()
        y_t = y_t.to(u_t.dtype) * F.silu(z_t)
        return residual + self.out_proj(y_t), conv_state, ssm_state
