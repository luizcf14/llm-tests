"""Testes do src/model/rope.py — propriedades de RoPE e p-RoPE."""

import torch

from src.model.rope import RotaryEmbedding, rotate_half


def _x() -> torch.Tensor:
    """Input determinístico [B,H,T,D]."""
    g = torch.Generator().manual_seed(0)
    return torch.randn(2, 4, 8, 64, generator=g)


def test_rope_completo_preserva_norma():
    rope = RotaryEmbedding(head_dim=64, base=10_000.0)
    x = _x()
    y = rope.apply(x, torch.arange(8))
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), rtol=1e-4, atol=1e-5)


def test_rope_deterministico_e_dtype():
    rope = RotaryEmbedding(head_dim=64, base=10_000.0)
    x = _x().to(torch.bfloat16)
    pos = torch.arange(8)
    y1, y2 = rope.apply(x.clone(), pos), rope.apply(x.clone(), pos)
    assert torch.equal(y1, y2)
    assert y1.dtype == torch.bfloat16


def test_p_rope_dim_correta_e_pass_through():
    # p-RoPE global estilo Gemma 4: frac=0.25 sobre head_dim=64 → 16 dims rotacionadas.
    rope = RotaryEmbedding(head_dim=64, base=1_000_000.0, rotary_frac=0.25)
    assert rope.rotary_dim == 16
    x = _x()
    y = rope.apply(x, torch.arange(8))
    # Dims não rotacionadas devem chegar intactas (pass-through).
    assert torch.allclose(y[..., 16:], x[..., 16:])


def test_posicoes_arbitrarias_preservam_norma():
    # Offsets tipo KV-cache incremental (inferência) usam o ramo de recomputação.
    rope = RotaryEmbedding(head_dim=64, base=10_000.0)
    x = _x()
    y = rope.apply(x, torch.arange(8) + 100)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), rtol=1e-4, atol=1e-5)


def test_rotate_half_muda_o_tensor():
    t = torch.randn(3, 8)
    r = rotate_half(t)
    assert r.shape == t.shape and not torch.allclose(r, t)