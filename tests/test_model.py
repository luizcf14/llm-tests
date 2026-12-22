"""Testes do src/model — máscaras, causalidade, forward/loss e pesos empilhados."""

import torch

from src.model.attention import build_causal_mask, build_sliding_window_mask
from src.model.config import ModelConfig
from src.model.gemma_pt import GemmaPTForCausalLM


def _small_cfg() -> ModelConfig:
    """Config minúscula p/ testes rápidos em CPU (ratio=2 → há globais em 6 camadas)."""
    return ModelConfig(
        hidden_size=64,
        num_layers=6,
        num_q_heads=4,
        head_dim=16,
        num_kv_heads=2,
        mlp_multiplier=2.0,
        vocab_size=500,
        sliding_window=8,
        local_global_ratio=2,
    )


def test_sliding_window_mask():
    T, W = 32, 8
    dev = torch.device("cpu")
    m = build_sliding_window_mask(T, W, dev)
    assert m.shape == (T, T) and m.dtype == torch.bool

    i, j = torch.meshgrid(torch.arange(T), torch.arange(T), indexing="ij")
    causal = build_causal_mask(T, dev)
    # Nunca atende ao futuro.
    assert not bool((m & ~causal).any())
    # Janela: [i-W+1, i] permitido; uma posição além da janela é bloqueada.
    for row in range(W, T):
        assert m[row, row - W + 1 : row + 1].all()
        assert not bool(m[row, row - W])


def test_causality_logits_independent_of_future():
    torch.manual_seed(0)
    cfg = _small_cfg()
    model = GemmaPTForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 24))

    with torch.no_grad():
        base = model(ids)[0]
        pert = ids.clone()
        pert[0, 20:] = (pert[0, 20:] + 7) % cfg.vocab_size  # só o futuro muda
        out = model(pert)[0]

    assert torch.allclose(base[:, :20], out[:, :20], atol=1e-5)


def test_forward_loss_shapes_tied_and_overfit():
    torch.manual_seed(0)
    cfg = _small_cfg()
    model = GemmaPTForCausalLM(cfg)

    # lm_head empilhado: mesmo parâmetro, não cópia.
    assert model.lm_head.weight is model.embed_tokens.weight

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(ids, labels=ids)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    # Sanity check de overfit: alguns passos no MESMO batch devem reduzir a loss.
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    first_loss = loss.item()
    for _ in range(40):
        _, l = model(ids, labels=ids)
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    assert l.item() < first_loss * 0.7, f"loss não caiu o suficiente: {first_loss:.3f} -> {l.item():.3f}"


def test_mini_preset_builds_and_counts():
    cfg = ModelConfig.from_preset("mini")  # vocab real vem de special_ids.json (32k)
    assert cfg.vocab_size == 32_000
    model = GemmaPTForCausalLM(cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n[calibração] mini: {total / 1e6:.1f}M parâmetros (alvo README ~30M)")
    assert total > 0