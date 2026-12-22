"""Calibração de presets: contagem analítica de parâmetros vs metas do README.

Fórmula densa por camada (GEMA-PT):
    attn  = H*(nq*hd) + H*kv_dim [+ H*kv_dim se v_proj] + (nq*hd)*H + 4*H (norms)
    mlp   = 3*H*I, com I = round(H * mlp_multiplier)   (GeGLU: gate/up/down)
    total = V*H (embeddings; lm_head empilhado não conta extra) + Σcamadas + H

MoE (moe_mini): o MLP denso é substituído por especialista compartilhado +
`num_experts` roteados (top_k ativos). Mostra totais e params ATIVOS.

Uso: python scripts/calibrate_presets.py [--build mini,pequeno]
  --build constrói os modelos reais (PyTorch) para conferência exata.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.config import ModelConfig, list_presets  # noqa: E402

TARGETS = {"mini": 30e6, "pequeno": 150e6, "medio": 350e6, "grande": 700e6}


def analytic_counts(cfg: ModelConfig) -> tuple[int, int]:
    """Retorna (params_totais, params_ativos_por_token)."""
    H = cfg.hidden_size
    nq, hd, nkv = cfg.num_q_heads, cfg.head_dim, cfg.num_kv_heads
    I = int(round(H * cfg.mlp_multiplier))

    def layer_params(is_global: bool) -> tuple[int, int]:
        # attn: q_proj + o_proj + k_proj + 4 norms (sempre presentes)
        total = H * (nq * hd) + (nq * hd) * H + H * nkv * hd + 4 * H
        active = total
        if not (is_global and cfg.reuse_keys_as_values):  # v_proj?
            total += H * nkv * hd
            active += H * nkv * hd
        moe = cfg.moe or {}
        if moe.get("enabled"):  # MoE substitui o MLP denso em todas as camadas
            shared_i = I
            routed_i = int(round(H * moe.get("expert_mlp_multiplier", 1)))
            total += 3 * H * shared_i + moe["num_experts"] * 3 * H * routed_i
            active += 3 * H * shared_i + moe["top_k"] * 3 * H * routed_i
        else:  # MLP GeGLU denso (gate/up/down)
            total += 3 * H * I
            active += 3 * H * I
        return total, active

    tot = act = 0
    # Locais e globais diferem em v_proj (reuso key→value nas globais); soma por camada.
    for i in range(cfg.num_layers):
        t, a = layer_params(cfg.is_global_layer(i))
        tot += t
        act += a
    embeddings = cfg.vocab_size * H
    return embeddings + tot + H, embeddings + act + H


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", default="", help="presets separados por vírgula p/ contagem exata")
    args = parser.parse_args()

    print(f"{'preset':<10} {'total (analítico)':>18} {'ativos/token':>14}  alvo README   status")
    for name in list_presets():
        cfg = ModelConfig.from_preset(name)
        total, active = analytic_counts(cfg)
        target = TARGETS.get(name)
        if target:
            ratio = total / target
            status = "OK" if 0.8 <= ratio <= 1.25 else f"AJUSTAR ({ratio:.2f}x)"
        else:
            status = "(meta MoE — Fase 3)"
        print(f"{name:<10} {total/1e6:>14.1f}M {active/1e6:>12.1f}M  "
              f"{(str(round(target/1e6))+'M') if target else '—':<12} {status}")

    if args.build:
        from src.model.gemma_pt import GemmaPTForCausalLM

        for name in args.build.split(","):
            cfg = ModelConfig.from_preset(name.strip())
            model = GemmaPTForCausalLM(cfg)
            real = sum(p.numel() for p in model.parameters())
            print(f"[exato] {name}: {real/1e6:.2f}M parâmetros (modelo construído)")


if __name__ == "__main__":
    main()