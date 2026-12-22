"""Modelo GEMA-PT — transformer decoder-only estilo Gemma 4 (fase dense).

Estrutura por camada (Gemma 3/4 usa pré E pós-norm com RMSNorm):
    x = x + post_attention_layernorm(attn(input_layernorm(x)))
    x = x + post_feedforward_layernorm(mlp(pre_feedforward_layernorm(x)))

Detalhes do Gemma 4 implementados aqui:
- intercalação local/global (padrão `local_global_ratio` locais : 1 global,
  primeira camada sempre local — ver ModelConfig.is_global_layer);
- RoPE completo nas locais / p-RoPE parcial nas globais;
- sliding window nas camadas locais; causal pura nas globais;
- embeddings escalados por sqrt(hidden) (ScaledWordEmbedding do Gemma);
- lm_head empilhado (tied) por padrão;
- gradient checkpointing opcional (flag `use_checkpointing`).

MoE e cabeças MTP chegam na Fase 3.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from src.model.attention import build_causal_mask, build_sliding_window_mask
from src.model.config import ModelConfig
from src.model.mlp import MLP
from src.model.norm import RMSNorm
from src.model.rope import make_rotary_embeddings


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        from src.model.attention import Attention

        self.is_global = cfg.is_global_layer(layer_idx)
        h = cfg.hidden_size
        self.input_layernorm = RMSNorm(h)
        self.post_attention_layernorm = RMSNorm(h)
        self.pre_feedforward_layernorm = RMSNorm(h)
        self.post_feedforward_layernorm = RMSNorm(h)
        self.self_attn = Attention(cfg, is_global=self.is_global)
        self.mlp = MLP(h, int(round(h * cfg.mlp_multiplier)))

    def forward(self, x, rope, positions, mask):
        residual = x
        h = self.input_layernorm(x)
        attn_out = self.self_attn(h, rope, positions, mask=mask)
        x = residual + self.post_attention_layernorm(attn_out)

        residual = x
        h2 = self.pre_feedforward_layernorm(x)
        mlp_out = self.mlp(h2)
        return residual + self.post_feedforward_layernorm(mlp_out)


class GemmaPTForCausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig, use_checkpointing: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_checkpointing = use_checkpointing

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(cfg, i) for i in range(cfg.num_layers)]
        )
        self.norm = RMSNorm(cfg.hidden_size)  # norm final antes do lm_head

        if cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.embed_tokens.weight  # parâmetro compartilhado
        else:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        self._init_weights()
        # Instâncias de RoPE (global p-RoPE parcial / local completo).
        self.rope_global, self.rope_local = make_rotary_embeddings(cfg)

    def _init_weights(self) -> None:
        std = 0.02
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.trunc_normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)

    def _masks(self, seq_len: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        causal = build_causal_mask(seq_len, device)
        windowed = build_sliding_window_mask(seq_len, self.cfg.sliding_window, device)
        return causal, windowed

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Retorna (logits [B,T,V], loss opcional com labels shift-1)."""
        b, t = input_ids.shape
        device = input_ids.device

        x = self.embed_tokens(input_ids)
        if self.cfg.embed_scale:  # ScaledWordEmbedding do Gemma
            x = x * math.sqrt(self.cfg.hidden_size)

        positions = torch.arange(t, device=device)
        causal_mask, windowed_mask = self._masks(t, device)

        for idx, layer in enumerate(self.layers):
            rope = self.rope_global if layer.is_global else self.rope_local
            mask = causal_mask if layer.is_global else windowed_mask
            if self.use_checkpointing and self.training:
                x = cp.checkpoint(layer, x, rope, positions, mask, use_reentrant=False)
            else:
                x = layer(x, rope, positions, mask=mask)

        x = self.norm(x)
        logits = self.lm_head(x).float()  # CE estável em fp32 sob AMP bf16

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())