"""Modelo MambaByteForCausalLM — LM token-free (nível de byte UTF-8).

Mantém a mesma assinatura principal de `GemmaPTForCausalLM.forward(input_ids, labels)`
para facilitar benchmarks comparativos, mas sem nenhuma dependência de `src/model/`.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from src.mambabyte.config import MambaByteConfig
from src.mambabyte.ssm import MambaBlock, RMSNorm
from src.mambabyte.ssm3 import Mamba3Block


def _make_block(cfg: MambaByteConfig) -> nn.Module:
    return Mamba3Block(cfg) if cfg.ssm_version == 3 else MambaBlock(cfg)


class MambaByteForCausalLM(nn.Module):
    def __init__(self, cfg: MambaByteConfig, use_checkpointing: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_checkpointing = use_checkpointing

        self.embed_bytes = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([_make_block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_bytes.weight

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Linear):
                if name.endswith("dt_proj"):
                    continue  # preserva inicialização específica de Δ
                s = residual_std if name.endswith("out_proj") else std
                nn.init.normal_(mod.weight, mean=0.0, std=s)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Retorna (logits [B, T, V], loss opcional com shift-1)."""
        x = self.embed_bytes(input_ids)
        for layer in self.layers:
            if self.use_checkpointing and self.training:
                x = cp.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)

        x = self.norm(x)
        logits = self.lm_head(x).float()  # Cross-Entropy estável em fp32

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
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_bytes: int = 64,
        temperature: float = 1.0,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Geração autoregressiva O(1) em memória por passo (estado recorrente fixo)."""
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        dtype = self.embed_bytes.weight.dtype
        states = [layer.init_state(bsz, device, dtype=dtype) for layer in self.layers]

        # Prefill byte a byte para preencher os estados recorrentes.
        last_hidden = None
        for t in range(seq_len):
            h = self.embed_bytes(input_ids[:, t])
            for i, layer in enumerate(self.layers):
                h, *new_state = layer.step(h, *states[i])
                states[i] = tuple(new_state)
            last_hidden = h

        generated = [input_ids]
        for _ in range(max_new_bytes):
            logits = self.lm_head(self.norm(last_hidden)).float()
            if temperature <= 0.0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            generated.append(next_id)
            if eos_id is not None and (next_id == eos_id).all():
                break

            h = self.embed_bytes(next_id.squeeze(-1))
            for i, layer in enumerate(self.layers):
                h, *new_state = layer.step(h, *states[i])
                states[i] = tuple(new_state)
            last_hidden = h

        return torch.cat(generated, dim=1)

    @torch.no_grad()
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
