"""Configuração dos modelos GEMA-PT (presets estilo Gemma 4).

Carrega YAMLs de configs/presets.yaml, resolve o vocab_size real do tokenizer
treinado (artifacts/tokenizer/special_ids.json) e oferece contagem de parâmetros
para calibrar os presets contra as metas do README.
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESETS_FILE = ROOT / "configs" / "presets.yaml"
SPECIAL_IDS_FILE = ROOT / "artifacts" / "tokenizer" / "special_ids.json"


@dataclass
class ModelConfig:
    # Dimensões do transformer (dense; MoE/MTP chegam na Fase 3)
    hidden_size: int
    num_layers: int
    num_q_heads: int
    head_dim: int
    num_kv_heads: int
    mlp_multiplier: float = 4.0
    vocab_size: int = 32_000

    # Atenção local/global (Gemma 3/4)
    sliding_window: int = 1024
    local_global_ratio: int = 5          # N locais : 1 global; período = ratio+1
    rope_base_local: int = 10_000
    rope_base_global: int = 1_000_000
    p_rope_p: float = 0.25               # fração de dims rotacionadas (globais)

    # Otimizações de KV-cache / embeddings
    reuse_keys_as_values: bool = True    # globais: values = keys
    tie_word_embeddings: bool = True
    embed_scale: bool = True             # Gemma escala embeddings por sqrt(hidden)

    # Reservado p/ Fase 3 (carregado mas ainda não usado pelo modelo dense):
    moe: dict | None = None

    def __post_init__(self) -> None:
        if self.local_global_ratio < 1:
            raise ValueError("local_global_ratio deve ser >= 1")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim deve ser par (pares de rotação)")

    # ------------------------------------------------------------ helpers --

    def is_global_layer(self, layer_idx: int) -> bool:
        """Padrão Gemma 3/4: `ratio` camadas locais e 1 global por período.

        A primeira camada é sempre local; globais em (i+1) % (ratio+1) == 0.
        """
        return (layer_idx + 1) % (self.local_global_ratio + 1) == 0

    @property
    def q_out_dim(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    # ------------------------------------------------------------- factory --

    @classmethod
    def from_preset(cls, name: str) -> "ModelConfig":
        import yaml  # import tardio: mantém o módulo leve p/ ferramentas sem YAML

        data = yaml.safe_load(PRESETS_FILE.read_text(encoding="utf-8"))
        raw = dict(data["presets"][name])
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"campos desconhecidos no preset '{name}': {sorted(unknown)}")

        # vocab_size real do tokenizer treinado tem prioridade sobre o YAML.
        if SPECIAL_IDS_FILE.exists():
            meta = json.loads(SPECIAL_IDS_FILE.read_text(encoding="utf-8"))
            raw["vocab_size"] = int(meta["vocab_size_actual"])
        return cls(**raw)

    # ------------------------------------------------------------- params ---

    def count_parameters(self, include_embeddings: bool = True) -> int:
        """Conta parâmetros construindo o modelo real (fonte da verdade)."""
        from src.model.gemma_pt import GemmaPTForCausalLM

        model = GemmaPTForCausalLM(self)
        total = sum(p.numel() for p in model.parameters())
        if not include_embeddings:
            emb = model.embed_tokens.weight.numel()
            lm_extra = 0 if self.tie_word_embeddings else model.lm_head.weight.numel()
            total -= emb + lm_extra
        return total


def list_presets() -> list[str]:
    import yaml

    data = yaml.safe_load(PRESETS_FILE.read_text(encoding="utf-8"))
    return sorted(data["presets"].keys())