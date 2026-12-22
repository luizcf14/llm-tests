"""Configuração dos modelos MambaByte (desacoplada do GEMA-PT).

Carrega presets de configs/mambabyte.yaml e calcula dimensões derivadas
(d_inner, dt_rank) e contagem exata de parâmetros.
"""

import math
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESETS_FILE = ROOT / "configs" / "mambabyte.yaml"


@dataclass
class MambaByteConfig:
    d_model: int
    n_layers: int
    vocab_size: int = 260          # 256 bytes UTF-8 + 4 especiais (<pad>,<bos>,<eos>,<unk>)
    ssm_version: int = 1           # 1 = Mamba-1 (S6), 3 = Mamba-3 (Trapezoidal + Complexo + MIMO)
    d_state: int = 16              # dimensão N do estado oculto do SSM
    d_conv: int = 4                # kernel da convolução causal 1D (Mamba-1)
    expand: int = 2                # d_inner = expand * d_model
    headdim: int = 64              # dimensão por cabeça P (Mamba-3)
    mimo_rank: int = 4             # rank MIMO R (Mamba-3)
    dt_rank: int | None = None     # None -> ceil(d_model / 16), padrão Mamba-1
    dt_min: float = 0.001
    dt_max: float = 0.1
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-5
    use_fast_path: bool = True     # usa mamba-ssm em CUDA se disponível (Mamba-1)

    def __post_init__(self) -> None:
        if self.d_model < 16:
            raise ValueError("d_model deve ser >= 16")
        if self.n_layers < 1:
            raise ValueError("n_layers deve ser >= 1")
        if self.vocab_size < 256:
            raise ValueError("vocab_size deve cobrir ao menos os 256 bytes UTF-8")
        if self.ssm_version not in (1, 3):
            raise ValueError("ssm_version deve ser 1 (Mamba-1) ou 3 (Mamba-3)")
        if self.d_conv < 1:
            raise ValueError("d_conv deve ser >= 1")
        if self.ssm_version == 3:
            if self.d_state % 2 != 0:
                raise ValueError("Mamba-3 requer d_state par (rotações complexas)")
            if self.d_inner % self.headdim != 0:
                raise ValueError("Mamba-3 requer d_inner divisível por headdim")
            if self.mimo_rank < 1:
                raise ValueError("mimo_rank deve ser >= 1")
        if self.dt_rank is None:
            self.dt_rank = math.ceil(self.d_model / 16)

    @property
    def d_inner(self) -> int:
        return int(self.expand * self.d_model)

    @classmethod
    def from_preset(cls, name: str) -> "MambaByteConfig":
        import yaml

        data = yaml.safe_load(PRESETS_FILE.read_text(encoding="utf-8"))
        raw = dict(data["presets"][name])
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"campos desconhecidos no preset '{name}': {sorted(unknown)}")
        return cls(**raw)

    def count_parameters(self, include_embeddings: bool = True) -> int:
        from src.mambabyte.model import MambaByteForCausalLM

        model = MambaByteForCausalLM(self)
        total = sum(p.numel() for p in model.parameters())
        if not include_embeddings:
            emb = model.embed_bytes.weight.numel()
            lm_extra = 0 if self.tie_word_embeddings else model.lm_head.weight.numel()
            total -= emb + lm_extra
        return total


def list_presets() -> list[str]:
    import yaml

    data = yaml.safe_load(PRESETS_FILE.read_text(encoding="utf-8"))
    return sorted(data["presets"].keys())
