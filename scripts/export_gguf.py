"""Exportador extra (plugin) de checkpoints GEMA-PT -> Hugging Face -> GGUF.

Converte um checkpoint `ckpt.pt` do GEMA-PT + tokenizer SentencePiece para um
diretório compatível com Hugging Face (`config.json`, pesos `safetensors` ou
`.bin`, `tokenizer.model`, `tokenizer_config.json`) e, opcionalmente, chama o
`convert_hf_to_gguf.py` do `llama.cpp` para gerar o arquivo `.gguf`.

Ajustes feitos automaticamente na exportação:
- RMSNorm: converte `weight` (GEMA-PT: `x * w`) para `weight - 1.0` (Gemma HF:
  `x * (1 + w)`), incluindo `q_norm`, `k_norm`, pré/pós-norms e `norm` final;
- Camadas globais com `reuse_keys_as_values=True` (sem `v_proj`): replica
  `k_proj.weight` em `v_proj.weight` no formato `gemma3` para compatibilidade.

Uso:
    # 1. Apenas exportar para pasta Hugging Face:
    python scripts/export_gguf.py --ckpt artifacts/runs/mini_wiki_1ep/ckpt.pt --preset mini

    # 2. Exportar para HF e já gerar o .gguf via llama.cpp:
    python scripts/export_gguf.py --ckpt artifacts/runs/mini_wiki_1ep/ckpt.pt --preset mini \
        --llama_cpp_dir /caminho/para/llama.cpp --outtype f16
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.model.config import ModelConfig, list_presets


def _cast_dtype(name: str) -> torch.dtype:
    return {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[name]


def build_hf_config(cfg: ModelConfig, special_tokens: dict[str, int]) -> dict:
    """Monta config.json no schema Gemma3ForCausalLM (compatível com llama.cpp)."""
    layer_types = [
        "full_attention" if cfg.is_global_layer(i) else "sliding_attention"
        for i in range(cfg.num_layers)
    ]
    return {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": int(round(cfg.hidden_size * cfg.mlp_multiplier)),
        "num_hidden_layers": cfg.num_layers,
        "num_attention_heads": cfg.num_q_heads,
        "num_key_value_heads": cfg.num_kv_heads,
        "head_dim": cfg.head_dim,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "sliding_window": cfg.sliding_window,
        "sliding_window_pattern": cfg.local_global_ratio + 1,
        "layer_types": layer_types,
        "rope_theta": float(cfg.rope_base_global),
        "rope_local_base_freq": float(cfg.rope_base_local),
        "partial_rotary_factor": float(cfg.p_rope_p),
        "query_pre_attn_scalar": cfg.head_dim,
        "max_position_embeddings": 8192,
        "pad_token_id": int(special_tokens.get("<pad>", 3)),
        "bos_token_id": int(special_tokens.get("<bos>", 4)),
        "eos_token_id": int(special_tokens.get("<eos>", 5)),
        "torch_dtype": "bfloat16",
    }


def convert_state_dict_to_hf(
    state_dict: dict[str, torch.Tensor], cfg: ModelConfig, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Remapeia chaves do GemmaPTForCausalLM para Gemma3ForCausalLM (HF)."""
    hf: dict[str, torch.Tensor] = {}

    def _norm(t: torch.Tensor) -> torch.Tensor:
        # Gemma oficial aplica x * (1 + weight); GEMA-PT aplica x * weight.
        return (t.float() - 1.0).to(dtype)

    hf["model.embed_tokens.weight"] = state_dict["embed_tokens.weight"].to(dtype)
    hf["model.norm.weight"] = _norm(state_dict["norm.weight"])
    if not cfg.tie_word_embeddings and "lm_head.weight" in state_dict:
        hf["lm_head.weight"] = state_dict["lm_head.weight"].to(dtype)

    for i in range(cfg.num_layers):
        src = f"layers.{i}"
        dst = f"model.layers.{i}"

        hf[f"{dst}.input_layernorm.weight"] = _norm(state_dict[f"{src}.input_layernorm.weight"])
        hf[f"{dst}.post_attention_layernorm.weight"] = _norm(
            state_dict[f"{src}.post_attention_layernorm.weight"]
        )
        hf[f"{dst}.pre_feedforward_layernorm.weight"] = _norm(
            state_dict[f"{src}.pre_feedforward_layernorm.weight"]
        )
        hf[f"{dst}.post_feedforward_layernorm.weight"] = _norm(
            state_dict[f"{src}.post_feedforward_layernorm.weight"]
        )

        hf[f"{dst}.self_attn.q_proj.weight"] = state_dict[f"{src}.self_attn.q_proj.weight"].to(dtype)
        hf[f"{dst}.self_attn.k_proj.weight"] = state_dict[f"{src}.self_attn.k_proj.weight"].to(dtype)
        v_key = f"{src}.self_attn.v_proj.weight"
        if v_key in state_dict:
            hf[f"{dst}.self_attn.v_proj.weight"] = state_dict[v_key].to(dtype)
        else:
            # Camada global com reuse_keys_as_values: replica k_proj em v_proj.
            hf[f"{dst}.self_attn.v_proj.weight"] = state_dict[f"{src}.self_attn.k_proj.weight"].to(
                dtype
            )
        hf[f"{dst}.self_attn.o_proj.weight"] = state_dict[f"{src}.self_attn.o_proj.weight"].to(dtype)
        hf[f"{dst}.self_attn.q_norm.weight"] = _norm(state_dict[f"{src}.self_attn.q_norm.weight"])
        hf[f"{dst}.self_attn.k_norm.weight"] = _norm(state_dict[f"{src}.self_attn.k_norm.weight"])

        hf[f"{dst}.mlp.gate_proj.weight"] = state_dict[f"{src}.mlp.gate_proj.weight"].to(dtype)
        hf[f"{dst}.mlp.up_proj.weight"] = state_dict[f"{src}.mlp.up_proj.weight"].to(dtype)
        hf[f"{dst}.mlp.down_proj.weight"] = state_dict[f"{src}.mlp.down_proj.weight"].to(dtype)

    return hf


def export_hf_dir(
    ckpt_path: Path,
    preset: str | None,
    tok_dir: Path,
    hf_dir: Path,
    dtype_name: str = "bf16",
) -> Path:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    resolved_preset = preset or raw.get("preset")
    if not resolved_preset:
        raise SystemExit(
            "Checkpoint não contém o campo 'preset' — informe --preset (ex.: --preset mini)."
        )
    cfg = ModelConfig.from_preset(resolved_preset)
    special_meta = json.loads((tok_dir / "special_ids.json").read_text(encoding="utf-8"))
    special_tokens = special_meta["special_tokens"]

    hf_dir.mkdir(parents=True, exist_ok=True)
    hf_state = convert_state_dict_to_hf(raw["model"], cfg, _cast_dtype(dtype_name))

    try:
        from safetensors.torch import save_file

        weights_path = hf_dir / "model.safetensors"
        save_file(hf_state, str(weights_path))
    except ImportError:
        weights_path = hf_dir / "pytorch_model.bin"
        torch.save(hf_state, weights_path)

    hf_cfg = build_hf_config(cfg, special_tokens)
    (hf_dir / "config.json").write_text(
        json.dumps(hf_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Copia tokenizer SentencePiece e grava tokenizer_config.json mínimo para o llama.cpp.
    shutil.copy2(tok_dir / "sp.model", hf_dir / "tokenizer.model")
    tok_cfg = {
        "tokenizer_class": "GemmaTokenizer",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "add_bos_token": True,
        "add_eos_token": False,
        "model_max_length": 8192,
    }
    (hf_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[export] HF salvo em: {hf_dir} ({weights_path.name}, preset={resolved_preset})")
    if cfg.reuse_keys_as_values or cfg.p_rope_p < 1.0:
        print(
            "[aviso] Este checkpoint usa reuse_keys_as_values / p-RoPE (Gemma 4); "
            "valide os logits no llama.cpp se converter como Gemma3ForCausalLM."
        )
    return hf_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exporta GEMA-PT para formato HF e GGUF (llama.cpp)")
    p.add_argument("--ckpt", required=True, help="caminho do ckpt.pt do GEMA-PT")
    p.add_argument("--preset", default=None, choices=list_presets())
    p.add_argument("--tokenizer_dir", default="artifacts/tokenizer")
    p.add_argument("--out_dir", default=None, help="pasta de saída (padrão: artifacts/exports/<run>)")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "f16", "f32"])
    p.add_argument(
        "--llama_cpp_dir",
        default=None,
        help="pasta do repositório llama.cpp (se informada, roda convert_hf_to_gguf.py)",
    )
    p.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint não encontrado: {ckpt_path}")

    tok_dir = Path(args.tokenizer_dir)
    if not tok_dir.is_absolute():
        tok_dir = ROOT / tok_dir

    run_label = ckpt_path.parent.name or "gema_pt"
    out_root = Path(args.out_dir) if args.out_dir else ROOT / "artifacts" / "exports" / run_label
    hf_dir = out_root / "hf"
    export_hf_dir(ckpt_path, args.preset, tok_dir, hf_dir, dtype_name=args.dtype)

    gguf_path = out_root / f"{run_label}-{args.outtype}.gguf"
    if args.llama_cpp_dir:
        converter = Path(args.llama_cpp_dir) / "convert_hf_to_gguf.py"
        if not converter.exists():
            raise SystemExit(f"convert_hf_to_gguf.py não encontrado em {converter}")
        cmd = [
            sys.executable,
            str(converter),
            str(hf_dir),
            "--outfile",
            str(gguf_path),
            "--outtype",
            args.outtype,
        ]
        print("[export] executando:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print(f"[export] GGUF gerado em: {gguf_path}")
    else:
        print(
            "\nPróximo passo para gerar o .gguf (com o repositório llama.cpp clonado):\n"
            f"  python /caminho/para/llama.cpp/convert_hf_to_gguf.py {hf_dir} "
            f"--outfile {gguf_path} --outtype {args.outtype}"
        )


if __name__ == "__main__":
    main()
