"""Interação / geração de texto com checkpoints do GEMA-PT (Transformer).

Exemplos:
    # Modo interativo (REPL):
    python scripts/generate.py --ckpt artifacts/runs/mini_run/ckpt.pt --preset mini

    # Prompt único:
    python scripts/generate.py --ckpt artifacts/runs/mini_run/ckpt.pt --preset mini --prompt "O Brasil é" --max_tokens 120
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterator

import sentencepiece as spm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.model.config import ModelConfig, list_presets
from src.model.gemma_pt import GemmaPTForCausalLM


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: list[int],
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
) -> int:
    """Amostra o próximo token a partir de logits [V]."""
    logits = logits.clone()
    if repetition_penalty != 1.0 and generated_ids:
        for tid in set(generated_ids):
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())

    scaled = logits / temperature
    if top_k > 0:
        k = min(top_k, scaled.shape[-1])
        thresh = torch.topk(scaled, k).values[-1]
        scaled = scaled.masked_fill(scaled < thresh, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def stream_generate(
    model: GemmaPTForCausalLM,
    sp: spm.SentencePieceProcessor,
    bos_id: int,
    eos_id: int,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.1,
    max_ctx: int = 1024,
    use_bf16: bool = False,
) -> Iterator[str]:
    """Geração autoregressiva com streaming limpo via diff de DecodeIds."""
    device = next(model.parameters()).device
    prompt_ids = [bos_id, *sp.Encode(prompt)]
    all_ids = list(prompt_ids)
    gen_ids: list[int] = []
    prev_text = ""

    for _ in range(max_new_tokens):
        ctx = all_ids[-max_ctx:]
        inp = torch.tensor([ctx], dtype=torch.long, device=device)
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            logits, _ = model(inp)
        next_id = _sample_next_token(
            logits[0, -1],
            generated_ids=gen_ids[-64:],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if next_id == eos_id:
            break
        all_ids.append(next_id)
        gen_ids.append(next_id)

        decoded = sp.DecodeIds(gen_ids)
        delta = decoded[len(prev_text) :]
        if delta:
            yield delta
            prev_text = decoded


def load_tokenizer(tok_dir: Path) -> tuple[spm.SentencePieceProcessor, int, int]:
    model_path = tok_dir / "sp.model"
    special_path = tok_dir / "special_ids.json"
    if not model_path.exists() or not special_path.exists():
        raise SystemExit(
            f"Tokenizer não encontrado em {tok_dir}. "
            "Rode antes: python scripts/train_tokenizer.py"
        )
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    special = json.loads(special_path.read_text(encoding="utf-8"))["special_tokens"]
    return sp, int(special["<bos>"]), int(special["<eos>"])


def load_model(
    ckpt_path: Path, preset: str | None, device: torch.device
) -> tuple[GemmaPTForCausalLM, str, int]:
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    resolved_preset = preset or state.get("preset")
    if not resolved_preset:
        raise SystemExit(
            "Checkpoint não traz o nome do preset salvo — informe --preset (ex.: --preset mini)."
        )
    cfg = ModelConfig.from_preset(resolved_preset)
    model = GemmaPTForCausalLM(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, resolved_preset, int(state.get("step", 0))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interação com modelo GEMA-PT (Transformer)")
    p.add_argument("--ckpt", required=True, help="caminho do checkpoint ckpt.pt")
    p.add_argument(
        "--preset",
        default=None,
        choices=list_presets(),
        help="preset do modelo (obrigatório se o ckpt não tiver 'preset' salvo)",
    )
    p.add_argument("--tokenizer_dir", default="artifacts/tokenizer")
    p.add_argument("--prompt", default=None, help="prompt único (se omitido, abre modo interativo)")
    p.add_argument("--max_tokens", type=int, default=128)
    p.add_argument("--max_ctx", type=int, default=1024, help="contexto máximo enviado ao modelo")
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy (determinístico)")
    p.add_argument("--top_k", type=int, default=40, help="0 = desativado")
    p.add_argument("--top_p", type=float, default=0.95, help="1.0 = desativado")
    p.add_argument("--rep_penalty", type=float, default=1.1, help="penalidade de repetição (1.0 = off)")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def _run_once(
    model: GemmaPTForCausalLM,
    sp: spm.SentencePieceProcessor,
    bos_id: int,
    eos_id: int,
    prompt: str,
    max_tokens: int,
    max_ctx: int,
    temperature: float,
    top_k: int,
    top_p: float,
    rep_penalty: float,
    use_bf16: bool,
) -> None:
    t0 = time.perf_counter()
    n_chunks = 0
    print(prompt, end="", flush=True)
    for piece in stream_generate(
        model,
        sp=sp,
        bos_id=bos_id,
        eos_id=eos_id,
        prompt=prompt,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=rep_penalty,
        max_ctx=max_ctx,
        use_bf16=use_bf16,
    ):
        print(piece, end="", flush=True)
        n_chunks += 1
    dt = max(1e-6, time.perf_counter() - t0)
    print(f"\n\n[{n_chunks} tokens em {dt:.2f}s | {n_chunks/dt:.1f} tok/s]")


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint não encontrado em {ckpt_path}.")

    tok_dir = Path(args.tokenizer_dir)
    if not tok_dir.is_absolute():
        tok_dir = ROOT / tok_dir

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    sp, bos_id, eos_id = load_tokenizer(tok_dir)
    model, preset, step = load_model(ckpt_path, args.preset, device)
    print(
        f"[GEMA-PT] carregado {ckpt_path.name} (preset={preset}, step={step}, "
        f"{model.n_params()/1e6:.2f}M params, device={device})"
    )

    if args.prompt is not None:
        _run_once(
            model, sp, bos_id, eos_id, args.prompt,
            args.max_tokens, args.max_ctx, args.temperature,
            args.top_k, args.top_p, args.rep_penalty, use_bf16,
        )
        return

    temp, top_k, top_p = args.temperature, args.top_k, args.top_p
    rep, max_tokens = args.rep_penalty, args.max_tokens
    print("Comandos: :temp <v> | :top_p <v> | :top_k <v> | :rep <v> | :max <tokens> | :sair\n")
    while True:
        try:
            prompt = input("Prompt> ")
        except (EOFError, KeyboardInterrupt):
            print("\nSaindo.")
            break

        cmd = prompt.strip()
        if not cmd:
            continue
        if cmd in (":sair", ":quit", ":exit"):
            break
        if cmd.startswith(":temp "):
            temp = float(cmd.split()[1])
            print(f"temperature = {temp}")
            continue
        if cmd.startswith(":top_p "):
            top_p = float(cmd.split()[1])
            print(f"top_p = {top_p}")
            continue
        if cmd.startswith(":top_k "):
            top_k = int(cmd.split()[1])
            print(f"top_k = {top_k}")
            continue
        if cmd.startswith(":rep "):
            rep = float(cmd.split()[1])
            print(f"rep_penalty = {rep}")
            continue
        if cmd.startswith(":max "):
            max_tokens = int(cmd.split()[1])
            print(f"max_tokens = {max_tokens}")
            continue

        _run_once(
            model, sp, bos_id, eos_id, prompt,
            max_tokens, args.max_ctx, temp, top_k, top_p, rep, use_bf16,
        )


if __name__ == "__main__":
    main()
