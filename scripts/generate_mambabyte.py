"""Interação / geração de texto com checkpoints do MambaByte (streaming UTF-8).

Exemplos:
    # Modo interativo (REPL) usando o último checkpoint do preset mini:
    python scripts/generate_mambabyte.py --ckpt artifacts/mambabyte/mini/latest.pt

    # Geração única a partir de um prompt:
    python scripts/generate_mambabyte.py --ckpt artifacts/mambabyte/mini/latest.pt --prompt "O Brasil é" --max_bytes 200
"""

import argparse
import codecs
import sys
import time
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mambabyte.config import MambaByteConfig
from src.mambabyte.dataset import EOS_ID, ByteCodec
from src.mambabyte.model import MambaByteForCausalLM


def _sample_next_id(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
) -> torch.Tensor:
    """Amostra o próximo byte [1, 1] a partir de logits [1, V]."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    scaled = logits / temperature
    if top_k > 0:
        k = min(top_k, scaled.shape[-1])
        thresh = torch.topk(scaled, k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < thresh, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def stream_generate(
    model: MambaByteForCausalLM,
    prompt: str,
    max_new_bytes: int = 256,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    use_bf16: bool = False,
) -> Iterator[str]:
    """Gera texto em streaming incremental UTF-8 (estado recorrente O(1) por byte)."""
    device = next(model.parameters()).device
    dtype = model.embed_bytes.weight.dtype
    ids = ByteCodec.encode(prompt, add_bos=True, add_eos=False)
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    states = [layer.init_state(1, device, dtype=dtype) for layer in model.layers]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        # Prefill do prompt
        last_hidden = None
        for t in range(inp.shape[1]):
            h = model.embed_bytes(inp[:, t])
            for i, layer in enumerate(model.layers):
                h, *new_state = layer.step(h, *states[i])
                states[i] = tuple(new_state)
            last_hidden = h

        # Geração byte a byte
        for _ in range(max_new_bytes):
            logits = model.lm_head(model.norm(last_hidden)).float()
            next_id = _sample_next_id(logits, temperature=temperature, top_k=top_k, top_p=top_p)
            byte_val = int(next_id.item())
            if byte_val == EOS_ID:
                break
            if 0 <= byte_val <= 255:
                chunk = decoder.decode(bytes([byte_val]), final=False)
                if chunk:
                    yield chunk

            h = model.embed_bytes(next_id.squeeze(-1))
            for i, layer in enumerate(model.layers):
                h, *new_state = layer.step(h, *states[i])
                states[i] = tuple(new_state)
            last_hidden = h

    tail = decoder.decode(b"", final=True)
    if tail:
        yield tail


def load_model(ckpt_path: Path, device: torch.device) -> tuple[MambaByteForCausalLM, int]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = MambaByteConfig(**ckpt["model_cfg"])
    model = MambaByteForCausalLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, int(ckpt.get("step", 0))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interação com modelo MambaByte treinado")
    p.add_argument(
        "--ckpt",
        default="artifacts/mambabyte/mini/latest.pt",
        help="caminho do checkpoint .pt",
    )
    p.add_argument("--prompt", default=None, help="prompt único (se omitido, abre modo interativo)")
    p.add_argument("--max_bytes", type=int, default=256, help="máximo de bytes gerados por resposta")
    p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy (determinístico)")
    p.add_argument("--top_k", type=int, default=0, help="0 = desativado")
    p.add_argument("--top_p", type=float, default=0.95, help="nucleus sampling (1.0 = desativado)")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def _run_once(
    model: MambaByteForCausalLM,
    prompt: str,
    max_bytes: int,
    temperature: float,
    top_k: int,
    top_p: float,
    use_bf16: bool,
) -> None:
    t0 = time.perf_counter()
    chars = 0
    print(prompt, end="", flush=True)
    for piece in stream_generate(
        model,
        prompt=prompt,
        max_new_bytes=max_bytes,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        use_bf16=use_bf16,
    ):
        print(piece, end="", flush=True)
        chars += len(piece)
    dt = max(1e-6, time.perf_counter() - t0)
    print(f"\n\n[{chars} chars em {dt:.2f}s | {chars/dt:.1f} chars/s]")


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise SystemExit(
            f"Checkpoint não encontrado em {ckpt_path}.\n"
            "Treine antes com: python scripts/train_mambabyte.py --preset mini"
        )

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model, step = load_model(ckpt_path, device)
    print(
        f"[MambaByte] carregado {ckpt_path.name} (step={step}, "
        f"{model.n_params()/1e6:.2f}M params, device={device})"
    )

    if args.prompt is not None:
        _run_once(model, args.prompt, args.max_bytes, args.temperature, args.top_k, args.top_p, use_bf16)
        return

    # Modo interativo (REPL)
    temp, top_k, top_p, max_bytes = args.temperature, args.top_k, args.top_p, args.max_bytes
    print("Comandos: :temp <v> | :top_p <v> | :top_k <v> | :max <bytes> | :sair\n")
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
        if cmd.startswith(":max "):
            max_bytes = int(cmd.split()[1])
            print(f"max_bytes = {max_bytes}")
            continue

        _run_once(model, prompt, max_bytes, temp, top_k, top_p, use_bf16)


if __name__ == "__main__":
    main()
