"""Script de treino do GEMA-PT (Fase 2 em diante).

Pipeline: AdamW + warmup/cosine, AMP bf16 (sem GradScaler), gradient clipping,
acumulação de gradiente, logging TensorBoard e checkpoint/resume.

O treino é orientado a PASSOS DE OTIMIZADOR (--max_steps), não a épocas: as
janelas do train.bin são percorridas em loop infinito até atingir max_steps.
Uma passada completa pelo corpus (~580M tokens) equivale a aproximadamente
tokens_corpus / (batch_size * grad_accum * seq_len) passos.

Uso:
    python scripts/train.py --preset mini --max_steps 200        # smoke test na GPU
    python scripts/train.py --preset pequeno --seq_len 1024      # run completa

Dados: data/tokenized/{train,val}.bin (build_dataset.py --stage tokenize);
use --data_dir para apontar outra pasta (ex.: cópia local em vez de mount).
Checkpoints/logs: artifacts/runs/<run_name>/.
"""

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar src/ ao rodar como script

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.model.config import ModelConfig
from src.model.gemma_pt import GemmaPTForCausalLM
from src.training.data import TokenBinDataset


def build_lr_lambda(warmup_steps: int, total_steps: int):
    """Warmup linear + decaimento cosseno até 10% do pico."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return fn


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> AdamW:
    """AdamW com weight decay apenas em matrizes 2D+ (exclui RMSNorm e biases)."""
    decay, no_decay = [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in name or "bias" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def evaluate(model, loader, device, max_batches: int = 30) -> float:
    """Loss média em até `max_batches` lotes de validação (barato e estável)."""
    model.eval()
    losses = []
    with torch.no_grad():
        for i, (x, _y) in enumerate(loader):
            if i >= max_batches:
                break
            x_dev = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # GemmaPTForCausalLM já faz shift-1 internamente -> labels=x_dev
                _, loss = model(x_dev, labels=x_dev)
            losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="mini")
    parser.add_argument("--run_name", default=None, help="padrão: <preset>_<data>")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=200, help="passos de otimizador")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--eval_batches", type=int, default=30, help="lotes de val por avaliação")
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (VRAM)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--data_dir",
        default=None,
        help="pasta dos .bin tokenizados (padrão: data/tokenized do repositório)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponível — treino exige GPU (AMP bf16).")
    device = torch.device("cuda")
    torch.manual_seed(42)

    run_name = args.run_name or f"{args.preset}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = ROOT / "artifacts" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir / "tb"))

    cfg = ModelConfig.from_preset(args.preset)
    model = GemmaPTForCausalLM(cfg, use_checkpointing=args.checkpointing).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    sched = LambdaLR(opt, build_lr_lambda(args.warmup_steps, args.max_steps))

    data_dir = Path(args.data_dir) if args.data_dir else ROOT / "data" / "tokenized"
    train_ds = TokenBinDataset(data_dir / "train.bin", args.seq_len)
    val_ds = TokenBinDataset(data_dir / "val.bin", args.seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=min(8, len(val_ds)), shuffle=False, num_workers=0)

    start_step = 0
    ckpt_path = run_dir / "ckpt.pt"
    if args.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_step = int(state["step"])

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_tokens = tokens_per_step * args.max_steps
    tok_str = f"{total_tokens / 1e9:.2f}B" if total_tokens >= 1e9 else f"{total_tokens / 1e6:.0f}M"
    print(f"[GEMA-PT] preset={args.preset} params={n_params/1e6:.1f}M "
          f"seq={args.seq_len} bs={args.batch_size}x{args.grad_accum} run={run_name}")
    print(f"[GEMA-PT] dados: {data_dir} | alvo: {args.max_steps} passos (~{tok_str} tokens) "
          f"| 1 passada do corpus ≈ {len(train_ds)*args.seq_len//max(tokens_per_step,1)} passos")

    model.train()
    step = start_step
    tokens_since_log = 0
    t_log = time.perf_counter()
    data_iter = iter(train_loader)

    first_batch = True
    while step < args.max_steps:
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        step_tokens = 0

        for _ in range(args.grad_accum):
            try:
                if first_batch:
                    t_data0 = time.perf_counter()
                x, _y = next(data_iter)
                if first_batch:
                    dt_data = time.perf_counter() - t_data0
                    print(f"[GEMA-PT] primeiro lote carregado em {dt_data:.2f}s"
                          + ("  ← ALTO! O caminho dos dados está lento; copie os .bin "
                             "para disco local e use --data_dir" if dt_data > 5 else ""), flush=True)
                    first_batch = False
            except StopIteration:
                data_iter = iter(train_loader)  # loop infinito de janelas fixas
                x, _y = next(data_iter)
            x = x.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                # GemmaPTForCausalLM já faz shift-1 internamente -> labels=x
                _, loss = model(x, labels=x)
            (loss / args.grad_accum).backward()
            accum_loss += loss.item() / args.grad_accum
            step_tokens += x.shape[0] * x.shape[1]

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        tokens_since_log += step_tokens

        if step % args.log_every == 0 or step == start_step + 1:
            dt = time.perf_counter() - t_log
            tok_s = tokens_since_log / max(dt, 1e-9)
            lr_now = opt.param_groups[0]["lr"]
            restantes = args.max_steps - step
            eta_h = (restantes * tokens_per_step / max(tok_s, 1.0)) / 3600
            pct = 100.0 * step / args.max_steps
            print(f"step {step}/{args.max_steps} ({pct:.1f}%) | loss {accum_loss:.4f} "
                  f"| lr {lr_now:.2e} | {tok_s:,.0f} tok/s | ETA ~{eta_h:.1f}h "
                  f"| vram {torch.cuda.memory_allocated()/2**30:.1f}GB", flush=True)
            writer.add_scalar("train/loss", accum_loss, step)
            writer.add_scalar("train/lr", lr_now, step)
            writer.add_scalar("perf/tokens_per_s", tok_s, step)
            tokens_since_log = 0
            t_log = time.perf_counter()

        if args.eval_every and step % args.eval_every == 0:
            val_loss = evaluate(model, val_loader, device, max_batches=args.eval_batches)
            ppl = math.exp(min(val_loss, 20))
            print(f"step {step:>6} | VAL loss {val_loss:.4f} (ppl ~{ppl:.1f})", flush=True)
            writer.add_scalar("val/loss", val_loss, step)

        if args.save_every and step % args.save_every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "preset": args.preset}, ckpt_path)

    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "step": step, "preset": args.preset}, ckpt_path)
    print(f"[GEMA-PT] treino concluído em {run_dir} (checkpoint: {ckpt_path})")
    writer.close()


if __name__ == "__main__":
    main()