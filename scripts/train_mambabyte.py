"""CLI de treino dedicado ao MambaByte (desacoplado do GEMA-PT).

Exemplos:
    # 1. Sanity check (overfit em 1 batch — loss deve cair perto de 0):
    python scripts/train_mambabyte.py --preset mini --overfit --max_steps 100 --seq_len 256 --batch_size 2 --grad_accum 1

    # 2. Smoke run no preset mini (~30M) na RTX 5060 Ti:
    python scripts/train_mambabyte.py --preset mini --max_steps 1000 --seq_len 512 --batch_size 4 --grad_accum 4

    # 3. Retomar de checkpoint:
    python scripts/train_mambabyte.py --preset mini --resume artifacts/mambabyte/mini/latest.pt
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mambabyte.config import MambaByteConfig, list_presets
from src.mambabyte.trainer import MambaByteTrainer, TrainConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treino MambaByte (token-free, bytes UTF-8)")
    p.add_argument("--preset", default="mini", choices=list_presets())
    p.add_argument("--data_dir", default="data/clean/parts")
    p.add_argument("--out_dir", default=None, help="default: artifacts/mambabyte/<preset>")
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_interval", type=int, default=200)
    p.add_argument("--eval_steps", type=int, default=10)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--sample_interval", type=int, default=200)
    p.add_argument("--checkpointing", action="store_true", help="ativa gradient checkpointing")
    p.add_argument("--compile", action="store_true", help="ativa torch.compile (recomendado no Linux)")
    p.add_argument("--no_shuffle", action="store_true", help="desativa embaralhamento dos documentos/blocos")
    p.add_argument("--shuffle_buffer", type=int, default=256, help="tamanho do buffer de embaralhamento")
    p.add_argument("--overfit", action="store_true", help="sanity check: overfit em 1 batch")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--resume", default=None, help="caminho de checkpoint .pt para retomar")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = ROOT / args.data_dir
    jsonl_paths = sorted(data_dir.glob("part-*.jsonl"))
    if not jsonl_paths:
        raise SystemExit(
            f"Nenhum part-*.jsonl encontrado em {data_dir}. "
            "Rode antes: python scripts/build_dataset.py --stage clean"
        )

    out_dir = args.out_dir or str(ROOT / "artifacts" / "mambabyte" / args.preset)
    model_cfg = MambaByteConfig.from_preset(args.preset)
    train_cfg = TrainConfig(
        preset=args.preset,
        data_dir=str(data_dir),
        out_dir=out_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        eval_steps=args.eval_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        sample_interval=args.sample_interval,
        use_checkpointing=args.checkpointing,
        compile_model=args.compile,
        shuffle=not args.no_shuffle,
        shuffle_buffer=args.shuffle_buffer,
        overfit_one_batch=args.overfit,
        device=args.device,
        resume_from=args.resume,
        seed=args.seed,
    )

    trainer = MambaByteTrainer(model_cfg, train_cfg, jsonl_paths)
    trainer.train()


if __name__ == "__main__":
    main()
