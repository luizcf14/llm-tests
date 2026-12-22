"""Loop de treino dedicado ao MambaByte (desacoplado do GEMA-PT).

Recursos:
- AMP bf16 automático em CUDA (sem GradScaler) e fallback fp32 em CPU;
- AdamW com weight decay apenas em matrizes 2D (exclui RMSNorm, bias, A_log, D);
- Warmup linear + cosine decay + gradient clipping + gradient accumulation;
- Validação periódica, amostras de texto geradas em UTF-8, TensorBoard opcional,
  checkpoint/resume e modo `--overfit` (sanity check em 1 batch).
"""

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader

from src.mambabyte.config import MambaByteConfig
from src.mambabyte.dataset import BOS_ID, EOS_ID, ByteCodec, ByteJsonlDataset
from src.mambabyte.model import MambaByteForCausalLM


@dataclass
class TrainConfig:
    preset: str = "mini"
    data_dir: str = "data/clean/parts"
    out_dir: str = "artifacts/mambabyte/mini"
    seq_len: int = 512
    batch_size: int = 4
    grad_accum: int = 4
    max_steps: int = 1000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_steps: int = 10
    log_interval: int = 10
    save_interval: int = 500
    sample_interval: int = 200
    sample_prompt: str = "O Brasil é um país"
    sample_bytes: int = 120
    val_every: int = 500
    shuffle: bool = True
    shuffle_buffer: int = 256
    use_checkpointing: bool = False
    compile_model: bool = False
    overfit_one_batch: bool = False
    seed: int = 42
    device: str = "auto"
    resume_from: str | None = None


def cosine_lr(
    step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr_ratio: float = 0.1
) -> float:
    """Warmup linear seguido de decaimento cosseno até max_lr * min_lr_ratio."""
    min_lr = max_lr * min_lr_ratio
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    denom = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / denom
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_optimizer(
    model: MambaByteForCausalLM, lr: float, weight_decay: float
) -> torch.optim.AdamW:
    """AdamW aplicando weight decay apenas em projeções 2D (nunca em norms/bias/A_log/D)."""
    no_decay_names = ("bias", "norm", "A_log", "D")
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim < 2 or any(k in name for k in no_decay_names):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    fused = torch.cuda.is_available() and next(model.parameters()).is_cuda
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=fused)


def _infinite_loader(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise RuntimeError("Dataset vazio — verifique data_dir e seq_len.")


class MambaByteTrainer:
    def __init__(
        self,
        model_cfg: MambaByteConfig,
        train_cfg: TrainConfig,
        jsonl_paths: list[Path],
    ) -> None:
        self.model_cfg = model_cfg
        self.cfg = train_cfg
        self.jsonl_paths = jsonl_paths

        torch.manual_seed(train_cfg.seed)
        if train_cfg.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(train_cfg.device)
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        self.out_dir = Path(train_cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.raw_model = MambaByteForCausalLM(
            model_cfg, use_checkpointing=train_cfg.use_checkpointing
        ).to(self.device)
        self.optimizer = build_optimizer(
            self.raw_model, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
        )
        self.step = 0

        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(self.out_dir / "tb"))
        except Exception:
            pass

        if train_cfg.resume_from:
            self.load_checkpoint(Path(train_cfg.resume_from))

        # torch.compile após carregar checkpoint para preservar chaves limpas no state_dict.
        if train_cfg.compile_model:
            self.model = torch.compile(self.raw_model)
        else:
            self.model = self.raw_model

    def _make_loader(self, split: str) -> DataLoader:
        ds = ByteJsonlDataset(
            self.jsonl_paths,
            seq_len=self.cfg.seq_len,
            val_every=self.cfg.val_every,
            split=split,
            shuffle=(self.cfg.shuffle and split == "train" and not self.cfg.overfit_one_batch),
            shuffle_buffer=self.cfg.shuffle_buffer,
            seed=self.cfg.seed,
        )
        return DataLoader(ds, batch_size=self.cfg.batch_size, drop_last=True)

    def save_checkpoint(self, tag: str) -> Path:
        ckpt_path = self.out_dir / f"{tag}.pt"
        payload = {
            "step": self.step,
            "model_cfg": asdict(self.model_cfg),
            "train_cfg": asdict(self.cfg),
            "model_state": self.raw_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        torch.save(payload, ckpt_path)
        latest = self.out_dir / "latest.pt"
        if ckpt_path != latest:
            torch.save(payload, latest)
        return ckpt_path

    def load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.step = int(ckpt["step"])

    @torch.no_grad()
    def evaluate(self) -> float | None:
        self.model.eval()
        loader = self._make_loader("val")
        losses: list[float] = []
        for i, (x, y) in enumerate(loader):
            if i >= self.cfg.eval_steps:
                break
            x, y = x.to(self.device), y.to(self.device)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16
            ):
                _, loss = self.model(x, labels=y)
            losses.append(float(loss.item()))
        self.model.train()
        return sum(losses) / len(losses) if losses else None

    @torch.no_grad()
    def sample_text(self) -> str:
        self.raw_model.eval()
        ids = ByteCodec.encode(self.cfg.sample_prompt, add_bos=True, add_eos=False)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16
        ):
            out = self.raw_model.generate(
                inp,
                max_new_bytes=self.cfg.sample_bytes,
                temperature=0.8,
                eos_id=EOS_ID,
            )
        self.raw_model.train()
        return ByteCodec.decode(out[0].tolist(), skip_special=True)

    def train(self) -> dict[str, float]:
        self.model.train()
        train_loader = self._make_loader("train")
        data_iter = _infinite_loader(train_loader)
        fixed_batch = next(data_iter) if self.cfg.overfit_one_batch else None

        n_params = self.raw_model.n_params()
        bytes_per_step = self.cfg.batch_size * self.cfg.seq_len * self.cfg.grad_accum
        print(
            f"[MambaByte] preset={self.cfg.preset} | params={n_params/1e6:.2f}M | "
            f"device={self.device} | bf16={self.use_bf16} | compile={self.cfg.compile_model} | "
            f"shuffle={self.cfg.shuffle} | bytes/step={bytes_per_step}"
        )

        last_loss = float("nan")
        t0 = time.perf_counter()

        while self.step < self.cfg.max_steps:
            lr = cosine_lr(
                self.step,
                self.cfg.max_steps,
                self.cfg.warmup_steps,
                self.cfg.lr,
                self.cfg.min_lr_ratio,
            )
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(self.cfg.grad_accum):
                x, y = fixed_batch if fixed_batch is not None else next(data_iter)
                x, y = x.to(self.device), y.to(self.device)
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16
                ):
                    _, loss = self.model(x, labels=y)
                    loss_scaled = loss / self.cfg.grad_accum
                loss_scaled.backward()
                accum_loss += float(loss.item()) / self.cfg.grad_accum

            if self.cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            self.step += 1
            last_loss = accum_loss

            if self.step % self.cfg.log_interval == 0 or self.step == 1:
                dt = max(1e-6, time.perf_counter() - t0)
                bps = (bytes_per_step * self.cfg.log_interval) / dt if self.step > 1 else bytes_per_step / dt
                vram = (
                    f" | vram={torch.cuda.max_memory_allocated(self.device)/1e9:.2f}GB"
                    if self.device.type == "cuda"
                    else ""
                )
                print(
                    f"step {self.step:5d}/{self.cfg.max_steps} | "
                    f"loss={last_loss:.4f} | bpb={last_loss/math.log(2):.3f} | "
                    f"lr={lr:.2e} | {bps/1e3:.1f}k bytes/s{vram}"
                )
                if self.writer is not None:
                    self.writer.add_scalar("train/loss", last_loss, self.step)
                    self.writer.add_scalar("train/bpb", last_loss / math.log(2), self.step)
                    self.writer.add_scalar("train/lr", lr, self.step)
                t0 = time.perf_counter()

            if (
                not self.cfg.overfit_one_batch
                and self.cfg.eval_interval > 0
                and self.step % self.cfg.eval_interval == 0
            ):
                val_loss = self.evaluate()
                if val_loss is not None:
                    print(
                        f"  [val] step {self.step} | val_loss={val_loss:.4f} | "
                        f"val_bpb={val_loss/math.log(2):.3f}"
                    )
                    if self.writer is not None:
                        self.writer.add_scalar("val/loss", val_loss, self.step)

            if self.cfg.sample_interval > 0 and self.step % self.cfg.sample_interval == 0:
                sample = self.sample_text().replace("\n", " ")
                print(f"  [sample] {sample[:200]}")

            if self.cfg.save_interval > 0 and self.step % self.cfg.save_interval == 0:
                ckpt = self.save_checkpoint(f"ckpt_step_{self.step:06d}")
                print(f"  [ckpt] salvo em {ckpt}")

        self.save_checkpoint("latest")
        if self.writer is not None:
            self.writer.close()
        return {"step": float(self.step), "train_loss": last_loss}
