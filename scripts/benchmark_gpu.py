"""Benchmark de throughput da GPU — Fase 0 do GEMA-PT.

Mede TFLOPs efetivos em matmul bf16 (proxy para treino) e simula um passo
de treinamento denso pequeno para estimar tokens/s reais.
Uso: python scripts/benchmark_gpu.py
"""
import time

import torch


def bench_matmul(dtype, n=8192, iters=50):
    assert torch.cuda.is_available(), "CUDA indisponivel"
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    # aquecimento
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    flops = 2 * n**3 / dt
    del a, b, c
    return flops


def bench_training_step():
    """Passo fwd+bwd de um transformer denso ~150M params (preset Pequeno)."""
    torch.manual_seed(0)
    # dims aproximadas do preset Pequeno: d_model=768, 12 camadas, vocab 32k
    d_model, n_layers, seq = 768, 12, 1024

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = torch.nn.LayerNorm(d_model)
            self.qkv = torch.nn.Linear(d_model, 3 * d_model)
            self.proj = torch.nn.Linear(d_model, d_model)
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(d_model, 4 * d_model),
                torch.nn.GELU(),
                torch.nn.Linear(4 * d_model, d_model),
            )

        def forward(self, x):
            h = self.ln(x)
            qkv = self.qkv(h).chunk(3, dim=-1)
            # atencao simplificada (causal via tril inferior) sem SDPA para medir compute bruto
            B, T, _ = qkv[0].shape
            att = qkv[0] @ qkv[1].transpose(-2, -1) / (d_model**0.5)
            mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            x = x + self.proj(att @ qkv[2])
            return x + self.mlp(self.ln(x))

    model = torch.nn.ModuleList([Block() for _ in range(n_layers)])
    emb = torch.nn.Embedding(32000, d_model).cuda().to(torch.bfloat16)
    head = torch.nn.Linear(d_model, 32000, dtype=torch.bfloat16).cuda()
    model = model.cuda().to(torch.bfloat16)
    opt = torch.optim.AdamW(list(model.parameters()) + list(emb.parameters()) + list(head.parameters()))

    x = torch.randint(0, 32000, (4, seq), device="cuda")
    y = x.clone()

    def step():
        opt.zero_grad(set_to_none=True)
        h = emb(x)
        for blk in model:
            h = blk(h)
        logits = head(h).float()
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, 32000), y.reshape(-1), ignore_index=-100
        )
        (loss * 65536).backward()  # escala p/ bf16 nao subtrair gradiente
        opt.step()
        return loss.item()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_steps = 5
    for _ in range(n_steps):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n_steps
    tokens_per_s = 4 * seq / dt
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    return tokens_per_s, vram_gb


if __name__ == "__main__":
    print("=== Benchmark GEMA-PT — Fase 0 ===")
    tflops_bf16 = bench_matmul(torch.bfloat16)
    print(f"Matmul bf16 (8192^3):        {tflops_bf16 / 1e12:.1f} TFLOPs efetivos")

    try:
        tps, vram = bench_training_step()
        print(f"Passo treino ~150M densos:   {tps:.0f} tokens/s (batch 4x1024)")
        print(f"VRAM alocada nesse teste:    {vram:.2f} GB")
        # estimativa: preset Pequeno 150M params, 10B tokens
        dias = 10e9 / tps / 86400
        print(f"Estimativa 10B tokens (~150M): {dias:.1f} dias")
    except RuntimeError as e:
        print(f"Benchmark de treino falhou (OOM?): {e}")
