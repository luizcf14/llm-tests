"""Benchmark de GPU — Fase 0 do GEMA-PT.

Verifica CUDA, identifica a GPU e mede throughput sustentado de bf16 GEMM
(proxy da capacidade computacional de treino). As estimativas de tempo por
preset usam FLOPs ~= 6 * N_ativos * tokens com MFU tipica de ~35% do pico.
"""

import time

import torch


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponivel — verifique drivers/instalacao.")

    props = torch.cuda.get_device_properties(0)
    print(f"GPU   : {props.name} | sm_{props.major}{props.minor}")
    print(f"VRAM  : {props.total_memory / 2**30:.1f} GB total")
    print(f"Torch : {torch.__version__} | CUDA {torch.version.cuda}")

    # Throughput sustentado de bf16 GEMM (quadrada grande, regime estavel).
    n = 8192
    a = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")

    for _ in range(5):  # warmup (clocks, caching)
        c = a @ b
    torch.cuda.synchronize()

    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters

    tflops = 2 * n**3 / dt / 1e12
    print(f"GEMM bf16 {n}x{n}: {tflops:.1f} TFLOPS sustentados ({dt * 1e3:.1f} ms/iter)")

    # Estimativa de capacidade efetiva de treino (MFU ~35% do GEMM medido).
    eff = tflops * 0.35
    print(f"Capacidade efetiva estimada p/ treino: ~{eff:.0f} TFLOPS")


if __name__ == "__main__":
    main()