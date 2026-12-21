# Benchmarks — GEMA-PT

## Fase 0 — Throughput da GPU (2026-12-21)

Hardware: **NVIDIA RTX 5060 Ti (16 GB)**, sm_120 (Blackwell), PyTorch 2.11.0+cu128, bf16 suportado.
Script: `scripts/benchmark_gpu.py`

| Métrica | Resultado |
|---|---|
| Matmul bf16 (8192³) | **44–52 TFLOPs** efetivos (duas execuções: 44 e 51,7 — variação térmica/de background) |
| Passo de treino ~150M densos (batch 4×1024, seq 1024) | **~32.000–37.000 tokens/s** |
| VRAM alocada nesse teste | 4,26 GB |

> Nota: os números do README (44 TFLOPs / ~31,7k tokens/s) vêm de uma execução; este documento registra também a segunda execução (51,7 TFLOPs / ~37k tokens/s). Usar o valor **conservador** para planejamento.

### Estimativas calibradas para o preset Pequeno (~150M params)

- **10B tokens ≈ 3 dias** de treino contínuo (sem paradas).
- Margem para overhead real (dataloader, avaliação, checkpoints): contar ~1,3–1,5× → **4–5 dias**.
- Preset Médio (~350M): tempo ~2,3× maior por token → 10B tokens ≈ 1 semana.
- Preset Grande (~700M) e MoE-mini: viáveis, mas com gradient checkpointing obrigatório; medir na prática na Fase 3.

### Observações metodológicas

- O teste de treino usa atenção simplificada (sem SDPA/flash attention) e cross-entropy em fp32 — números são **otimistas/pessimistas dependendo do componente**; a ordem de grandeza é válida para calibrar os presets do README.
- A VRAM medida (4,26 GB) confirma folga confortável no preset Pequeno; o Grande (~700M) deve ficar próximo de 13–15 GB com checkpointing — testar antes de comprometer runs longas.

### Decisão decorrente

Estratégia confirmada: **validar pipeline ponta-a-ponta no preset Pequeno** (dias, não semanas), depois escalar para Médio/Grande/MoE na Fase 3.