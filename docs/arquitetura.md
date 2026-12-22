# Arquitetura e Treinamento — GEMA-PT

Documento de referência da Fase 2: o que cada camada do modelo faz, **por que** ela existe (com base no Gemma 3/4) e **como treinar**.

## Camadas do modelo (`src/model/gemma_pt.py`)

Fluxo por camada decoder (normas pré E pós, assinatura Gemma 3/4):

```text
x = x + post_attention_layernorm( attn( input_layernorm(x) ) )
x = x + post_feedforward_layernorm( mlp( pre_feedforward_layernorm(x) ) )
```

| Componente | Por que usamos (fonte/motivo) |
|---|---|
| **Embeddings escalados** (`× √hidden`) | Convenção do Gemma ("ScaledWordEmbedding"): estabiliza a escala dos gradientes na inicialização de modelos pequenos. |
| **RMSNorm ×4 por camada** (pré/pós) | RMSNorm normaliza sem centralizar média — mais barato e estável que LayerNorm (Zhang & Sennrich 2019). O padrão duplo pré+pós-norm é o do relatório Gemma 3/4: pré-norm preserva o fluxo dos residuais, pós-norm estabiliza a saída de cada sub-camada. |
| **GQA** (Grouped-Query Attention) | Menos heads de K/V que de Q → KV-cache muito menor e inferência mais rápida com qualidade quase equivalente à MHA (Ainslie et al. 2023). Presets usam 2–4 grupos KV. |
| **QK-Norm** (RMSNorm por head em q/k, antes do RoPE) | Substitui o soft-capping do Gemma 2: limita logits de atenção sem distorcer gradientes; essencial para estabilidade em bf16 e taxas de aprendizado maiores (Henry et al. 2020 / relatório Gemma 3). |
| **Atenção local/global intercalada** (`local_global_ratio` locais : 1 global, primeira camada sempre local) | Contexto longo sem explosão de KV-cache: só as camadas globais atendem todo o histórico; as locais usam janela deslizante (~1024 tokens). Ablação do Gemma 3 mostra impacto mínimo na perplexidade (5:1 é o padrão dos modelos médios/grandes). |
| **Sliding window nas camadas locais** | Reduz a memória do KV-cache em >85% vs atenção global pura em contextos de 32k+ (relatório Gemma 3, fig. 5/6), mantendo dependências de curto prazo — que são a maioria dos casos reais. |
| **RoPE completo base 10k (locais) / p-RoPE parcial p=0.25 base 1M (globais)** | RoPE codifica posição por rotação (sucessão relativa, extrapola melhor que posicional absoluta). O Gemma 4 usa rotação **parcial** nas globais: só 25% das dims rotacionadas → melhora a extrapolação de contexto longo e permite compressões de KV. Base alta (1M) nas globais é convenção Gemma 3/4 para long-context. |
| **`values = keys` nas camadas globais** (`reuse_keys_as_values`, sem v_proj) | O relatório Gemma 4 reusa a key pós-RoPE como valor nas globais: corta o KV-cache dessas camadas pela metade (~37,5% do footprint global). |
| **MLP GeGLU** (gate/up/down, GELU-tanh, sem bias) | FFN de maior capacidade com portões; a aproximação tanh da GELU é exatamente a dos pesos oficiais Gemma (`PytorchGELUTanh` nos dumps HF). |
| **lm_head empilhado (tied)** | Com vocab 32k, economiza ~16M parâmetros — pesado para modelos de 30–150M. Gemma grandes não usam; nós usamos por custo/benefício em escala pequena. |
| **Norm final + logits em fp32** | Estabilidade do cross-entropy sob AMP bf16 (logits convertidos antes da loss). |

**Reservado para a Fase 3:** MoE (especialistas roteados + compartilhado, já parametrizado no preset `moe_mini`) e cabeças MTP para speculative decoding. Os tokens especiais de thinking/tools já existem no tokenizer (`scripts/train_tokenizer.py` → `special_ids.json`).

## Como treinar

### Pré-requisitos
1. Dataset tokenizado (ver [pipeline-dados.md](pipeline-dados.md)): `data/tokenized/{train,val}.bin` + meta.json;
2. Tokenizer em `artifacts/tokenizer/` (o vocab_size real é resolvido automaticamente via `special_ids.json`).

### Smoke test (validação rápida na GPU)
```powershell
python scripts/train.py --preset mini --max_steps 150 --log_every 10 --eval_every 75
```
Esperado: loss caindo de ~ln(32000) ≈ 10,4 nos primeiros passos.

### Run completa (exemplo — preset Pequeno)
```powershell
python scripts/train.py --preset pequeno --seq_len 1024 --batch_size 8 --grad_accum 4 `
    --lr 3e-4 --warmup_steps 200 --max_steps 50000 --eval_every 500 --save_every 1000
```

### O que o script faz (`scripts/train.py`)
- **Otimizador**: AdamW (β₂=0.95, weight decay padrão) com **warmup linear + decaimento cosseno** até 10% do pico;
- **AMP bf16** via `torch.autocast` — sem GradScaler (bf16 não precisa); logits/loss em fp32;
- **Clipping** de gradiente (norma 1.0) a cada passo de otimizador + **acumulação** (`--grad_accum`) para batch efetivo maior que a VRAM permite;
- **Logging**: TensorBoard em `artifacts/runs/<run>/tb` (train/loss, train/lr, val/loss, perf/tokens_per_s) + console. Visualizar com `tensorboard --logdir artifacts\runs\<run>\tb`;
- **Checkpoints**: `ckpt.pt` (modelo+otimizador+sched+step) a cada `--save_every`; retomar com `--resume`;
- **Avaliação**: loss/ppl no val.bin periódico.

### VRAM por preset (RTX 5060 Ti 16GB, bf16 + checkpointing)
Ver tabela no README. Para presets Médio/Grande adicione `--checkpointing` e reduza `--batch_size` com `--grad_accum` compensando. Calibração de parâmetros: `python scripts/calibrate_presets.py`.

## Testes

```powershell
python -m pytest tests -q
```
Cobrem: limpeza/dedup (test_clean, test_dedup), RoPE/p-RoPE (test_rope) e modelo — máscaras de sliding window, **causalidade** (logits não dependem do futuro), forward/loss, pesos empilhados e sanity check de overfit em um batch (test_model).