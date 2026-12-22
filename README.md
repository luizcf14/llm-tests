# GEMA-PT

**LLM em português brasileiro, treinada do zero, com arquitetura inspirada no Gemma 4** (Google DeepMind).

> 🚧 **Status: Fase 0 — em desenvolvimento.** Projeto de estudo e engenharia: implementar a arquitetura do Gemma 4 em PyTorch, construir um dataset pt-BR e treinar modelos configuráveis em hardware de consumidor (NVIDIA RTX 5060 Ti, 16 GB).

## 🎯 Visão geral

- **Treinado do zero** — sem pesos iniciais; todo o treino parte de inicialização aleatória.
- **Português brasileiro** — corpus próprio combinando Wikipedia, Domínio Público, corpora curados e legislação brasileira.
- **Arquitetura Gemma 4** — atenção local/global intercalada, p-RoPE, QK-Norm, MoE opcional, cabeça MTP para *speculative decoding* e modo *thinking*.
- **Configurável** — presets de ~30M a ~700M parâmetros (e variante MoE), todos definidos em YAML.
- **Chamada de ferramentas (tools)** — suporte nativo a *function calling* e saída JSON estruturada, como no Gemma 4: tokens especiais + dados sintéticos de tool use gerados via API (mesma pipeline do thinking mode). Não requer mudanças na arquitetura; entra na fase de pós-treino.

## 🏗️ Arquitetura

Componentes implementados conforme o [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770):

| Componente | Detalhe |
|---|---|
| Base | Transformer **decoder-only** |
| Normalização | **RMSNorm** pré e pós-norm + **QK-Norm** nas atenções |
| Atenção | **GQA** (Grouped-Query Attention) |
| Local/Global | Intercalação **5:1**: camadas locais com *sliding window* (~1024, configurável) entre camadas globais — reduz o KV-cache em contextos longos |
| Posicional | **RoPE** (base 10k) nas camadas locais; **p-RoPE** (p=0.25, base 1M) nas globais |
| Memória de KV | Reuso `values = keys` nas camadas globais + compartilhamento de KV-cache (~37,5% de redução segundo o relatório) |
| MLP | GeGLU-style, dimensões por preset |
| **MoE** (opcional) | Especialistas roteados *top-k* + especialista compartilhado, com *load-balancing loss* — escala reduzida do Gemma 4 26B-A4B |
| **MTP** | Cabeça(s) de *multi-token prediction*: loss auxiliar no treino e *drafter* para *speculative decoding* na inferência |
| **Thinking mode** | Tokens especiais (`<think>...</think>`) para traços de raciocínio antes da resposta |
| **Tool calling** | Chamadas de função em JSON estruturado, treinadas com dados sintéticos (ver [docs/tools-calling.md](docs/tools-calling.md)) |

**Diferenças deliberadas do oficial:** vocabulário menor (SentencePiece BPE com 16k–32k em vez de ~262k — exagero para modelos pequenos) e escala reduzida dos especialistas MoE. Multimodal (visão/áudio) e QAT ficam **fora do escopo inicial**, como possíveis fases futuras.

## 📐 Presets de modelo

Hardware de referência: **1× NVIDIA RTX 5060 Ti (16 GB)**, treino em bf16 com AMP + gradient checkpointing.

| Preset | Params ativos | VRAM (treino) | Tokens realistas | Tempo estimado* |
|---|---|---|---|---|
| Mini | ~30M | ~2 GB | 1–2B | horas – 1 dia |
| Pequeno | ~150M | ~4 GB | 5–15B | dias |
| Médio | ~350M | ~8 GB | 7–20B | 1–3 semanas |
| Grande | ~700M | ~14 GB (apertado) | 10B+ | semanas |
| MoE-mini | ~1B total / ~250M ativos | ~12 GB (optimizer 8-bit) | — | semanas |

\* Calibrado com benchmark real na RTX 5060 Ti (Fase 0): ~44 TFLOPS bf16 GEMM; passo de treino simulado do preset Pequeno (~150M) mediu **~31,7k tokens/s** (batch 4×1024, 4,3 GB VRAM) → **10B tokens ≈ 3–4 dias**. Estratégia: validar a pipeline ponta-a-ponta no preset Pequeno antes de escalar.

## 🗂️ Dados pt-BR

**Fontes:**

1. Corpora públicos curados (subset pt de mC4/OSCAR/CulturaX) — volume com pouco trabalho de limpeza;
2. Wikipédia em português (dumps/API) + livros de Domínio Público — texto limpo e confiável;
3. Legislação federal brasileira via **LexML** e **Dados Abertos do Senado** — vocabulário jurídico formal;
4. Verbetes do JusBrasil (scraping, Fase 2) — corpus complementar de domínio; ressalva: os termos de uso podem restringir reuso comercial.

**Limpeza:** filtro de idioma (pt apenas), deduplicação (exata + MinHash), remoção de boilerplate (especialmente jurídico) e filtros de qualidade.

**Tokenizer:** SentencePiece BPE treinado no corpus, vocabulário 16k–32k + tokens especiais (thinking, padding etc.). Corpus final em binários tokenizados *memory-mapped*, com split de validação e conjunto de avaliação fixo.

## 🧠 Thinking mode & MTP

- Traços de raciocínio **sintéticos gerados via API** (Gemini/GPT) a partir de perguntas de matemática, código e QA em pt-BR, com prompts controlados para estilo homogêneo;
- Misturados ao treino na fase final, junto dos tokens especiais `<think>`/`</think>`;
- A cabeça MTP também habilita **speculative decoding** na inferência (mais tokens/s no modelo treinado).

## 📁 Estrutura do projeto

```text
GEMA-PT/
├── configs/        # YAMLs dos presets (Mini → Grande, MoE)
├── docs/           # documentação técnica e decisões de design
├── src/
│   ├── model/      # atenção local/global, RMSNorm, QK-norm, RoPE/p-RoPE, MoE, MTP
│   ├── data/       # pipeline pt-BR + tokenizer SentencePiece
│   ├── training/   # loop de treino, AMP bf16, AdamW, checkpoints
│   └── inference/  # geração com KV-cache + speculative decoding
├── scripts/        # build_dataset.py, train_tokenizer.py, train.py, generate.py, evaluate.py
├── data/           # corpus bruto + binários tokenizados (não versionado)
├── artifacts/      # tokenizer treinado, checkpoints, logs (não versionado)
└── tests/          # testes dos componentes de arquitetura
```

## ⚙️ Treino e inferência

**Treino:** AdamW com cosine schedule + warmup, AMP bf16, gradient clipping, gradient checkpointing, checkpoint/resume e logging via TensorBoard. GPU única.

**Inferência:** geração com KV-cache; amostragem por temperature/top-k/top-p; *speculative decoding* usando a cabeça MTP como drafter.

## ✅ Testes

Suíte `pytest` cobrindo: causalidade da atenção, correção da máscara do sliding window, equivalência de RoPE/p-RoPE, roteamento MoE + loss de balanceamento, round-trip do tokenizer e *sanity check* de overfit em um único batch.

## 🗺️ Fases do projeto

- [x] **Fase 0** — Setup do repositório, benchmark de throughput da GPU (44 TFLOPS bf16; ~31,7k tokens/s @ ~150M), calibração dos presets
- [x] **Fase 1** — Pipeline de dados v1 (Wikipedia pt-BR → ~580M tokens) + tokenizer treinado; demais fontes pendentes
- [x] **Fase 2** — Arquitetura núcleo (dense) + testes verdes + validação em batch real (loss 10.44→9.79 no 1º passo de AdamW)
- [ ] **Fase 3** — Run escalada do preset escolhido; MoE e MTP/speculative decoding
- [ ] **Fase 4** — Dados sintéticos (raciocínio + tool calling) → thinking mode; avaliação final

## 💻 Requisitos e instalação

- Python 3.12+, GPU NVIDIA com driver recente (desenvolvido em RTX 5060 Ti — Blackwell/sm_120 exige wheels CUDA **cu128+**)
- Windows: PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128   # Blackwell/sm_120
pip install -r requirements.txt
```

## 📚 Referências

- [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770) (arXiv:2607.02770)
- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (arXiv:2503.19786)
- [Anúncio do Gemma 4 — Google Blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- [Welcome Gemma 4 — Hugging Face Blog](https://huggingface.co/blog/gemma4)

## 📄 Licença

A definir. Observações: Wikipedia é CC BY-SA; textos de legislação federal brasileira têm regime aberto (verificar termos do LexML/Senado por fonte); verbetes do JusBrasil podem ter restrições nos termos de uso.