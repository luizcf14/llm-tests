# Pipeline de Dados pt-BR — Documentação Técnica

**Status:** implementado na Fase 1 (dez/2026). Fonte atual: Wikipédia pt-BR; demais fontes (Domínio Público, LexML/Senado, JusBrasil) entram em etapas posteriores.

## Fluxo do pipeline

```text
data/raw/wikipedia/part-*.jsonl        (wikitext bruto — download_wikipedia.py)
        │  scripts/build_dataset.py --stage clean [--near]
        ▼
data/clean/parts/part-*.jsonl          (texto limpo + dedup; stats.json ao lado)
        │  scripts/build_dataset.py --stage corpus-text
        ▼
data/clean/tokenizer_input.txt         (amostra p/ treino do tokenizer)
        │  scripts/train_tokenizer.py --input ... [--vocab_size 32000]
        ▼
artifacts/tokenizer/{sp.model, sp.vocab, special_ids.json}
        │  scripts/build_dataset.py --stage tokenize
        ▼
data/tokenized/{train.bin, val.bin}    (uint32, docs separados por <eos>) + meta.json
```

## Estágios e comandos

| Comando | O que faz |
|---|---|
| `python scripts/download_wikipedia.py` | Baixa `wikimedia/wikipedia` 20231101.pt (HF) → JSONL particionado. Cache HF em `.hf_cache/` (E:) |
| `python scripts/build_dataset.py --stage clean [--near]` | Limpeza de wikitext + qualidade + idioma; dedup exata sempre ativa, MinHash+LSH com `--near`. Estado global entre partes |
| `python scripts/build_dataset.py --stage corpus-text [--limit N]` | Materializa amostra (padrão 100k docs) para treino do tokenizer |
| `python scripts/train_tokenizer.py --input data/clean/tokenizer_input.txt` | SentencePiece BPE, vocab padrão 32k, tokens especiais fixos |
| `python scripts/build_dataset.py --stage tokenize [--val_every N]` | Codifica corpus limpo → binários uint32; split val determinístico (1 a cada N docs) |

## Formatos de dados

- **JSONL bruto/limpo**: uma linha por artigo — `{"id", "title", "text"}`.
- **`.bin` tokenizado**: `uint32` little-endian, sequência contínua; cada documento é `<bos> tokens... <eos>`. Leitura memory-mapped no treino (Fase 2).
- **Metadados**: `data/clean/parts/stats.json` (contadores do clean), `data/tokenized/meta.json` (tokens/docs por split + vocab), `artifacts/tokenizer/special_ids.json` (ids dos especiais).

## Tokens especiais (definidos no tokenizer)

```text
<pad> <bos> <eos>  <think>  </think>  <tool> </tool> <tool_result> </tool_result>
```

- `<think>`/`</think>`: thinking mode (traços de raciocínio — ver docs/tools-calling.md para o padrão de tools);
- Nunca são divididos pelo BPE (`user_defined_symbols`); ids resolvidos após treino em `special_ids.json`;
- Nota: os nomes dos tokens de thinking são montados via `_tok()` (concatenação) no script, pois literais com esses caracteres sofriam corrupção na cadeia de edição/escrita desta sessão.

## Decisões de design

1. **Vocabulário 32k (não ~262k do Gemma)**: com corpus pt-BR limitado, vocab grande só dilui estatística e infla a matriz de embeddings de modelos pequenos. BPE 32k cobre pt-BR com folga; configurável via `--vocab_size`.
2. **Normalização `identity` no SentencePiece**: o texto já é normalizado a montante (NFKC + colapso de espaços em `clean.py`); evitar re-normalização preserva round-trip exato encode/decode nos `.bin`.
3. **Dedup em duas camadas**: exata por BLAKE2b do texto normalizado (rápida, estado global entre partes) + MinHash 64 permutações com bandas de 8 linhas via LSH (`NearDeduper`, numpy puro). Quase-duplicados só com `--near` (custo ~1.5–2× no tempo de clean).
4. **Split val determinístico** (doc #0 a cada 500): reproduzível sem shuffle; ~2.2k docs de validação para o corpus completo.
5. **Streaming ponta-a-ponta**: geradores + escrita em lotes — memória constante mesmo com >1M artigos.

## Alternativas descartadas

- *HF `tokenizers` (Rust)*: mais rápido, mas menos transparente e sem integração tão direta com símbolos definidos pelo usuário; SentencePiece é suficiente para treino offline único.
- *Biblioteca `datasketch`*: MinHash pronto, mas dependência extra para ~80 linhas de numpy já testadas.
- *Parquet como formato intermediário*: colunar não ajuda em leitura sequencial única; JSONL mantém transparência e debug fácil.
- *Limpeza paralela (multiprocessing)*: single-process faz ~820 art./s (~25 min no corpus completo) — otimização só se necessário.

## Resultados medidos

### Smoke test (1 parte, 50k artigos, sem `--near`)
- Velocidade: **~820 artigos/s** → projeção full run ~23 min (sem near).
- Rejeição por qualidade/idioma: **6,5%**; mantidos: 93,5%.

### Full run (1.112.246 artigos, com `--near`) — concluído em ~19 min (~975 art./s)
- Rejeitados por qualidade/idioma: **165.236** (14,9%)
- Duplicados exatos: **1.475** · quase-duplicados (MinHash+LSH): **172.206** (15,5%)
- Mantidos: **773.329 artigos** (69,5% do corpus) → `data/clean/parts/` + `stats.json`
- Observação: o LSH com bandas de 8 linhas é agressivo em bag-of-words; para reter mais artigos semanticamente distintos (mesmo tema), aumente `rows_per_band`/`num_perm` no `NearDeduper` e rode novamente.

### Tokenização (concluída)
- **train.bin**: 771.782 docs · ~580,4M tokens (uint32 little-endian)
- **val.bin**: 1.547 docs · ~1,2M tokens (split determinístico: doc #0 a cada 500)
- Tokenizer: vocab real 32.000, round-trip validado; ids dos especiais em `special_ids.json`

## Testes

`tests/test_clean.py` (wikitext sintético + smoke em dados reais) e `tests/test_dedup.py` (exata, quase-duplicados, distintos, vazios). Rodar: `python -m pytest tests -q`.