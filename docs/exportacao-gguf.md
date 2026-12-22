# 📦 Exportação para Hugging Face e GGUF (Plugin Extra)

Documento do script extra [scripts/export_gguf.py](../scripts/export_gguf.py), mantido de forma desacoplada do núcleo do **GEMA-PT** (`src/model/`), para exportar checkpoints treinados (`ckpt.pt`) para o formato **Hugging Face** e convertê-los para **GGUF** (`llama.cpp`, Ollama, LM Studio).

---

## 🎯 Objetivo

Permitir testar checkpoints do `GEMA-PT` fora do PyTorch — com quantização (`Q8_0`, `Q4_K_M`, `F16`, `BF16`) e inferência otimizada em CPU/GPU via `llama.cpp` — sem acoplar dependências externas (`safetensors`, `llama.cpp`) ao fluxo principal de treino.

---

## ⚙️ O que o script faz automaticamente

1. **Carrega o checkpoint e o tokenizer:**
   - Lê `ckpt.pt` (detectando `preset` automaticamente quando salvo no checkpoint, ou usando `--preset`).
   - Copia `artifacts/tokenizer/sp.model` como `tokenizer.model` e gera `tokenizer_config.json` com os tokens especiais de `artifacts/tokenizer/special_ids.json` (`<pad>`, `<bos>`, `<eos>`, `<unk>`).
2. **Remapeia pesos para o schema `Gemma3ForCausalLM` (Hugging Face):**
   - **RMSNorm (`weight` → `weight - 1.0`):** o `GEMA-PT` aplica `x * weight` (inicializado em `1.0`), enquanto o Gemma oficial aplica `x * (1 + weight)` (inicializado em `0.0`). O script converte todas as normas (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`, `q_norm`, `k_norm` e `norm` final).
   - **Camadas globais com `reuse_keys_as_values=True`:** quando `v_proj` não existe no checkpoint, replica `k_proj.weight` em `v_proj.weight` para manter compatibilidade estrutural.
   - **Formato dos pesos:** grava `model.safetensors` quando o pacote `safetensors` está instalado; caso contrário faz fallback para `pytorch_model.bin`.
3. **Conversão opcional para `.gguf`:**
   - Se `--llama_cpp_dir` for informado, executa `convert_hf_to_gguf.py` diretamente e grava `<run>-<outtype>.gguf`.

---

## ⚠️ Ressalvas de compatibilidade (Gemma 4 vs. Gemma 3 no `llama.cpp`)

- **`p-RoPE` (`p_rope_p = 0.25`) e `K = V` pós-RoPE nas camadas globais:** o `GEMA-PT` implementa recursos inspirados no Gemma 4, e no [src/model/attention.py](../src/model/attention.py) o reuso `v = k` nas camadas globais usa `k` **pós-RoPE** (enquanto o Gemma 4 oficial usa `k` pré-RoPE e o Gemma 3 usa `v_proj` separado + RoPE completo).
- **Na prática:** o arquivo exportado carrega no `llama.cpp` como `Gemma3ForCausalLM`, mas vale comparar a saída com [scripts/generate.py](../scripts/generate.py) no mesmo prompt (com `--temperature 0`) para verificar eventual divergência de logits nas camadas globais.
- **MambaByte:** este exportador é específico para o **GEMA-PT (Transformer)**. O módulo [src/mambabyte/](../src/mambabyte/) (vocabulário byte-level customizado / Mamba-3) não tem suporte nativo em GGUF e deve ser testado via [scripts/generate_mambabyte.py](../scripts/generate_mambabyte.py).

---

## 🚀 Como usar

### 1. Exportar apenas para formato Hugging Face

```bash
python scripts/export_gguf.py \
  --ckpt artifacts/runs/mini_wiki_1ep/ckpt.pt \
  --preset mini \
  --dtype bf16
```

Saída padrão gerada em `artifacts/exports/<run>/hf/`:

```text
artifacts/exports/mini_wiki_1ep/hf/
├── config.json
├── model.safetensors        # ou pytorch_model.bin
├── tokenizer.model
└── tokenizer_config.json
```

### 2. Exportar para HF e já gerar o `.gguf`

Com o repositório [llama.cpp](https://github.com/ggml-org/llama.cpp) clonado localmente:

```bash
python scripts/export_gguf.py \
  --ckpt artifacts/runs/mini_wiki_1ep/ckpt.pt \
  --preset mini \
  --llama_cpp_dir ~/llama.cpp \
  --outtype f16
```

Opções de `--outtype`: `f32`, `f16`, `bf16`, `q8_0`.

### 3. Quantizar para 4-bit (opcional, via `llama-quantize`)

```bash
~/llama.cpp/build/bin/llama-quantize \
  artifacts/exports/mini_wiki_1ep/mini_wiki_1ep-f16.gguf \
  artifacts/exports/mini_wiki_1ep/mini_wiki_1ep-q4_k_m.gguf \
  Q4_K_M
```

### 4. Testar o `.gguf` no `llama-cli`

```bash
~/llama.cpp/build/bin/llama-cli \
  -m artifacts/exports/mini_wiki_1ep/mini_wiki_1ep-q8_0.gguf \
  -p "O Brasil é um país" \
  -n 128 \
  --temp 0.7
```

---

## 📋 Parâmetros do CLI

| Flag | Padrão | Descrição |
|---|---|---|
| `--ckpt` | *(obrigatório)* | Caminho do `ckpt.pt` gerado por `scripts/train.py` |
| `--preset` | `None` | Preset do modelo (`mini`, `pequeno`, `medio`, `grande`, `moe_mini`); opcional se o checkpoint já tiver o campo `preset` |
| `--tokenizer_dir` | `artifacts/tokenizer` | Diretório com `sp.model` e `special_ids.json` |
| `--out_dir` | `artifacts/exports/<run>` | Pasta raiz de saída |
| `--dtype` | `bf16` | Precisão dos pesos salvos no formato HF (`bf16`, `f16`, `f32`) |
| `--llama_cpp_dir` | `None` | Caminho do repo `llama.cpp` para invocar `convert_hf_to_gguf.py` automaticamente |
| `--outtype` | `f16` | Tipo numérico do `.gguf` gerado (`f32`, `f16`, `bf16`, `q8_0`) |
