# Treinando em Outra Máquina

Guia para mover o treinamento do GEMA-PT para outro PC. **Máquina secundária: Linux + RTX 4090** (Ada, sm_89 — coberta pelas wheels cu128, sem ajustes).

## O que copiar desta máquina

| Item | Necessário? | Tamanho aprox. |
|---|---|---|
| Código + `configs/` + `docs/` | ✅ sim | KB — via git ou cópia da pasta |
| `data/tokenized/` (`train.bin`, `val.bin`, `meta.json`) | ✅ **obrigatório p/ treinar** | ~2,4 GB |
| `artifacts/tokenizer/` (`sp.model`, `sp.vocab`, `special_ids.json`) | ✅ **obrigatório** (resolve o vocab real) | ~1 MB |
| `data/clean/`, `data/raw/` | opcionais — só p/ re-limpar/re-tokenizar no destino | ~6 GB + 2,8 GB |

> ⚠️ **`.venv` copiado NÃO funciona em outro sistema/SO** (binários e caminhos do Windows). No Linux, apague e recrie: `rm -rf .venv`. O mesmo vale para `.hf_cache/`, `.tmppip/` e `.pipcache/` (podem ser apagados no destino).

## Setup — Linux (RTX 4090)

```bash
# a partir da raiz do repositório copiado:
rm -rf .venv                                  # se veio da máquina Windows
python3 -m venv .venv
source .venv/bin/activate                     # ativa o venv na sessão atual
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 4090 (Ada/sm_89) ✓
pip install -r requirements.txt

# validação:
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
```

GPUs mais antigas (< Turing, sm_75): confira a wheel adequada em pytorch.org.

## Setup — Windows (script pronto)

```powershell
# a partir da raiz do repositório:
powershell -ExecutionPolicy Bypass -File scripts\setup_machine.ps1
```

## Rodando o treino

**Linux (com o venv ativado, use `python` direto):**

```bash
# smoke test (~minutos; loss deve cair de ~ln(32000) ≈ 10,4)
python scripts/train.py --preset mini --max_steps 150

# run completa (exemplo — preset Pequeno)
python -u scripts\train.py ...   # no Linux use barras normais:
python -u scripts/train.py --preset pequeno --seq_len 1024 \
    --batch_size 8 --grad_accum 4 --lr 3e-4 --warmup_steps 200 \
    --max_steps 50000 --eval_every 500 --save_every 500
```

**Windows:** `.\.venv\Scripts\python.exe scripts\train.py ...` (ou ative com `.\.venv\Scripts\Activate.ps1`).

Todas as opções de treino estão em [arquitetura.md](arquitetura.md). Com 24 GB de VRAM, os presets Médio/Grande cabem com folga; para o Grande use `--checkpointing`.

## Sobrevivendo a quedas de energia 💾

Use `--save_every` pequeno (ex.: 500) e retome após qualquer interrupção:

```bash
python -u scripts/train.py --preset pequeno ... --resume
```

O `ckpt.pt` em `artifacts/runs/<run>/` guarda modelo + otimizador + scheduler + step — o treino continua de onde parou. Rode sempre com `-u` (saída não-bufferizada) para o log ser útil mesmo se o processo for morto.