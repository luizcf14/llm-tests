"""Baixa a Wikipédia em português para data/raw/wikipedia/ (JSONL particionado).

Fonte: HF datasets 'wikimedia/wikipedia', config 20231101.pt (~2M artigos).
O cache do HF fica em .hf_cache/ no disco E: porque C: está sem espaço.

Uso:
    python scripts/download_wikipedia.py                 # dataset completo
    python scripts/download_wikipedia.py --limit 50000   # amostra para testes
"""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download da Wikipédia pt-BR")
    parser.add_argument("--limit", type=int, default=None, help="máx. de artigos (testes)")
    args = parser.parse_args()

    from datasets import load_dataset  # import só depois de definir HF_HOME
    from tqdm.auto import tqdm

    out_dir = ROOT / "data" / "raw" / "wikipedia"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"Dataset carregado: {len(ds)} artigos. Escrevendo em {out_dir} ...")

    chunk_size = 50_000
    part, written = 0, 0
    buf: list[str] = []
    for row in tqdm(ds, desc="wikipédia pt"):
        text = (row.get("text") or "").strip()
        if not text:
            continue
        record = {
            "id": row.get("id"),
            "title": row.get("title", ""),
            "text": text,
        }
        buf.append(json.dumps(record, ensure_ascii=False))
        written += 1
        if len(buf) >= chunk_size:
            (out_dir / f"part-{part:05d}.jsonl").write_text("\n".join(buf), encoding="utf-8")
            part += 1
            buf.clear()
    if buf:
        (out_dir / f"part-{part:05d}.jsonl").write_text("\n".join(buf), encoding="utf-8")

    print(f"Concluído: {written} artigos gravados em {part + 1} partes.")


if __name__ == "__main__":
    main()