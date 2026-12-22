"""Pipeline de dataset GEMA-PT (Fase 1): bruto → limpo → tokenizado.

Estágios (rodar nesta ordem):
    clean         data/raw/wikipedia/part-*.jsonl -> data/clean/parts/*.jsonl + stats.json
                  Limpeza de wikitext, filtros de qualidade e dedup exata por hash.
                  --near ativa também o MinHash+LSH (mais lento).
    corpus-text   Amostra do jsonl limpo -> data/clean/tokenizer_input.txt
                  (entrada para scripts/train_tokenizer.py)
    tokenize      Jsons limpos + artifacts/tokenizer/sp.model ->
                  data/tokenized/{train,val}.bin (uint32, separados por <eos>) + meta.json

Uso:
    python scripts/build_dataset.py --stage clean [--near] [--max_parts N]
    python scripts/build_dataset.py --stage corpus-text [--limit 100000]
    python scripts/build_dataset.py --stage tokenize
"""

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite importar src/ ao rodar como script

RAW_DIR = ROOT / "data" / "raw" / "wikipedia"
CLEAN_PARTS = ROOT / "data" / "clean" / "parts"
TOKENIZED_DIR = ROOT / "data" / "tokenized"


def stage_clean(args) -> None:
    from tqdm.auto import tqdm

    from src.data.clean import clean_record
    from src.data.dedup import ExactDeduper, NearDeduper

    CLEAN_PARTS.mkdir(parents=True, exist_ok=True)
    raw_parts = sorted(RAW_DIR.glob("part-*.jsonl"))
    if args.max_parts:
        raw_parts = raw_parts[: args.max_parts]

    stats = {
        "executado_em": datetime.now(timezone.utc).isoformat(),
        "near_dedup": bool(args.near),
        "artigos_entrada": 0,
        "rejeitados_qualidade_idioma": 0,
        "duplicados_exatos": 0,
        "quase_duplicados": 0,
        "mantidos": 0,
    }

    exact = ExactDeduper()  # estado global entre todas as partes
    near = NearDeduper() if args.near else None

    for raw_path in tqdm(raw_parts, desc="partes brutas"):
        out_path = CLEAN_PARTS / raw_path.name
        kept = 0
        with (
            raw_path.open(encoding="utf-8") as fin,
            out_path.open("w", encoding="utf-8") as fout,
        ):
            for line in tqdm(fin, desc=raw_path.name, leave=False):
                rec = json.loads(line)
                stats["artigos_entrada"] += 1
                text = clean_record(rec, min_chars=args.min_chars)
                if text is None:
                    stats["rejeitados_qualidade_idioma"] += 1
                    continue
                if exact.is_duplicate(text):
                    stats["duplicados_exatos"] += 1
                    continue
                if near is not None and not near.should_keep(text):
                    stats["quase_duplicados"] += 1
                    continue
                fout.write(
                    json.dumps(
                        {"id": rec.get("id"), "title": rec.get("title", ""), "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
        stats["mantidos"] += kept

    (CLEAN_PARTS / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def stage_corpus_text(args) -> None:
    out_path = ROOT / "data" / "clean" / "tokenizer_input.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as out:
        for part in sorted(CLEAN_PARTS.glob("part-*.jsonl")):
            with part.open(encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    out.write(rec["text"] + "\n\n")
                    written += 1
                    if written >= args.limit:
                        break
            if written >= args.limit:
                break
    print(f"{written} documentos escritos em {out_path}")


def stage_tokenize(args) -> None:
    import numpy as np
    import sentencepiece as spm

    tok_dir = ROOT / "artifacts" / "tokenizer"
    model_path = tok_dir / "sp.model"
    if not model_path.exists():
        raise SystemExit(
            f"Tokenizer não encontrado em {model_path}. Rode antes:\n"
            "  python scripts/train_tokenizer.py --input data/clean/tokenizer_input.txt"
        )
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    special_ids = json.loads((tok_dir / "special_ids.json").read_text(encoding="utf-8"))
    bos, eos = special_ids["special_tokens"]["<bos>"], special_ids["special_tokens"]["<eos>"]

    TOKENIZED_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "data": date.today().isoformat(),
        "tokenizer_vocab_size": sp.GetPieceSize(),
        "train_docs": 0, "val_docs": 0, "train_tokens": 0, "val_tokens": 0,
    }

    for split in ("train", "val"):
        bin_path = TOKENIZED_DIR / f"{split}.bin"
        with bin_path.open("wb") as out:
            batch: list[int] = []
            doc_i = 0
            docs = tokens = 0
            for part in sorted(CLEAN_PARTS.glob("part-*.jsonl")):
                with part.open(encoding="utf-8") as f:
                    for line in f:
                        is_val = doc_i % args.val_every == 0
                        doc_i += 1
                        if (split == "val") != is_val:
                            continue
                        rec = json.loads(line)
                        ids = [bos, *sp.Encode(rec["text"]), eos]
                        batch.extend(ids)
                        docs += 1
                        tokens += len(ids)
                        if len(batch) >= 200_000:
                            out.write(np.asarray(batch, dtype=np.uint32).tobytes())
                            batch.clear()
            if batch:
                out.write(np.asarray(batch, dtype=np.uint32).tobytes())
        meta[f"{split}_docs"] = docs
        meta[f"{split}_tokens"] = tokens
        print(f"{split}: {docs} docs, ~{tokens/1e6:.1f}M tokens -> {bin_path}")

    (TOKENIZED_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["clean", "corpus-text", "tokenize"])
    parser.add_argument("--near", action="store_true", help="ativa MinHash+LSH no clean")
    parser.add_argument("--max_parts", type=int, default=None)
    parser.add_argument("--min_chars", type=int, default=200)
    parser.add_argument("--limit", type=int, default=100_000, help="docs p/ corpus-text")
    parser.add_argument("--val_every", type=int, default=500, help="1 a cada N docs vira val")
    args = parser.parse_args()

    {"clean": stage_clean, "corpus-text": stage_corpus_text, "tokenize": stage_tokenize}[args.stage](args)


if __name__ == "__main__":
    main()