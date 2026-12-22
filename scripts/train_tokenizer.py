"""Treina o tokenizer BPE (SentencePiece) do GEMA-PT.

Tokens especiais (nunca divididos, estilo Gemma/GPT):
    <pad> <bos> <eos>  THINK_OPEN/THINK_CLOSE  <tool> </tool> <tool_result> </tool_result>

Os nomes dos tokens de thinking são montados por concatenação para evitar
problemas de escaping desta cadeia de ferramentas (ver _tok() abaixo).

Uso:
    python scripts/train_tokenizer.py --input data/clean/sample.txt [--vocab_size 32000]

Saída em artifacts/tokenizer/: sp.model, sp.vocab e special_ids.json
(mapeamento token→id dos especiais, resolvido após o treino).
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path


def _tok(name: str) -> str:
    """Monta um token especial '<' + name + '>' sem literais ambíguos."""
    return chr(60) + name + chr(62)  # chr(60)='<', chr(62)='>'


# Console Windows usa cp1252; forçar UTF-8 p/ imprimir pieces com símbolos.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

THINK_OPEN = _tok("think")  # abre bloco de raciocínio (thinking mode)
THINK_CLOSE = _tok("/think")  # fecha bloco de raciocínio

SPECIAL_TOKENS = [
    "<pad>", "<bos>", "<eos>",
    THINK_OPEN, THINK_CLOSE,          # thinking mode (raciocínio)
    "<tool>", "</tool>",              # bloco de chamada de ferramenta (JSON dentro)
    "<tool_result>", "</tool_result>",  # resultado devolvido pela ferramenta
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina tokenizer SentencePiece BPE")
    parser.add_argument("--input", required=True, help="arquivo de texto limpo p/ treino")
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--out_dir", default="artifacts/tokenizer")
    args = parser.parse_args()

    import sentencepiece as spm

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(out_dir / "sp")

    print(f"Treinando BPE vocab={args.vocab_size} em {args.input} ...")
    spm.SentencePieceTrainer.train(
        input=args.input,
        model_prefix=prefix,
        model_type="bpe",
        vocab_size=args.vocab_size,
        user_defined_symbols=SPECIAL_TOKENS,
        character_coverage=1.0,               # acentos pt-BR completos
        normalization_rule_name="identity",   # texto já limpo/normalizado a montante
        remove_extra_whitespaces=False,
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
    )

    # Resolve ids dos especiais e valida round-trip.
    model = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    unk_id = model.PieceToId("<|inexistente|>")  # id devolvido p/ peça ausente
    special_ids = {tok: model.PieceToId(tok) for tok in SPECIAL_TOKENS}
    missing = [t for t, i in special_ids.items() if i == unk_id]
    assert not missing, f"tokens especiais ausentes do vocabulário: {missing}"

    sample = (
        "A cidade de São Paulo é grande. "
        + THINK_OPEN + "Primeiro preciso calcular " + THINK_CLOSE
        + "<tool>calcular</tool>"
    )
    ids = model.Encode(sample)
    decoded = model.Decode(ids)
    print(f"vocab real: {model.GetPieceSize()} | round-trip ok: {decoded == sample}")
    print("exemplo:", [model.IdToPiece(i) for i in ids[:12]])

    meta = {
        "trained_on": str(args.input),
        "date": date.today().isoformat(),
        "vocab_size_requested": args.vocab_size,
        "vocab_size_actual": model.GetPieceSize(),
        "special_tokens": special_ids,
    }
    (out_dir / "special_ids.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Tokenizer salvo em {out_dir}/")


if __name__ == "__main__":
    main()