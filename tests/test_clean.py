"""Testes do src/data/clean.py — wikitext sintético + smoke em dados reais."""

import json
from pathlib import Path

import pytest

from src.data.clean import clean_record, clean_wikitext, is_portuguese, passes_quality

RAW_SAMPLE = Path("data/raw/wikipedia/part-00000.jsonl")


# ------------------------------------------------------------- wikitext ----


def test_remove_refs_e_templates():
    wiki = (
        "São Paulo é uma cidade{{cite web|url=http://x}} no Brasil."
        "<ref>nota de rodapé</ref> Segundo dados<ref name='a'>outra</ref>."
    )
    out = clean_wikitext(wiki)
    assert "{{" not in out and "<ref" not in out
    assert "São Paulo é uma cidade no Brasil. Segundo dados." == out.strip()


def test_links_e_headings():
    wiki = "== História ==\nO [[Brasil|país]] cresceu com [[Economia]]. {{sem fontes}}"
    out = clean_wikitext(wiki)
    assert "História" in out and "país" in out and "Economia" in out
    assert "[[" not in out and "{{" not in out


def test_rejeita_redirect_e_stub():
    assert clean_record({"text": "#REDIRECT [[X]]"}) is None
    assert clean_record({"text": "curto"}) is None


# ------------------------------------------------------------- qualidade ---


@pytest.mark.parametrize(
    "texto,esperado",
    [
        ("A cidade de São Paulo é o maior centro urbano do Brasil e da América do Sul.", True),
        ("The quick brown fox jumps over the lazy dog near the river bank today.", False),
    ],
)
def test_is_portuguese(texto: str, esperado: bool):
    assert is_portuguese(texto * 3) is esperado


def test_passes_quality():
    ok = "texto suficiente " * 20
    assert passes_quality(ok) and not passes_quality("pequeno")


# ------------------------------------------------------- dados reais -------


@pytest.mark.skipif(not RAW_SAMPLE.exists(), reason="dados brutos ainda não baixados")
def test_smoke_dados_reais():
    kept = rejected = 0
    exemplo = None
    with RAW_SAMPLE.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 200:
                break
            record = json.loads(line)
            cleaned = clean_record(record)
            if cleaned is None:
                rejected += 1
            else:
                kept += 1
                exemplo = exemplo or (record.get("title"), cleaned)
    assert kept > 50, f"limpeza agressiva demais? kept={kept} rejected={rejected}"
    title, text = exemplo
    print(f"\nExemplo limpo ({title}): {text[:200]}...")