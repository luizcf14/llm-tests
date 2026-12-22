"""Testes do src/data/dedup.py — dedup exata e MinHash+LSH."""

from src.data.dedup import NearDeduper, iter_exact_dedup

_BASE = (
    "A economia do Brasil é a maior da América Latina e o país possui grande "
    "diversidade biológica e cultural com importantes centros urbanos pelo "
    "território sendo referência regional em comércio indústria e serviços "
    "com história colonial que moldou suas instituições sociais e políticas"
)


def test_exact_dedup_repetido():
    records = [
        {"text": _BASE},
        {"text": "  " + _BASE.replace(" ", "  ") + " "},  # normaliza igual → duplicado
        {"text": "Texto completamente diferente sobre outro assunto qualquer."},
    ]
    kept = [rec for ok, rec in iter_exact_dedup(records) if ok]
    assert len(kept) == 2


def test_near_dedup_captura_edicao_minima():
    deduper = NearDeduper()
    variant = _BASE.replace("maior", "segunda maior").replace("país possui", "nossa nação possui")
    assert deduper.should_keep(_BASE) is True
    assert deduper.should_keep(variant) is False  # quase-duplicado (Jaccard altíssimo)


def test_near_dedup_mantem_distintos():
    deduper = NearDeduper()
    outro = (
        "O futebol é o esporte mais popular do país com copas mundiais memoráveis "
        "e estádios icônicos por todas as regiões refletindo a cultura local das "
        "torcidas organizadas que acompanham os clubes desde a década de vinte"
    )
    assert deduper.should_keep(_BASE) is True
    assert deduper.should_keep(outro) is True


def test_near_dedup_texto_vazio():
    deduper = NearDeduper()
    assert deduper.should_keep("") is False
    assert deduper.should_keep("!!! ... ???") is False  # sem tokens \w+ → rejeita