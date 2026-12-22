"""Corrige literais corrompidos dos tokens de thinking nos arquivos do projeto.

Os tokens  `` e  `` sofriam corrupção na cadeia de escrita/edição desta
sessão (viravam runs de crase ou strings vazias). Aqui as linhas afetadas
são reconstruídas inteiras, com os tokens montados via chr() em runtime —
estratégia determinística já validada em scripts/train_tokenizer.py.

Uso: python scripts/fix_think_tokens.py   (idempotente)
"""

from pathlib import Path

LT, GT = chr(60), chr(62)  # '<' e '>' sem literais ambíguos
TO = LT + "think" + GT  # token de abertura do thinking mode
TC = LT + "/think" + GT  # token de fechamento


def rebuild(path: str, anchor: str, new_line: str) -> None:
    p = Path(path)
    lines = p.read_text(encoding="utf-8").split("\n")
    changed = False
    for i, ln in enumerate(lines):
        if anchor in ln and ln != new_line:
            print(f"{path}:{i + 1}\n  antes : {ln!r}\n  depois: {new_line!r}")
            lines[i] = new_line
            changed = True
    if changed:
        p.write_text("\n".join(lines), encoding="utf-8")


rebuild(
    "README.md",
    "**Thinking mode** | Tokens especiais",
    f"| **Thinking mode** | Tokens especiais (`{TO}...{TC}`) para traços de raciocínio antes da resposta |",
)
rebuild(
    "README.md",
    "junto dos tokens especiais",
    f"- Misturados ao treino na fase final, junto dos tokens especiais `{TO}`/`{TC}`;",
)
rebuild(
    "docs/pipeline-dados.md",
    "<pad> <bos> <eos>",
    f"<pad> <bos> <eos>  {TO}  {TC}  <tool> </tool> <tool_result> </tool_result>",
)
rebuild(
    "docs/pipeline-dados.md",
    ": thinking mode (traços de raciocínio",
    f"- `{TO}`/`{TC}`: thinking mode (traços de raciocínio — ver docs/tools-calling.md para o padrão de tools);",
)
rebuild(
    "docs/tools-calling.md",
    "no mesmo estilo dos tokens de thinking",
    f"1. **Tokens especiais** — marcar blocos de ferramenta no fluxo do tokenizer, no mesmo estilo dos tokens de thinking (`{TO}`, `<tool_result>` etc., nomes finais já definidos em `scripts/train_tokenizer.py`).",
)

print("Concluído.")