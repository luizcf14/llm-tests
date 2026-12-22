# Tool Calling (chamada de ferramentas) — Decisão de design

**Status:** aprovado (2026-12), a implementar na Fase 3/4.

## Contexto

O usuário pediu suporte a **tool calling** no modelo, além do thinking mode e MTP já planejados. O Gemma 3/4 suporta function calling nativamente: o modelo é treinado para emitir chamadas de função em JSON estruturado quando apropriado.

## Decisão

Adicionar tool calling ao escopo via três mecanismos:

1. **Tokens especiais** — marcar blocos de ferramenta no fluxo do tokenizer, no mesmo estilo dos tokens de thinking (`<think>`, `<tool_result>` etc., nomes finais já definidos em `scripts/train_tokenizer.py`).
2. **Formato de treino** — exemplos em JSON: descrição da função (nome + parâmetros) no prompt do sistema; a resposta do modelo contém `{"name": ..., "arguments": {...}}`; resultado da ferramenta devolvido como turno seguinte.
3. **Dados sintéticos via API** — mesma pipeline já planejada para o thinking mode: gerar conversas pt-BR com chamadas de função (clima, cálculo, busca, agenda etc.) usando um LLM grande + schemas JSON controlados.

## Pontos de atenção

- Vocabulário pequeno (16k–32k) exige cuidado com tokens de nomes de funções — usar BPE comum e nunca tokens especiais para conteúdo dinâmico.
- Loss: mascarar loss nas partes "copiadas" do prompt (definições de ferramentas), treinando só a geração da chamada/resultado, como prática padrão.
- Inferência: parser simples que detecta o token especial de início de ferramenta e faz parse até fechá-lo; validação contra o schema antes de executar.

## Alternativas descartadas

- *Fine-tuning apenas* (sem tokens especiais): funciona, mas menos robusto em modelos pequenos.
- Tool calling nativo na arquitetura (cabeça dedicada): overkill para esta escala.