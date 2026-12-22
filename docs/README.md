# 📚 Documentação — GEMA-PT

Índice de documentos técnicos e decisões do projeto. Este diretório é alimentado continuamente conforme o desenvolvimento avança.

## Documentos

| Arquivo | Conteúdo |
|---|---|
| [tools-calling.md](tools-calling.md) | Decisão e plano para suporte a chamadas de ferramentas (tool calling / function calling) |
| [benchmarks.md](benchmarks.md) | Resultados mensuráveis: throughput da GPU (Fase 0) e estimativas calibradas dos presets |
| [pipeline-dados.md](pipeline-dados.md) | Pipeline pt-BR: estágios, formatos, tokens especiais, decisões de design e resultados medidos |
| [arquitetura.md](arquitetura.md) | Camadas do modelo (Gemma 4-style), justificativas por componente e guia completo de treinamento |
| [outra-maquina.md](outra-maquina.md) | Como mover o treino para outro PC: o que copiar, setup e retomada com `--resume` |
| [exportacao-gguf.md](exportacao-gguf.md) | Plugin extra para exportar checkpoints GEMA-PT para Hugging Face e GGUF (`llama.cpp`) |

*(novos documentos serão adicionados aqui: arquitetura detalhada, pipeline de dados, formato dos dados sintéticos etc.)*

## Convenção

- Cada decisão relevante de design vira um documento curto com contexto, decisão e alternativas descartadas.
- Resultados mensuráveis (benchmarks da Fase 0, perdas de treino) serão registrados em `docs/benchmarks.md` quando existirem.