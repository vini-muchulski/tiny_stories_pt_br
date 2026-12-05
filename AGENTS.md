# AGENTS.md

## Escopo do projeto

Traduzir os splits `train` e `validation` do TinyStories de inglês para português brasileiro com o Tencent Hy-MT3 1.8B Q8_0 e o `llama.cpp` com CUDA. A validação começa na RTX 3090 local. Mantenha os caminhos relativos à raiz do projeto para permitir a cópia ao DGX.

## Estrutura e estado

- `pyproject.toml`, `uv.lock` e `.python-version` declaram e fixam o ambiente Python 3.12 (`datasets`, `httpx`, `huggingface-hub`, `pyarrow`, `tqdm`) para criar a `.venv` com `uv sync`.
- `configs/` guarda perfis de hardware (`rtx3090.env` e `dgx.env`) carregados por `scripts/iniciar_servidor.sh` via `PERFIL` (padrão `rtx3090`).
- `scripts/01_baixar_llama_cpp.py` instala a build oficial `b12676` para Linux x86-64 com as bibliotecas CUDA 12.8 em `bin/llama_cpp/b12676-cuda12.8/` conferindo o SHA-256 dos dois pacotes. A build já está instalada e foi usada nos testes locais do Hy-MT3.
- `scripts/02_baixar_dataset.py` baixa o TinyStories e o salva em Apache Arrow em `data/raw/tinystories/` (2.119.719 histórias em `train` e 21.990 em `validation`). O notebook original com a saída registrada foi preservado em `legacy/download_tiny_stories.ipynb`. Leia a cópia local com `load_from_disk()` e use a coluna `text`.
- `scripts/03_baixar_modelo.py` baixa o GGUF do Hugging Face (`tencent/Hy-MT3-1.8B-GGUF`) para `models/Hy-MT3-1.8B-Q8_0.gguf`. O arquivo já está presente localmente; use esse caminho com `-m`.
- `docs/model_card_hy_mt3.md` contém o model card. `docs/plano_traducao.md` contém o plano de tradução, persistência e benchmark.
- `legacy/translategemma_dgx/` contém os notebooks e JSONs do fluxo anterior com TranslateGemma 4B.

## Execução local

- Na raiz do projeto, execute `./scripts/iniciar_servidor.sh` em um terminal separado (`PERFIL=rtx3090` por padrão; `PERFIL=dgx` sobe 1 instância de 64 slots com `CTX=131072`, `--backend-sampling` e `-t 8 -tb 8`, com suporte opcional a `INSTANCIAS>1`; veja `README.md` para variáveis de ambiente e comandos auxiliares).
- Execute `.venv/bin/python -u scripts/traduzir.py --split validation --minutos 2` com o servidor ativo (`--minutos 0` executa sem limite de tempo; `--url` aceita múltiplas URLs separadas por vírgula e `--timeout` define o limite por requisição). O cliente envia uma história por requisição, mantém até 32 requisições concorrentes por padrão e mostra uma única barra de progresso.
- O cliente grava checkpoints Parquet em `data/translated/<split>/` a cada 32 traduções completas e ao encerrar. A retomada pula os IDs já salvos. Para repetir um teste do zero e preservar a comparação, arquive o diretório atual antes de executar novamente.
- Execute `.venv/bin/python -u scripts/inspecionar_amostras.py --quantidade 5` para inspecionar amostras aleatórias dos Parquet, com o original e a tradução. O padrão é três amostras.
- Os logs do servidor e do cliente são salvos em `logs/`. O cliente imprime o total de erros e o detalhe da primeira falha.

## Resultados da validação

| Contexto total solicitado | Traduções salvas em 120 s | Falhas registradas |
| --- | ---: | ---: |
| 32.768 | 462 | 20 |
| 65.356 | 453 | 1 |

- O teste de 32.768 tokens foi arquivado em `data/translated/validation-32k-20261124-171602/`. O teste mais recente está em `data/translated/validation/`.
- `scripts/iniciar_servidor.sh` usa `-c 65356` por padrão. O servidor confirmou 32 slots de 2.048 tokens no teste mais recente. O registro `validation:00000199` ficou pendente após truncamento ao atingir o contexto do slot. Veja `logs/servidor-64k-20261124-171659.log` e `logs/validacao-64k-20261124-171712.log`.
- O benchmark de outros níveis de concorrência, o reprocessamento dos casos truncados com contexto maior e a execução em `train` ainda estão pendentes.

## Regras de trabalho

- Responda em português. Faça alterações mínimas, respeite o escopo solicitado e gere código legível, sem comentários.
- Explicite suposições que afetem a implementação e esclareça ambiguidades que impeçam uma alteração segura. Para tarefas com várias etapas, indique brevemente como verificar cada uma.
- O usuário executa os scripts, notebooks, servidor e testes de inferência. Faça revisão estática quando for suficiente e relate o que foi efetivamente verificado.
- Não faça commits, alterações no GitHub, compilações com Catkin ou execuções do ROS.
