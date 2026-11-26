# AGENTS.md

## Escopo do projeto

Traduzir os splits `train` e `validation` do TinyStories de inglês para português brasileiro com o Tencent Hy-MT3 1.8B Q8_0 e o `llama.cpp` com CUDA. A validação começa na RTX 3090 local. Mantenha os caminhos relativos à raiz do projeto para permitir a cópia ao DGX.

## Estrutura e estado

- `dataset_download/download_tiny_stories.ipynb` baixa o TinyStories e o salva em Apache Arrow, em `dataset_download/tinystories/`. A saída salva do notebook registra 2.119.719 histórias em `train` e 21.990 em `validation`. Leia a cópia local com `load_from_disk()` e use a coluna `text`.
- O GGUF do projeto está em `tecent_model_readme/tencent/Hy-MT3-1.8B-GGUF/Hy-MT3-1.8B-Q8_0.gguf`. Use esse arquivo com `-m`. O comando com `-hf` no README é uma referência anterior.
- `baixar_llama_cpp.py` instala a build oficial `b12676` para Linux x86-64 com as bibliotecas CUDA 12.8 em `llama_cpp/b12676-cuda12.8/`. O script confere o SHA-256 dos dois pacotes. A build foi instalada e usada nos testes locais do Hy-MT3.
- `tecent_model_readme/README.md` contém o model card. `tecent_model_readme/README_TinyStories_PTBR.md` contém o plano de tradução, persistência e benchmark.
- `dgx_files/` contém os notebooks e JSONs do fluxo anterior com TranslateGemma 4B.

## Execução local

- Na raiz do projeto, copie o comando de inicialização do guia `comandos.txt` para um terminal separado. O servidor carrega o GGUF em `CUDA0`, usa 32 slots com continuous batching e expõe a API em `http://127.0.0.1:8022/v1` com o alias `hy-mt3`.
- O cliente usa uma `.venv` de Python 3.12 criada com `uv` e as dependências `datasets`, `httpx`, `pyarrow` e `tqdm`.
- Execute `python teste_traducao_unica.py --minutos 2` com o servidor ativo. O cliente envia uma história por requisição, mantém até 32 requisições concorrentes e mostra uma única barra de progresso.
- O cliente grava checkpoints Parquet em `dataset_traduzido/validation/` a cada 32 traduções completas e ao encerrar. A retomada pula os IDs já salvos. Para repetir um teste do zero e preservar a comparação, arquive o diretório atual de validação antes de executar novamente.
- Execute `python printar_amostras_traduzidos.py --quantidade 5` para inspecionar amostras aleatórias dos Parquet, com o original e a tradução. O padrão é três amostras.
- Os logs do servidor e do cliente foram capturados com `2>&1 | tee` em `logs/`. O cliente atual imprime o total de erros e o detalhe da primeira falha.

## Resultados da validação

| Contexto total solicitado | Traduções salvas em 120 s | Falhas registradas |
| --- | ---: | ---: |
| 32.768 | 462 | 20 |
| 65.356 | 453 | 1 |

- O teste de 32.768 tokens foi arquivado em `dataset_traduzido/validation-32k-20261124-171602/`. O teste mais recente está em `dataset_traduzido/validation/`.
- `comandos.txt` registra `-c 65356`. O servidor confirmou 32 slots de 2.048 tokens no teste mais recente. O registro `validation:00000199` ficou pendente após truncamento ao atingir o contexto do slot. Veja `logs/servidor-64k-20261124-171659.log` e `logs/validacao-64k-20261124-171712.log`.
- O benchmark de outros níveis de concorrência, o reprocessamento dos casos truncados com contexto maior e a execução em `train` ainda estão pendentes.

## Regras de trabalho

- Responda em português. Faça alterações mínimas, respeite o escopo solicitado e gere código legível, sem comentários.
- Explicite suposições que afetem a implementação e esclareça ambiguidades que impeçam uma alteração segura. Para tarefas com várias etapas, indique brevemente como verificar cada uma.
- O usuário executa os scripts, notebooks, servidor e testes de inferência. Faça revisão estática quando for suficiente e relate o que foi efetivamente verificado.
- Não faça commits, alterações no GitHub, compilações com Catkin ou execuções do ROS.
