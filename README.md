# TinyStories PT-BR (Tencent Hy-MT3 1.8B + llama.cpp)

Pipeline para traduzir os splits `train` e `validation` do dataset [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) de inglês para português brasileiro com o modelo **Tencent Hy-MT3 1.8B Q8_0** via `llama.cpp` com CUDA e continuous batching.

## Estrutura do repositório

- `scripts/`: scripts de setup, inicialização do servidor, tradução e inspeção.
- `configs/`: perfis de hardware para o servidor (`rtx3090.env` e `dgx.env`).
- `docs/`: documentação de referência (`plano_traducao.md` e `model_card_hy_mt3.md`).
- `legacy/`: notebooks e dados do fluxo anterior (`translategemma_dgx/` e `download_tiny_stories.ipynb`).
- `bin/` *(ignorado pelo Git)*: binários locais do `llama.cpp` com CUDA 12.8.
- `models/` *(ignorado pelo Git)*: pesos GGUF (`Hy-MT3-1.8B-Q8_0.gguf`).
- `data/` *(ignorado pelo Git)*: dataset original (`data/raw/tinystories/`) e checkpoints Parquet traduzidos (`data/translated/`).
- `logs/` *(ignorado pelo Git)*: logs de servidor, cliente, status e métricas.

## Setup em uma nova máquina

Na raiz do projeto:

```bash
uv sync
.venv/bin/python scripts/01_baixar_llama_cpp.py
.venv/bin/python scripts/02_baixar_dataset.py
.venv/bin/python scripts/03_baixar_modelo.py
```

Cada script verifica se o destino já existe antes de baixar novamente.

## Execução

Abra dois terminais na raiz do projeto.

### Terminal 1 — Subir o servidor

```bash
./scripts/iniciar_servidor.sh
```

O script carrega `configs/rtx3090.env` por padrão e salva o log automaticamente em `logs/servidor-<timestamp>.log`. Para trocar de perfil ou sobrescrever variáveis (por exemplo, no DGX):

```bash
PERFIL=dgx ./scripts/iniciar_servidor.sh
PERFIL=dgx PORT=8023 ./scripts/iniciar_servidor.sh
```

### Terminal 2 — Verificar saúde, traduzir e inspecionar

Prepare o diretório de logs:

```bash
mkdir -p logs
set -o pipefail
```

Confirmar que o servidor está pronto:

```bash
curl -fsS -w '\n' http://127.0.0.1:8022/health 2>&1 | tee "logs/status-$(date +%Y%m%d-%H%M%S).log"
```

Traduzir a validação por dois minutos (retoma automaticamente a partir dos IDs pendentes em `data/translated/validation/`):

```bash
.venv/bin/python -u scripts/traduzir.py --split validation --minutos 2 2>&1 | tee "logs/validacao-$(date +%Y%m%d-%H%M%S).log"
```

Use `--minutos 0` para executar sem limite de tempo (por exemplo, ao processar todo o split `validation` ou `train`) e `--concorrencia` para ajustar o número de requisições paralelas.

Inspecionar cinco amostras aleatórias (funciona com o servidor desligado):

```bash
.venv/bin/python -u scripts/inspecionar_amostras.py --split validation --quantidade 5 2>&1 | tee "logs/amostras-$(date +%Y%m%d-%H%M%S).log"
```

Capturar métricas do servidor enquanto ele estiver ativo:

```bash
curl -fsS http://127.0.0.1:8022/metrics 2>&1 | tee "logs/metricas-$(date +%Y%m%d-%H%M%S).log"
```

Repetir um teste do zero (com o cliente parado, arquive os Parquet atuais):

```bash
mv data/translated/validation "data/translated/validation-$(date +%Y%m%d-%H%M%S)"
```
