# TinyStories PT-BR — Tradução com Hy-MT3 e llama.cpp

## 1. Objetivo

Traduzir integralmente o dataset TinyStories do inglês para português brasileiro (PT-BR), utilizando um modelo de tradução local em formato GGUF, com aceleração CUDA e continuous batching do llama.cpp.

O objetivo é maximizar o throughput agregado, preservar a qualidade das traduções e permitir a retomada do processamento após interrupções.

## 2. Recursos

- Dataset: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- Modelo: [tencent/Hy-MT3-1.8B-GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF)
- Motor de inferência: [llama.cpp](https://github.com/ggml-org/llama.cpp)
- Quantização inicial proposta: `Q8_0`.
- GPU de referência: NVIDIA RTX 3090, 24 GB de VRAM.
- Ambiente: Ubuntu, llama.cpp compilado com CUDA.
- Diretório local de referência: `~/LM_Studio/llama_cpp_local`.
- API local: `http://127.0.0.1:8022/v1`.

## 3. Prompt de tradução

Enviar uma história por requisição, como mensagem do usuário, inicialmente sem system prompt adicional. Manter o chat template do modelo.

```text
Translate the following text into Brazilian Portuguese. Note that you should only output the translated result without any additional explanation:

{source_text}
```

Substituir `{source_text}` pelo conteúdo original da coluna `text` do dataset, sem concatenar histórias diferentes no mesmo prompt.

Exemplo sintético para teste (não é uma amostra literal do dataset):

```text
Translate the following text into Brazilian Portuguese. Note that you should only output the translated result without any additional explanation:

Once upon a time, there was a little boy named Tom. He loved to play in the garden. One day, he found a small yellow bird under a tree. The bird could not fly. Tom took the bird home and gave it some food and water. After a few days, the bird was strong enough to fly again. Tom was happy to see his new friend return to the sky.
```

Configuração de amostragem discutida anteriormente, a confirmar no model card da Tencent:

| Parâmetro | Valor inicial |
|---|---:|
| Temperature | 0.7 |
| Top P | 0.6 |
| Top K | 20 |
| Repetition penalty | 1.05 |

## 4. Dimensão estimada do dataset

Contagens de referência discutidas no chat anterior (não medidas com o tokenizer do Hy-MT3):

| Split | Histórias | Tokens de referência |
|---|---:|---:|
| Train | 2.119.719 | 512.274.933 |
| Validation | 21.990 | 5.151.931 |
| Total | 2.141.709 | 517.426.864 |

Média de aproximadamente 242 tokens por história. As contagens dependem da versão do dataset e do tokenizer utilizado.

Estimativa inicial:

| Componente | Tokens |
|---|---:|
| Histórias originais | ~517 milhões |
| Instruções de tradução | ~64 milhões |
| Traduções PT-BR | ~500–650 milhões |
| Total (entrada + saída) | ~1,08–1,23 bilhão |

Utilizar 600 milhões de tokens de saída como hipótese de planejamento, não como uma medição real. Medir os tokens de entrada e saída com o tokenizer/modelo efetivamente utilizado.

## 5. Continuous batching

O llama-server mantém múltiplas sequências independentes em processamento simultâneo, compartilhando os pesos do modelo. Quando uma sequência termina, outra pode ocupar o slot disponível.

Cada história deve ser traduzida por uma requisição independente. O cliente envia requisições concorrentes; o servidor organiza os batches de inferência. Não é necessário juntar várias histórias em um único prompt.

O throughput relevante é a soma dos tokens gerados por todas as sequências por segundo, e não apenas a velocidade de uma requisição isolada.

## 6. Configuração inicial do llama-server

Executar a partir de `~/LM_Studio/llama_cpp_local`:

```bash
./llama.cpp/build-cuda/bin/llama-server \
    -hf tencent/Hy-MT3-1.8B-GGUF:Q8_0 \
    --alias hy-mt3 \
    -ngl 99 \
    -c 32768 \
    -np 32 \
    -b 4096 \
    -ub 512 \
    -fa on \
    --cont-batching \
    --temp 0.7 \
    --top-k 20 \
    --top-p 0.6 \
    --repeat-penalty 1.05 \
    --jinja \
    --metrics \
    --host 127.0.0.1 \
    --port 8022
```

| Parâmetro | Finalidade |
|---|---|
| `-hf` | Carregar o modelo do Hugging Face |
| `-ngl 99` | Offload das camadas para a GPU |
| `-c 32768` | Contexto total de referência |
| `-np 32` | Até 32 sequências paralelas |
| `-b 4096` | Batch lógico máximo de tokens |
| `-ub 512` | Microbatch físico |
| `-fa on` | Flash Attention |
| `--cont-batching` | Continuous batching |
| `--jinja` | Aplicar o chat template do modelo |
| `--metrics` | Expor métricas do servidor |

O comando é uma configuração inicial proposta, ainda não executada ou validada. Confirmar a disponibilidade da quantização, a compatibilidade do modelo e os argumentos suportados pela build instalada (`llama-server --help`).

## 7. Dimensionamento do contexto

Na divisão convencional do contexto total entre 32 slots:

| Contexto total | Contexto nominal por slot |
|---:|---:|
| 65536 | 2048 |
| 32768 | 1024 |
| 24576 | 768 |
| 16384 | 512 |
| 8192 | 256 |

Consumo médio hipotético de uma sequência:

- Instrução: ~30 tokens.
- História original: ~242 tokens.
- Tradução: ~300 tokens.
- Total: ~572 tokens, sem contar tokens especiais do template.

A configuração inicial foi reduzida de `-c 65536` para `-c 32768`, mantendo `-np 32`. O objetivo é diminuir a reserva de KV cache sem comprometer a maioria das histórias.

O comportamento de alocação e os limites por sequência dependem da versão do llama.cpp e do uso de KV cache unificado. Confirmar os valores reais nos logs de inicialização. Não assumir que a divisão nominal seja um limite rígido em todas as versões.

Histórias maiores devem ser encaminhadas para uma configuração de contexto superior ou reprocessadas separadamente. A média não garante que todas as histórias caibam. Medir a distribuição de comprimento (p50, p95, p99, máximo), considerar os tokens do chat template e reservar espaço suficiente para a saída. Detectar truncamentos; não aceitar traduções incompletas silenciosamente.

## 8. Tempo estimado de tradução

Para 600 milhões de tokens de saída:

| Throughput agregado de geração | Tempo estimado |
|---:|---:|
| 200 tokens/s | 34,72 dias |
| 500 tokens/s | 13,89 dias |
| 1.000 tokens/s | 6,94 dias |
| 2.000 tokens/s | 3,47 dias |
| 4.000 tokens/s | 1,74 dias |
| 8.000 tokens/s | 20,83 horas |

Fórmula: `tempo_dias = tokens_saida / (throughput_agregado * 86400)`.

Esses números são cenários hipotéticos, não benchmarks da RTX 3090. Não incluem explicitamente prefill, tokenização, overhead HTTP, persistência, falhas ou períodos ociosos. Se o throughput medido for calculado de ponta a ponta, esses custos já estarão refletidos nele.

## 9. Pipeline Python a implementar

Dependências previstas: `datasets`, `httpx`, `asyncio`, `pyarrow` e, opcionalmente, `tqdm`.

1. Carregar os splits `train` e `validation` do TinyStories, preferencialmente em streaming se necessário.
2. Atribuir um identificador estável a cada história, preservando o split e o índice original.
3. Enviar requisições concorrentes para `POST http://127.0.0.1:8022/v1/chat/completions`, usando `model=hy-mt3` e o prompt definido anteriormente.
4. Limitar a concorrência inicial a 32 requisições em voo, sem criar milhões de tarefas simultaneamente.
5. Persistir resultados incrementalmente em shards Parquet, com identificadores estáveis e mecanismo de retomada.
6. Registrar erros, respostas vazias, limites de geração atingidos e falhas de contexto; aplicar retries limitados e reprocessar histórias longas separadamente.
7. Medir `prompt_tokens`, `completion_tokens`, tempo decorrido, histórias/s e tokens de saída/s agregados.
8. Manter dados originais e traduções associados, sem misturar os splits.

Schema proposto:

| Coluna | Tipo |
|---|---|
| `id` | string |
| `split` | string |
| `text_en` | string |
| `text_pt_br` | string |
| `prompt_tokens` | integer |
| `completion_tokens` | integer |

Manter registros de falhas separados ou adicionar campos de status. A retomada deve considerar somente traduções completas e persistidas com sucesso.

## 10. Plano de benchmark

Antes de traduzir o dataset completo:

- Selecionar uma amostra reproduzível de 1.000 histórias para benchmark inicial, posteriormente ampliar para 10.000.
- Comparar paralelismo de 1, 8, 16, 32 e 64 sequências.
- Ajustar o contexto total para manter espaço adequado por sequência em cada teste.
- Comparar valores de `-b`, `-ub` e, se necessário, quantizações diferentes, alterando uma variável por vez.
- Monitorar VRAM, throughput agregado, tempo de ponta a ponta e taxa de traduções completas.
- Avaliar manualmente a fidelidade semântica, fluência em PT-BR, preservação dos diálogos e ausência de explicações adicionais.
- Selecionar a configuração com maior throughput sustentável, sem comprometer a qualidade nem provocar truncamentos.

## 11. Estado atual e próximo passo

Até o momento, foram definidos o modelo, o dataset, o prompt, a estratégia de continuous batching e uma configuração inicial de 32 sequências com contexto total de 32768 tokens.

Ainda não foram executados benchmarks, confirmada a compatibilidade do comando com a build local ou implementado o pipeline Python. Não há medição real de throughput ou da quantidade de tokens PT-BR.

Próximo passo: iniciar o llama-server, validar uma tradução individual e depois implementar um cliente assíncrono para benchmark de requisições concorrentes. Só então iniciar a tradução integral, com persistência incremental e retomada.
