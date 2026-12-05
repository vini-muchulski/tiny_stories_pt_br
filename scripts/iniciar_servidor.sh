#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-${ROOT_DIR}/configs/${PERFIL:-rtx3090}.env}"
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Arquivo de configuração não encontrado: ${CONFIG_FILE}" >&2
  exit 1
fi
while IFS='=' read -r key value || [[ -n "${key}" ]]; do
  [[ -z "${key}" || "${key}" == \#* ]] && continue
  if [[ -z "${!key+x}" ]]; then
    export "${key}=${value}"
  fi
done < "${CONFIG_FILE}"

LLAMA_SERVER="${LLAMA_SERVER:-${ROOT_DIR}/bin/llama_cpp/b12676-cuda12.8/llama-server}"
MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/models/Hy-MT3-1.8B-Q8_0.gguf}"
ALIAS="${ALIAS:-hy-mt3}"
DEVICE="${DEVICE:-CUDA0}"
NGL="${NGL:-all}"
CTX="${CTX:-65356}"
SLOTS="${SLOTS:-32}"
BATCH="${BATCH:-4096}"
UBATCH="${UBATCH:-512}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8022}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs}"

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/servidor-$(date +%Y%m%d-%H%M%S).log"

"${LLAMA_SERVER}" \
  -m "${MODEL_PATH}" \
  --alias "${ALIAS}" \
  --device "${DEVICE}" \
  -ngl "${NGL}" \
  -c "${CTX}" \
  -np "${SLOTS}" \
  -b "${BATCH}" \
  -ub "${UBATCH}" \
  -fa on \
  --cont-batching \
  --temp 0.7 \
  --top-k 20 \
  --top-p 0.6 \
  --repeat-penalty 1.05 \
  --jinja \
  --metrics \
  --host "${HOST}" \
  --port "${PORT}" \
  "$@" 2>&1 | tee "${LOG_FILE}"
