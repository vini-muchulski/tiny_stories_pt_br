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
THREADS="${THREADS:-}"
BACKEND_SAMPLING="${BACKEND_SAMPLING:-0}"
INSTANCIAS="${INSTANCIAS:-1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8022}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs}"

mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"

SERVER_ARGS=(
  -m "${MODEL_PATH}"
  --alias "${ALIAS}"
  --device "${DEVICE}"
  -ngl "${NGL}"
  -c "${CTX}"
  -np "${SLOTS}"
  -b "${BATCH}"
  -ub "${UBATCH}"
  -fa on
  --cont-batching
  --temp 0.7
  --top-k 20
  --top-p 0.6
  --repeat-penalty 1.05
  --jinja
  --metrics
  --host "${HOST}"
)

if [[ -n "${THREADS}" ]]; then
  SERVER_ARGS+=(-t "${THREADS}" -tb "${THREADS}")
fi
if [[ "${BACKEND_SAMPLING}" == "1" ]]; then
  SERVER_ARGS+=(--backend-sampling)
fi

if [[ "${INSTANCIAS}" -le 1 ]]; then
  LOG_FILE="${LOG_DIR}/servidor-${TIMESTAMP}.log"
  "${LLAMA_SERVER}" "${SERVER_ARGS[@]}" --port "${PORT}" "$@" 2>&1 | tee "${LOG_FILE}"
  exit 0
fi

PIDS=()
URLS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

for ((i = 0; i < INSTANCIAS; i++)); do
  current_port=$((PORT + i))
  log_file="${LOG_DIR}/servidor-${TIMESTAMP}-p${current_port}.log"
  "${LLAMA_SERVER}" "${SERVER_ARGS[@]}" --port "${current_port}" "$@" > "${log_file}" 2>&1 &
  PIDS+=("$!")
  URLS+=("http://${HOST}:${current_port}")
  echo "Instância $((i + 1))/${INSTANCIAS} iniciada na porta ${current_port} (PID $!, log: ${log_file})"
done

URL_LIST="$(IFS=','; echo "${URLS[*]}")"
echo "URLs para traduzir.py: --url ${URL_LIST}"
wait
