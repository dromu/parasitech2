#!/usr/bin/env bash
# Ejecuta una lista de trabajos repartiéndolos entre varias GPUs.
#
#   bash run_parallel.sh <archivo_de_trabajos> [carpeta_de_logs]
#
# Cada línea del archivo es: <nombre> <comando...>
# Cada GPU toma el siguiente trabajo pendiente apenas termina el anterior
# (cola compartida protegida con flock), así ninguna queda ociosa.
# Variables: GPUS="0 1" (por defecto).
set -uo pipefail
JOBS=$1
LOGS=${2:-logs}
GPUS=${GPUS:-"0 1"}
mkdir -p "$LOGS"
QUEUE=$(mktemp "${JOBS}.cola.XXXX")
cp "$JOBS" "$QUEUE"
LOCK="$QUEUE.lock"
FAILED="$LOGS/fallidos.txt"
: > "$FAILED"

pop_job() {
  # Saca la primera línea de la cola de forma atómica
  ( flock 9
    line=$(head -n 1 "$QUEUE")
    [ -n "$line" ] && sed -i '1d' "$QUEUE"
    printf '%s' "$line"
  ) 9>"$LOCK"
}

worker() {
  local gpu=$1
  while true; do
    local job; job=$(pop_job)
    [ -z "$job" ] && break
    local name=${job%% *} cmd=${job#* }
    echo "[$(date '+%H:%M:%S')] GPU $gpu  inicia   $name"
    if CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" > "$LOGS/$name.log" 2>&1; then
      echo "[$(date '+%H:%M:%S')] GPU $gpu  termina  $name"
    else
      echo "[$(date '+%H:%M:%S')] GPU $gpu  FALLA    $name  (ver $LOGS/$name.log)"
      ( flock 9; echo "$name" >> "$FAILED" ) 9>"$LOCK"
    fi
  done
}

echo "Trabajos: $(grep -c . "$JOBS")  |  GPUs: $GPUS  |  logs en $LOGS/"
for g in $GPUS; do worker "$g" & done
wait
rm -f "$QUEUE" "$LOCK"
if [ -s "$FAILED" ]; then
  echo "Terminado con fallos: $(tr '\n' ' ' < "$FAILED")"
  exit 1
fi
echo "Todos los trabajos terminaron bien."
