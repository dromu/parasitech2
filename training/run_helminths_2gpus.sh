#!/usr/bin/env bash
# Rama Helmintos en dos GPUs: el mejor detector y el mejor clasificador de la
# rama Protozoos, cada uno con 3 semillas (6 entrenamientos en total).
#
#   bash run_helminths_2gpus.sh
#
# Requiere haber corrido antes prepare_helminths.py.
# Variables opcionales: GPUS="0 1", SEEDS="0 1 2", WORKERS=6, IMGSZ=640, DRY_RUN=1
# Si se interrumpe, al relanzarlo se saltan las corridas ya terminadas.
set -euo pipefail
cd "$(dirname "$0")"
export GPUS=${GPUS:-"0 1"}
SEEDS=${SEEDS:-"0 1 2"}
W=${WORKERS:-6}
IMGSZ=${IMGSZ:-640}
LOGS=logs/helminths
mkdir -p "$LOGS"

if [ ! -f work/helminths/yolo/fold0.yaml ]; then
  echo "Falta preparar los datos: corre primero prepare_helminths.py"; exit 1
fi

run_dir() { [ "$1" = 0 ] && echo fold0 || echo "fold0_seed$1"; }

# 1) Recortes para el clasificador (solo la primera vez; 1 recorte de fondo por imagen)
if [ ! -f work/helminths/crops/manifest.csv ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== Generando recortes =="
  python make_crops.py --branch helminths --bg-per-image 1
fi

# 2) Cola de entrenamientos: detector primero (más lento), luego el clasificador
J=$LOGS/jobs.txt; : > "$J"
for s in $SEEDS; do
  [ -f "runs/helminths/yolo11s_${IMGSZ}/$(run_dir "$s")/meta.json" ] || \
    echo "yolo11s_${IMGSZ}_s$s python train_yolo.py --branch helminths --model yolo11s.pt --fold 0 --seed $s --imgsz $IMGSZ --epochs 100 --batch 32 --workers $W" >> "$J"
done
for s in $SEEDS; do
  [ -f "runs/helminths_cls/vit_small_patch16_224/$(run_dir "$s")/metrics.json" ] || \
    echo "vit_small_s$s python train_classifier.py --branch helminths --model vit_small_patch16_224.augreg_in21k_ft_in1k --fold 0 --seed $s --workers $W" >> "$J"
done

echo "== Entrenamientos pendientes: $(grep -c . "$J" || true) =="
if [ "${DRY_RUN:-0}" = 1 ]; then sed 's/^/  /' "$J"; exit 0; fi
[ -s "$J" ] && bash run_parallel.sh "$J" "$LOGS"

# 3) Tablas
python evaluate_detection.py --branch helminths
python evaluate_classification.py --branch helminths
echo "Listo. Tablas en results/helminths/"
