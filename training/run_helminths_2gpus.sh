#!/usr/bin/env bash
# Rama Helmintos completa en dos GPUs: 4 detectores + 4 clasificadores, 1 semilla.
#
#   bash run_helminths_2gpus.sh
#
# Requiere haber corrido antes prepare_helminths.py.
# Evaluación: prueba OFICIAL de Chula-ParasiteEgg-11 (test_labels_200.json),
# más prueba externa (ParasitoBank), especie no vista (Strongyloides) y campos negativos.
#
# Variables opcionales: GPUS="0 1", SEED=0, WORKERS=6, DRY_RUN=1
# Si se interrumpe, al relanzarlo se saltan las corridas ya terminadas.
set -euo pipefail
cd "$(dirname "$0")"
export GPUS=${GPUS:-"0 1"}
SEED=${SEED:-0}
W=${WORKERS:-6}
LOGS=logs/helminths
mkdir -p "$LOGS"

if [ ! -f work/helminths/yolo/fold0.yaml ]; then
  echo "Falta preparar los datos: corre primero prepare_helminths.py"; exit 1
fi

RD=$([ "$SEED" = 0 ] && echo fold0 || echo "fold0_seed$SEED")
det_done() { [ -f "runs/helminths/$1/$RD/meta.json" ]; }
cls_done() { [ -f "runs/helminths_cls/$1/$RD/metrics.json" ]; }

# 1) Recortes para los clasificadores (una sola vez; 1 recorte de fondo por imagen)
if [ ! -f work/helminths/crops/manifest.csv ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== Generando recortes =="
  python make_crops.py --branch helminths --bg-per-image 1
fi

# 2) Cola de entrenamientos. Los más lentos primero para que las dos GPUs terminen a la par.
#    Detectores a 640 px (los huevos ocupan buena parte de la imagen).
J=$LOGS/jobs.txt; : > "$J"
A="--branch helminths --fold 0 --seed $SEED --workers $W"
det_done frcnn_r50v2_640 || echo "frcnn_r50v2_640 python train_frcnn.py $A --min-size 640 --max-size 1024 --epochs 12 --batch 8" >> "$J"
det_done rtdetr-l_640    || echo "rtdetr-l_640 python train_yolo.py $A --model rtdetr-l.pt --imgsz 640 --epochs 100 --batch 16" >> "$J"
det_done yolo11m_640     || echo "yolo11m_640 python train_yolo.py $A --model yolo11m.pt --imgsz 640 --epochs 100 --batch 32" >> "$J"
det_done yolo11s_640     || echo "yolo11s_640 python train_yolo.py $A --model yolo11s.pt --imgsz 640 --epochs 100 --batch 32" >> "$J"
cls_done tf_efficientnetv2_s   || echo "tf_efficientnetv2_s python train_classifier.py $A --model tf_efficientnetv2_s.in21k_ft_in1k --img-size 384 --batch 32" >> "$J"
cls_done convnext_tiny         || echo "convnext_tiny python train_classifier.py $A --model convnext_tiny.fb_in22k_ft_in1k" >> "$J"
cls_done vit_small_patch16_224 || echo "vit_small_patch16_224 python train_classifier.py $A --model vit_small_patch16_224.augreg_in21k_ft_in1k" >> "$J"
cls_done resnet50              || echo "resnet50 python train_classifier.py $A --model resnet50.a1_in1k" >> "$J"

echo "== Entrenamientos pendientes: $(grep -c . "$J" || true) de 8 =="
if [ "${DRY_RUN:-0}" = 1 ]; then sed 's/^/  /' "$J"; exit 0; fi
[ -s "$J" ] && bash run_parallel.sh "$J" "$LOGS"

# 3) Tablas (prueba oficial de Chula + prueba externa + especie no vista)
python evaluate_detection.py --branch helminths
python evaluate_classification.py --branch helminths
echo "Listo. Tablas en results/helminths/"
