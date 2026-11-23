#!/usr/bin/env bash
# Entrena y evalúa todos los detectores de la rama Protozoos (5 particiones).
# Si una corrida ya terminó (existe meta.json), se salta: se puede relanzar
# el script tras una interrupción sin repetir trabajo.
#
#   bash run_protozoa_detectors.sh             # todas las particiones
#   FOLDS="0" bash run_protozoa_detectors.sh   # solo la partición 0 (prueba rápida)
#
# Lotes pensados para una RTX 3090 (24 GB). Si aparece "CUDA out of memory",
# baja el --batch de ese modelo.
set -euo pipefail
cd "$(dirname "$0")"
FOLDS=${FOLDS:-"0 1 2 3 4"}

done_run() { [ -f "runs/protozoa/$1/fold$2/meta.json" ]; }

for f in $FOLDS; do
  done_run yolo11s_1280 "$f"     || python train_yolo.py --model yolo11s.pt  --fold "$f" --imgsz 1280 --batch 16
  done_run yolo11m_1280 "$f"     || python train_yolo.py --model yolo11m.pt  --fold "$f" --imgsz 1280 --batch 8
  done_run rtdetr-l_1280 "$f"    || python train_yolo.py --model rtdetr-l.pt --fold "$f" --imgsz 1280 --batch 4
  done_run frcnn_r50v2_1333 "$f" || python train_frcnn.py --fold "$f" --batch 4
done

# Ablación A2 (resolución): el mismo YOLO11-s a 640 px
for f in $FOLDS; do
  done_run yolo11s_640 "$f" || python train_yolo.py --model yolo11s.pt --fold "$f" --imgsz 640 --batch 32
done

python evaluate_detection.py --branch protozoa
