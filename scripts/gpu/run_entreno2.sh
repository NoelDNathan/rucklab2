#!/usr/bin/env bash
# Entrenamiento tras la tanda 2 (en la misma máquina, después de run_tanda2.sh):
#   bash scripts/gpu/run_entreno2.sh
# 1) re-ID entre compañeros con personas MPFB (objetivo: rank-1 entre compañeros ≥ 0,9);
# 2) detector YOLO11m a 1280 px con el lote MPFB;
# 3) lector de dorsales con dorsales MPFB;
# 4) detecciones del detector nuevo en los 6 clips a 30 fps (para el tracking en la sesión).
set -uo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU RUCKSIM_TORCH_DEVICE=0
O=outputs/tanda2
R=resultados_gpu
mkdir -p $R $O/logs
date +%s > $O/t0_entreno

# frames de los clips (el empaquetado dejó solo los vídeos): video.mp4 = versión «móvil»
for d in $O/clips/*; do
  [ -d "$d/frames_movil" ] || { mkdir -p "$d/frames_movil" &&
    ffmpeg -loglevel error -i "$d/video.mp4" -start_number 0 "$d/frames_movil/%06d.png"; }
done
VAL=$O/clips/partido_s0_f840

# 1) re-ID (CPU; en paralelo con el detector en GPU)
( python -m tracking_lab.reid --test $VAL --train $O/lote/p*/renders/* --epochs 20 \
    --weights $R/reid_mpfb.pt --out $R/reid_mpfb.json > $O/logs/reid.log 2>&1 ) &
# 3) dorsales (CPU)
( python -m tracking_lab.dorsal train --data $O/dorsal_mpfb --out $R/dorsal_mpfb --epochs 12 \
    > $O/logs/dorsal.log 2>&1 ) &

# 2) detector (GPU)
python -m tracking_lab.train_detector --renders $O/lote/p*/renders --val $VAL --model yolo11m.pt --epochs 40 \
    --imgsz 1280 --batch 16 --phone-aug --name yolo11m_mpfb_1280 --device 0 --workers 8 \
    --out outputs/det_train_mpfb > $O/logs/detector.log 2>&1
cp outputs/det_train_mpfb/*/weights/best.pt $R/yolo11m_mpfb_1280_best.pt
cp outputs/det_train_mpfb/calidad_afinado_*.json $R/ 2>/dev/null

# 4) detecciones en los clips
python - <<'PY' > $O/logs/dets_clips.log 2>&1
import numpy as np
from pathlib import Path
from tracking_lab.real_detector import run_yolo
for d in sorted(Path("outputs/tanda2/clips").iterdir()):
    dets = run_yolo(d / "frames_movil", "resultados_gpu/yolo11m_mpfb_1280_best.pt", imgsz=1280, device="0")
    np.save(f"resultados_gpu/dets_mpfb_{d.name}.npy", dets)
    print(d.name, len(dets), flush=True)
PY
wait
python - <<'PY'
import json, time
from pathlib import Path
t0 = int(Path("outputs/tanda2/t0_entreno").read_text())
Path("resultados_gpu/entreno2.json").write_text(json.dumps({"horas": (time.time() - t0) / 3600}))
PY
tar -cf $R/tanda2_entreno.tar $R/*.pt $R/*.json $R/*.npy $R/dorsal_mpfb $O/logs 2>/dev/null
ls -la $R
echo "Hecho entreno."
