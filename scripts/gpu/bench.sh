#!/usr/bin/env bash
# Prueba comparable con lo medido en CPU (mismas órdenes, mismos datos):
#   1) render de partido_s100 del lote det_v1 (960x540, 16 muestras, 120 frames)  — CPU: 7,8 s/frame
#   2) entrenamiento YOLO11s 960 px, lote 8, freeze 10, efectos de móvil          — CPU: ~5 s/it
#   3) detección YOLO11n 960 px sobre esos 120 frames
# Registra el uso de GPU (nvidia-smi) y de CPU para ver qué limita.  Desde la raíz del repo, tras setup.sh.
set -euo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU RUCKSIM_TORCH_DEVICE=0
B=outputs/bench
mkdir -p "$B"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 2 > "$B/gpu_uso.csv" &
SMI=$!
python - > "$B/cpu_uso.csv" <<'PY' &
import time
def snap():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]
a = snap()
while True:
    time.sleep(2)
    b = snap()
    print(f"{time.time():.0f},{100 * (1 - (b[1] - a[1]) / max(b[0] - a[0], 1)):.0f}", flush=True)
    a = b
PY
CPU=$!
trap 'kill $SMI $CPU 2>/dev/null || true' EXIT
mark() { echo "$1 $(date +%s)" >> "$B/tiempos.txt"; }
: > "$B/tiempos.txt"

mark render_inicio
python -m rucksim.blender.batch --out "$B" --n 1 --seconds 60 --fps-out 2 > "$B/render.log" 2>&1
mark render_fin

mark train_inicio
python -m tracking_lab.train_detector --renders "$B/renders" --val "$B/renders/partido_s100" --model yolo11s.pt \
    --epochs 3 --imgsz 960 --batch 8 --freeze 10 --phone-aug --name bench_s --device 0 --workers 8 \
    --out "$B/train" > "$B/train.log" 2>&1
mark train_fin

mark det_inicio
python - <<'PY' > "$B/det.log" 2>&1
import time
from tracking_lab.real_detector import run_yolo
run_yolo("outputs/bench/renders/partido_s100/frames_movil", "yolo11n.pt", device="0")  # calentamiento
t = time.time()
d = run_yolo("outputs/bench/renders/partido_s100/frames_movil", "yolo11n.pt", device="0")
print(f"DET_S_POR_FRAME {(time.time() - t) / 120:.4f}  detecciones {len(d)}")
PY
mark det_fin
cat "$B/tiempos.txt"
