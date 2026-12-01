#!/usr/bin/env bash
# Compara detectores afinados sobre el MISMO clip de validación (partido_s0, frames 840–1440, render a
# 1920x1080): recall por visibilidad, precisión y tracking completo (tracker v3, calibración con error).
# Pesos en pesos/: yolo11n_afinado.pt y yolo11s_s_movil.pt (CPU, 960 px); el YOLO11m sale del lote.
#   bash scripts/gpu/comparar_detectores.sh
set -euo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_TORCH_DEVICE=0
V=outputs/render/partido_s0_f840
M=$(ls outputs/det_train_gpu/*/weights/best.pt | head -1)
mkdir -p resultados_gpu
python - "$V" "$M" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from rucksim.boxsim.render import BoxGT
from rucksim.tactical.sim import SimResult
from tracking_lab.real_detector import assign_teams_clean, detection_quality, run_yolo
V, M = Path(sys.argv[1]), sys.argv[2]
gt = BoxGT.load(V / "boxes.npz")
sim = SimResult.load(V)
present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
present[:, [a["id"] for a in sim.agents if a["kind"] != 0]] = False
res = {}
for name, w, imgsz in [("n_cpu_960", "pesos/yolo11n_afinado.pt", 960), ("s_cpu_960", "pesos/yolo11s_s_movil.pt", 960),
                       ("m_gpu_1280", M, 1280)]:
    d = run_yolo(V / "frames_movil", w, imgsz=imgsz, device="0")
    d[:, 6] = assign_teams_clean(V / "frames_movil", d)
    np.save(V / f"dets_{name}.npy", d)
    res[name] = detection_quality(d, gt.visible, present, gt.vis)
    print(name, json.dumps(res[name]), flush=True)
Path("resultados_gpu/calidad_detectores_1080p.json").write_text(json.dumps(res, indent=1))
PY
python -m tracking_lab.eval_render "$V" --dets dets_n_cpu_960.npy dets_s_cpu_960.npy dets_m_gpu_1280.npy \
    --calib 0.25 --out resultados_gpu/tracking_detectores_1080p.json
