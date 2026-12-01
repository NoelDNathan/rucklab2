"""Tabla resumen de docs/lab_v1/calib_final/*.json (calibración por líneas).

    python scripts/resumen_calib.py
"""
import json
from pathlib import Path

import numpy as np
from rucksim.camera.model import CameraTrack

DIRS = {"val540": "outputs/render/partido_s0_f840", "val1080_dets_m": "outputs/render_1080/partido_s0_f840",
        "val1080_dets_m_arranque_auto": "outputs/render_1080/partido_s0_f840"}
rows = []
for f in sorted(Path("docs/lab_v1/calib_final").glob("*.json")):
    d = json.loads(f.read_text())
    n = f.stem
    clip = n.replace("30fps_sinclic_", "").replace("30fps_", "").replace("2fps_", "")
    rd = DIRS.get(n) or (f"outputs/calib30/{clip}" if n.startswith("30fps") else f"outputs/det_v1/renders/{clip}")
    try:
        h = float(CameraTrack.load(Path(rd) / "camera.npz").center[2])
    except Exception:
        h = float("nan")
    rows.append((n, h, d))
    print(f"{n:34s} altura {h:4.1f} m | suelo mediana {d['error_suelo_m']['mediana']:5.2f} p90 {d['error_suelo_m']['p90']:6.2f}"
          f" | frames <1 m {100 * d['frames_bien_1m']:5.1f} % | ruido lab {d['error_suelo_m_ruido_simulado_lab']['mediana']:4.2f}"
          f" | relocalizados {d['frames_relocalizados']:2d} | arranque {d['error_inicial_deg']:.1f}° {100 * d['error_inicial_zoom']:.0f} %")
for pre in ("30fps_", "30fps_sinclic_", "2fps_"):
    sel = [d for n, _, d in rows if n.startswith(pre) and (pre != "30fps_" or "sinclic" not in n)]
    if sel:
        print(f"{pre:16s} n={len(sel):2d}  mediana de medianas {np.median([d['error_suelo_m']['mediana'] for d in sel]):.2f} m"
              f"  frames <1 m (media) {100 * np.mean([d['frames_bien_1m'] for d in sel]):.1f} %"
              f"  clips con ≥ 90 % de frames <1 m: {sum(d['frames_bien_1m'] >= 0.9 for d in sel)}")
