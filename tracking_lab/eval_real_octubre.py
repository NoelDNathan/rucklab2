"""Clip real con lo aprovechable del proyecto rucklab (octubre), medido solo con el etiquetado.

    python -m tracking_lab.eval_real_octubre --out docs/tracking/real_prueba1_octubre.json

- Filtro de campo con la recta de banda por frame de octubre (`lines.json`, numeración del vídeo original; el clip
  etiquetado empieza en el frame 2400). Se quitan las detecciones con los pies a más de media altura de caja por fuera
  (margen fijado a priori).
- Detector RF-DETR-M 960 (Apache 2.0), confianzas igualadas por cuantiles a las de YOLO-COCO (sin etiquetas).
- Re-ID `clean` de octubre (DINOv2-small contrastivo, entrenado sin etiquetas y sin el tramo de evaluación) en la
  unión de pistas, en lugar de los histogramas de color. Umbral de parecido: el mismo a priori (0,3).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .eval_real import drop_non_players, image_cmc, load_real, run_bytetrack, track_quality
from .eval_real30 import to10
from .eval_render import crops_for
from .reid import hist_embed
from .stitch_img import stitch
from .team_classifier import fit_assign, region_features

START = 2400


def band_filter(d, lines, step=1, margin_h=0.5):
    keys = np.array(sorted(map(int, lines)))
    s = np.zeros(len(d))
    for n, r in enumerate(d):
        k = keys[np.argmin(np.abs(keys - (START + step * int(r[0]))))]
        a, b, c = lines[str(k)]["line"]
        s[n] = a * (r[1] + r[3]) / 2 + b * r[4] + c
    inside = np.sign(np.median(s))           # el lado del campo: el de la mayoría de detecciones
    return d[inside * s >= -margin_h * (d[:, 4] - d[:, 2])].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--lines", default="outputs/real/prueba1-corte-equipos/lines.json")
    ap.add_argument("--reid", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--dets", nargs="*", default=["coco", "rfdetr"])
    ap.add_argument("--out", default="docs/tracking/real_prueba1_octubre.json")
    a = ap.parse_args()
    from .reid_rucklab import RucklabReID
    reid = RucklabReID(a.reid)
    c10 = load_real(Path(a.real))
    src = Path(a.src)
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lines = json.loads(Path(a.lines).read_text())
    res = {}
    for dn in a.dets:
        d = band_filter(np.load(src / f"dets30_{dn}.npy")[:, :9], lines)
        d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
        X = crops_for(src / "frames30", d)
        out = run_bytetrack(c30, d, Hs, None, team_gate=True)
        for en, E in (("histogramas", hist_embed(X)), ("re-ID rucklab", reid.embed(X))):
            r = track_quality(c10, to10(drop_non_players(stitch(out, d, E, Hs, 30), d)))
            key = f"{dn} 30 fps + banda | unión con {en}"
            res[key] = r
            print(f"{key:48s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} "
                  f"ids/j {r['ids_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
