"""Oráculos en el clip real: cuánto mejoraría el sistema actual con detecciones perfectas, con el equipo perfecto o
con la asociación perfecta. El etiquetado entra como entrada del oráculo para medir techos; no se ajusta nada.

    python -m tracking_lab.oraculo_real --out docs/tracking/real_prueba1_oraculos.json

- «detecciones perfectas»: las cajas del etiquetado sin identidades. El etiquetado está a 10 fps (frame k = 3k del
  vídeo); los dos frames intermedios se interpolan si la persona está en los dos extremos. Pasan por todo el sistema
  actual (equipo por color, re-ID en el tracker, unión de pistas, sin pistas sin equipo).
- «+ equipo perfecto»: además, el equipo verdadero de cada caja (el clasificador de color no se usa).
- «asociación perfecta»: nuestras detecciones con la identidad verdadera de la caja con la que coinciden (IoU ≥ 0,5);
  el resto se descarta. Es el techo de mejorar solo el tracker.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .eval_real import image_cmc, load_real, team_quality, track_quality
from .eval_real30 import to10
from .trackers.kalman import iou_matrix


def gt_dets30(c, step=3):
    """Cajas del etiquetado a 30 fps: [frame, x1, y1, x2, y2, score, equipo, -1, 0] y el id verdadero de cada fila."""
    rows, ids = [], []
    T = c["T"]
    for k in range(T):
        for p in np.nonzero(c["present"][k])[0]:
            a = c["visible"][k, p]
            rows.append([step * k, *a, 0.95, -1, -1, 0])
            ids.append(p)
            if k + 1 < T and c["present"][k + 1, p]:
                b = c["visible"][k + 1, p]
                for s in range(1, step):
                    w = s / step
                    rows.append([step * k + s, *((1 - w) * a + w * b), 0.95, -1, -1, 0])
                    ids.append(p)
    d = np.array(rows, np.float64)
    o = np.lexsort((d[:, 1], d[:, 0]))
    return d[o], np.array(ids)[o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--lines", default="outputs/real/prueba1-corte-equipos/lines.json")
    ap.add_argument("--reid", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--out", default="docs/tracking/real_prueba1_oraculos.json")
    a = ap.parse_args()
    from .eval_mejoras import best_pipeline, prepare_real
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_render import crops_for
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    c10 = load_real(Path(a.real))
    src = Path(a.src)
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    res = {}

    def report(key, o):
        r = track_quality(c10, to10(o))
        res[key] = r
        print(f"{key:58s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} "
              f"ids/j {r['ids_por_jugador']:.2f}", flush=True)

    # 0. sistema actual
    d, Ec, Hh, thr = prepare_real(src, "rfdetr", json.loads(Path(a.lines).read_text()), a.reid)
    report("sistema actual (RF-DETR)", best_pipeline(c30, d, Ec, Hh, thr, Hs))

    # 3. asociación perfecta con nuestras detecciones (a 10 fps: donde hay etiquetado)
    d10 = d[np.isclose(d[:, 0] % 3, 0)].copy()
    d10[:, 0] //= 3
    o = []
    for k in range(c10["T"]):
        idx = np.nonzero(d10[:, 0] == k)[0]
        P = np.nonzero(c10["present"][k])[0]
        if not len(idx) or not len(P):
            continue
        I = iou_matrix(d10[idx, 1:5], c10["visible"][k, P])
        from scipy.optimize import linear_sum_assignment
        r_, c_ = linear_sum_assignment(-I)
        for i, j in zip(r_, c_):
            if I[i, j] >= 0.5:
                o.append([k, P[j] + 1, *d10[idx[i], 1:5]])
    o = np.array(o, np.float64)
    r = track_quality(c10, o)
    res["nuestras detecciones + asociación perfecta"] = r
    print(f"{'nuestras detecciones + asociación perfecta':58s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} "
          f"AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f}", flush=True)

    # 1. detecciones perfectas por el sistema actual
    g, gid = gt_dets30(c10)
    g[:, 6], _ = fit_assign(g, region_features(src / "frames30", g))
    X = crops_for(src / "frames30", g)
    cache = src / "emb30_gt_rucklab.npy"
    if cache.exists() and len(np.load(cache)) == len(g):
        E = np.load(cache)
    else:
        from .reid_rucklab import RucklabReID
        E = RucklabReID(a.reid).embed(X)
        np.save(cache, E)
    Eg = E - E.mean(0)
    Eg /= np.linalg.norm(Eg, axis=1, keepdims=True) + 1e-9
    thr_g, _ = eer_threshold(*self_pairs(g, Eg))
    Hg = hist_embed(X)
    report("detecciones perfectas + sistema actual", best_pipeline(c30, g, Eg, Hg, thr_g, Hs))

    # 2. + equipo perfecto (equipo de la mayoría de detecciones de cada jugador según el clasificador → el verdadero:
    #    el etiquetado no trae equipo, se usa el mayoritario del clasificador por jugador, sin errores por caja)
    _, _, maj, _ = team_quality(c10, d10)
    gt_team = np.array([maj.get(int(p), -1) for p in gid])
    g2 = g.copy()
    g2[:, 6] = gt_team
    report("detecciones perfectas + equipo perfecto", best_pipeline(c30, g2, Eg, Hg, thr_g, Hs))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
