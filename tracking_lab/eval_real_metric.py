"""Clip real: tracking en metros sobre el campo (PitchTracker) con la calibración por líneas de `calib_real`.

    python -m tracking_lab.calib_real                      # outputs/real/prueba1-corte/calib.npz
    python -m tracking_lab.eval_real_metric --out docs/tracking/real_prueba1_metrico.json

Mismo flujo que el mejor del plano de la imagen (30 fps, filtro de banda, equipo por color, sin pistas sin equipo), con
el tracker en metros y su configuración de la simulación (`banco.BASE_TRK` + `unmatched_cost` 16), sin tocar nada con
el etiquetado. Sin matriz de proyección completa (solo la homografía del suelo): sin la hipótesis de la cabeza.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .banco import BASE_TRK
from .eval_real import drop_non_players, image_cmc, load_real, track_quality
from .eval_real30 import to10
from .eval_real_octubre import band_filter
from .eval_render import crops_for
from .reid import hist_embed
from .team_classifier import fit_assign, region_features
from .trackers.pitch_tracker import PitchTracker


def run_metric(d, Hg, Hs, C, size, E=None, **kw):
    tr = PitchTracker(fps=30, **dict(BASE_TRK, unmatched_cost=16.0, **kw))
    by_f: dict = {}
    for n, f in enumerate(d[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in range(len(Hg)):
        rows = by_f.get(f, [])
        D = d[rows] if rows else np.zeros((0, 9))
        ctx = {"size": size, "H_ground": Hg[f], "cam_xy": C[:2], "cam_h": float(C[2]),
               "H_prev2cur": Hs[f] if f > 0 else None}
        if E is not None and rows:
            ctx["emb"] = E[rows]
        tr.update(f, D, ctx)
    return tr.results()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--lines", default="outputs/real/prueba1-corte-equipos/lines.json")
    ap.add_argument("--calib", default="outputs/real/prueba1-corte/calib.npz")
    ap.add_argument("--dets", nargs="*", default=["rfdetr", "coco"])
    ap.add_argument("--out", default="docs/tracking/real_prueba1_metrico.json")
    a = ap.parse_args()
    c10 = load_real(Path(a.real))
    src = Path(a.src)
    fr = sorted((src / "frames30").glob("*.jpg"))
    Hs = image_cmc(fr)
    cal = np.load(a.calib)
    Hg, C = cal["H_ground"], cal["C"]
    lines = json.loads(Path(a.lines).read_text())
    res = {}
    for dn in a.dets:
        d = band_filter(np.load(src / f"dets30_{dn}.npy")[:, :9], lines)
        d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
        d[:, 7] = -1                                   # sin dorsales
        X = crops_for(src / "frames30", d)
        embs = {"histogramas": hist_embed(X)}
        cache = src / f"emb30_{dn}_banda_rucklab.npy"
        if cache.exists() and len(np.load(cache)) == len(d):
            E = np.load(cache)
            E = E - E.mean(0)
            embs["re-ID rucklab"] = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        variants = [("sin apariencia", None, {})]
        for en, E in embs.items():
            variants.append((f"apariencia {en}", E, dict(app_weight=4.0, stitch_app_min=0.5)))
        for name, E, kw in variants:
            out = run_metric(d, Hg, Hs, C, (1280, 720), E, **kw)
            r = track_quality(c10, to10(drop_non_players(out, d)))
            key = f"{dn} 30 fps + banda | metros | {name}"
            res[key] = r
            print(f"{key:56s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} "
                  f"ids/j {r['ids_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
