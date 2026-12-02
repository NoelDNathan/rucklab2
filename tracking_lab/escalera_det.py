"""¿Qué parte del detector frena el tracking? Oráculo completo y quitando un factor cada vez.

    python -m tracking_lab.escalera_det [--out docs/tracking/escalera_det.json]

Factores (todos con la verdad del render):
- caja: las detecciones encontradas se ajustan a la caja visible verdadera (con `ruido` px de error);
- sobrantes: se quitan las detecciones que no son de ningún jugador presente;
- equipo: equipo verdadero en vez del clasificador (que deja un 20–40 % «desconocido» en los clips MPFB);
- perdidos: se añaden los jugadores presentes con ≥ 3 articulaciones visibles que el detector no encuentra
  (lo que aportaría un detector de pose).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .oraculo_pose import evaluate, fill, fix_boxes, load, match_dets

FACTORES = ("caja", "sobrantes", "equipo", "perdidos")


def build(dets, gt, present, kp, sim, T, on: set, ruido=0.0, seed=0):
    rng = np.random.default_rng(seed)
    team = {a["id"]: a["team"] for a in sim.agents}
    who = match_dets(gt, present, dets, T)
    d, keep = fix_boxes(dets, gt, who, snap="caja" in on, drop="sobrantes" in on)
    src = np.nonzero(keep)[0]                       # índice en `dets` de cada fila (−1 = añadida)
    if "caja" in on and ruido:
        d[:, 1:5] += rng.normal(0, ruido, (len(d), 4))
    if "perdidos" in on:
        w = match_dets(gt, present, d, T)
        d, order, n0 = fill(d, gt, present, kp, w, sim, 3, rng, sigma_px=ruido)
        src = np.where(order < n0, src[np.minimum(order, n0 - 1)], -1)
    if "equipo" in on:
        w = match_dets(gt, present, d, T)
        f, p = np.nonzero(w >= 0)
        d[w[f, p], 6] = [team[i] for i in p]
    return d, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="outputs/tanda2/clips")
    ap.add_argument("--res", default="outputs/vast/tanda2/resultados_gpu")
    ap.add_argument("--out", default="docs/tracking/escalera_det.json")
    a = ap.parse_args()
    from .eval_render import crops_for
    from .reid import CNNEmbedder
    reid = CNNEmbedder.load(Path(a.res) / "reid_mpfb_soft.pt")
    APP = dict(app_weight=12.0, stitch_app_min=0.3)
    full = set(FACTORES)
    variants = {"detector MPFB": (set(), 0.0), "oráculo completo": (full, 0.0),
                "oráculo completo, cajas con 3 px de error": (full, 3.0)}
    for f in FACTORES:
        variants[f"completo sin «{f}»"] = (full - {f}, 0.0)
    for f in FACTORES:
        variants[f"solo «{f}»"] = ({f}, 0.0)
    allr = {}
    for rd in sorted(Path(a.clips).iterdir()):
        gt, sim, T, present, kp = load(rd)
        prep = np.load(rd / "prep_mpfb.npz")
        dets, R = prep["dets_dorsal"], prep["reid"]
        rows = {}
        for name, (on, ruido) in variants.items():
            d, src = build(dets, gt, present, kp, sim, T, on, ruido)
            E = np.zeros((len(d), R.shape[1]), np.float32)
            E[src >= 0] = R[src[src >= 0]]
            new = np.nonzero(src < 0)[0]
            if len(new):
                E[new] = reid.embed(crops_for(rd / "frames_movil_jpg", d[new]), use_proj=True)
            E -= E.mean(0)
            E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
            for app, EE, kw in (("sin apariencia", None, {}), ("re-ID centrado 12", E, APP)):
                r = evaluate(rd, d, EE, gt, sim, present, T, kw)
                rows[f"{name} | {app}"] = r
                print(f"{rd.name:18s} {name:44s} {app:18s} HOTA {r['HOTA']:.3f} cruces bien "
                      f"{100 * r['cruces_bien']:.0f}% cambios id {r['cambios_id']}", flush=True)
        allr[rd.name] = rows
    names = list(next(iter(allr.values())))
    mean = {}
    for n in names:
        mean[n] = {k: float(np.mean([allr[c][n][k] for c in allr])) for k in allr[next(iter(allr))][n]}
        mean[n]["cambios_id"] = float(sum(allr[c][n]["cambios_id"] for c in allr))
    print("\n== media de los 6 clips (cambios de id: suma)")
    for n, r in mean.items():
        print(f"{n:64s} HOTA {r['HOTA']:.3f} ids/j {r['ids_por_jugador']:.2f} cruces bien "
              f"{100 * r['cruces_bien']:.0f}% cambios id {r['cambios_id']:.0f}")
    allr["media"] = mean
    Path(a.out).write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
