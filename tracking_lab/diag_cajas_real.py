"""El diagnóstico de las cajas (`diag_cajas.py`) repetido en el clip real prueba1. SOLO MIDE: el etiquetado entra
como oráculo (qué pasaría si las cajas fueran perfectas en un aspecto), no se elige ni se ajusta nada con él.

- Las detecciones y el sistema son los de siempre: RF-DETR de COCO a 30 fps, filtro de banda, v3 con re-ID `clean`.
- El etiquetado está a 10 fps; a 30 fps se interpola (`oraculo_real.gt_dets30`) si la persona está en los dos
  frames etiquetados de los extremos. Se mide en los frames etiquetados (k ↔ 3k).
- Variantes: L (cada detección emparejada, IoU ≥ 0,5, toma la caja etiquetada; «solo caja» deja su apariencia), R
  (se añaden las cajas etiquetadas sin detección), P (se quitan las detecciones sin pareja).

Ojo al leerlo: un tercio de las cajas del etiquetado salió del RF-DETR de COCO (casi iguales a nuestras detecciones),
y el etiquetado no marca a quien no se ve claro (lo que P quita incluye a esas personas).

    python -m tracking_lab.diag_cajas_real --out docs/tracking/real_prueba1_diag_cajas.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .diag_cajas import emparejar, variante

REAL = Path("outputs/real/prueba1-80s")
SRC = Path("outputs/real/prueba1-corte")
LINES = Path("outputs/real/prueba1-corte-equipos/lines.json")
T6 = Path("outputs/tanda6")


def gt30(c10, T30):
    """Etiquetado a 30 fps en el formato de la simulación (visible, present) para emparejar."""
    from .oraculo_real import gt_dets30
    g, ids = gt_dets30(c10)
    P = c10["visible"].shape[1]
    vis = np.full((T30, P, 4), np.nan, np.float32)
    keep = g[:, 0] < T30
    vis[g[keep, 0].astype(int), ids[keep]] = g[keep, 1:5]
    pres = np.isfinite(vis[..., 0]) & np.isin(c10["cls"], (1, 2))[None]
    return {"T": T30, "visible": vis, "present": pres}


def cache_gt_real(c, fr):
    """Embedding `clean`, histograma y color de cada caja etiquetada (a 30 fps), en caché."""
    p = T6 / "real_gt_cache.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    from .eval_render import crops_for
    from .reid import hist_embed
    from .reid_rucklab import RucklabReID
    from .team_classifier import region_features
    rows = [[f, *c["visible"][f, i], 0.9, -1, 0, 0, i] for f in range(c["T"]) for i in np.nonzero(c["present"][f])[0]]
    R = np.array(rows)
    X = crops_for(SRC / "frames30", R[:, :9])
    E = RucklabReID("outputs/real/octubre/reid/clean.pt").embed(X)
    out = {"R": R, "E": E, "H": hist_embed(X), "F": region_features(SRC / "frames30", R[:, :9]),
           "vis": np.ones(len(R))}
    np.savez(p, **out)
    return out


def correr(c10, c30, d, E, H, F, Hs):
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import track_quality
    from .eval_real30 import to10
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .hota_por_iou import hota_curves
    from .team_classifier import fit_assign
    d = d.copy()
    d[:, 6], _ = fit_assign(d, F)
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    o10 = to10(np.asarray(best_pipeline_v3(c30, d, Ec, H, thr, Hs), float)[:, :6])
    r = track_quality(c10, o10)
    h = hota_curves(c10, o10)
    r = {k: float(r[k]) for k in ("HOTA", "DetA", "AssA", "IDF1", "cambios_id_por_jugador")}
    r["HOTA@0.5"] = float(h["HOTA"][9]) if isinstance(h, dict) else None
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/tracking/real_prueba1_diag_cajas.json")
    a = ap.parse_args()
    from .eval_real import image_cmc, load_real
    from .eval_real_octubre import band_filter
    from .eval_render import crops_for
    from .reid import hist_embed
    from .team_classifier import region_features
    c10 = load_real(REAL)
    fr = sorted((SRC / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    d = band_filter(np.load(SRC / "dets30_rfdetr.npy")[:, :9], json.loads(LINES.read_text()))
    E = np.load(T6 / "emb" / "real_clean.npy").astype(np.float32)
    assert len(E) == len(d)
    Hh = hist_embed(crops_for(SRC / "frames30", d))
    F = region_features(SRC / "frames30", d)
    g = gt30(c10, len(fr))
    G = cache_gt_real(g, fr)
    gid, fallos = emparejar(d, g)
    # solo cuentan los frames con etiquetado (los demás no tienen verdad: ahí no se quita ni se corrige nada)
    etiq = np.isin(d[:, 0].astype(int), np.nonzero(g["present"].any(1))[0])
    info = {"detecciones": int(len(d)), "emparejadas": int((gid >= 0).sum()),
            "sin_pareja_en_frames_etiquetados": int(((gid < 0) & etiq).sum()),
            "cajas_etiquetadas_30fps": int(g["present"].sum()), "sin_detectar": len(fallos)}
    print(info, flush=True)
    res = {"info": info, "variantes": {}}
    variantes = [(L, R, P) for L, R, P in itertools.product((0, 1), repeat=3)] + [("caja", 0, 0), ("apariencia", 0, 0)]
    for L, R, P in variantes:
        quitar = ((gid < 0) & etiq) if P else None
        dd, EE, HH, FF = variante(d, E, Hh, F, gid, G, L, R, 0, quitar=quitar)
        k = f"L{L}R{R}P{P}" if L in (0, 1) else f"L_{L}"
        r = correr(c10, c30, dd, EE, HH, FF, Hs)
        res["variantes"][k] = r
        print(f"{k:14s} HOTA {r['HOTA']:.3f} HOTA@0,5 {r['HOTA@0.5']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} "
              f"IDF1 {r['IDF1']:.3f} cambios/j {r['cambios_id_por_jugador']:.1f}", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
