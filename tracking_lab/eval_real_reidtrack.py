"""Clip real: re-ID dentro de la asociación del tracker (al estilo BoT-SORT), con el umbral fijado sin etiquetas.

    python -m tracking_lab.eval_real_reidtrack --out docs/tracking/real_prueba1_reidtrack.json

Umbral de apariencia sin etiquetas, con las propias detecciones:
- «misma persona»: la misma caja en frames seguidos (IoU ≥ 0,7) sin ninguna otra caja cerca (IoU < 0,05 con las demás);
- «personas distintas»: dos cajas del mismo frame que se tocan (IoU 0,05–0,5), justo el caso de los cruces.
Se elige la distancia que iguala los dos errores (EER). El etiquetado solo mide.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .eval_real import drop_non_players, image_cmc, load_real, run_bytetrack, track_quality
from .eval_real30 import to10
from .eval_real_octubre import band_filter
from .eval_render import crops_for
from .reid import hist_embed
from .stitch_img import stitch
from .team_classifier import fit_assign, region_features
from .trackers.kalman import iou_matrix


def self_pairs(d, E):
    """Distancias (coseno / 2, como en el tracker) de parejas «misma» y «distinta» sacadas sin etiquetas."""
    by_f: dict = {}
    for n, f in enumerate(d[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    same, diff = [], []
    for f, idx in by_f.items():
        idx = np.array(idx)
        A = iou_matrix(d[idx, 1:5], d[idx, 1:5])
        np.fill_diagonal(A, 0)
        alone = A.max(1) < 0.05
        i, j = np.nonzero(np.triu((A >= 0.05) & (A <= 0.5)))
        diff += list((1 - (E[idx[i]] * E[idx[j]]).sum(1)) / 2)
        nxt = np.array(by_f.get(f + 1, []))
        if len(nxt) and alone.any():
            B = iou_matrix(d[idx[alone], 1:5], d[nxt, 1:5])
            k = B.argmax(1)
            ok = B[np.arange(len(k)), k] >= 0.7
            a, b = idx[alone][ok], nxt[k[ok]]
            same += list((1 - (E[a] * E[b]).sum(1)) / 2)
    return np.array(same), np.array(diff)


def eer_threshold(same, diff):
    ts = np.linspace(0, 1, 1001)
    fr = np.array([(same > t).mean() for t in ts])      # misma persona rechazada
    fa = np.array([(diff <= t).mean() for t in ts])     # personas distintas aceptadas
    k = int(np.argmin(np.abs(fr - fa)))
    return float(ts[k]), float(fr[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--lines", default="outputs/real/prueba1-corte-equipos/lines.json")
    ap.add_argument("--reid", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--dets", nargs="*", default=["rfdetr", "coco"])
    ap.add_argument("--out", default="docs/tracking/real_prueba1_reidtrack.json")
    a = ap.parse_args()
    c10 = load_real(Path(a.real))
    src = Path(a.src)
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lines = json.loads(Path(a.lines).read_text())
    reid = None
    res = {}
    for dn in a.dets:
        d = band_filter(np.load(src / f"dets30_{dn}.npy")[:, :9], lines)
        d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
        cache = src / f"emb30_{dn}_banda_rucklab.npy"
        X = crops_for(src / "frames30", d)
        if cache.exists() and len(np.load(cache)) == len(d):
            E = np.load(cache)
        else:
            if reid is None:
                from .reid_rucklab import RucklabReID
                reid = RucklabReID(a.reid)
            E = reid.embed(X)
            np.save(cache, E)
        Ec = E - E.mean(0)
        Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        same, diff = self_pairs(d, Ec)
        thr, err = eer_threshold(same, diff)
        gate = float(np.quantile(same, 0.95))          # veto: más lejos que el 95 % de las parejas «misma»
        print(f"{dn}: parejas misma {len(same)} distinta {len(diff)} → umbral {thr:.3f} (EER {err:.2f}), veto {gate:.3f}", flush=True)
        H = hist_embed(X)
        for name, kw in (("sin apariencia", {}),
                         ("apariencia (EER)", dict(emb_thr=thr)),
                         ("apariencia (EER) + veto p95", dict(emb_thr=thr, emb_gate=gate)),
                         ("solo veto p95", dict(emb_thr=0.0, emb_gate=gate))):
            out = run_bytetrack(c30, d, Hs, Ec if "emb_thr" in kw else None, team_gate=True, **kw)
            r = track_quality(c10, to10(drop_non_players(stitch(out, d, H, Hs, 30), d)))
            key = f"{dn} 30 fps + banda | {name} + unión"
            res[key] = dict(r, umbral=thr, veto=gate)
            print(f"{key:62s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} "
                  f"ids/j {r['ids_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
