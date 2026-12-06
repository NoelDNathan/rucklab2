"""HOTA, DetA y AssA por umbral de IoU (α = 0,05 … 0,95) en el clip real: solo para medir, no se ajusta nada.

Separa «encuentra y sigue a los jugadores» (α bajos y medios) de «dibuja la caja igual que el GT» (α ≥ 0,8).

    python -m tracking_lab.hota_por_iou --dets rfdetr rfdetrveo05al rfdetrveo2al \
        --out docs/tracking/real_prueba1_hota_por_iou.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .eval.metrics import _frames, _patch_numpy_aliases
from .eval_mejoras import best_pipeline_v3, prepare_real
from .eval_real import image_cmc, load_real
from .eval_real30 import to10
from .trackers.kalman import iou_matrix


def hota_curves(c10, out):
    _patch_numpy_aliases()
    from trackeval.metrics import HOTA
    T = c10["T"]
    gt_ids, gt_b, tr_ids, tr_b = _frames(c10["visible"], c10["present"], out, T)
    ug, ut = np.unique(np.concatenate(gt_ids)), np.unique(np.concatenate(tr_ids))
    gm, tm = {g: k for k, g in enumerate(ug)}, {t: k for k, t in enumerate(ut)}
    data = {"num_timesteps": T, "num_gt_ids": len(ug), "num_tracker_ids": len(ut),
            "num_gt_dets": int(sum(len(x) for x in gt_ids)), "num_tracker_dets": int(sum(len(x) for x in tr_ids)),
            "gt_ids": [np.array([gm[g] for g in x], int) for x in gt_ids],
            "tracker_ids": [np.array([tm[t] for t in x], int) for x in tr_ids],
            "similarity_scores": [iou_matrix(a, b) for a, b in zip(gt_b, tr_b)]}
    h = HOTA().eval_sequence(data)
    return {k: [round(float(v), 3) for v in h[k]] for k in ("HOTA", "DetA", "AssA")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--lines", default="outputs/real/prueba1-corte-equipos/lines.json")
    ap.add_argument("--reid", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--dets", nargs="+", default=["rfdetr", "rfdetrveo05al", "rfdetrveo2al"])
    ap.add_argument("--out", default="docs/tracking/real_prueba1_hota_por_iou.json")
    a = ap.parse_args()
    src = Path(a.src)
    c10 = load_real(Path(a.real))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lines = json.loads(Path(a.lines).read_text())
    res = {"alfa": [round(0.05 * k, 2) for k in range(1, 20)]}
    for dn in a.dets:
        d, Ec, Hh, thr = prepare_real(src, dn, lines, a.reid)
        res[dn] = hota_curves(c10, to10(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs)))
        h = res[dn]["HOTA"]
        print(f"{dn:14s} HOTA medio {np.mean(h):.3f}  @0,5 {h[9]:.3f}  @0,75 {h[14]:.3f}  @0,9 {h[17]:.3f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
