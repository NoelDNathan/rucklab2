"""Precisión, recall y F1 frente al umbral en la validación sintética, para un RF-DETR afinado y el de COCO.

El umbral de mejor F1 de cada uno es lo que usa `eval_veo.align_scores` para llevar las confianzas del afinado a la
escala del de COCO **sin mirar el GT real** (los datos reales etiquetados son solo para medir).

    python -m tracking_lab.umbral_sim --valid outputs/tanda4/coco/valid \
        --pesos outputs/vast/tanda4/tanda4_rfdetr_veo2_best.pth --out outputs/tanda4/umbral_sim.json

Emparejamiento voraz por confianza con IoU ≥ 0,5. Por defecto una de cada `--paso` imágenes (en CPU, ~1,5 s cada una).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .trackers.kalman import iou_matrix


def curva(model, person, V, imgs, gt):
    S, TP, n_gt = [], [], 0
    for im in imgs:
        p = model.predict(cv2.imread(str(V / im["file_name"]))[:, :, ::-1].copy(), threshold=0.05)
        if person is not None:
            k = p.class_id == person
        else:                                       # varias clases como «persona»: sin la misma caja por clase
            from .eval_detectores import dedup_clases
            k = dedup_clases(np.c_[np.zeros(len(p.xyxy)), p.xyxy, p.confidence, -np.ones(len(p.xyxy)),
                                   p.class_id, np.zeros(len(p.xyxy))])
        B, s = p.xyxy[k], p.confidence[k]
        G = np.array(gt.get(im["id"], []), float).reshape(-1, 4)
        n_gt += len(G)
        o = np.argsort(-s)
        B, s = B[o], s[o]
        used = np.zeros(len(G), bool)
        iou = iou_matrix(B, G) if len(G) and len(B) else np.zeros((len(B), len(G)))
        for i in range(len(B)):
            ok = False
            if len(G):
                j = int(np.where(~used, iou[i], 0).argmax())
                ok = bool(iou[i, j] >= 0.5 and not used[j])
                used[j] |= ok
            S.append(s[i])
            TP.append(ok)
    S, TP = np.array(S), np.array(TP)
    rows = []
    for t in np.arange(0.1, 0.95, 0.05):
        k = S >= t
        tp = TP[k].sum()
        P, R = tp / max(k.sum(), 1), tp / max(n_gt, 1)
        rows.append((round(float(t), 2), round(float(P), 3), round(float(R), 3),
                     round(float(2 * P * R / max(P + R, 1e-9)), 3)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valid", required=True, help="carpeta COCO de validación (con _annotations.coco.json)")
    ap.add_argument("--pesos", required=True, help="pesos del RF-DETR afinado (una clase)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--paso", type=int, default=8)
    ap.add_argument("--size", default="medium")
    ap.add_argument("--resolucion", type=int, default=960)
    ap.add_argument("--multiclase", action="store_true",
                    help="pesos afinados con varias clases (jugador, árbitro): todas cuentan como persona")
    a = ap.parse_args()
    import rfdetr
    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[a.size]
    V = Path(a.valid)
    co = json.loads((V / "_annotations.coco.json").read_text())
    gt = {}
    for an in co["annotations"]:
        x, y, w, h = an["bbox"]
        gt.setdefault(an["image_id"], []).append([x, y, x + w, y + h])
    imgs = co["images"][::a.paso]
    res = {"imagenes": len(imgs)}
    for name, w, person in (("veo", a.pesos, None if a.multiclase else 0), ("coco", None, 1)):  # afinado: class_id 0
        rows = curva(cls(resolution=a.resolucion, **({"pretrain_weights": w} if w else {})), person, V, imgs, gt)
        best = max(rows, key=lambda r: r[3])
        print(name, "mejor F1 (umbral, P, R, F1)", best, flush=True)
        res[name] = {"curva": rows, "mejor": best}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
