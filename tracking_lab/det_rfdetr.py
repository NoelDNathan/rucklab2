"""Detecciones de personas con RF-DETR (Apache 2.0), como en el proyecto rucklab (octubre).

    python -m tracking_lab.det_rfdetr --frames outputs/real/prueba1-corte/frames30 \
        --out outputs/real/prueba1-corte/dets30_rfdetr.npy

Salida en el formato de `dets_*.npy`: [frame, x1, y1, x2, y2, score, equipo=-1, 0, 0]. RF-DETR da confianzas mucho
más bajas que YOLO: con `--igualar ref.npy` se reescalan por cuantiles a la distribución de otro detector (sin
etiquetas), para que valgan los mismos umbrales del tracker.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

PERSON = 1        # RF-DETR usa los ids originales de COCO


def detect(frames, size="medium", resolution=960, threshold=0.1):
    import rfdetr
    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[size]
    model = cls(resolution=resolution)
    rows, t0 = [], time.time()
    for f, p in enumerate(frames):
        img = cv2.imread(str(p))[:, :, ::-1].copy()
        pred = model.predict(img, threshold=threshold)
        for b, s, c in zip(pred.xyxy, pred.confidence, pred.class_id):
            if int(c) == PERSON:
                rows.append([f, *b, s, -1, 0, 0])
        if f % 50 == 0:
            print(f"{f}/{len(frames)} {time.time() - t0:.0f} s", flush=True)
    return np.array(rows, np.float64)


def match_scores(d, ref):
    """Confianza por cuantiles: el rango de cada detección se lleva a la distribución de `ref`."""
    q = np.sort(ref[:, 5])
    rk = np.argsort(np.argsort(d[:, 5])) / max(len(d) - 1, 1)
    o = d.copy()
    o[:, 5] = np.quantile(q, rk)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="medium")
    ap.add_argument("--resolucion", type=int, default=960)
    ap.add_argument("--igualar", default=None, help="dets_*.npy de referencia para reescalar las confianzas")
    a = ap.parse_args()
    d = detect(sorted(Path(a.frames).glob("*.jpg")), a.size, a.resolucion)
    np.save(Path(a.out).with_name(Path(a.out).stem + "_bruto.npy"), d)
    if a.igualar:
        d = match_scores(d, np.load(a.igualar))
    np.save(a.out, d)
    print(a.out, len(d))


if __name__ == "__main__":
    main()
