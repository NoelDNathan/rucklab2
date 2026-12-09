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


def detect(frames, size="medium", resolution=960, threshold=0.1, weights=None):
    """weights: pesos afinados (`train_rfdetr`); por defecto, los de COCO."""
    import rfdetr
    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[size]
    model = cls(resolution=resolution, **({"pretrain_weights": weights} if weights else {}))
    person = 0 if weights else PERSON        # los pesos afinados tienen una sola clase (id 0 al predecir)
    rows, t0 = [], time.time()
    for f, p in enumerate(frames):
        img = cv2.imread(str(p))[:, :, ::-1].copy()
        pred = model.predict(img, threshold=threshold)
        for b, s, c in zip(pred.xyxy, pred.confidence, pred.class_id):
            if int(c) == person:
                rows.append([f, *b, s, -1, 0, 0])
        if f % 50 == 0:
            print(f"{f}/{len(frames)} {time.time() - t0:.0f} s", flush=True)
    return np.array(rows, np.float64)


def detect_lote(frames, size="medium", resolution=960, threshold=0.1, weights=None, lote=8, model=None):
    """Como `detect`, por lotes (en la GPU) y para pesos afinados con varias clases: todas son personas (jugador,
    árbitro) y la clase predicha queda en la columna 7 (0 jugador, 1 árbitro; con los de COCO, 0)."""
    import rfdetr
    if model is None:
        cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[size]
        model = cls(resolution=resolution, **({"pretrain_weights": weights} if weights else {}))
    rows, t0 = [], time.time()
    for i in range(0, len(frames), lote):
        imgs = [cv2.imread(str(p))[:, :, ::-1].copy() for p in frames[i:i + lote]]
        preds = model.predict(imgs, threshold=threshold)
        preds = preds if isinstance(preds, list) else [preds]
        for j, pred in enumerate(preds):
            for b, s, c in zip(pred.xyxy, pred.confidence, pred.class_id):
                if weights or int(c) == PERSON:
                    rows.append([i + j, *b, s, -1, int(c) if weights else 0, 0])
        if (i // lote) % 50 == 0:
            print(f"{i}/{len(frames)} {time.time() - t0:.0f} s", flush=True)
    return np.array(rows, np.float64).reshape(-1, 9)


def tiles(width, height, nx=2, ny=2, overlap=0.2):
    """Recortes solapados (x0, y0, x1, y1) que cubren la imagen."""
    tw, th = int(width / (nx - (nx - 1) * overlap)), int(height / (ny - (ny - 1) * overlap))
    xs = np.linspace(0, width - tw, nx).astype(int)
    ys = np.linspace(0, height - th, ny).astype(int)
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def detect_tiles(frames, size="medium", resolution=960, threshold=0.1, nx=2, ny=2):
    """Solo los recortes (el frame completo ya está en las detecciones normales). Cada recorte se amplía al
    tamaño de entrada del modelo: un 2×2 da ~1,7 veces más píxeles por jugador. Se quitan las cajas cortadas por un
    borde interior del recorte (las verá entera otro recorte o el frame completo)."""
    import rfdetr
    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[size]
    model = cls(resolution=resolution)
    rows, t0 = [], time.time()
    for f, p in enumerate(frames):
        img = cv2.imread(str(p))[:, :, ::-1]
        H, W = img.shape[:2]
        for x0, y0, x1, y1 in tiles(W, H, nx, ny):
            pred = model.predict(img[y0:y1, x0:x1].copy(), threshold=threshold)
            for b, s, c in zip(pred.xyxy, pred.confidence, pred.class_id):
                if int(c) != PERSON:
                    continue
                inner = ((b[0] < 2 and x0 > 0) or (b[1] < 2 and y0 > 0) or
                         (b[2] > x1 - x0 - 2 and x1 < W) or (b[3] > y1 - y0 - 2 and y1 < H))
                if not inner:
                    rows.append([f, b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, s, -1, 0, 0])
        if f % 50 == 0:
            print(f"{f}/{len(frames)} {time.time() - t0:.0f} s", flush=True)
    return np.array(rows, np.float64)


def merge(a, b, iou_thr=0.5, ios_thr=0.8):
    """NMS por frame sobre la unión: fuera la caja si solapa (IoU) con otra de más confianza o está casi entera
    dentro de ella (IoS)."""
    D = np.concatenate([a, b])
    keep = []
    for f in np.unique(D[:, 0]):
        idx = np.nonzero(D[:, 0] == f)[0]
        idx = idx[np.argsort(-D[idx, 5])]
        B = D[idx, 1:5]
        area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
        sup = np.zeros(len(idx), bool)
        for i in range(len(idx)):
            if sup[i]:
                continue
            keep.append(idx[i])
            ix = np.maximum(0, np.minimum(B[i, 2], B[:, 2]) - np.maximum(B[i, 0], B[:, 0]))
            iy = np.maximum(0, np.minimum(B[i, 3], B[:, 3]) - np.maximum(B[i, 1], B[:, 1]))
            inter = ix * iy
            iou = inter / (area[i] + area - inter + 1e-9)
            ios = inter / (np.minimum(area[i], area) + 1e-9)
            sup |= (iou >= iou_thr) | (ios >= ios_thr)
    return D[np.sort(keep)]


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
    ap.add_argument("--pesos", default=None, help="pesos afinados (por defecto, COCO)")
    ap.add_argument("--igualar", default=None, help="dets_*.npy de referencia para reescalar las confianzas")
    a = ap.parse_args()
    d = detect(sorted(Path(a.frames).glob("*.jpg")), a.size, a.resolucion, weights=a.pesos)
    np.save(Path(a.out).with_name(Path(a.out).stem + "_bruto.npy"), d)
    if a.igualar:
        d = match_scores(d, np.load(a.igualar))
    np.save(a.out, d)
    print(a.out, len(d))


if __name__ == "__main__":
    main()
