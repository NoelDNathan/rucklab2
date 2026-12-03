"""Pose (YOLO11-pose, Ultralytics, AGPL: solo investigación) para completar las cajas de jugadores tapados.

    python -m tracking_lab.pose_cajas --frames outputs/real/prueba1-corte/frames30 \
        --out outputs/real/prueba1-corte/pose30.npy

En los montones el detector solo ve la parte de arriba del jugador tapado: la caja acaba por encima de los pies y su
posición en el campo sale metros más lejos. Si la pose ve hombros y caderas pero no los tobillos, los pies se estiman
con las proporciones del cuerpo: de la cadera al tobillo hay ~1,6 veces lo que del hombro a la cadera (≈ 0,47 y 0,30 de
la altura; tablas antropométricas), y la caja se alarga hasta ahí. Nada se ajusta con el etiquetado.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .trackers.kalman import iou_matrix

# COCO: 5/6 hombros, 11/12 caderas, 15/16 tobillos
SH, HIP, ANK = (5, 6), (11, 12), (15, 16)
LEG_RATIO = 1.6          # (cadera → tobillo) / (hombro → cadera), de pie
KP_CONF = 0.3


def run_pose(frames, weights="outputs/pose/yolo11m-pose.pt", imgsz=1280, conf=0.1):
    """Filas [frame, x1, y1, x2, y2, score, 17 × (x, y, conf)]."""
    from ultralytics import YOLO
    model = YOLO(weights)
    rows, t0 = [], time.time()
    for f, p in enumerate(frames):
        r = model.predict(str(p), imgsz=imgsz, conf=conf, verbose=False)[0]
        if r.keypoints is not None and len(r.boxes):
            B = r.boxes.xyxy.cpu().numpy()
            S = r.boxes.conf.cpu().numpy()
            K = r.keypoints.data.cpu().numpy().reshape(len(B), -1)
            for b, s, k in zip(B, S, K):
                rows.append([f, *b, s, *k])
        if f % 50 == 0:
            print(f"{f}/{len(frames)} {time.time() - t0:.0f} s", flush=True)
    return np.array(rows, np.float64)


def grouped(dets, min_iou=0.05):
    """Detecciones que tocan a otra en el mismo frame (las que pueden estar tapadas)."""
    g = np.zeros(len(dets), bool)
    for f in np.unique(dets[:, 0]):
        idx = np.nonzero(dets[:, 0] == f)[0]
        A = iou_matrix(dets[idx, 1:5], dets[idx, 1:5])
        np.fill_diagonal(A, 0)
        g[idx] = A.max(1) >= min_iou
    return g


def run_pose_crops(frames, dets, sel, weights="outputs/pose/yolo11m-pose.pt", imgsz=320, conf=0.1, bs=32):
    """Pose de arriba abajo: un recorte por detección seleccionada, con margen a los lados y espacio debajo para las
    piernas tapadas. Devuelve filas [índice de la detección, x1, y1, x2, y2, score, 17 × (x, y, conf)] en píxeles
    del frame (la pose del recorte cuya parte de arriba se parece más a la caja)."""
    import cv2
    from ultralytics import YOLO
    model = YOLO(weights)
    idx = np.nonzero(sel)[0]
    by_f: dict = {}
    for n in idx:
        by_f.setdefault(int(dets[n, 0]), []).append(n)
    rows, batch, meta, t0 = [], [], [], time.time()

    def flush():
        if not batch:
            return
        res = model.predict(batch, imgsz=imgsz, conf=conf, verbose=False)
        for r, (n, x0, y0) in zip(res, meta):
            if r.keypoints is None or not len(r.boxes):
                continue
            B = r.boxes.xyxy.cpu().numpy() + [x0, y0, x0, y0]
            K = r.keypoints.data.cpu().numpy().reshape(len(B), 17, 3)
            K[:, :, 0] += x0
            K[:, :, 1] += y0
            b = dets[n, 1:5]
            # la parte de arriba de la pose (hasta la caja del detector) frente a la caja
            top = np.c_[B[:, :3], np.minimum(B[:, 3], b[3])]
            j = int(iou_matrix(top, b[None])[:, 0].argmax())
            if iou_matrix(top[j:j + 1], b[None])[0, 0] >= 0.3:
                rows.append([n, *B[j], float(r.boxes.conf[j]), *K[j].ravel()])
        batch.clear()
        meta.clear()

    for k, f in enumerate(sorted(by_f)):
        img = cv2.imread(str(frames[f]))
        Hh, Ww = img.shape[:2]
        for n in by_f[f]:
            x1, y1, x2, y2 = dets[n, 1:5]
            w, h = x2 - x1, y2 - y1
            X0, Y0 = int(max(0, x1 - 0.3 * w)), int(max(0, y1 - 0.1 * h))
            X1, Y1 = int(min(Ww, x2 + 0.3 * w)), int(min(Hh, y2 + 0.8 * h))
            batch.append(img[Y0:Y1, X0:X1])
            meta.append((n, X0, Y0))
            if len(batch) >= bs:
                flush()
        if k % 100 == 0:
            print(f"{k}/{len(by_f)} frames, {len(rows)} poses, {time.time() - t0:.0f} s", flush=True)
    flush()
    return np.array(rows, np.float64)


def complete_boxes_crops(dets, pose_rows, margin=0.03):
    """Como `complete_boxes`, con la pose ya emparejada a cada detección (salida de `run_pose_crops`)."""
    out = dets.copy()
    changed = np.zeros(len(dets), bool)
    for r in pose_rows:
        i = int(r[0])
        y, seen = foot_estimate(r[6:].reshape(17, 3))
        if y is None:
            continue
        h = dets[i, 4] - dets[i, 2]
        y = y + margin * h
        if y > dets[i, 4] + 0.05 * h:
            out[i, 4] = y
            changed[i] = True
    return out, changed


def foot_estimate(kp):
    """y estimada de los pies a partir de los puntos (17, 3), o None si no hay con qué."""
    def mean_y(idx):
        v = [kp[i, 1] for i in idx if kp[i, 2] >= KP_CONF]
        return float(np.mean(v)) if v else None
    ank = mean_y(ANK)
    if ank is not None:
        return ank, True
    sh, hip = mean_y(SH), mean_y(HIP)
    if sh is None or hip is None or hip <= sh:
        return None, False
    return hip + LEG_RATIO * (hip - sh), False


def complete_boxes(dets, pose, min_iou=0.3, margin=0.03):
    """Alarga hacia abajo las cajas cuyo pie estimado por la pose queda por debajo del borde de la caja.
    Devuelve (dets nuevas, máscara de cajas cambiadas)."""
    out = dets.copy()
    changed = np.zeros(len(dets), bool)
    by_f: dict = {}
    for n, f in enumerate(pose[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in np.unique(dets[:, 0]).astype(int):
        idd = np.nonzero(dets[:, 0] == f)[0]
        ip = np.asarray(by_f.get(f, []), int)
        if not len(ip):
            continue
        # la pose se compara con la parte de arriba de la caja (la que ve el detector)
        I = iou_matrix(dets[idd, 1:5], pose[ip, 1:5])
        for a, i in enumerate(idd):
            j = int(I[a].argmax())
            if I[a, j] < min_iou:
                continue
            kp = pose[ip[j], 6:].reshape(17, 3)
            y, seen = foot_estimate(kp)
            if y is None or seen:
                continue
            h = dets[i, 4] - dets[i, 2]
            y = y + margin * h
            if y > dets[i, 4] + 0.05 * h:            # solo si la caja se queda claramente corta
                out[i, 4] = y
                changed[i] = True
    return out, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="outputs/pose/yolo11m-pose.pt")
    a = ap.parse_args()
    P = run_pose(sorted(Path(a.frames).glob("*.jpg")), a.weights)
    np.save(a.out, P)
    print(a.out, len(P))


if __name__ == "__main__":
    main()
