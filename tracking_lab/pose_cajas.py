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
