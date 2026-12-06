"""¿Cómo dibuja las cajas un detector de COCO frente a nuestras etiquetas del render? Medido solo con la simulación.

Las etiquetas «visibles» salen del pase de índice de objeto (sin bordes suavizados: un píxel del borde cubierto a
medias no cuenta), mientras que la imagen final lleva desenfoque de movimiento, el aspecto de móvil y compresión. Las
cajas de COCO las dibujó gente alrededor de lo que se ve. Este script empareja las cajas del RF-DETR de COCO con las
etiquetas en frames de los vídeos del render y mide la diferencia por lado y por tamaño del jugador. Nada del vídeo real.

    python -m tracking_lab.cajas_convencion --renders "outputs/tanda4/clips/renders/*" --paso 15 \
        --out outputs/tanda4/cajas_convencion.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

from .trackers.kalman import iou_matrix

PERSON = 1


def frames_video(path, idx):
    cap = cv2.VideoCapture(str(path))
    out, k, want = {}, 0, set(idx)
    while want:
        ok, im = cap.read()
        if not ok:
            break
        if k in want:
            out[k] = im
            want.discard(k)
        k += 1
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", required=True)
    ap.add_argument("--paso", type=int, default=15)
    ap.add_argument("--min-vis", type=float, default=0.5)
    ap.add_argument("--umbral", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import rfdetr
    from rucksim.boxsim.render import BoxGT
    model = rfdetr.RFDETRMedium(resolution=960)
    filas = []      # alto etiqueta, dx1, dy1, dx2, dy2 (detector − etiqueta, píxeles), iou, ancho etiqueta
    for d in sorted(Path(p) for p in glob.glob(a.renders)):
        if not (d / "boxes.npz").exists() or not (d / "video.mp4").exists():
            continue
        gt = BoxGT.load(d / "boxes.npz")
        T = gt.visible.shape[0]
        idx = list(range(0, T, a.paso))
        ims = frames_video(d / "video.mp4", idx)
        for f, im in ims.items():
            ok = (gt.vis[f] >= a.min_vis) & np.isfinite(gt.visible[f, :, 0])
            G = gt.visible[f][ok].astype(float)
            # solo jugadores sueltos: con otro cerca, la caja del detector puede abarcar a los dos
            if len(G) > 1:
                ov = iou_matrix(G, G)
                np.fill_diagonal(ov, 0)
                G = G[ov.max(1) == 0]
            if not len(G):
                continue
            p = model.predict(im[:, :, ::-1].copy(), threshold=a.umbral)
            B = p.xyxy[p.class_id == PERSON]
            if not len(B):
                continue
            M = iou_matrix(B, G)
            for j in range(len(G)):
                i = int(M[:, j].argmax())
                if M[i, j] >= 0.5 and int(M[i].argmax()) == j:
                    g, b = G[j], B[i]
                    filas.append([g[3] - g[1], b[0] - g[0], b[1] - g[1], b[2] - g[2], b[3] - g[3], M[i, j], g[2] - g[0]])
        print(d.name, len(filas), flush=True)
    F = np.array(filas)
    res = {"cajas": len(F)}
    for nombre, k in (("todas", np.ones(len(F), bool)), ("alto<40px", F[:, 0] < 40),
                      ("40-80px", (F[:, 0] >= 40) & (F[:, 0] < 80)), ("alto>=80px", F[:, 0] >= 80)):
        X = F[k]
        if not len(X):
            continue
        res[nombre] = {"n": int(len(X)), "iou_media": round(float(X[:, 5].mean()), 3),
                       "izq_px": round(float(np.median(-X[:, 1])), 2), "arriba_px": round(float(np.median(-X[:, 2])), 2),
                       "der_px": round(float(np.median(X[:, 3])), 2), "abajo_px": round(float(np.median(X[:, 4])), 2),
                       "ancho_det/etiqueta": round(float(np.median((X[:, 3] - X[:, 1] + X[:, 6]) / X[:, 6])), 3),
                       "alto_det/etiqueta": round(float(np.median((X[:, 4] - X[:, 2] + X[:, 0]) / X[:, 0])), 3)}
        print(nombre, res[nombre], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
