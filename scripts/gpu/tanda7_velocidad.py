"""Tanda 7: cuánto tarda detectar un vídeo de Hospitalet entero (para planear la tanda 8). Sobre las muestras de 60 s
de cada cámara: solo decodificar, y decodificar + detectar (un hilo lee mientras la GPU detecta), con varios lotes.

    python scripts/gpu/tanda7_velocidad.py --pesos PESOS --videos entrada/muestras/*.m* --out outputs/tanda7/hosp

Guarda las detecciones brutas (`OUT/<vídeo>.npy`, frame a 30 fps desde el principio de la muestra) y `velocidad.json`.
Las muestras quedan fuera del tramo reservado para el examen final (17:45:00–17:47:30).
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np


def leer(path, q, n_max=None):
    cap = cv2.VideoCapture(str(path))
    k = 0
    while True:
        ok, f = cap.read()
        if not ok or (n_max and k >= n_max):
            break
        q.put(f[:, :, ::-1].copy())
        k += 1
    q.put(None)


def solo_decodificar(path):
    q: queue.Queue = queue.Queue(maxsize=64)
    t0, n = time.time(), 0
    th = threading.Thread(target=leer, args=(path, q), daemon=True)
    th.start()
    while q.get() is not None:
        n += 1
    return n, time.time() - t0


def detectar(model, path, lote, n_max=None):
    q: queue.Queue = queue.Queue(maxsize=4 * lote)
    th = threading.Thread(target=leer, args=(path, q, n_max), daemon=True)
    th.start()
    rows, k, t0, fin = [], 0, time.time(), False
    while not fin:
        imgs = []
        while len(imgs) < lote:
            f = q.get()
            if f is None:
                fin = True
                break
            imgs.append(f)
        if not imgs:
            break
        preds = model.predict(imgs, threshold=0.1)
        preds = preds if isinstance(preds, list) else [preds]
        for j, p in enumerate(preds):
            for b, s, c in zip(p.xyxy, p.confidence, p.class_id):
                rows.append([k + j, *b, s, -1, int(c), 0])
        k += len(imgs)
    return np.array(rows, np.float64).reshape(-1, 9), k, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import rfdetr
    pesos = None if a.pesos == "none" else a.pesos
    model = rfdetr.RFDETRMedium(resolution=960, **({"pretrain_weights": pesos} if pesos else {}))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for v in a.videos:
        v = Path(v)
        n, s = solo_decodificar(v)
        r = {"frames": n, "decodificar_fps": n / s}
        for lote in (8, 16):                         # los primeros 600 frames bastan para comparar lotes
            _, k, s = detectar(model, v, lote, n_max=600)
            r[f"detectar_lote{lote}_fps"] = k / s
        d, k, s = detectar(model, v, 16)
        r["completo_lote16_fps"] = k / s
        np.save(out / f"{v.stem}.npy", d)
        res[v.name] = r
        print(v.name, json.dumps(r), flush=True)
    (out / "velocidad.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
