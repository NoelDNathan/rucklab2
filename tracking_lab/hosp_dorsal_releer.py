"""Vuelve a leer los dorsales de todos los recortes de torso de la tanda 8 con un lector nuevo (p. ej. el afinado con
las lecturas de los subagentes, `dorsal_consulta afinar`) y guarda las lecturas por vídeo con el mismo formato que
`pista_dorsal` de las pistas: [pista, frame, número, p_legible, confianza, alto de la caja].

    python -m tracking_lab.hosp_dorsal_releer --t8 outputs/tanda8 --lector outputs/modelos/dorsal_hosp/dorsal.pt \
        --out outputs/tanda8/dorsal_v2

Con `--lecturas DIR` no se ejecuta ningún lector: se toman las lecturas ya hechas por recorte (p. ej. las del modelo de
visión y lenguaje, `lector_vlm.py --tars`, un `<trozo>.npz` con `lecturas` y `nombres`).

    python -m tracking_lab.hosp_dorsal_releer --lecturas outputs/lectores/vlm_torsos --out outputs/tanda8/dorsal_vlm

Luego `hosp_cvat --dorsales outputs/tanda8/dorsal_v2` usa estas lecturas para el atributo `number`.
"""
from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np


def filas_a_pista(t8):
    """{trozo: {fila: (vídeo, pista, frame, alto)}} desde pistas/*.npz."""
    res: dict = {}
    for f in sorted((Path(t8) / "pistas").glob("*.npz")):
        z = np.load(f)
        c = z["cajas"]
        for zi, nombre in json.loads(str(z["trozos"])).items():
            m = np.flatnonzero(c[:, 9] == int(zi))
            d = res.setdefault(nombre, {})
            for i in m:
                d[int(c[i, 8])] = (f.stem, int(c[i, 1]), int(c[i, 0]), float(c[i, 5] - c[i, 3]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--lector", help="pesos de DorsalNet")
    ap.add_argument("--lecturas", help="carpeta con <trozo>.npz de lecturas ya hechas (lector_vlm --tars)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    assert a.lector or a.lecturas, "--lector o --lecturas"
    net = None
    if a.lector:
        from .dorsal import DorsalNet
        net = DorsalNet.load(a.lector)
    mapa = filas_a_pista(a.t8)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    por_video: dict = {}
    t0 = time.time()
    tars = sorted((Path(a.t8) / "torsos").glob("*.tar"))
    n = 0
    for k, t in enumerate(tars):
        trozo = t.stem
        m = mapa.get(trozo, {})
        X, meta = [], []
        if a.lecturas:
            f = Path(a.lecturas) / f"{trozo}.npz"
            if not f.exists():
                print(f"falta {f}", flush=True)
                continue
            z = np.load(f)
            P = []
            for nm, r in zip(z["nombres"], z["lecturas"]):
                fila = int(str(nm).rsplit("/", 1)[1][:-4].split("_")[1])
                if fila in m:
                    num, pl, conf = (float(x) for x in r[:3])
                    P.append((num, pl, conf if num >= 0 else 0.0))   # lectura inválida (p. ej. 3 cifras): no segura
                    meta.append(m[fila])
            for (video, g, fr, h), (num, pl, conf) in zip(meta, P):
                por_video.setdefault(video, []).append([g, fr, num, pl, conf, h])
            n += len(P)
            continue
        with tarfile.open(t) as tf:
            for nm in tf.getnames():
                if not nm.endswith(".jpg"):
                    continue
                fila = int(nm.rsplit("/", 1)[1][:-4].split("_")[1])
                if fila not in m:
                    continue            # caja que el tracker no puso en ninguna pista
                img = cv2.imdecode(np.frombuffer(tf.extractfile(nm).read(), np.uint8), 1)
                if img is None or img.shape[0] != net.size or img.shape[1] != net.size:
                    img = None if img is None else cv2.resize(img, (net.size, net.size))
                if img is None:
                    continue
                X.append(img)
                meta.append(m[fila])
        if not X:
            continue
        P = net.predict(np.array(X), bs=a.bs)
        for (video, g, fr, h), (num, pl, conf) in zip(meta, P):
            por_video.setdefault(video, []).append([g, fr, num, pl, conf, h])
        n += len(X)
        print(f"{k + 1}/{len(tars)} {trozo}: {len(X)} recortes ({n / (time.time() - t0):.0f}/s)", flush=True)
    for video, rows in por_video.items():
        np.save(out / f"{video}.npy", np.array(rows, np.float32))
    print(f"FIN {n} recortes en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
