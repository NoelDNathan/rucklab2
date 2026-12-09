"""Árbitro de Hospitalet por el color del torso (camiseta verde y blanca, distinta de los dos equipos).

T5 lo reconoce bien cuando vota, pero vota poco (0,6 % de las cajas de la 1.ª parte) y el tracker mete al árbitro en
uno de los dos equipos el resto del tiempo. Aquí se mide la fracción de píxeles verdes (H 35–95, S ≥ 25, V ≥ 70: es
un verde apagado) en el centro del torso (fuera de los bordes, donde entra el césped), en los recortes de torso de la
tanda 8 (solo cajas grandes) y en todas las cajas de los frames enteros guardados cada 300, y se agrega por pista.

Medido en Hospitalet: el árbitro sale en un 23–38 % de los frames enteros y sus pistas van mezcladas con jugadores
(mediana del 23–41 % de muestras verdes por pista), así que una etiqueta por pista tiene techo bajo. Lo que sí sirve:
las pistas que T5 llama árbitro sin nada de verde no lo son (peto amarillo en la banda, pistas mezcladas). Añadir
pistas solo por el verde no: la mitad son protecciones azules de los postes (con césped detrás) o jugadores.

    python -m tracking_lab.hosp_arbitro recortes --t8 outputs/tanda8 --out outputs/tanda8/verde
    python -m tracking_lab.hosp_arbitro pistas --verde outputs/tanda8/verde --pistas outputs/tanda8/unidas

`recortes` guarda por vídeo [pista del tracker, frame, verde, oscuro]; `pistas` lo pasa a las pistas de
`hosp_dorsal_unir` (con `caja_origen`) y escribe `<pistas>/verde_pistas.json` {vídeo: {pista: [verde mediano, n]}}.
"""
from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np


def medir(img, h=(35, 95), s_min=25, v_min=70):
    """(fracción verde, fracción oscura) del centro del recorte (25–75 % de ancho, 15–85 % de alto)."""
    H, W = img.shape[:2]
    c = img[int(0.15 * H):int(0.85 * H), int(0.25 * W):int(0.75 * W)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    verde = (hsv[..., 0] >= h[0]) & (hsv[..., 0] <= h[1]) & (hsv[..., 1] >= s_min) & (hsv[..., 2] >= v_min)
    oscuro = hsv[..., 2] < 60
    return float(verde.mean()), float(oscuro.mean())


def recortes(t8, out):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for p in sorted((t8 / "pistas").glob("*.npz")):
        v = p.stem
        z = np.load(p)
        C = z["cajas"]
        fila2 = {}
        for zi, nombre in json.loads(str(z["trozos"])).items():
            for i in np.flatnonzero(C[:, 9] == int(zi)):
                fila2[(nombre, int(C[i, 8]))] = (int(C[i, 1]), int(C[i, 0]))
        filas = []
        for t in sorted((t8 / "torsos").glob(f"{v}__*.tar")):
            with tarfile.open(t) as tf:
                for m in tf.getmembers():
                    if not m.name.endswith(".jpg"):
                        continue
                    tro, f = m.name.split("/")
                    gf = fila2.get((tro, int(f[:-4].split("_")[1])))
                    if gf is None:
                        continue
                    img = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), 1)
                    if img is not None:
                        filas.append([gf[0], gf[1], *medir(img)])
        # los recortes de torso son solo de cajas grandes: se añaden todas las cajas de los frames enteros (cada 300)
        from .dorsal import torso_crop
        for foto in sorted((t8 / "fotos").glob(f"{v}_[0-9]*.jpg")):
            k = int(foto.stem.rsplit("_", 1)[1])
            img = cv2.imread(str(foto))
            if img is None:
                continue
            for r in C[C[:, 0] == k]:
                if r[5] - r[3] >= 40:
                    filas.append([r[1], k, *medir(torso_crop(img, r[2:6], size=64))])
        np.save(out / f"{v}.npy", np.array(filas, np.float32).reshape(-1, 4))
        print(f"{v}: {len(filas)} recortes ({time.time() - t0:.0f} s)", flush=True)


def por_pista(z, V):
    """{pista nueva: (verde mediano, n recortes)} con `caja_origen` de las pistas unidas (o la pista misma)."""
    C = z["cajas"]
    org = z["caja_origen"] if "caja_origen" in z else C[:, 1].astype(int)
    key = org.astype(np.int64) * 10_000_000 + C[:, 0].astype(np.int64)
    o = np.argsort(key)
    ks = key[o]
    kr = V[:, 0].astype(np.int64) * 10_000_000 + V[:, 1].astype(np.int64)
    p = np.minimum(np.searchsorted(ks, kr), len(ks) - 1)
    hay = ks[p] == kr
    g = C[o[p[hay]], 1].astype(int)
    vv = V[hay, 2]
    res = {}
    oo = np.argsort(g, kind="stable")
    for s in np.split(oo, np.flatnonzero(np.diff(g[oo])) + 1):
        if len(s):
            res[int(g[s[0]])] = (round(float(np.median(vv[s])), 3), len(s))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["recortes", "pistas"])
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--out", default="outputs/tanda8/verde")
    ap.add_argument("--verde", default="outputs/tanda8/verde")
    ap.add_argument("--pistas", default="outputs/tanda8/unidas")
    a = ap.parse_args()
    if a.modo == "recortes":
        recortes(Path(a.t8), Path(a.out))
        return
    res = {}
    for p in sorted(Path(a.pistas).glob("*.npz")):
        V = np.load(Path(a.verde) / f"{p.stem}.npy")
        res[p.stem] = {str(k): list(x) for k, x in por_pista(np.load(p), V).items()}
    (Path(a.pistas) / "verde_pistas.json").write_text(json.dumps(res))
    print({k: len(x) for k, x in res.items()})


if __name__ == "__main__":
    main()
