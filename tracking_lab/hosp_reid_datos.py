"""Conjunto de re-ID con identidades de Hospitalet por dorsal: recortes de cuerpo entero de las pistas con número.

Un mismo (equipo, número) es la misma persona en todo el partido (cada equipo lleva números distintos): los
positivos salen de minutos, cámaras y sitios distintos, sin el atajo de los tramos de la tanda 6 (mismo tramo = mismo
fondo). Los negativos difíciles son compañeros con la misma camiseta.

Fuentes (todo ya en local): las fotos de la pasada (un frame cada 10 s por vídeo, `outputs/tanda8/fotos`) y, si
están, los frames del tramo de dos cámaras (`outputs/dos_camaras/frames{A,B}.tar`, uno cada `--cada_s` s). Cajas y
números de `outputs/tanda8/unidas` (tras cortar y unir por dorsal). Nunca entra el margen del examen (`EXCLUIR`).

    python -m tracking_lab.hosp_reid_datos --out outputs/reid_dorsal/datos.npz --hoja outputs/reid_dorsal/hoja.jpg
"""
from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .eval_render import crops_img
from .hosp_cvat import EXCLUIR
from .hosp_dos_camaras import Pistas, U, tiempos

FOTOS = Path("outputs/tanda8/fotos")
EQUIPOS = ("naranja", "negro")


def excluido(video, t):
    return any(a <= t <= b for a, b in EXCLUIR.get(video, []))


def imagenes(video, cada_s):
    """(frame, imagen) de las fotos de la pasada y de los tars del tramo de dos cámaras."""
    for p in sorted(FOTOS.glob(f"{video}_[0-9]*.jpg")):
        yield int(p.stem.rsplit("_", 1)[1]), cv2.imread(str(p))
    tars = {"1era parte": ("outputs/dos_camaras/framesA.tar", "A"),
            "VID20261114173521": ("outputs/dos_camaras/framesB.tar", "B")}
    if video in tars and Path(tars[video][0]).exists():
        tar, pref = tars[video]
        with tarfile.open(tar) as tf:
            ms = sorted((int(m.name[len(pref) + 1:-4]), m) for m in tf.getmembers() if m.name.startswith(pref + "_"))
            t = tiempos(video)
            ult = -1e9
            for k, m in ms:
                if t[k] - ult >= cada_s:
                    ult = t[k]
                    yield k, cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/reid_dorsal/datos.npz")
    ap.add_argument("--hoja", default="outputs/reid_dorsal/hoja.jpg")
    ap.add_argument("--min_h", type=float, default=50, help="alto mínimo de la caja (px)")
    ap.add_argument("--cada_s", type=float, default=1.0)
    ap.add_argument("--min_rec", type=int, default=10, help="recortes mínimos por identidad")
    a = ap.parse_args()
    colores = json.loads(Path("outputs/tanda8/colores_equipos.json").read_text())
    verdes = json.loads((U / "verde_pistas.json").read_text())
    X, ident, equipo, vid, tt, kk, alto = [], [], [], [], [], [], []
    claves = {}
    videos = sorted(p.stem for p in U.glob("*.npz"))
    for vi, v in enumerate(videos):
        P = Pistas(v, colores, verdes)
        t = tiempos(v)
        vistos = set()
        n0 = len(X)
        for k, img in imagenes(v, a.cada_s):
            if k in vistos or img is None or k >= len(t) or excluido(v, t[k]):
                continue
            vistos.add(k)
            C = P.cajas(k)
            g = C[:, 1].astype(int)
            h = C[:, 5] - C[:, 3]
            # la caja tiene que ser del equipo de la identidad (columna 7: equipo por el color de esa caja); quita
            # los trozos de pista que en realidad son de otro jugador
            eq_caja = P.nm[np.where(C[:, 7] >= 0, C[:, 7], 2).astype(int)]
            sel = [i for i in range(len(C)) if P.ok[g[i]] and P.num[g[i]] >= 0 and P.equipo[g[i]] in EQUIPOS
                   and h[i] >= a.min_h and eq_caja[i] == P.equipo[g[i]]]
            if not sel:
                continue
            for i, c in zip(sel, crops_img(img, C[sel, 2:6])):
                key = (P.equipo[g[i]], int(P.num[g[i]]))
                X.append(c)
                ident.append(claves.setdefault(key, len(claves)))
                equipo.append(EQUIPOS.index(key[0]))
                vid.append(vi)
                tt.append(float(t[k]))
                kk.append(k)
                alto.append(float(h[i]))
        print(f"{v:22s} {len(X) - n0:6d} recortes", flush=True)
    # fuera las identidades con muy pocos recortes
    cnt = Counter(ident)
    keep = [j for j in range(len(ident)) if cnt[ident[j]] >= a.min_rec]
    remap = {i: n for n, i in enumerate(sorted({ident[j] for j in keep}))}
    inv = {v: k for k, v in claves.items()}
    claves = {inv[i]: remap[i] for i in remap}
    X, equipo, vid, tt, kk, alto = ([L[j] for j in keep] for L in (X, equipo, vid, tt, kk, alto))
    ident = [remap[ident[j]] for j in keep]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nombres = [f"{e}#{n}" for (e, n), _ in sorted(claves.items(), key=lambda x: x[1])]
    np.savez_compressed(out, crops=np.stack(X), ident=np.array(ident), equipo=np.array(equipo), video=np.array(vid),
                        t=np.array(tt), frame=np.array(kk), alto=np.array(alto), nombres=np.array(nombres),
                        videos=np.array(videos))
    cnt = Counter(ident)
    por_vid = {nombres[i]: len({vid[j] for j in range(len(ident)) if ident[j] == i}) for i in cnt}
    print(f"{len(X)} recortes, {len(claves)} identidades; recortes por identidad (mediana) "
          f"{int(np.median(list(cnt.values())))}; en ≥ 2 vídeos: {sum(v >= 2 for v in por_vid.values())}", flush=True)
    for i, n in sorted(cnt.items(), key=lambda x: -x[1]):
        print(f"  {nombres[i]:12s} {n:5d} recortes en {por_vid[nombres[i]]} vídeos", flush=True)
    # hoja de revisión: una fila por identidad, 12 recortes repartidos en el tiempo
    filas = []
    ident = np.array(ident)
    for i in sorted(cnt, key=lambda x: nombres[x]):
        r = np.flatnonzero(ident == i)
        r = r[np.argsort(np.array(tt)[r] + 1e5 * np.array(vid)[r])]
        pick = r[np.linspace(0, len(r) - 1, min(12, len(r))).astype(int)]
        fila = np.zeros((128, 64 * 13, 3), np.uint8)
        cv2.putText(fila, nombres[i].replace("naranja", "NAR").replace("negro", "NEG"), (2, 70), 0, 0.45,
                    (255, 255, 255), 1)
        for j, p in enumerate(pick):
            fila[:, 64 * (j + 1):64 * (j + 2)] = X[p]
        filas.append(fila)
    cv2.imwrite(a.hoja, np.vstack(filas), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
