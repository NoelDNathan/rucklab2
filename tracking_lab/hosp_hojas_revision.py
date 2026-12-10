"""Hojas de recortes de torso para revisar a ojo lecturas dudosas del dorsal en Hospitalet (sin GT).

Cada caso es (equipo, número): equipo «N» (naranja), «O» (rayas oscuras) o «?» (caja sin equipo). Se toman lecturas
seguras y limpias (`hosp_dorsal_unir.limpias`), repartidas entre pistas (como mucho `por_pista` por pista), y se pegan
en una hoja con el vídeo, la pista y el frame. El equipo naranja de cada vídeo es el de mayor R − B medio de sus pistas.

    python -m tracking_lab.hosp_hojas_revision --casos O:19 O:18 O:16 N:11 O:11 ?:13 ?:14 \
        --out outputs/ident/revision_dorsales
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np

from . import hosp_dorsal_unir as H


def naranja(C, color):
    rb: dict = {0: [], 1: []}
    g = C[:, 1].astype(int)
    for pid, (c, n) in color.items():
        e = H.equipo_cajas(C[g == int(pid), 7])
        if e in rb:
            rb[e] += [c] * int(n)
    return int(np.mean(rb[1] or [0]) > np.mean(rb[0] or [0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--dorsales", default="outputs/tanda8/dorsal_vlm")
    ap.add_argument("--casos", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--por-pista", type=int, default=2)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    H.UMBRAL.update(pl=0.98, conf=0.98)
    casos = [(c.split(":")[0], int(c.split(":")[1])) for c in a.casos]
    color = json.loads((Path(a.t8) / "color_pistas.json").read_text())
    cand: dict = {c: [] for c in casos}
    for p in sorted((Path(a.t8) / "pistas").glob("*.npz")):
        v = p.stem
        z = np.load(p)
        C = z["cajas"]
        D = np.load(Path(a.dorsales) / f"{v}.npy")
        ok = H.limpias(C, D, H.PorFrame(C))
        trozos = json.loads(str(z["trozos"]))
        key = C[:, 1].astype(np.int64) * 10_000_000 + C[:, 0].astype(np.int64)
        o = np.argsort(key)
        kr = D[:, 0].astype(np.int64) * 10_000_000 + D[:, 1].astype(np.int64)
        fila = o[np.minimum(np.searchsorted(key[o], kr), len(o) - 1)]
        nar = naranja(C, color.get(v, {}))
        for i in np.flatnonzero(ok):
            e = int(C[fila[i], 7])
            t = "?" if e < 0 else ("N" if e == nar else "O")
            c = (t, int(D[i, 2]))
            if c in cand:
                r = C[fila[i]]
                cand[c].append((v, int(D[i, 0]), int(D[i, 1]), trozos[str(int(r[9]))], int(r[8]), float(D[i, 4])))
    rng = np.random.default_rng(a.semilla)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    resumen = {}
    for (t, num), lst in cand.items():
        rng.shuffle(lst)
        cuenta: dict = {}
        sel = []
        for x in lst:
            k = (x[0], x[1])
            if cuenta.get(k, 0) < a.por_pista:
                cuenta[k] = cuenta.get(k, 0) + 1
                sel.append(x)
            if len(sel) == a.n:
                break
        tiles = []
        for v, g, fr, trozo, f, conf in sel:
            with tarfile.open(Path(a.t8) / "torsos" / f"{trozo}.tar") as tf:
                nm = next((m for m in tf.getnames() if m.endswith(f"_{f}.jpg")), None)
                img = cv2.imdecode(np.frombuffer(tf.extractfile(nm).read(), np.uint8), 1) if nm else None
            if img is None:
                continue
            img = cv2.resize(img, (160, 160))
            cv2.rectangle(img, (0, 140), (160, 160), (0, 0, 0), -1)
            cv2.putText(img, f"{v[:4]} p{g} f{fr}", (2, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            tiles.append(img)
        while len(tiles) % 6:
            tiles.append(np.zeros((160, 160, 3), np.uint8))
        hoja = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        nombre = f"{ {'N': 'naranja', 'O': 'oscuro', '?': 'sinequipo'}[t] }_{num}.jpg".replace(" ", "")
        cv2.imwrite(str(out / nombre), hoja, [cv2.IMWRITE_JPEG_QUALITY, 88])
        resumen[nombre] = {"lecturas": len(lst), "pistas": len({(x[0], x[1]) for x in lst}),
                           "muestra": [list(x[:3]) for x in sel]}
        print(nombre, resumen[nombre]["lecturas"], "lecturas,", resumen[nombre]["pistas"], "pistas", flush=True)
    (out / "resumen.json").write_text(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
