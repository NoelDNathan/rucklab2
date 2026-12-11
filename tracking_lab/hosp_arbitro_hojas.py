"""Hojas para revisar a ojo el árbitro de `hosp_arbitro2` (sin GT).

- `fotos`: los frames enteros guardados cada 300 (`tanda8/fotos`), reducidos, con la caja elegida como árbitro en
  rojo (o «sin árbitro» en el título). Sirve para las dos preguntas: ¿la caja roja es el árbitro? (precisión) y, en
  las fotos sin caja, ¿se ve al árbitro? (cobertura).
- `recortes`: miniaturas de cajas elegidas (de `hosp_color_cajas`, solo frames múltiplos de 5 con algo de verde).

    python -m tracking_lab.hosp_arbitro_hojas fotos --arbitro outputs/arbitro/v2 --n 48 --out outputs/arbitro/hojas
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def fotos(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.semilla)
    items = []
    for f in sorted(Path(a.fotos).glob("*.jpg")):
        v, k = f.stem.rsplit("_", 1)
        if a.videos and v not in a.videos:
            continue
        p = Path(a.arbitro) / f"{v}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        i = np.searchsorted(z["frame"], int(k))
        if i >= len(z["frame"]) or z["frame"][i] != int(k):
            continue
        items.append((f, v, int(k), z["caja"][i], int(z["pista"][i])))
    rng.shuffle(items)
    items = items[:a.n]
    tiles = []
    for f, v, k, caja, pista in items:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        if np.isfinite(caja).all():
            x1, y1, x2, y2 = caja.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)   # sin margen: la caja tal cual
            txt = f"{len(tiles) + 1}   ARBITRO MARCADO   ({v[:14]} f{k})"
        else:
            txt = f"{len(tiles) + 1}   SIN ARBITRO   ({v[:14]} f{k})"
        zoom = None
        if np.isfinite(caja).all():                     # ampliación de la caja elegida (3× su alto alrededor)
            cx, cy, hh = (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 30)
            a0, b0 = int(max(0, cy - 1.5 * hh)), int(min(h, cy + 1.5 * hh))
            c0, d0 = int(max(0, cx - 1.2 * hh)), int(min(w, cx + 1.2 * hh))
            zoom = cv2.resize(img[a0:b0, c0:d0], (240, 300))
        s = 800 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        lienzo = np.zeros((450, 800, 3), np.uint8)
        hh0, ww0 = min(450, img.shape[0]), min(800, img.shape[1])
        lienzo[:hh0, :ww0] = img[:hh0, :ww0]
        if zoom is not None:
            lienzo[34:334, 800 - 244:800 - 4] = zoom
        cv2.rectangle(lienzo, (0, 0), (800, 32), (0, 0, 0), -1)
        cv2.putText(lienzo, txt, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        tiles.append(lienzo)
    for h in range(0, len(tiles), 4):
        grupo = tiles[h:h + 4]
        while len(grupo) < 4:
            grupo.append(np.zeros_like(tiles[0]))
        hoja = np.vstack([np.hstack(grupo[i:i + 2]) for i in range(0, 4, 2)])
        cv2.imwrite(str(out / f"fotos_{h // 4:02d}.jpg"), hoja, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (out / "indice.json").write_text(json.dumps([{"n": i + 1, "video": v, "frame": k} for i, (_, v, k, _, _)
                                                 in enumerate(items)], ensure_ascii=False, indent=1))
    print(len(tiles), "fotos;", sum(np.isfinite(x[3]).all() for x in items), "con árbitro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["fotos"])
    ap.add_argument("--arbitro", default="outputs/arbitro/v2")
    ap.add_argument("--fotos", default="outputs/tanda8/fotos")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--out", default="outputs/arbitro/hojas")
    a = ap.parse_args()
    fotos(a)


if __name__ == "__main__":
    main()
