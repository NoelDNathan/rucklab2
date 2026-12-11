"""Manchas verdes con forma de torso en **cada frame** de Hospitalet: candidatos a árbitro que el detector no vio.

Motivo (revisión a ojo, 2026-12-11): en muchos frames el árbitro (camiseta verde con aros blancos) se ve, pero el
detector no le pone caja (queda entre dos jugadores y la supresión de solapes se lo come). Buscar el color solo dentro
de las cajas no puede encontrarlo.

Por frame: máscara de verde saturado (H 33–90; de noche, con los focos, el verde baja a H 35–40, S ≥ 60, V ≥ 60 en OpenCV), solo en la franja vertical donde hay
jugadores (cajas con conf ≥ 0,3 ± 20 px), apertura 3×3 y componentes conexas. Se queda con las que tienen tamaño de
torso para la altura de los jugadores cercanos (alto entre 0,12 y 0,6 de esa altura, ancho entre 0,1 y 0,5, más alta
que ancha × 0,8, densa ≥ 30 %): así caen las franjas de césped verde de la valla. Cada mancha da una caja de persona
estimada (el torso empieza al 15 % del alto) y su fracción de blanco alrededor (aros).

Salida `out/manchas/<trozo>.npz`: `m` = [frame, x1, y1, x2, y2, alto_ref, area_frac, blanco_frac, w, h, oscuro_debajo] (float32).
Mismos trozos y `EXCLUIR` que `hosp_pasada.py`. Solo CPU.

    python scripts/gpu/hosp_manchas_verdes.py --videos v/*.mp4 --ligeros outputs/tanda8/ligeros \
        --indices outputs/tanda8/indices --out outputs/arbitro/color --procesos 4
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosp_pasada as hp


def manchas(img, cajas, h_max=90, s_min=60, h_min=33):
    import cv2
    if not len(cajas):
        return []
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= h_min) & (h <= h_max) & (s >= s_min) & (v >= 60)).astype(np.uint8)
    y0 = max(int(cajas[:, 1].min()) - 20, 0)
    y1 = int(cajas[:, 3].max()) + 20
    m[:y0] = 0
    m[y1:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    alto = cajas[:, 3] - cajas[:, 1]
    blanco = ((s < 45) & (v >= 150))
    out = []
    W = img.shape[1]
    for k in range(1, n):
        x, y, w, hh, a = st[k]
        d = np.abs(cajas[:, 3] - (y + 2.2 * hh))
        H = float(np.median(alto[np.argsort(d)[:5]]))
        if not (0.12 * H <= hh <= 0.6 * H and 0.1 * H <= w <= 0.5 * H and hh >= 0.8 * w and a >= 0.3 * w * hh):
            continue
        cx = x + w / 2
        top = y - 0.15 * H
        bl = blanco[y:y + hh, max(x - w // 4, 0):x + w + w // 4].mean()
        # pantalón: franja bajo la mancha (0,1H) oscura en el árbitro; los protectores de poste son de color
        yb = min(y + hh + int(0.1 * H) + 1, img.shape[0])
        pant = v[y + hh:yb, x:x + w]
        osc = float((pant < 70).mean()) if pant.size else 0.0
        out.append((max(cx - 0.2 * H, 0), top, min(cx + 0.2 * H, W), top + H, H, a / (w * hh), bl, w, hh, osc))
    return out


def trozo(args):
    tz, pts, tb, lig, out, h_max, s_min = args
    import queue
    import threading
    nombre = f"{tz['stem']}__{tz['f0']:06d}"
    dst = out / "manchas" / f"{nombre}.npz"
    if dst.exists():
        return nombre, 0, 0.0
    t0 = time.time()
    det = np.load(lig / f"{nombre}.npz", allow_pickle=True)["det"]
    det = det[det[:, 5] >= 0.3]
    fr = det[:, 0].astype(int)
    q: queue.Queue = queue.Queue(maxsize=32)
    th = threading.Thread(target=hp.decodificar, args=(tz, pts, tb, q), daemon=True)
    th.start()
    filas, n = [], 0
    while True:
        x = q.get()
        if x is None:
            break
        k, _, img = x
        if k >= tz["f1x"]:
            continue
        n += 1
        for c in manchas(img, det[fr == k, 1:5], h_max, s_min):
            filas.append((k, *c))
    th.join()
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, m=np.array(filas, np.float32).reshape(-1, 11))
    return nombre, n, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--ligeros", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--indices", required=True)
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--trozo", type=int, default=1800)
    ap.add_argument("--solape", type=int, default=60)
    ap.add_argument("--h-max", type=int, default=90, help="tono máximo (OpenCV); de noche el verde tira a turquesa")
    ap.add_argument("--s-min", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "indices").mkdir(parents=True, exist_ok=True)
    for f in Path(a.indices).glob("*.npz"):
        d = out / "indices" / f.name
        if not d.exists():
            d.write_bytes(f.read_bytes())
    tzs = hp.plan(a.videos, out, a.trozo, a.solape)
    lig = Path(a.ligeros)
    tareas = []
    for tz in tzs:
        if (lig / f"{tz['stem']}__{tz['f0']:06d}.npz").exists():
            z = np.load(out / "indices" / f"{tz['stem']}.npz")
            tareas.append((tz, z["pts"], float(z["tb"]), lig, out, a.h_max, a.s_min))
    print(f"{len(tareas)} trozos", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procesos) as p:
        for k, (nb, n, s) in enumerate(p.imap_unordered(trozo, tareas)):
            print(f"{k + 1}/{len(tareas)} {nb}: {n} frames en {s:.0f} s ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("FIN", flush=True)


if __name__ == "__main__":
    main()
