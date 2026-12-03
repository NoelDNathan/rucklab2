"""Filtro de personas fuera del terreno de juego, automático y sin entrenar (no necesita calibrar la cámara).

    python -m tracking_lab.campo outputs/real/prueba1-80s --dets dets_coco.npy   # → dets_coco_campo.npy

1. **Césped:** la componente verde mayor de la imagen (descarta público tras la valla, gradas, edificios).
2. **Líneas límite:** segmentos blancos largos y rectos (Hough) cerca del césped, sin las cajas de las
   personas, que tienen todas las demás líneas pintadas a un mismo lado (la banda, la línea de balón
   muerto). Se juntan los segmentos de ±0,5 s porque las líneas lejanas salen a ratos.
3. Se descartan las detecciones con los pies fuera del césped o al otro lado de una línea límite a más de
   media altura de caja (≈ 1 m).

Todos los umbrales están fijados a priori (no se ajustan con el etiquetado real: solo sirve para medir).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

WORK_W = 640                 # anchura de trabajo (px)
MIN_SEG = 0.12               # longitud mínima de un segmento de línea (fracción de la anchura)
MARGIN_H = 0.5               # margen fuera de una línea límite, en alturas de caja (≈ 1 m)
MIN_BOUND = 0.15             # longitud mínima de una línea límite candidata (fracción de la anchura)


def grass_mask(img_small):
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
    g = ((hsv[..., 0] > 30) & (hsv[..., 0] < 95) & (hsv[..., 1] > 25) & (hsv[..., 2] > 15)).astype(np.uint8)   # sombras incluidas
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g, 4)
    if n <= 1:
        return np.zeros(g.shape, bool)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    # rellenar los huecos (jugadores, líneas): cierre grande y relleno de agujeros
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out > 0


def line_segments(img_small, grass, boxes_small):
    """Segmentos de líneas blancas pintadas: (n, 4) x1 y1 x2 y2 en la imagen pequeña."""
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    white = (tophat > 25) & (hsv[..., 1] < 90)
    inner = cv2.dilate(grass.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0   # la banda está en el borde
    white &= inner
    for x1, y1, x2, y2 in boxes_small:
        white[max(int(y1) - 2, 0):int(y2) + 3, max(int(x1) - 2, 0):int(x2) + 3] = False
    W = img_small.shape[1]
    segs = cv2.HoughLinesP(white.astype(np.uint8) * 255, 1, np.pi / 360, threshold=40,
                           minLineLength=int(MIN_SEG * W), maxLineGap=12)
    return np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float32)


def boundary_lines(segs, min_len, min_others=3, frac=0.9):
    """Rectas límite: segmentos largos con (casi) todas las demás líneas a un lado. Devuelve (a, b, c, lado)
    con a·x + b·y + c = 0 normalizada y `lado` = signo del interior del campo."""
    out = []
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    mids = (segs[:, :2] + segs[:, 2:]) / 2
    for k in np.nonzero(L >= min_len)[0]:
        x1, y1, x2, y2 = segs[k]
        a, b = y2 - y1, x1 - x2
        n = np.hypot(a, b)
        a, b = a / n, b / n
        c = -(a * x1 + b * y1)
        d = mids @ np.array([a, b]) + c
        # las demás líneas: fuera del propio segmento y no colineales (a más de 6 px de la recta)
        other = (np.arange(len(segs)) != k) & (np.abs(d) > 6)
        if other.sum() < min_others:
            continue
        pos = (d[other] > 0).mean()
        if pos >= frac or pos <= 1 - frac:
            out.append((a, b, c, 1.0 if pos >= 0.5 else -1.0))
    return out


def field_limits(frames, dets, window=5):
    """Por frame: rectas límite (en px de la imagen completa) y máscara de césped (pequeña)."""
    raw, grass_all = [], []
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    scale = None
    for f, p in enumerate(frames):
        img = cv2.imread(str(p))
        scale = WORK_W / img.shape[1]
        small = cv2.resize(img, (WORK_W, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        g = grass_mask(small)
        bx = dets[by_f.get(f, []), 1:5] * scale
        raw.append(line_segments(small, g, bx) / scale)
        grass_all.append(g)
    W = frames and cv2.imread(str(frames[0])).shape[1]
    limits = []
    for f in range(len(frames)):
        # segmentos del frame más los de los vecinos (la cámara apenas se mueve en ±0,5 s)
        segs = np.concatenate([raw[g] for g in range(max(0, f - window), min(len(raw), f + window + 1))])
        limits.append(boundary_lines(raw[f], MIN_BOUND * W) if len(raw[f]) else [])
        if len(segs):
            limits[-1] = boundary_lines(np.concatenate([raw[f], segs]), MIN_BOUND * W)
    return limits, grass_all, scale, raw


def filter_dets(frames, dets):
    limits, grass, scale, raw = field_limits(frames, dets)
    keep = np.ones(len(dets), bool)
    why = np.zeros(len(dets), int)                       # 0 dentro, 1 fuera del césped, 2 fuera de una línea límite
    for n, r in enumerate(dets):
        f = int(r[0])
        x1, y1, x2, y2 = r[1:5]
        fx, fy = float((x1 + x2) / 2), float(y2)
        g = grass[f]
        gx, gy = int(np.clip(fx * scale, 0, g.shape[1] - 1)), int(np.clip(fy * scale, 0, g.shape[0] - 1))
        if not g[max(gy - 3, 0):gy + 4, max(gx - 3, 0):gx + 4].any():
            keep[n], why[n] = False, 1
            continue
        for a, b, c, side in limits[f]:
            if side * (a * fx + b * fy + c) < -MARGIN_H * (y2 - y1):
                keep[n], why[n] = False, 2
                break
    return keep, limits, raw, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--dets", default="dets_coco.npy")
    ap.add_argument("--debug", type=int, nargs="*", default=[], help="frames de los que guardar una imagen")
    a = ap.parse_args()
    rd = Path(a.clip)
    frames = sorted((rd / "frames").glob("*.jpg"))
    dets = np.load(rd / a.dets)
    keep, limits, raw, why = filter_dets(frames, dets)
    out = rd / a.dets.replace(".npy", "_campo.npy")
    np.save(out, dets[keep])
    print(f"{a.dets}: {len(dets)} → {keep.sum()} detecciones ({100 * (1 - keep.mean()):.1f} % fuera); "
          f"fuera del césped {(why == 1).sum()}, fuera de una línea límite {(why == 2).sum()}; "
          f"frames con línea límite: {sum(bool(l) for l in limits)} de {len(limits)}")
    for f in a.debug:
        img = cv2.imread(str(frames[f]))
        for s in raw[f]:
            cv2.line(img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (255, 0, 255), 2)
        for a_, b_, c_, side in limits[f]:                  # recta límite en amarillo
            W_ = img.shape[1]
            if abs(b_) > 1e-6:
                p0 = (0, int(-c_ / b_)); p1 = (W_, int(-(c_ + a_ * W_) / b_))
            else:
                p0 = (int(-c_ / a_), 0); p1 = (int(-c_ / a_), img.shape[0])
            cv2.line(img, p0, p1, (0, 255, 255), 2)
        m = dets[:, 0] == f
        for r, k in zip(dets[m], keep[m]):
            cv2.rectangle(img, (int(r[1]), int(r[2])), (int(r[3]), int(r[4])), (0, 200, 0) if k else (0, 0, 255), 2)
        cv2.imwrite(str(rd / f"campo_debug_{f:03d}.jpg"), img)


if __name__ == "__main__":
    main()
