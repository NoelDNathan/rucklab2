"""Distancia de color entre vídeo real y render, sin etiquetas: césped, contraste y jugadores.

    python scripts/realismo_color.py real:outputs/real/prueba1-80s/clip.mp4 sim:outputs/prueba_bedlam/renders

Para cada fuente (vídeo o carpeta de renders con `frames_movil/`) mide en Lab (CIE, L 0–100):
- césped: mediana de L, a, b y croma de los píxeles verdes de la mitad de abajo, y su textura (desviación de L en
  ventanas de 9 px);
- imagen: percentiles 5/50/95 de L (contraste) y croma medio;
- líneas pintadas: % del campo, y cuánto más claras (dL) o de color (dC) son que el césped de alrededor;
- jugadores (cajas de un detector COCO en el real y del render en la simulación): L p10/p90 y croma, y el contraste
  con el césped de alrededor.

Solo se usan imágenes, nunca las etiquetas del vídeo real (regla del proyecto: el GT real es solo para medir el
tracking). Sirve para ajustar el aspecto de la simulación a varios vídeos reales a la vez, no a uno.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _lab(img_bgr):
    lab = cv2.cvtColor(img_bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return lab


def frames_video(path, n=12):
    cap = cv2.VideoCapture(str(path))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, tot - 1, n + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        if ok:
            out.append(im)
    return out


def frames_renders(d: Path, sub="frames_movil"):
    out = []
    for s in sorted(d.iterdir()):
        for f in sorted((s / sub).glob("*.png")) if (s / sub).exists() else []:
            out.append((cv2.imread(str(f)), s, int(f.stem)))
    return out


def stats(img, boxes=()):
    h, w = img.shape[:2]
    if w != 1280:
        img = cv2.resize(img, (1280, int(round(h * 1280 / w))), interpolation=cv2.INTER_AREA)
        boxes = [np.asarray(b) * 1280 / w for b in boxes]
        h, w = img.shape[:2]
    lab = _lab(img)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)
    hue = np.degrees(np.arctan2(B, A)) % 360
    # césped: verde (a < 0, tono entre 100° y 220° en el plano ab) en la mitad de abajo, sin cajas
    yy = np.arange(h)[:, None] * np.ones((1, w))
    m = (yy > 0.45 * h) & (A < -3) & (hue > 100) & (hue < 220)
    pm = np.zeros((h, w), bool)
    for b in boxes:
        x0, y0, x1, y1 = [int(v) for v in b]
        pm[max(0, y0):y1, max(0, x0):x1] = True
    m &= ~pm
    mu = cv2.blur(L, (9, 9))
    tex = np.sqrt(np.maximum(cv2.blur(L * L, (9, 9)) - mu * mu, 0))
    r = {"cesped_L": float(np.median(L[m])), "cesped_a": float(np.median(A[m])), "cesped_b": float(np.median(B[m])),
         "cesped_C": float(np.median(C[m])), "cesped_tex": float(np.median(tex[m])), "cesped_frac": float(m.mean()),
         "L5": float(np.percentile(L, 5)), "L50": float(np.percentile(L, 50)), "L95": float(np.percentile(L, 95)),
         "C_media": float(C.mean())}
    # líneas pintadas: píxeles del campo mucho más claros (o con más color) que el césped de alrededor (mediana de 31 px)
    L8 = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    Lm = cv2.medianBlur(L8, 31).astype(np.float32) / 2.55
    Am = cv2.medianBlur(np.clip(A + 128, 0, 255).astype(np.uint8), 31).astype(np.float32) - 128
    Bm = cv2.medianBlur(np.clip(B + 128, 0, 255).astype(np.uint8), 31).astype(np.float32) - 128
    campo = (yy > 0.45 * h) & (Am < -3) & ((np.degrees(np.arctan2(Bm, Am)) % 360) > 100) & ~pm
    dL = L - Lm
    dC = np.hypot(A - Am, B - Bm)
    lin = campo & ((dL > 10) | (dC > 12))
    r.update({"lineas_frac": float(lin.sum() / max(campo.sum(), 1) * 100),
              "lineas_dL": float(np.median(dL[lin])) if lin.sum() > 50 else np.nan,
              "lineas_dL90": float(np.percentile(dL[lin], 90)) if lin.sum() > 50 else np.nan,
              "lineas_dC": float(np.median(dC[lin])) if lin.sum() > 50 else np.nan})
    pl = []
    for b in boxes:
        x0, y0, x1, y1 = [int(v) for v in b]
        if y1 - y0 < 30:
            continue
        x0, y0 = max(0, x0), max(0, y0)
        Lb, Cb = L[y0:y1, x0:x1], C[y0:y1, x0:x1]
        # césped de alrededor (anillo de 6 px fuera de la caja)
        X0, Y0, X1, Y1 = max(0, x0 - 6), max(0, y0 - 6), min(w, x1 + 6), min(h, y1 + 6)
        ring = m[Y0:Y1, X0:X1].copy()
        ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
        Lr = L[Y0:Y1, X0:X1][ring]
        pl.append([np.percentile(Lb, 10), np.percentile(Lb, 90), np.median(Cb),
                   np.median(Lb) - (np.median(Lr) if Lr.size > 20 else np.nan)])
    if pl:
        pl = np.nanmedian(np.array(pl, float), 0)
        r.update({"jug_L10": float(pl[0]), "jug_L90": float(pl[1]), "jug_C": float(pl[2]), "jug_vs_cesped": float(pl[3])})
    return r


def _media(rs):
    ks = sorted({k for r in rs for k in r})
    return {k: float(np.nanmedian([r.get(k, np.nan) for r in rs])) for k in ks}


def fuente(spec):
    nombre, ruta = spec.split(":", 1)
    p = Path(ruta)
    rs = []
    if p.is_dir():
        for im, s, k in frames_renders(p):
            g = np.loadtxt(s / "gt.txt", delimiter=",", ndmin=2)
            g = g[(g[:, 0] == k + 1) & (g[:, 8] > 0.6)]
            rs.append(stats(im, [(x, y, x + w, y + h) for x, y, w, h in g[:, 2:6]]))
    else:
        dets = p.parent / "dets_coco.npy"
        d = np.load(dets) if dets.exists() and p.name == "clip.mp4" else None
        cap = cv2.VideoCapture(str(p))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in np.linspace(0, tot - 1, 14)[1:-1].astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, im = cap.read()
            if not ok:
                continue
            bx = []
            if d is not None:
                dd = d[(d[:, 0] == i) & (d[:, 5] > 0.6)]
                bx = [b[1:5] for b in dd]
            else:
                bx = _detectar(im)
            rs.append(stats(im, bx))
    return nombre, _media(rs), len(rs)


_DET = None


def _detectar(im):
    """Personas con YOLO11n COCO (solo cajas, para las estadísticas de jugadores de vídeos sin detecciones)."""
    global _DET
    try:
        if _DET is None:
            from ultralytics import YOLO
            _DET = YOLO("yolo11n.pt")
        r = _DET(im[..., ::-1].copy(), classes=[0], conf=0.5, verbose=False)[0]
        return [b for b in r.boxes.xyxy.cpu().numpy()]
    except Exception:
        return []


def main():
    out = {}
    for spec in sys.argv[1:]:
        n, r, k = fuente(spec)
        out[n] = r
        print(f"{n:12s} ({k} imágenes)", flush=True)
    ks = list(next(iter(out.values())).keys())
    print(f"{'':14s}" + "".join(f"{n[:10]:>11s}" for n in out))
    for k in ks:
        print(f"{k:14s}" + "".join(f"{out[n].get(k, np.nan):11.2f}" for n in out))
    return out


if __name__ == "__main__":
    main()
