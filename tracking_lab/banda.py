"""Línea de banda cercana por frame y filtro de personas de fuera del campo.

Portado del proyecto rucklab (rama `feat/track-video`: `src/rucklab/tracking/geometry.py`, `pitch.py`, `track.py`,
octubre de 2026), con nuestra compensación de cámara (homografías entre frames) en lugar de su afín.

    python -m tracking_lab.banda --frames outputs/real/prueba1-corte/frames30 \
        --dets outputs/real/prueba1-corte/dets30_rfdetr_bruto.npy --out outputs/real/prueba1-corte/banda.json

Una recta es (a, b, c) con a·x + b·y + c = 0 y |(a, b)| = 1: a·x + b·y + c es la distancia firmada en píxeles, positiva
del lado del campo.

1. Segmentos blancos sobre el césped: contraste local (top-hat) del brillo, poca saturación, junto a césped y sin
   personas encima (camisetas blancas); Hough probabilístico; el segmento debe ir sobre césped.
2. Candidata a banda cercana (cámara en la banda del banquillo): larga (≥ ¼ del ancho), diagonal (15–70°) y llega al
   borde inferior. La banda lejana la resuelve el césped: detrás no hay.
3. El campo es el lado del centro de la imagen hacia el horizonte. Se elige la candidata más larga con ≥ 3 personas
   fiables dentro y ≥ 1 fuera (a más de 0,3 alturas de cuerpo).
4. Si un frame no tiene banda, se arrastra la del anterior con el movimiento de la cámara durante 3 s como mucho.

Todos los números son los de octubre (fijados en su día sin el etiquetado actual) o del propio método.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

WORK_WIDTH = 640


def green_mask(small_bgr):
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h > 28) & (h < 95) & (s > 35) & (v > 25)


def grass_below(green, box, scale):
    """Fracción de césped en una franja bajo los pies (1 si los pies están en el borde inferior)."""
    x0, y0, x1, y1 = (v * scale for v in box)
    h, w = y1 - y0, x1 - x0
    ya, yb = int(y1), int(min(green.shape[0], y1 + max(3.0, 0.12 * h)))
    xa, xb = int(max(0.0, x0 - 0.3 * w)), int(min(green.shape[1], x1 + 0.3 * w))
    if yb - ya < 2 or xb <= xa:
        return 1.0
    return float(green[ya:yb, xa:xb].mean())


def white_segments(small_bgr, green, people, scale):
    hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    tophat = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, kernel)
    white = ((tophat > 30) & (hsv[..., 1] < 90)).astype(np.uint8)
    near_green = cv2.dilate(green.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    white[~near_green] = 0
    for b in people:
        x0, y0, x1, y1 = (int(v * scale) for v in b)
        white[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 0
    segs = cv2.HoughLinesP(white, 1, np.pi / 180, 50, minLineLength=110, maxLineGap=20)
    if segs is None:
        return []
    turf = cv2.dilate(green.astype(np.uint8), np.ones((7, 7), np.uint8))
    out = []
    for x0, y0, x1, y1 in segs.reshape(-1, 4):
        xs = np.linspace(x0, x1, 30).astype(int)
        ys = np.linspace(y0, y1, 30).astype(int)
        if turf[ys, xs].mean() > 0.85:
            out.append((x0 / scale, y0 / scale, x1 / scale, y1 / scale))
    return out


def line_from_segment(seg):
    x0, y0, x1, y1 = seg
    a, b = y1 - y0, x0 - x1
    n = math.hypot(a, b)
    return np.array([a / n, b / n, -(a * x0 + b * y0) / n])


def is_candidate(seg, width, height):
    x0, y0, x1, y1 = seg
    if math.hypot(x1 - x0, y1 - y0) < 0.25 * width or y1 == y0:
        return False
    if not 15 <= math.degrees(math.atan2(abs(y1 - y0), abs(x1 - x0))) <= 70:
        return False
    x_bottom = x0 + (height - y0) * (x1 - x0) / (y1 - y0)
    return 0 <= x_bottom <= width


def orient_inside(line, width, height):
    return line if line[0] * width / 2 + line[1] * 0.3 * height + line[2] >= 0 else -line


def pick_touchline(segments, feet, width, height):
    best, best_len = None, 0.0
    for seg in segments:
        if not is_candidate(seg, width, height):
            continue
        line = orient_inside(line_from_segment(seg), width, height)
        d = [(line[0] * x + line[1] * y + line[2]) / h for x, y, h in feet]
        inside = sum(v > 0.3 for v in d)
        outside = sum(v < -0.3 for v in d)
        length = math.hypot(seg[2] - seg[0], seg[3] - seg[1])
        if inside >= 3 and outside >= 1 and length > best_len:
            best, best_len = line, length
    return best


def warp_line(line, H):
    """Recta del frame anterior llevada al actual con la homografía H (puntos p' ~ H p)."""
    out = np.linalg.inv(H).T @ line
    return out / math.hypot(out[0], out[1])


def detect_lines(frames, dets, Hs, fps, trusted_score=0.3, memory_s=3.0):
    """dets: [frame, x1, y1, x2, y2, score, ...] con las confianzas originales del detector.
    Devuelve {frame: {"line": [a, b, c], "source": "det" | "prop"}} y la fracción de césped bajo cada detección."""
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    lines, carried, age = {}, None, 0.0
    grass = np.ones(len(dets))
    for f, p in enumerate(frames):
        img = cv2.imread(str(p))
        height, width = img.shape[:2]
        scale = WORK_WIDTH / width
        small = cv2.resize(img, None, fx=scale, fy=scale)
        green = green_mask(small)
        idx = np.asarray(by_f.get(f, []), int)
        for n in idx:
            grass[n] = grass_below(green, dets[n, 1:5], scale)
        trusted = idx[dets[idx, 5] >= trusted_score] if len(idx) else idx
        boxes = dets[trusted, 1:5]
        feet = [((b[0] + b[2]) / 2, b[3], b[3] - b[1]) for b in boxes]
        found = pick_touchline(white_segments(small, green, boxes, scale), feet, width, height)
        if found is not None:
            carried, age = found, 0.0
            lines[f] = {"line": found.tolist(), "source": "det"}
        elif carried is not None and Hs[f] is not None and age < memory_s:
            carried, age = warp_line(carried, Hs[f]), age + 1 / fps
            lines[f] = {"line": carried.tolist(), "source": "prop"}
        else:
            carried = None
    return lines, grass


def filter_dets(d, lines, grass=None, margin_h=0.5, min_grass=0.35, offset=0, step=1):
    """Quita las detecciones con los pies a más de `margin_h` alturas por fuera de la banda (en los frames con banda)
    y, si se da `grass`, las que no tienen césped bajo los pies. `lines` usa la numeración `offset + step·frame`."""
    keep = np.ones(len(d), bool)
    for n, r in enumerate(d):
        L = lines.get(offset + step * int(r[0]))
        if L is not None:
            a, b, c = L["line"]
            keep[n] = a * (r[1] + r[3]) / 2 + b * r[4] + c >= -margin_h * (r[4] - r[2])
    if grass is not None:
        keep &= grass >= min_grass
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--dets", required=True, help="detecciones con las confianzas originales")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from .eval_real import image_cmc
    frames = sorted(Path(a.frames).glob("*.jpg"))
    d = np.load(a.dets)
    lines, grass = detect_lines(frames, d, image_cmc(frames), a.fps)
    Path(a.out).write_text(json.dumps({str(k): v for k, v in lines.items()}))
    np.save(Path(a.out).with_suffix(".cesped.npy"), grass)
    src = [v["source"] for v in lines.values()]
    print(f"{len(frames)} frames: banda detectada {src.count('det')}, arrastrada {src.count('prop')}, "
          f"sin banda {len(frames) - len(lines)}")


if __name__ == "__main__":
    main()
