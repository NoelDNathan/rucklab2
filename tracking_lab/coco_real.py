"""Conjuntos COCO para RF-DETR a partir del GT real (MOT) de un partido: jugador (1) y árbitro (2).

    python -m tracking_lab.coco_real --frames outputs/real/prueba1-80s/frames --gt outputs/real/prueba1-80s/gt/gt/gt.txt \
        --out outputs/tanda7/datos/prueba1
    python -m tracking_lab.coco_real --frames outputs/real/gotics-corte/frames30 --paso-frames 10 \
        --gt outputs/real/gotics/entreno/gt.txt --ignorar outputs/real/gotics/entreno/ignorar.txt \
        --out outputs/tanda7/datos/gotics

- **Validación = el último 20 % del clip en el tiempo**, no frames al azar: frames seguidos son casi iguales y la
  validación vería el entrenamiento. Con ella se elige el punto de parada y el umbral del detector; el partido con el
  que se mide nunca entra aquí.
- Las cajas dudosas (`--ignorar`, p. ej. las interpoladas de CVAT) se tapan con la imagen desenfocada: si no, una
  persona sin caja le enseña al detector que es fondo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def leer_mot(path):
    if not path or not Path(path).exists() or Path(path).stat().st_size == 0:
        return np.zeros((0, 9))
    return np.loadtxt(path, delimiter=",", ndmin=2)


def tapar(img, cajas, borde=4):
    """Rellena las cajas con la misma imagen muy desenfocada (sin bordes duros que el detector pueda aprender)."""
    if not len(cajas):
        return img
    fondo = cv2.GaussianBlur(img, (0, 0), 25)
    h, w = img.shape[:2]
    out = img.copy()
    for x, y, bw, bh in cajas:
        x1, y1 = max(int(x) - borde, 0), max(int(y) - borde, 0)
        x2, y2 = min(int(x + bw) + borde, w), min(int(y + bh) + borde, h)
        out[y1:y2, x1:x2] = fondo[y1:y2, x1:x2]
    return out


def construir(frames, gt, out, ignorar=None, paso_frames=1, frac_val=0.2, prefijo="", calidad=95):
    """frames: carpeta con las imágenes; la fila MOT con frame k (desde 1) es la imagen (k-1)·paso_frames."""
    frames, out = Path(frames), Path(out)
    G, I = leer_mot(gt), leer_mot(ignorar)
    ks = sorted({int(k) for k in G[:, 0]})
    corte = ks[int(round(len(ks) * (1 - frac_val)))]
    stats = {}
    for parte, sel in (("train", [k for k in ks if k < corte]), ("valid", [k for k in ks if k >= corte])):
        dst = out / parte
        dst.mkdir(parents=True, exist_ok=True)
        images, anns, n_tapadas = [], [], 0
        for k in sel:
            src = frames / f"{(k - 1) * paso_frames:06d}.jpg"
            img = cv2.imread(str(src))
            ig = I[I[:, 0] == k][:, 2:6] if len(I) else []
            n_tapadas += len(ig)
            img = tapar(img, ig)
            h, w = img.shape[:2]
            fn = f"{prefijo}{k:06d}.jpg"
            cv2.imwrite(str(dst / fn), img, [cv2.IMWRITE_JPEG_QUALITY, calidad])
            iid = len(images)
            images.append({"id": iid, "file_name": fn, "width": w, "height": h})
            for r in G[G[:, 0] == k]:
                x, y, bw, bh = (float(v) for v in r[2:6])
                x1, y1, x2, y2 = max(x, 0.0), max(y, 0.0), min(x + bw, float(w)), min(y + bh, float(h))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                anns.append({"id": len(anns), "image_id": iid, "category_id": int(r[7]),
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
        coco = {"images": images, "annotations": anns, "categories": CATEGORIAS}
        (dst / "_annotations.coco.json").write_text(json.dumps(coco))
        stats[parte] = {"imagenes": len(images), "cajas": len(anns), "tapadas": n_tapadas,
                        "frames_gt": [sel[0], sel[-1]] if sel else []}
    test = out / "test"
    if not test.exists():
        test.symlink_to("valid")
    (out / "conjunto.json").write_text(json.dumps(stats, indent=1))
    return stats


CATEGORIAS = [{"id": 1, "name": "player", "supercategory": "person"},
              {"id": 2, "name": "referee", "supercategory": "person"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--ignorar", default=None)
    ap.add_argument("--paso-frames", type=int, default=1)
    ap.add_argument("--frac-val", type=float, default=0.2)
    ap.add_argument("--prefijo", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(construir(a.frames, a.gt, a.out, a.ignorar, a.paso_frames, a.frac_val, a.prefijo), indent=1))


if __name__ == "__main__":
    main()
