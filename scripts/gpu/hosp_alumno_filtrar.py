"""Quita de un conjunto del alumno ya hecho (`hosp_alumno_datos.py`) las cajas de las pistas de gente pegada a la
cámara (`tracking_lab.hosp_cvat.cerca_camara`: espectadores y personal, no jugadores). Las imágenes no cambian: esas
personas pasan a ser fondo, que es lo que son. Guarda el original como `_annotations.coco.json.orig`.

    python scripts/gpu/hosp_alumno_filtrar.py --t8 outputs/tanda8 --datos outputs/tanda9/datos/hosp [--prueba]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

from tracking_lab.hosp_cvat import cerca_camara


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + ab[None, :] - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", required=True)
    ap.add_argument("--datos", required=True)
    ap.add_argument("--prueba", action="store_true", help="solo contar")
    a = ap.parse_args()
    cerca = {}
    for p in sorted((Path(a.t8) / "pistas").glob("*.npz")):
        z = np.load(p)
        C = z["cajas"]
        malas = np.flatnonzero(cerca_camara(z))
        m = np.isin(C[:, 1].astype(int), malas)
        cerca[p.stem.replace(" ", "_")] = C[m]
    for split in ("train", "valid"):
        f = Path(a.datos) / split / "_annotations.coco.json"
        J = json.loads(f.read_text())
        quitar = set()
        por_img = {}
        for an in J["annotations"]:
            por_img.setdefault(an["image_id"], []).append(an)
        for im in J["images"]:
            mt = re.match(r"hosp_(.+)_(\d+)\.jpg$", im["file_name"])
            stem, k = mt.group(1), int(mt.group(2))
            R = cerca.get(stem)
            anns = por_img.get(im["id"], [])
            if R is None or not anns:
                continue
            R = R[R[:, 0] == k]
            if not len(R):
                continue
            B = np.array([[x, y, x + w, y + h] for x, y, w, h in (an["bbox"] for an in anns)])
            M = iou(B, R[:, 2:6])
            for an, v in zip(anns, M.max(1)):
                if v > 0.5:
                    quitar.add(an["id"])
        print(f"{split}: quito {len(quitar)} de {len(J['annotations'])} cajas", flush=True)
        if not a.prueba and quitar:
            shutil.copy(f, f.with_name(f.name + ".orig"))
            J["annotations"] = [an for an in J["annotations"] if an["id"] not in quitar]
            f.write_text(json.dumps(J))


if __name__ == "__main__":
    main()
