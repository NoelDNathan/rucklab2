"""Afinar RF-DETR (Apache 2.0) con renders de la simulación.

    python -m tracking_lab.train_rfdetr --renders "outputs/tanda3/lote/renders/*" --data outputs/tanda3/coco \
        --out outputs/tanda3/rfdetr --epochs 15

Conjunto en formato COCO (el de RF-DETR: train/, valid/, test/ con `_annotations.coco.json`) a partir de cada render:
`frames_movil/` (aspecto de vídeo comprimido) y `labels_yolo/` (cajas visibles de las personas). La validación son
secuencias enteras apartadas (no frames sueltos de las mismas). Categoría única «person» con id 1, como en COCO, para
que el modelo afinado se use igual que el original (`det_rfdetr.PERSON`).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

import cv2


def relabel(d, min_vis, tmp):
    """Etiquetas YOLO regeneradas desde `boxes.npz` con otro umbral de visibilidad (fracción del cuerpo que se ve). El
    etiquetado real no marca a quien no se ve claro: en la simulación, los jugadores por debajo de `min_vis` dejan de
    ser cajas (y pasan a ser fondo para el detector)."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.export.schema import LabelSchema
    from rucksim.export.writers import write_yolo_labels
    from rucksim.tactical.sim import SimResult
    gt = BoxGT.load(d / "boxes.npz")
    schema = LabelSchema(min_vis=min_vis, min_area=40.0 * (gt.width * gt.height) / (1920 * 1080))
    write_yolo_labels(tmp, SimResult.load(d), gt, schema)
    return tmp


def build_coco(render_dirs, out, n_val=6, seed=0, quality=90, min_vis=None, margen=None):
    """margen: (izquierda, arriba, derecha, abajo) en píxeles de la imagen que se suman a cada caja. Las etiquetas
    salen del pase de índice de objeto (sin bordes suavizados) y quedan ~1 px por lado más ajustadas que lo que se ve;
    los márgenes se miden con la simulación (`cajas_convencion.py`), nunca con el GT real."""
    out = Path(out)
    dirs = sorted(Path(d) for d in render_dirs if (Path(d) / "labels_yolo").exists())
    # las dos cámaras de un mismo partido (`x` y `x_B`) van siempre al mismo lado: si no, la validación vería el mismo
    # momento que el entrenamiento desde la otra banda. n_val cuenta partidos
    grupos: dict[str, list[Path]] = {}
    for d in dirs:
        grupos.setdefault(d.name[:-2] if d.name.endswith("_B") else d.name, []).append(d)
    claves = sorted(grupos)
    random.Random(seed).shuffle(claves)
    split = {"valid": [d for c in claves[:n_val] for d in grupos[c]],
             "train": [d for c in claves[n_val:] for d in grupos[c]]}
    stats = {}
    for name, ds in split.items():
        dst = out / name
        dst.mkdir(parents=True, exist_ok=True)
        images, anns = [], []
        for d in ds:
            fdir = d / "frames_movil"
            ldir = d / "labels_yolo"
            if min_vis is not None:
                ldir = relabel(d, min_vis, out / "_labels" / d.name)
            for lab in sorted(ldir.glob("*.txt")):
                src = next((fdir / (lab.stem + e) for e in (".png", ".jpg") if (fdir / (lab.stem + e)).exists()), None)
                if src is None:
                    continue
                img = cv2.imread(str(src))
                h, w = img.shape[:2]
                fn = f"{d.name}_{lab.stem}.jpg"
                cv2.imwrite(str(dst / fn), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                iid = len(images)
                images.append({"id": iid, "file_name": fn, "width": w, "height": h})
                for line in lab.read_text().split("\n"):
                    p = line.split()
                    if len(p) != 5:
                        continue
                    cx, cy, bw, bh = (float(v) for v in p[1:])
                    x, y, ww, hh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
                    if margen:
                        x1, y1 = max(x - margen[0], 0.0), max(y - margen[1], 0.0)
                        x2, y2 = min(x + ww + margen[2], float(w)), min(y + hh + margen[3], float(h))
                        x, y, ww, hh = x1, y1, x2 - x1, y2 - y1
                    anns.append({"id": len(anns), "image_id": iid, "category_id": 1, "bbox": [x, y, ww, hh],
                                 "area": ww * hh, "iscrowd": 0})
        coco = {"images": images, "annotations": anns,
                "categories": [{"id": 1, "name": "person", "supercategory": "person"}]}
        (dst / "_annotations.coco.json").write_text(json.dumps(coco))
        stats[name] = {"secuencias": len(ds), "imagenes": len(images), "cajas": len(anns)}
    test = out / "test"
    if not test.exists():
        test.symlink_to((out / "valid").resolve())
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", nargs="+", required=True, help="carpetas de render (admite comodines)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="medium")
    ap.add_argument("--resolucion", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-val", type=int, default=6)
    ap.add_argument("--min-vis", type=float, default=None,
                    help="regenerar las etiquetas con este mínimo de fracción visible (por defecto, las del render: 0,1)")
    ap.add_argument("--margen", type=float, nargs=4, default=None, metavar=("IZQ", "ARRIBA", "DER", "ABAJO"),
                    help="píxeles que se suman a cada caja (medidos con la simulación: cajas_convencion.py)")
    a = ap.parse_args()
    dirs = [d for pat in a.renders for d in glob.glob(pat)]
    stats = build_coco(dirs, a.data, a.n_val, min_vis=a.min_vis, margen=a.margen)
    print("conjunto:", stats, flush=True)
    import rfdetr
    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[a.size]
    model = cls(resolution=a.resolucion)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.train(dataset_dir=a.data, epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.accum, lr=a.lr,
                output_dir=a.out)
    (Path(a.out) / "conjunto.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
