"""Afinar RF-DETR con GT real de un partido, con renders de la simulación o con los dos mezclados. Dos clases:
jugador (1) y árbitro (2).

    python -m tracking_lab.train_mezcla --real outputs/tanda7/datos/prueba1:1 --out outputs/tanda7/m/D3
    python -m tracking_lab.train_mezcla --real outputs/tanda7/datos/prueba1:4 --renders "lote/renders/*" \
        --sim-max 3000 --out outputs/tanda7/m/D5

- `--real DIR:REP`: conjunto de `coco_real.py`; su `train/` entra REP veces (sobremuestreo: hay ~10 veces menos
  imágenes reales que sintéticas). La validación es la unión de los `valid/` reales (último 20 % del clip de cada
  partido de entrenamiento); sin datos reales, una parte de los renders.
- `--renders`: etiquetas regeneradas desde `boxes.npz` con jugadores **y árbitro** (el render ya lo pintaba, pero las
  etiquetas de las tandas 4 y 5 solo tenían jugadores: era fondo). Los jueces de línea siguen sin caja (en el GT real
  no se etiquetan: van por fuera). `--min-vis` y `--margen` como en la tanda 5 (medidos con la simulación).
- `--pesos`: punto de partida (p. ej. el de la tanda 5, de una clase; RF-DETR rehace la cabeza para dos clases).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

from .coco_real import CATEGORIAS


def sim_items(render_dirs, max_imgs, seed=0):
    items = []
    for d in sorted(Path(x) for x in render_dirs):
        if not (d / "boxes.npz").exists():
            continue
        for f in sorted((d / "frames_movil").glob("*.[pj][np]g")):
            items.append((d, f))
    random.Random(seed).shuffle(items)
    return items[:max_imgs] if max_imgs else items


def sim_a_coco(items, dst, min_vis=0.5, margen=None, arbitro=True, calidad=90):
    """Imágenes y anotaciones COCO de los renders elegidos (categoría 1 jugador, 2 árbitro)."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.enums import Kind
    from rucksim.tactical.sim import SimResult
    dst.mkdir(parents=True, exist_ok=True)
    por_dir: dict[Path, list[Path]] = {}
    for d, f in items:
        por_dir.setdefault(d, []).append(f)
    images, anns = [], []
    for d, fs in por_dir.items():
        try:
            gt, sim = BoxGT.load(d / "boxes.npz"), SimResult.load(d)
        except Exception as e:                       # secuencia incompleta (trozo de tar sin su principio)
            print("salto", d.name, e, flush=True)
            continue
        kind = np.array([a["kind"] for a in sim.agents])
        cat = np.where(kind == Kind.PLAYER, 1, np.where((kind == Kind.REFEREE) & arbitro, 2, 0))
        present = gt.present(min_vis, 40.0 * (gt.width * gt.height) / (1920 * 1080)) & (cat > 0)[None]
        for f in fs:
            k = int(f.stem)
            if k >= present.shape[0]:
                continue
            img = cv2.imread(str(f))
            if img is None:
                continue
            h, w = img.shape[:2]
            sx, sy = w / gt.width, h / gt.height
            fn = f"sim_{d.name}_{f.stem}.jpg"
            cv2.imwrite(str(dst / fn), img, [cv2.IMWRITE_JPEG_QUALITY, calidad])
            iid = len(images)
            images.append({"id": iid, "file_name": fn, "width": w, "height": h})
            for i in np.nonzero(present[k])[0]:
                x1, y1, x2, y2 = gt.visible[k, i]
                x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
                if margen:
                    x1, y1, x2, y2 = x1 - margen[0], y1 - margen[1], x2 + margen[2], y2 + margen[3]
                x1, y1, x2, y2 = max(x1, 0.0), max(y1, 0.0), min(x2, float(w)), min(y2, float(h))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                anns.append({"id": len(anns), "image_id": iid, "category_id": int(cat[i]),
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                             "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0})
    return images, anns


def anadir_real(src_split: Path, dst: Path, images, anns, rep=1):
    """Enlaza las imágenes de un `train/` o `valid/` real y repite sus entradas REP veces."""
    co = json.loads((src_split / "_annotations.coco.json").read_text())
    for im in co["images"]:
        link = dst / im["file_name"]
        if not link.exists():
            os.symlink((src_split / im["file_name"]).resolve(), link)
    for _ in range(rep):
        remap = {}
        for im in co["images"]:
            remap[im["id"]] = len(images)
            images.append({**im, "id": len(images)})
        for an in co["annotations"]:
            anns.append({**an, "id": len(anns), "image_id": remap[an["image_id"]]})


def construir(data, real, renders, sim_max, min_vis, margen, arbitro, seed=0, n_val_sim=300):
    data = Path(data)
    tr, va = data / "train", data / "valid"
    tr.mkdir(parents=True, exist_ok=True)
    va.mkdir(parents=True, exist_ok=True)
    ti, ta, vi, vaa = [], [], [], []
    for spec in real:
        d, rep = (spec.rsplit(":", 1) + ["1"])[:2] if ":" in spec else (spec, "1")
        anadir_real(Path(d) / "train", tr, ti, ta, int(rep))
        anadir_real(Path(d) / "valid", va, vi, vaa, 1)
    if renders:
        items = sim_items(renders, sim_max + (0 if real else n_val_sim), seed)
        if not real:                                 # sin datos reales, la validación sale de la simulación
            vitems, items = items[:n_val_sim], items[n_val_sim:]
            i2, a2 = sim_a_coco(vitems, va, min_vis, margen, arbitro)
            off_i, off_a = len(vi), len(vaa)
            vi += [{**im, "id": im["id"] + off_i} for im in i2]
            vaa += [{**an, "id": an["id"] + off_a, "image_id": an["image_id"] + off_i} for an in a2]
        i2, a2 = sim_a_coco(items, tr, min_vis, margen, arbitro)
        off_i, off_a = len(ti), len(ta)
        ti += [{**im, "id": im["id"] + off_i} for im in i2]
        ta += [{**an, "id": an["id"] + off_a, "image_id": an["image_id"] + off_i} for an in a2]
    for dst, im, an in ((tr, ti, ta), (va, vi, vaa)):
        (dst / "_annotations.coco.json").write_text(json.dumps({"images": im, "annotations": an,
                                                                "categories": CATEGORIAS}))
    test = data / "test"
    if not test.exists():
        test.symlink_to("valid")
    stats = {"train": {"imagenes": len(ti), "cajas": len(ta), "arbitro": sum(a["category_id"] == 2 for a in ta)},
             "valid": {"imagenes": len(vi), "cajas": len(vaa)}}
    (data / "conjunto.json").write_text(json.dumps(stats, indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="*", default=[], help="DIR[:REP] de coco_real.py")
    ap.add_argument("--renders", nargs="*", default=[], help="carpetas de render (admite comodines)")
    ap.add_argument("--sim-max", type=int, default=3000)
    ap.add_argument("--min-vis", type=float, default=0.5)
    ap.add_argument("--margen", type=float, nargs=4, default=[0.89, 0.9, 0.94, 1.09])
    ap.add_argument("--sin-arbitro", action="store_true")
    ap.add_argument("--pesos", default=None)
    ap.add_argument("--data", default=None, help="carpeta del conjunto (por defecto OUT/datos)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="medium")
    ap.add_argument("--resolucion", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--solo-datos", action="store_true")
    a = ap.parse_args()
    renders = [d for pat in a.renders for d in glob.glob(pat)]
    data = Path(a.data or Path(a.out) / "datos")
    stats = construir(data, a.real, renders, a.sim_max, a.min_vis, a.margen, not a.sin_arbitro)
    print("conjunto:", stats, flush=True)
    if a.solo_datos:
        return
    import rfdetr
    cls = {"small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium, "base": rfdetr.RFDETRBase}[a.size]
    model = cls(resolution=a.resolucion, **({"pretrain_weights": a.pesos} if a.pesos else {}))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.train(dataset_dir=str(data), epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.accum, lr=a.lr,
                output_dir=a.out)
    (Path(a.out) / "conjunto.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
