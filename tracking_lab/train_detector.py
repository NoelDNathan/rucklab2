"""Afinado de un detector YOLO (clase única `jugador`, caja de la parte visible) con renders sintéticos.

    python -m tracking_lab.train_detector --renders outputs/det_v1/renders --val outputs/render/partido_s0_f840 \
        --model yolo11n.pt --epochs 15 --imgsz 640 --out outputs/det_train

Construye el dataset con enlaces simbólicos (frames_movil + labels_yolo), entrena en CPU y evalúa
recall por visibilidad y precisión sobre el clip de validación (otra semilla, otras equipaciones).
Tus imágenes reales de CVAT se pueden añadir a la lista de entrenamiento con --extra (carpetas
images/ y labels/ en formato YOLO).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def build_dataset(render_dirs, val_dir, out: Path, val_every=5, extra=()):
    from rucksim.boxsim.render import BoxGT
    from rucksim.export.schema import LabelSchema
    from rucksim.export.writers import write_yolo_labels
    from rucksim.tactical.sim import SimResult
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    n_train = 0
    for rd in render_dirs:
        rd = Path(rd)
        if not (rd / "labels_yolo").exists():
            continue
        for img in sorted((rd / "frames_movil").glob("*.png")):
            name = f"{rd.name}_{img.stem}"
            dst = out / "images" / "train" / f"{name}.png"
            if not dst.exists():
                os.symlink(img.resolve(), dst)
            lab = rd / "labels_yolo" / f"{img.stem}.txt"
            (out / "labels" / "train" / f"{name}.txt").write_text(lab.read_text() if lab.exists() else "")
            n_train += 1
    for ed in extra:
        ed = Path(ed)
        for img in sorted((ed / "images").glob("*")):
            dst = out / "images" / "train" / f"real_{img.name}"
            if not dst.exists():
                os.symlink(img.resolve(), dst)
            lab = ed / "labels" / f"{img.stem}.txt"
            (out / "labels" / "train" / f"real_{img.stem}.txt").write_text(lab.read_text() if lab.exists() else "")
            n_train += 1
    vd = Path(val_dir)
    if not (vd / "labels_yolo").exists():
        gt = BoxGT.load(vd / "boxes.npz")
        sim = SimResult.load(vd)
        write_yolo_labels(vd / "labels_yolo", sim, gt, LabelSchema(min_area=40.0 * gt.width * gt.height / (1920 * 1080)))
    n_val = 0
    for img in sorted((vd / "frames_movil").glob("*.png"))[::val_every]:
        dst = out / "images" / "val" / f"{vd.name}_{img.stem}.png"
        if not dst.exists():
            os.symlink(img.resolve(), dst)
        (out / "labels" / "val" / f"{vd.name}_{img.stem}.txt").write_text((vd / "labels_yolo" / f"{img.stem}.txt").read_text())
        n_val += 1
    yaml_p = out / "data.yaml"
    yaml_p.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: jugador\n")
    return yaml_p, n_train, n_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="outputs/det_train")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--freeze", type=int, default=0, help="capas iniciales congeladas (acelera en CPU)")
    a = ap.parse_args()
    out = Path(a.out)
    rds = sorted(p for p in Path(a.renders).iterdir() if (p / "render_meta.json").exists())
    yaml_p, n_tr, n_va = build_dataset(rds, a.val, out / "dataset", extra=a.extra)
    print(f"dataset: {n_tr} imágenes de entrenamiento ({len(rds)} secuencias), {n_va} de validación", flush=True)
    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=str(yaml_p), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device="cpu", workers=2,
                project=str(out.resolve()), name="run", exist_ok=True, single_cls=True, plots=False,
                patience=50, verbose=False, freeze=a.freeze or None)
    best = out / "run" / "weights" / "best.pt"
    # evaluación con nuestras métricas sobre todo el clip de validación
    from .real_detector import assign_teams_clean, detection_quality, run_yolo
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    vd = Path(a.val)
    dets = run_yolo(vd / "frames_movil", str(best), imgsz=max(a.imgsz, 960))
    dets[:, 6] = assign_teams_clean(vd / "frames_movil", dets)
    np.save(vd / "dets_afinado_frames_movil.npy", dets)
    gt = BoxGT.load(vd / "boxes.npz")
    sim = SimResult.load(vd)
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
    present[:, [x["id"] for x in sim.agents if x["kind"] != 0]] = False
    q = detection_quality(dets, gt.visible, present, gt.vis)
    q["n_train"], q["n_val"], q["modelo"] = n_tr, n_va, a.model
    print(json.dumps(q, indent=1))
    (out / "calidad_afinado.json").write_text(json.dumps(q, indent=1))


if __name__ == "__main__":
    main()
