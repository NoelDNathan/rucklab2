"""¿Encuentra un modelo de pose preentrenado (COCO) a los jugadores agrupados mejor que nuestro detector?

    python -m tracking_lab.pose_preentrenado --model outputs/pose/yolo11m-pose.pt --step 5

Corre el modelo sobre 1 de cada `step` frames de los 6 clips MPFB (CPU), guarda cajas y articulaciones en
`outputs/pose/<clip>.npz` y compara la recuperación (recall) con el detector MPFB en los mismos frames, por
situación (agrupado / solo) y por visibilidad.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .oraculo_pose import load, match_dets


def run_pose(model, files, imgsz, conf):
    from ultralytics import YOLO
    y = YOLO(model)
    rows, kps = [], []
    for f, p in files:
        r = y.predict(str(p), imgsz=imgsz, conf=conf, verbose=False, device="cpu", classes=[0])[0]
        if not len(r.boxes):
            continue
        b = r.boxes.xyxy.numpy()
        c = r.boxes.conf.numpy()
        k = r.keypoints.data.numpy()                          # (n, 17, 3)
        for i in range(len(b)):
            rows.append([f, *b[i], c[i], -1, -1, -1])
            kps.append(k[i])
    return np.array(rows, np.float32).reshape(-1, 9), np.array(kps, np.float32).reshape(-1, 17, 3)


def recall(gt, present, who, frames):
    c = Counter()
    for f in frames:
        P = np.nonzero(present[f])[0]
        if not len(P):
            continue
        from .trackers.kalman import iou_matrix
        iou = iou_matrix(gt.visible[f, P], gt.visible[f, P])
        np.fill_diagonal(iou, 0)
        for p, g in zip(P, iou.max(1) > 0.1):
            v = gt.vis[f, p]
            vb = "<0,25" if v < 0.25 else ("0,25-0,5" if v < 0.5 else ("0,5-0,75" if v < 0.75 else "≥0,75"))
            for key in (("agrupado" if g else "solo",), ("vis " + vb,), ("todos",)):
                c[key + ("n",)] += 1
                c[key + ("ok",)] += int(who[f, p] >= 0)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="outputs/tanda2/clips")
    ap.add_argument("--model", default="outputs/pose/yolo11m-pose.pt")
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="docs/tracking/pose_preentrenado.json")
    a = ap.parse_args()
    tot = {"pose": Counter(), "detector MPFB": Counter()}
    prec = Counter()
    for rd in sorted(Path(a.clips).iterdir()):
        gt, sim, T, present, kp = load(rd)
        frames = list(range(0, T, a.step))
        cache = Path("outputs/pose") / f"{rd.name}_{Path(a.model).stem}_s{a.step}.npz"
        if cache.exists():
            z = np.load(cache)
            dp, kpp = z["dets"], z["kp"]
        else:
            files = sorted((rd / "frames_movil_jpg").glob("*.jpg"))
            dp, kpp = run_pose(a.model, [(f, files[f]) for f in frames], a.imgsz, a.conf)
            np.savez_compressed(cache, dets=dp, kp=kpp)
        dm = np.load(rd / "prep_mpfb.npz")["dets"]
        dm = dm[np.isin(dm[:, 0].astype(int), frames)]
        for name, d in (("pose", dp), ("detector MPFB", dm)):
            who = match_dets(gt, present, d, T)
            tot[name].update(recall(gt, present, who, frames))
            # precisión aproximada: detecciones emparejadas con algún jugador presente / detecciones
            prec[(name, "ok")] += int((who[frames] >= 0).sum())
            prec[(name, "n")] += len(d)
        print(rd.name, "pose", len(dp), "MPFB", len(dm), flush=True)
    res = {}
    for name, c in tot.items():
        keys = sorted({k[:-1] for k in c})
        res[name] = {" ".join(k): {"recall": c[k + ("ok",)] / max(1, c[k + ("n",)]), "n": c[k + ("n",)]}
                     for k in keys}
        res[name]["precision_aprox"] = prec[(name, "ok")] / max(1, prec[(name, "n")])
    for k in res["pose"]:
        if k == "precision_aprox":
            continue
        print(f"{k:16s} n {res['pose'][k]['n']:6d}  recall pose {res['pose'][k]['recall']:.2f}  "
              f"MPFB {res['detector MPFB'][k]['recall']:.2f}")
    print(f"precisión aprox.: pose {res['pose']['precision_aprox']:.2f}  MPFB {res['detector MPFB']['precision_aprox']:.2f}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
