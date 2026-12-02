"""Detector real (YOLO preentrenado en COCO, clase persona) sobre frames renderizados.

Sirve para (1) comprobar si un detector real "se cree" el render (sim2real), (2) medir sus
errores frente al GT exacto por visibilidad y tamaño (calibra el modelo de ruido del laboratorio)
y (3) ejecutar los trackers con detecciones reales en lugar de simuladas.

    python -m tracking_lab.real_detector outputs/render/partido_s0_f840 --frames frames_movil --model yolo11n.pt

Equipo: clasificador no supervisado por color del torso (k-means sobre todas las detecciones).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .trackers.kalman import iou_matrix


def run_yolo(frames_dir: Path, model_name="yolo11n.pt", conf=0.1, imgsz=960, device=None):
    """device: "cpu", "0" (primera GPU)…; por defecto RUCKSIM_TORCH_DEVICE o cpu."""
    import os
    from ultralytics import YOLO
    device = device or os.environ.get("RUCKSIM_TORCH_DEVICE", "cpu")
    model = YOLO(model_name)
    files = (sorted(Path(frames_dir).glob("*.png")) or sorted(Path(frames_dir).glob("*.jpg"))
             or sorted(Path(str(frames_dir) + "_jpg").glob("*.jpg")))
    rows = []
    for k, fp in enumerate(files):
        r = model.predict(str(fp), classes=[0], conf=conf, imgsz=imgsz, verbose=False, device=device)[0]
        for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            rows.append([k, *b, float(s), -1, -1, -1])
    return np.array(rows, np.float32).reshape(-1, 9)


def torso_colors(frames_dir: Path, dets: np.ndarray):
    """Color medio (Lab) de la zona del torso de cada detección, ignorando píxeles de césped."""
    files = (sorted(Path(frames_dir).glob("*.png")) or sorted(Path(frames_dir).glob("*.jpg"))
             or sorted(Path(str(frames_dir) + "_jpg").glob("*.jpg")))
    feats = np.full((len(dets), 3), np.nan, np.float32)
    by_f = {}
    for n, d in enumerate(dets):
        by_f.setdefault(int(d[0]), []).append(n)
    for k, idxs in by_f.items():
        img = cv2.imread(str(files[k]))
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for n in idxs:
            x1, y1, x2, y2 = dets[n, 1:5]
            h, w = y2 - y1, x2 - x1
            ya, yb = int(y1 + 0.2 * h), int(y1 + 0.5 * h)
            xa, xb = int(x1 + 0.25 * w), int(x2 - 0.25 * w)
            if yb <= ya or xb <= xa:
                continue
            c_lab = lab[ya:yb, xa:xb].reshape(-1, 3).astype(np.float32)
            c_hsv = hsv[ya:yb, xa:xb].reshape(-1, 3)
            grass = (c_hsv[:, 0] > 30) & (c_hsv[:, 0] < 90) & (c_hsv[:, 1] > 60)
            c = c_lab[~grass] if (~grass).sum() > 3 else c_lab
            feats[n] = np.median(c, axis=0)
    return feats


def assign_teams(feats: np.ndarray, k=3, seed=0):
    """k-means (2 equipos + 1 grupo para árbitros/otros); los 2 grupos más grandes son los equipos."""
    ok = np.isfinite(feats[:, 0])
    X = feats[ok]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    cv2.setRNGSeed(seed)
    _, lab, _ = cv2.kmeans(X, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    sizes = np.bincount(lab, minlength=k)
    big = np.argsort(-sizes)[:2]
    team = np.full(len(feats), -1, int)
    t_ok = np.full(len(X), -1)
    t_ok[lab == big[0]] = 0
    t_ok[lab == big[1]] = 1
    team[ok] = t_ok
    return team


def assign_teams_clean(frames_dir: Path, dets: np.ndarray):
    """Clasificador por defecto: ajuste con detecciones aisladas, camiseta + pantalón, con rechazo (-1).
    Ver `team_classifier.py` (73 % → 98 % de acierto en las detecciones que decide)."""
    from .team_classifier import fit_assign, region_features
    team, _ = fit_assign(dets, region_features(frames_dir, dets))
    return team


def detection_quality(dets, gt_visible, present, vis, iou_thr=0.5, score_thr=0.3):
    """Recall por tramos de visibilidad y precisión global (detecciones con score ≥ score_thr)."""
    T = present.shape[0]
    bins = [(0.1, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.01)]
    hit = {b: [0, 0] for b in bins}
    tp = fp = 0
    for f in range(T):
        D = dets[(dets[:, 0] == f) & (dets[:, 5] >= score_thr), 1:5]
        ids = np.nonzero(present[f])[0]
        G = gt_visible[f, ids]
        iou = iou_matrix(G, D)
        from scipy.optimize import linear_sum_assignment
        matched_g = set()
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            for a, b in zip(r, c):
                if iou[a, b] >= iou_thr:
                    matched_g.add(a)
        tp += len(matched_g)
        fp += len(D) - len(matched_g)
        for a, i in enumerate(ids):
            for b in bins:
                if b[0] <= vis[f, i] < b[1]:
                    hit[b][1] += 1
                    hit[b][0] += int(a in matched_g)
    return {"precision": tp / max(tp + fp, 1),
            "recall_por_visibilidad": {f"{a:.1f}-{min(b, 1):.1f}": (h[0] / h[1] if h[1] else None, h[1])
                                        for (a, b), h in hit.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("--frames", default="frames_movil")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    a = ap.parse_args()
    rd = Path(a.render_dir)
    fd = rd / a.frames
    out = rd / f"dets_{Path(a.model).stem}_{a.frames}.npy"
    if out.exists():
        dets = np.load(out)
    else:
        dets = run_yolo(fd, a.model, imgsz=a.imgsz)
        dets[:, 6] = assign_teams_clean(fd, dets)
        np.save(out, dets)
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
    present[:, [x["id"] for x in sim.agents if x["kind"] != 0]] = False
    q = detection_quality(dets, gt.visible, present, gt.vis)
    print(json.dumps(q, indent=1))
    (rd / f"calidad_{Path(a.model).stem}_{a.frames}.json").write_text(json.dumps(q, indent=1))


if __name__ == "__main__":
    main()
