"""Clasificador de equipo no supervisado (por clip) a partir del color de las detecciones.

No necesita saber los colores de antemano: agrupa por color todas las detecciones del clip y
toma los dos grupos más grandes como equipos. Mejoras frente al k-means simple de `real_detector`:

  1. Ajuste solo con detecciones "limpias": aisladas (sin solaparse con otra), con confianza
     alta y altura suficiente. Las cajas de un ruck mezclan colores de varios jugadores.
  2. Rasgos de dos zonas: camiseta (torso) y pantalón, en Lab sin píxeles de césped.
  3. Rechazo: si una detección queda a distancia parecida de los dos equipos, o lejos de ambos,
     se marca -1 (desconocido) en lugar de forzar una decisión. El tracker trata -1 como "sin voto".

Evaluación contra el GT del render (equipo verdadero de la caja emparejada por IoU):

    python -m tracking_lab.team_classifier outputs/render/partido_s0_f840 --dets dets_yolo11s_frames_movil.npy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .trackers.kalman import iou_matrix

REGIONS = {"torso": (0.18, 0.48), "pantalon": (0.50, 0.66)}


def region_features(frames_dir: Path, dets: np.ndarray, regions=REGIONS):
    """Mediana Lab (sin césped) de cada zona → vector (len(regions)*3). NaN si no hay píxeles."""
    files = (sorted(Path(frames_dir).glob("*.png")) or sorted(Path(frames_dir).glob("*.jpg"))
             or sorted(Path(str(frames_dir) + "_jpg").glob("*.jpg")))
    feats = np.full((len(dets), 3 * len(regions)), np.nan, np.float32)
    by_f: dict[int, list[int]] = {}
    for n, d in enumerate(dets):
        by_f.setdefault(int(d[0]), []).append(n)
    for k, idxs in by_f.items():
        feats[idxs] = region_features_img(cv2.imread(str(files[k])), dets[idxs, 1:5], regions)
    return feats


def region_features_img(img, boxes, regions=REGIONS):
    """`region_features` de las cajas (x1, y1, x2, y2) de una imagen BGR ya decodificada. Convierte de color solo
    las zonas que usa (el resultado es el mismo que convirtiendo la imagen entera)."""
    feats = np.full((len(boxes), 3 * len(regions)), np.nan, np.float32)
    H, W = img.shape[:2]
    for n, (x1, y1, x2, y2) in enumerate(boxes):
        h, w = y2 - y1, x2 - x1
        xa, xb = int(max(x1 + 0.28 * w, 0)), int(min(x2 - 0.28 * w, W))
        for r, (a, b) in enumerate(regions.values()):
            ya, yb = int(max(y1 + a * h, 0)), int(min(y1 + b * h, H))
            if yb <= ya or xb <= xa:
                continue
            c = img[ya:yb, xa:xb]
            c_lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
            c_hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            grass = (c_hsv[:, 0] > 30) & (c_hsv[:, 0] < 90) & (c_hsv[:, 1] > 60)
            if (~grass).sum() < 3:
                continue
            feats[n, 3 * r:3 * r + 3] = np.median(c_lab[~grass], axis=0)
    return feats


def isolation(dets: np.ndarray):
    """IoU máxima de cada detección con otra del mismo frame."""
    out = np.zeros(len(dets), np.float32)
    for f in np.unique(dets[:, 0]):
        idx = np.nonzero(dets[:, 0] == f)[0]
        if len(idx) < 2:
            continue
        iou = iou_matrix(dets[idx, 1:5], dets[idx, 1:5])
        np.fill_diagonal(iou, 0)
        out[idx] = iou.max(1)
    return out


def fit_assign(dets, feats, k=3, min_score=0.5, min_h=28, max_iou=0.05, ratio=0.75, max_dist=None,
               weights=(1.0, 0.5), seed=0):
    """Ajusta k-means con detecciones limpias y asigna todas con rechazo.

    ratio: d(equipo más cercano) / d(otro equipo) por encima → -1.
    max_dist: distancia máxima al centro (por defecto, percentil 95 de las limpias).
    """
    wv = np.repeat(np.asarray(weights, np.float32), 3)[: feats.shape[1]]
    F = np.nan_to_num(feats * wv, nan=0.0)
    ok = np.isfinite(feats[:, 0])
    h = dets[:, 4] - dets[:, 2]
    clean = ok & (dets[:, 5] >= min_score) & (h >= min_h) & (isolation(dets) <= max_iou)
    if clean.sum() < 20:
        clean = ok
    X = F[clean]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    cv2.setRNGSeed(seed)
    _, lab, C = cv2.kmeans(X, k, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    sizes = np.bincount(lab.ravel(), minlength=k)
    big = np.argsort(-sizes)[:2]
    D = np.linalg.norm(F[:, None, :] - C[None], axis=2)          # (n, k)
    nearest = D.argmin(1)
    d_t = D[:, big]                                              # distancia a cada equipo
    t = d_t.argmin(1)
    d1 = d_t.min(1)
    d2 = d_t.max(1)
    if max_dist is None:
        dc = D[clean].min(1)
        max_dist = float(np.percentile(dc, 95)) * 1.5
    team = np.where(nearest == big[0], 0, np.where(nearest == big[1], 1, -1))
    amb = (d1 / np.maximum(d2, 1e-6) > ratio) | (d1 > max_dist)
    team[amb] = -1
    team[~ok] = -1
    return team, {"n_limpias": int(clean.sum()), "tamanos": sizes.tolist(), "max_dist": max_dist,
                  "t_sin_rechazo": t}


def gt_teams_for_dets(dets, gt_visible, present, agents, iou_thr=0.5):
    """Equipo verdadero de cada detección (-2 = sin pareja, 2 = árbitro/juez)."""
    from scipy.optimize import linear_sum_assignment
    out = np.full(len(dets), -2, int)
    vis_for = np.full(len(dets), np.nan, np.float32)
    kind = np.array([a["kind"] for a in agents])
    team = np.array([a.get("team", -1) for a in agents])
    for f in np.unique(dets[:, 0]).astype(int):
        idx = np.nonzero(dets[:, 0] == f)[0]
        ids = np.nonzero(present[f])[0]
        if not len(ids):
            continue
        iou = iou_matrix(gt_visible[f, ids], dets[idx, 1:5])
        r, c = linear_sum_assignment(-iou)
        for a, b in zip(r, c):
            if iou[a, b] >= iou_thr:
                i = ids[a]
                out[idx[b]] = team[i] if kind[i] == 0 else 2
    return out


def score(pred, true):
    """Exactitud con la mejor permutación de etiquetas, cobertura y tasa de error."""
    m = (true == 0) | (true == 1)
    p, t = pred[m], true[m]
    best = None
    for perm in ((0, 1), (1, 0)):
        q = np.where(p == 0, perm[0], np.where(p == 1, perm[1], -1))
        dec = q >= 0
        acc = float((q[dec] == t[dec]).mean()) if dec.any() else 0.0
        cand = {"exactitud_decididas": acc, "cobertura": float(dec.mean()),
                "error_sobre_total": float(((q != t) & dec).mean()), "perm": perm}
        if best is None or cand["exactitud_decididas"] > best["exactitud_decididas"]:
            best = cand
    best.pop("perm")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("--dets", default="dets_yolo11s_frames_movil.npy")
    ap.add_argument("--frames", default="frames_movil")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rd = Path(a.render_dir)
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    from .real_detector import assign_teams, torso_colors
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    dets = np.load(rd / a.dets)
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
    true = gt_teams_for_dets(dets, gt.visible, present, sim.agents)
    res = {"render": str(rd), "dets": a.dets, "n_dets_jugador": int(((true == 0) | (true == 1)).sum())}
    base = assign_teams(torso_colors(rd / a.frames, dets))
    res["kmeans_torso (anterior)"] = score(base, true)
    feats = region_features(rd / a.frames, dets)
    for name, kw in {
        "limpias+torso": dict(weights=(1.0, 0.0), ratio=1.01, max_dist=1e9),
        "limpias+torso+pantalon": dict(weights=(1.0, 0.5), ratio=1.01, max_dist=1e9),
        "limpias+torso+pantalon+rechazo": dict(weights=(1.0, 0.5)),
        "limpias+torso+pantalon+rechazo estricto": dict(weights=(1.0, 0.5), ratio=0.6),
    }.items():
        pred, info = fit_assign(dets, feats, **kw)
        res[name] = score(pred, true)
    # ¿dónde falla? exactitud por solapamiento (rucks) con el método final
    pred, _ = fit_assign(dets, feats, weights=(1.0, 0.5))
    iso = isolation(dets)
    by = {}
    for lo, hi in ((0, 0.05), (0.05, 0.3), (0.3, 1.01)):
        m = (iso >= lo) & (iso < hi)
        by[f"iou_vecino {lo}-{hi}"] = score(np.where(m, pred, -1), np.where(m, true, -2)) | {"n": int((m & (true >= 0) & (true <= 1)).sum())}
    res["por_solapamiento"] = by
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
