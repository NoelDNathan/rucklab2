"""Métricas de tracking: HOTA / CLEAR (MOTA) / Identity (IDF1) con TrackEval, más métricas de rugby.

Métricas específicas (usando la verdad completa del simulador):
- Supervivencia de ID por evento (ruck, melé, maul, touche): % de participantes que salen del
  evento con el mismo ID con el que entraron.
- Supervivencia de ID frente a la duración de la invisibilidad (huecos en la verdad por oclusión o
  por salir de plano): curva por tramos de duración.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..trackers.kalman import iou_matrix

GAP_BINS = [(0.3, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 1e9)]
GAP_LABELS = ["0.3-1s", "1-2s", "2-4s", "4-8s", ">8s"]


def _frames(gt_boxes, present, tracks, T):
    """Listas por frame: ids y cajas de GT y del tracker."""
    gt_ids, gt_b, tr_ids, tr_b = [], [], [], []
    by_f = {}
    for row in tracks:
        by_f.setdefault(int(row[0]), []).append(row)
    for f in range(T):
        ids = np.nonzero(present[f])[0]
        gt_ids.append(ids)
        gt_b.append(gt_boxes[f, ids])
        rows = np.array(by_f.get(f, []), float).reshape(-1, 6)
        tr_ids.append(rows[:, 1].astype(int))
        tr_b.append(rows[:, 2:6])
    return gt_ids, gt_b, tr_ids, tr_b


def _patch_numpy_aliases():
    # TrackEval usa alias eliminados en NumPy 2 (np.float, np.int, np.bool)
    for name, typ in (("float", float), ("int", int), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, typ)


ALFAS = np.round(np.arange(0.05, 0.99, 0.05), 2)       # umbrales de IoU del HOTA de TrackEval (19)
BANDA = (0.50, 0.75)                                  # métrica principal del proyecto (decisión 2026-12-10)


def hota_banda(h_alfa):
    """Resumen de la curva de HOTA por umbral α: la métrica principal (media de α 0,50…0,75) más @0,5 y @0,75.
    Por debajo de 0,5 no mide la caja; por encima de ~0,75 premia dibujar como el anotador (prueba1)."""
    h = np.asarray(h_alfa, float)
    k = (ALFAS >= BANDA[0] - 1e-9) & (ALFAS <= BANDA[1] + 1e-9)
    return {"HOTA_050_075": float(h[k].mean()), "HOTA@0.5": float(h[np.isclose(ALFAS, 0.5)][0]),
            "HOTA@0.75": float(h[np.isclose(ALFAS, 0.75)][0])}


def trackeval_metrics(gt_boxes, present, tracks, T):
    _patch_numpy_aliases()
    import trackeval  # noqa: F401
    from trackeval.metrics import CLEAR, HOTA, Identity
    gt_ids, gt_b, tr_ids, tr_b = _frames(gt_boxes, present, tracks, T)
    ug = np.unique(np.concatenate(gt_ids)) if T else np.zeros(0, int)
    ut = np.unique(np.concatenate(tr_ids)) if T else np.zeros(0, int)
    gmap = {g: k for k, g in enumerate(ug)}
    tmap = {t: k for k, t in enumerate(ut)}
    data = {"num_timesteps": T, "num_gt_ids": len(ug), "num_tracker_ids": len(ut),
            "num_gt_dets": int(sum(len(x) for x in gt_ids)), "num_tracker_dets": int(sum(len(x) for x in tr_ids)),
            "gt_ids": [np.array([gmap[g] for g in x], int) for x in gt_ids],
            "tracker_ids": [np.array([tmap[t] for t in x], int) for x in tr_ids],
            "similarity_scores": [iou_matrix(a, b) for a, b in zip(gt_b, tr_b)]}
    res = {}
    h = HOTA().eval_sequence(data)
    res["HOTA"] = float(np.mean(h["HOTA"]))
    res["DetA"] = float(np.mean(h["DetA"]))
    res["AssA"] = float(np.mean(h["AssA"]))
    res["HOTA_alfa"] = [float(x) for x in h["HOTA"]]
    res.update(hota_banda(h["HOTA"]))
    c = CLEAR().eval_sequence(data)
    for k in ("MOTA", "IDSW", "Frag", "MT", "ML", "CLR_FP", "CLR_FN"):
        res[k] = float(c[k])
    i = Identity().eval_sequence(data)
    for k in ("IDF1", "IDP", "IDR"):
        res[k] = float(i[k])
    res["n_gt_ids"] = len(ug)
    res["n_tr_ids"] = len(ut)
    return res


def match_per_frame(gt_boxes, present, tracks, T, iou_thr=0.5):
    """Asignación GT→ID del tracker por frame (Hungarian sobre IoU). Devuelve (T, N) con -1 si no hay."""
    N = present.shape[1]
    M = np.full((T, N), -1, int)
    gt_ids, gt_b, tr_ids, tr_b = _frames(gt_boxes, present, tracks, T)
    for f in range(T):
        if len(gt_ids[f]) == 0 or len(tr_ids[f]) == 0:
            continue
        iou = iou_matrix(gt_b[f], tr_b[f])
        r, c = linear_sum_assignment(-iou)
        for a, b in zip(r, c):
            if iou[a, b] >= iou_thr:
                M[f, gt_ids[f][a]] = tr_ids[f][b]
    return M


def _id_before(M, i, f, window):
    for g in range(f, max(-1, f - window), -1):
        if M[g, i] >= 0:
            return M[g, i]
    return -1


def _id_after(M, i, f, window):
    for g in range(f, min(M.shape[0], f + window)):
        if M[g, i] >= 0:
            return M[g, i]
    return -1


def event_survival(M, events, fps, players, before_s=1.0, after_s=2.5):
    """Supervivencia de ID por tipo de evento."""
    out = {}
    for e in events:
        if e["type"] not in ("ruck", "scrum", "maul", "lineout"):
            continue
        ok = tot = 0
        for i in e["participants"]:
            if i not in players:
                continue
            a = _id_before(M, i, e["start_frame"], int(before_s * fps))
            b = _id_after(M, i, e["end_frame"], int(after_s * fps))
            if a < 0 or b < 0:
                continue
            tot += 1
            ok += int(a == b)
        s = out.setdefault(e["type"], [0, 0])
        s[0] += ok
        s[1] += tot
    return {k: (v[0] / v[1] if v[1] else float("nan"), v[1]) for k, v in out.items()}


def gap_survival(M, present, in_frame, fps, players):
    """Supervivencia de ID tras huecos de invisibilidad en la verdad, por duración y causa."""
    res = {"occlusion": {l: [0, 0] for l in GAP_LABELS}, "out_of_frame": {l: [0, 0] for l in GAP_LABELS}}
    T = present.shape[0]
    for i in players:
        p = present[:, i]
        f = 0
        while f < T:
            if p[f]:
                f += 1
                continue
            g0 = f
            while f < T and not p[f]:
                f += 1
            g1 = f   # primer frame visible tras el hueco
            if g0 == 0 or g1 >= T:
                continue
            dur = (g1 - g0) / fps
            lab = next((l for (a, b), l in zip(GAP_BINS, GAP_LABELS) if a <= dur < b), None)
            if lab is None:
                continue
            cause = "out_of_frame" if np.mean(in_frame[g0:g1, i] < 0.2) > 0.5 else "occlusion"
            a = _id_before(M, i, g0 - 1, int(fps))
            b = _id_after(M, i, g1, int(2 * fps))
            if a < 0 or b < 0:
                continue
            res[cause][lab][1] += 1
            res[cause][lab][0] += int(a == b)
    return {c: {l: (v[0] / v[1] if v[1] else float("nan"), v[1]) for l, v in d.items()} for c, d in res.items()}


def trackeval_bev(gt_pos, present, track_hist, T, d_max=3.0):
    """HOTA / IDF1 en el plano del campo (vista cenital), independiente de la cámara.

    gt_pos: (T, N, 2) posiciones verdaderas; present: (T, N) jugadores a evaluar en cada frame
    (p. ej. visibles en alguna cámara); track_hist: {id: [(frame, x, y), ...]}.
    Similitud = max(0, 1 - d / d_max): con d_max = 3 m, el umbral 0.5 de IDF1 equivale a 1.5 m.
    """
    _patch_numpy_aliases()
    import trackeval  # noqa: F401
    from trackeval.metrics import HOTA, Identity
    by_f: dict = {}
    for tid, h in track_hist.items():
        for f, x, y in h:
            by_f.setdefault(int(f), []).append((tid, x, y))
    gt_ids, tr_ids, sims = [], [], []
    for f in range(T):
        ids = np.nonzero(present[f])[0]
        rows = by_f.get(f, [])
        tid = np.array([r[0] for r in rows], int)
        P = np.array([[r[1], r[2]] for r in rows], float).reshape(-1, 2)
        G = gt_pos[f, ids, :2]
        D = np.linalg.norm(G[:, None, :] - P[None], axis=2) if len(ids) and len(P) else np.zeros((len(ids), len(P)))
        gt_ids.append(ids)
        tr_ids.append(tid)
        sims.append(np.clip(1.0 - D / d_max, 0.0, 1.0))
    ug = np.unique(np.concatenate(gt_ids)) if T else np.zeros(0, int)
    ut = np.unique(np.concatenate(tr_ids)) if T else np.zeros(0, int)
    gmap = {g: k for k, g in enumerate(ug)}
    tmap = {t: k for k, t in enumerate(ut)}
    data = {"num_timesteps": T, "num_gt_ids": len(ug), "num_tracker_ids": len(ut),
            "num_gt_dets": int(sum(len(x) for x in gt_ids)), "num_tracker_dets": int(sum(len(x) for x in tr_ids)),
            "gt_ids": [np.array([gmap[g] for g in x], int) for x in gt_ids],
            "tracker_ids": [np.array([tmap[t] for t in x], int) for x in tr_ids],
            "similarity_scores": sims}
    h = HOTA().eval_sequence(data)
    i = Identity().eval_sequence(data)
    return {"HOTA": float(np.mean(h["HOTA"])), "DetA": float(np.mean(h["DetA"])), "AssA": float(np.mean(h["AssA"])),
            "IDF1": float(i["IDF1"]), "n_tr_ids": len(ut), "n_gt_ids": len(ug),
            "ids_por_jugador": len(ut) / max(1, len(ug))}
