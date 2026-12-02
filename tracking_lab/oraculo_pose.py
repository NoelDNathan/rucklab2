"""Oráculo de un detector por articulaciones: ¿cuánto ganaría el tracking si encontrásemos a los agrupados?

    python -m tracking_lab.oraculo_pose [--clips outputs/tanda2/clips] [--out docs/tracking/oraculo_pose.json]

Un detector de pose (tipo YOLO-pose) encuentra a una persona si ve algunas de sus articulaciones, aunque la
caja visible se confunda con la del vecino. Se simula con las articulaciones verdaderas del render
(`keypoints.npz`: u, v, visible por jugador):

1. diagnóstico: jugadores presentes que el detector MPFB no encuentra, según estén agrupados o solos y según
   cuántas articulaciones se ven;
2. relleno: se añaden esos jugadores como detecciones (caja visible verdadera + ruido de unos píxeles) si
   tienen ≥ k articulaciones visibles, y se mide el tracking con y sin re-ID.

El equipo de las detecciones añadidas es el verdadero (el clasificador de equipo ya acierta casi siempre) y
su apariencia sale del mismo re-ID sobre el recorte.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from rucksim.boxsim.render import BoxGT
from rucksim.camera.model import CameraTrack
from rucksim.tactical.sim import SimResult

from .banco import BASE_TRK, run
from .cruces import crossing_episodes, judge
from .eval.metrics import match_per_frame, trackeval_metrics
from .eval_mpfb import NEW
from .identidad_dorsal import relabel_by_numbers
from .run import perturb_camera
from .trackers.kalman import iou_matrix
from .trackers.pitch_tracker import PitchTracker


def load(rd: Path):
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    T = gt.vis.shape[0]
    present = gt.present(0.1, 40.0)
    present[:, [a["id"] for a in sim.agents if a["kind"] != 0]] = False
    kp = np.load(rd / "keypoints.npz")["kp"]                     # (T, N, 14, 3)
    return gt, sim, T, present, kp


def match_dets(gt, present, dets, T, thr=0.5):
    """Por frame: jugador → índice de detección (−1 si nadie), con húngaro sobre IoU visible."""
    who = np.full(present.shape, -1)
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in range(T):
        P = np.nonzero(present[f])[0]
        D = np.asarray(by_f.get(f, []))
        if not len(P) or not len(D):
            continue
        iou = iou_matrix(gt.visible[f, P], dets[D, 1:5])
        r, c = linear_sum_assignment(-iou)
        ok = iou[r, c] >= thr
        who[f, P[r[ok]]] = D[c[ok]]
    return who


def diagnose(gt, present, kp, who, T):
    """Fallos del detector por situación (agrupado / solo) y articulaciones visibles."""
    c = Counter()
    for f in range(T):
        P = np.nonzero(present[f])[0]
        if not len(P):
            continue
        iou = iou_matrix(gt.visible[f, P], gt.visible[f, P])
        np.fill_diagonal(iou, 0)
        grp = iou.max(1) > 0.1
        nk = (kp[f, P, :, 2] > 0.5).sum(1)
        for p, g, k in zip(P, grp, nk):
            kb = "0-2" if k < 3 else ("3-5" if k < 6 else "6+")
            c[("agrupado" if g else "solo", kb, "encontrado" if who[f, p] >= 0 else "perdido")] += 1
    return c


def fill(dets, gt, present, kp, who, sim, k_min, rng, solo_grupos=False, sigma_px=3.0):
    """Detecciones + jugadores perdidos con ≥ k_min articulaciones visibles (caja visible con ruido)."""
    team = {a["id"]: a["team"] for a in sim.agents}
    rows = []
    for f, p in zip(*np.nonzero(present & (who < 0))):
        if (kp[f, p, :, 2] > 0.5).sum() < k_min:
            continue
        if solo_grupos:
            P = np.nonzero(present[f])[0]
            io = iou_matrix(gt.visible[f, p][None], gt.visible[f, P])[0]
            io[P == p] = 0
            if io.max() <= 0.1:
                continue
        b = gt.visible[f, p] + rng.normal(0, sigma_px, 4)
        rows.append([f, *b, 0.9, team[p], -1, -1])
    add = np.array(rows, np.float32).reshape(-1, 9)
    out = np.concatenate([dets, add])
    order = np.argsort(out[:, 0], kind="stable")
    return out[order], order, len(dets)


def fix_boxes(dets, gt, who, snap=True, drop=True):
    """Oráculo de calidad de caja: `snap` ajusta las encontradas a la caja verdadera; `drop` quita las que no
    son de ningún jugador presente (falsos, cajas que juntan a dos y quedan con IoU < 0,5, duplicadas)."""
    d = dets.copy()
    keep = np.zeros(len(d), bool)
    for f, p in zip(*np.nonzero(who >= 0)):
        n = who[f, p]
        keep[n] = True
        if snap:
            d[n, 1:5] = gt.visible[f, p]
    return (d[keep], keep) if drop else (d, np.ones(len(d), bool))


def evaluate(rd, d, E, gt, sim, present, T, kw):
    cam = CameraTrack.load(rd / "camera.npz")
    tr = PitchTracker(fps=sim.fps, **dict(BASE_TRK, **NEW, **kw))
    out, _ = run(tr, d, perturb_camera(cam, seed=7), T, E, cmc_cam=cam)
    out = relabel_by_numbers(out, d)
    m = trackeval_metrics(gt.visible, present, out, T)
    M = match_per_frame(gt.visible, present, out, T)
    res = Counter(judge(crossing_episodes(gt, present, sim, T), M))
    n = sum(v for k, v in res.items() if k != "sin datos")
    # cambios de identidad por jugador (los «parpadeos» incluidos)
    changes = 0
    for p in range(M.shape[1]):
        s = M[M[:, p] >= 0, p]
        changes += int((s[1:] != s[:-1]).sum())
    return {"HOTA": float(m["HOTA"]), "AssA": float(m["AssA"]), "DetA": float(m["DetA"]),
            "ids_por_jugador": m["n_tr_ids"] / max(1, m["n_gt_ids"]), "cruces_bien": res["bien"] / max(1, n),
            "cruces_intercambio": res["intercambio"] / max(1, n), "cambios_id": changes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="outputs/tanda2/clips")
    ap.add_argument("--res", default="outputs/vast/tanda2/resultados_gpu")
    ap.add_argument("--out", default="docs/tracking/oraculo_pose.json")
    ap.add_argument("--solo", default=None, help="subcadena: solo esas variantes (más la base)")
    a = ap.parse_args()
    from .eval_render import crops_for
    from .reid import CNNEmbedder
    reid = CNNEmbedder.load(Path(a.res) / "reid_mpfb_soft.pt")
    APP = dict(app_weight=12.0, stitch_app_min=0.3)
    allr, diag = {}, Counter()
    for rd in sorted(Path(a.clips).iterdir()):
        gt, sim, T, present, kp = load(rd)
        prep = np.load(rd / "prep_mpfb.npz")
        dets, R = prep["dets_dorsal"], prep["reid"]
        who = match_dets(gt, present, dets, T)
        diag.update(diagnose(gt, present, kp, who, T))
        rng = np.random.default_rng(0)
        rows = {}
        variants = {"detector MPFB": None, "+ agrupados con ≥ 3 articulaciones": (3, True),
                    "+ todos con ≥ 3 articulaciones": (3, False), "+ todos con ≥ 1 articulación": (1, False),
                    "A: cajas ajustadas": ("caja", True, False), "B: sin cajas sobrantes": ("caja", False, True),
                    "A+B": ("caja", True, True), "A+B + todos con ≥ 3 articulaciones": ("caja+", True, True)}
        if a.solo:
            variants = {k: v for k, v in variants.items() if k == "detector MPFB" or a.solo in k}
        for name, opt in variants.items():
            if opt is None:
                d, Er = dets, R
            elif opt[0] in ("caja", "caja+"):
                d, keep = fix_boxes(dets, gt, who, snap=opt[1], drop=opt[2])
                Er = R[keep]
                if opt[0] == "caja+":
                    who2 = match_dets(gt, present, d, T)
                    d2, order, n0 = fill(d, gt, present, kp, who2, sim, 3, rng)
                    add_idx = np.nonzero(order >= n0)[0]
                    E2 = np.zeros((len(d2), R.shape[1]), np.float32)
                    E2[order < n0] = Er[order[order < n0]]
                    if len(add_idx):
                        E2[add_idx] = reid.embed(crops_for(rd / "frames_movil_jpg", d2[add_idx]), use_proj=True)
                    d, Er = d2, E2
            else:
                d, order, n0 = fill(dets, gt, present, kp, who, sim, opt[0], rng, solo_grupos=opt[1])
                # re-ID de las añadidas (sobre el recorte de la caja), las demás ya calculadas
                add_idx = np.nonzero(order >= n0)[0]
                Er = np.zeros((len(d), R.shape[1]), np.float32)
                Er[order < n0] = R[order[order < n0]]
                if len(add_idx):
                    Er[add_idx] = reid.embed(crops_for(rd / "frames_movil_jpg", d[add_idx]), use_proj=True)
            Ec = Er - Er.mean(0)
            Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
            for app, E, kw in (("sin apariencia", None, {}), ("re-ID centrado 12", Ec, APP)):
                r = evaluate(rd, d, E, gt, sim, present, T, kw)
                r["n_det"] = int(len(d))
                rows[f"{name} | {app}"] = r
                print(f"{rd.name:18s} {name:36s} {app:18s} HOTA {r['HOTA']:.3f} ids/j {r['ids_por_jugador']:.2f} "
                      f"cruces bien {100 * r['cruces_bien']:.0f}% cambios id {r['cambios_id']}", flush=True)
        allr[rd.name] = rows
    names = list(next(iter(allr.values())))
    mean = {n: {k: float(np.mean([allr[c][n][k] for c in allr])) for k in allr[next(iter(allr))][n]} for n in names}
    for n in mean:
        mean[n]["cambios_id"] = float(sum(allr[c][n]["cambios_id"] for c in allr))
    print("\n== diagnóstico (jugador×frame): situación, articulaciones visibles, resultado")
    tot = {}
    for (s, kb, res), v in sorted(diag.items()):
        tot.setdefault((s, kb), Counter())[res] += v
    for key, c in tot.items():
        n = sum(c.values())
        print(f"{key[0]:9s} {key[1]:4s} n {n:6d}  perdidos {100 * c['perdido'] / n:5.1f} %")
    print("\n== media de los 6 clips (cambios de id: suma)")
    for n, r in mean.items():
        print(f"{n:60s} HOTA {r['HOTA']:.3f} ids/j {r['ids_por_jugador']:.2f} cruces bien "
              f"{100 * r['cruces_bien']:.0f}% cambios id {r['cambios_id']:.0f}")
    allr["media"] = mean
    allr["diagnostico"] = {f"{s}|{kb}|{res}": v for (s, kb, res), v in diag.items()}
    Path(a.out).write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
