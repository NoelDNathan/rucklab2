"""Sistema actual sobre vídeo real etiquetado (CVAT, MOT 1.1) y comparación con la simulación.

    python -m tracking_lab.eval_real --real outputs/real/prueba1-80s --out docs/tracking/real_prueba1.json

El clip real: 30 s a 10 fps, 1280×720 (`frames/`, `gt/gt/gt.txt`, `dets_<detector>.npy`). Se mide por
componentes, con el mismo protocolo en un clip sintético MPFB submuestreado a 10 fps (referencia):

1. detector: recuperación de jugadores (solos / agrupados, por altura de caja) y precisión aproximada (las
   personas fuera del campo no están etiquetadas: cuentan como falsos positivos);
2. equipo (clasificador por color): fracción «desconocido» y pureza por jugador (el GT real no lleva
   equipo: cada jugador debería tener siempre el mismo);
3. re-ID: rank-1 con recortes limpios de las cajas verdaderas, frente a vistas del mismo jugador a ≥ 2 s;
4. tracking en el plano de la imagen (ByteTrack + compensación de cámara por flujo óptico), sin y con
   puerta por equipo y re-ID. El tracker en metros (PitchTracker) necesita calibrar la cámara: pendiente.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .eval.metrics import match_per_frame, trackeval_metrics
from .trackers.kalman import iou_matrix

H_BUCKETS = ((0, 40), (40, 60), (60, 90), (90, 1e9))


# ----------------------------------------------------------------------------- datos

def load_real(rd: Path):
    a = np.loadtxt(rd / "gt" / "gt" / "gt.txt", delimiter=",")
    T = int(a[:, 0].max())
    ids = np.unique(a[:, 1]).astype(int)
    col = {i: k for k, i in enumerate(ids)}
    vis = np.full((T, len(ids), 4), np.nan, np.float32)
    cls = np.zeros(len(ids), int)
    for f, i, x, y, w, h, _, c, _ in a:
        k = col[int(i)]
        vis[int(f) - 1, k] = (x, y, x + w, y + h)
        cls[k] = int(c)
    frames = sorted((rd / "frames").glob("*.jpg"))
    return {"T": T, "visible": vis, "cls": cls, "frames": frames, "fps": 10, "team_gt": None,
            "present": np.isfinite(vis[..., 0]) & np.isin(cls, (1, 2))[None]}


def load_sim(rd: Path, step=3):
    """Clip MPFB submuestreado (30 → 10 fps) con el mismo formato que el real."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    keep = np.arange(0, gt.vis.shape[0], step)
    present = gt.present(0.1, 40.0)
    kind = np.array([a["kind"] for a in sim.agents])
    present[:, kind != 0] = False
    vis = np.where(present[..., None], gt.visible, np.nan)[keep]
    files = sorted((rd / "frames_movil_jpg").glob("*.jpg"))
    sub = rd / f"frames_10fps"                       # enlaces a los frames elegidos, numerados de nuevo
    if not sub.exists():
        sub.mkdir()
        for k, f in enumerate(keep):
            (sub / f"{k:06d}.jpg").symlink_to(files[f].resolve())
    d = np.load(rd / "prep_mpfb.npz")["dets"]
    d = d[np.isin(d[:, 0].astype(int), keep)].copy()
    remap = {f: k for k, f in enumerate(keep)}
    d[:, 0] = [remap[int(f)] for f in d[:, 0]]
    return {"T": len(keep), "visible": vis.astype(np.float32), "cls": np.where(kind == 0, 1, 0),
            "frames": sorted(sub.glob("*.jpg")), "fps": 10, "dets": {"mpfb": d},
            "team_gt": np.array([a["team"] for a in sim.agents]), "present": present[keep]}


# ----------------------------------------------------------------------------- 1. detector

def match(c, dets, thr=0.5):
    who = np.full(c["present"].shape, -1)
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in range(c["T"]):
        P = np.nonzero(c["present"][f])[0]
        D = np.asarray(by_f.get(f, []))
        if not len(P) or not len(D):
            continue
        iou = iou_matrix(c["visible"][f, P], dets[D, 1:5])
        r, k = linear_sum_assignment(-iou)
        ok = iou[r, k] >= thr
        who[f, P[r[ok]]] = D[k[ok]]
    return who


def grouped(c):
    g = np.zeros(c["present"].shape, bool)
    for f in range(c["T"]):
        P = np.nonzero(c["present"][f])[0]
        if len(P) > 1:
            iou = iou_matrix(c["visible"][f, P], c["visible"][f, P])
            np.fill_diagonal(iou, 0)
            g[f, P] = iou.max(1) > 0.1
    return g


def det_quality(c, dets, conf=0.3):
    d = dets[dets[:, 5] >= conf]
    who = match(c, d)
    pl = c["present"] & (c["cls"] == 1)[None]
    g = grouped(c)
    h = c["visible"][..., 3] - c["visible"][..., 1]
    found = who >= 0
    out = {"recall": float(found[pl].mean()), "recall_solos": float(found[pl & ~g].mean()),
           "recall_agrupados": float(found[pl & g].mean()), "frac_agrupados": float(g[pl].mean()),
           "precision_aprox": float((who >= 0).sum() / max(1, len(d))), "dets_por_frame": len(d) / c["T"],
           "personas_por_frame": float(c["present"].sum() / c["T"])}
    for a, b in H_BUCKETS:
        m = pl & (h >= a) & (h < b)
        out[f"recall_h{a}-{int(min(b, 999))}"] = float(found[m].mean()) if m.any() else None
        out[f"frac_h{a}-{int(min(b, 999))}"] = float(m.sum() / pl.sum())
    return out


# ----------------------------------------------------------------------------- 2. equipo

def team_quality(c, dets):
    from .team_classifier import fit_assign, region_features
    d = dets.copy()
    d[:, 6], _ = fit_assign(d, region_features(c["frames"][0].parent, d))
    who = match(c, d)
    pl = np.nonzero(c["cls"] == 1)[0]
    unk, pur, maj = [], [], {}
    for p in pl:
        t = d[who[who[:, p] >= 0, p], 6].astype(int)
        if len(t) < 5:
            continue
        unk.append((t < 0).mean())
        dec = t[t >= 0]
        if len(dec):
            v = Counter(dec.tolist()).most_common(1)[0]
            pur.append(v[1] / len(dec))
            maj[int(p)] = v[0]
    out = {"desconocido": float(np.mean(unk)), "pureza_por_jugador": float(np.mean(pur)),
           "jugadores_pureza<0,9": int(np.sum(np.array(pur) < 0.9)), "n_jugadores": len(pur),
           "reparto_equipos": dict(Counter(maj.values()))}
    if c["team_gt"] is not None:                                  # sintético: acierto real
        ok = [(maj[p] == c["team_gt"][p]) for p in maj]
        acc = max(np.mean(ok), 1 - np.mean(ok))
        out["acierto_mayoria_por_jugador"] = float(acc)
    return d, who, maj, out


# ----------------------------------------------------------------------------- 3. re-ID

def clean_crops(c, min_h=40, every=1):
    rows, ids = [], []
    for f in range(0, c["T"], every):
        P = np.nonzero(c["present"][f] & (c["cls"] == 1))[0]
        if not len(P):
            continue
        B = c["visible"][f, P]
        iou = iou_matrix(B, c["visible"][f, np.nonzero(c["present"][f])[0]])
        iso = (iou > 0.05).sum(1) <= 1
        for k in np.nonzero(iso & ((B[:, 3] - B[:, 1]) >= min_h))[0]:
            rows.append([f, *B[k], 1, -1, -1, -1])
            ids.append(P[k])
    return np.array(rows, np.float32).reshape(-1, 9), np.array(ids)


def rank1(E, ids, frames, team=None, min_gap=20):
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    S = E @ E.T
    same = ids[:, None] == ids[None]
    near = np.abs(frames[:, None] - frames[None]) < min_gap
    S[same & near] = -np.inf
    np.fill_diagonal(S, -np.inf)
    res = {}
    for name, mask in (("todos", None), ("companeros", team)):
        if name == "companeros":
            if team is None:
                continue
            S2 = np.where(team[:, None] == team[None], S, -np.inf)
        else:
            S2 = S
        has_pos = np.isfinite(np.where(same, S2, -np.inf)).any(1)
        j = S2.argmax(1)
        res[f"rank1_{name}"] = float((ids[j] == ids)[has_pos].mean())
        res[f"n_{name}"] = int(has_pos.sum())
    return res


def reid_quality(c, maj, reid_path, every=2):
    from .eval_render import crops_for
    from .reid import CNNEmbedder, hist_embed
    d, ids = clean_crops(c, every=every)
    X = crops_for(c["frames"][0].parent, d)
    team = np.array([maj.get(int(i), -1) for i in ids]) if c["team_gt"] is None else c["team_gt"][ids]
    out = {"recortes": len(d), "jugadores": int(len(np.unique(ids)))}
    E = CNNEmbedder.load(reid_path).embed(X, use_proj=True)
    Ec = E - E.mean(0)
    for name, EE in (("histogramas", hist_embed(X)), ("re-ID MPFB", E), ("re-ID MPFB centrado", Ec)):
        out[name] = rank1(EE, ids, d[:, 0], team)
    return out


# ----------------------------------------------------------------------------- 4. tracking

def image_cmc(files, step_cache=None):
    """Homografía imagen(f−1) → imagen(f) por flujo óptico del fondo (sin cajas)."""
    Hs = [None]
    prev = cv2.cvtColor(cv2.imread(str(files[0])), cv2.COLOR_BGR2GRAY)
    for f in range(1, len(files)):
        g = cv2.cvtColor(cv2.imread(str(files[f])), cv2.COLOR_BGR2GRAY)
        Hs.append(cmc_step(prev, g))
        prev = g
    return Hs


def cmc_step(prev_gray, gray):
    """Homografía del fondo entre dos frames en gris (identidad si no hay bastantes puntos)."""
    from .calib_lineas import track_features
    p0, p1 = track_features(prev_gray, gray)
    H = None
    if len(p0) >= 8:
        H, _ = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
    return H if H is not None else np.eye(3)


def run_bytetrack(c, dets, Hs, E=None, **kw):
    from .trackers.bytetrack import ByteTrack
    tr = ByteTrack(fps=c["fps"], use_cmc=True, buffer_s=kw.pop("buffer_s", 3.0), out_det_box=True, **kw)
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in range(c["T"]):
        rows = by_f.get(f, [])
        D = dets[rows] if rows else np.zeros((0, 9))
        ctx = {"H_prev2cur": Hs[f]}
        if E is not None and rows:
            ctx["emb"] = E[rows]
        tr.update(f, D, ctx)
    return tr.results()


def drop_non_players(out, dets, max_unknown=0.6, min_votes=5):
    """Quita las pistas cuyo equipo es «desconocido» la mayor parte del tiempo (banquillo, staff, público:
    no visten ninguna de las dos equipaciones). Umbral fijado a priori, sin mirar el etiquetado."""
    team = np.full(len(out), -9)
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in np.unique(out[:, 0]).astype(int):
        io = np.nonzero(out[:, 0] == f)[0]
        idd = np.asarray(by_f.get(f, []))
        if not len(idd):
            continue
        iou = iou_matrix(out[io, 2:6], dets[idd, 1:5])
        j = iou.argmax(1)
        ok = iou[np.arange(len(io)), j] >= 0.6
        team[io[ok]] = dets[idd[j[ok]], 6]
    keep = np.ones(len(out), bool)
    for t in np.unique(out[:, 1]):
        m = out[:, 1] == t
        v = team[m][team[m] > -9]
        if len(v) >= min_votes and (v < 0).mean() > max_unknown:
            keep[m] = False
    return out[keep]


def track_quality(c, out):
    T = c["T"]
    m = trackeval_metrics(c["visible"], c["present"], out, T)
    M = match_per_frame(c["visible"], c["present"], out, T)
    ch = 0
    for p in range(M.shape[1]):
        s = M[M[:, p] >= 0, p]
        ch += int((s[1:] != s[:-1]).sum())
    return {"HOTA_050_075": m["HOTA_050_075"], "HOTA@0.5": m["HOTA@0.5"], "HOTA@0.75": m["HOTA@0.75"],
            "HOTA": float(m["HOTA"]), "AssA": float(m["AssA"]), "DetA": float(m["DetA"]),
            "IDF1": float(m["IDF1"]), "ids_por_jugador": m["n_tr_ids"] / max(1, m["n_gt_ids"]),
            "cambios_id_por_jugador": ch / max(1, int(c["present"].any(0).sum())), "HOTA_alfa": m["HOTA_alfa"]}


def evaluate(c, det_name, dets, reid_path):
    from .eval_render import crops_for
    from .reid import CNNEmbedder
    res = {"detector": det_quality(c, dets)}
    print(f"  detector {det_name}: " + ", ".join(f"{k} {v:.2f}" for k, v in res["detector"].items()
                                                  if isinstance(v, float)), flush=True)
    dteam, _, maj, res["equipo"] = team_quality(c, dets)
    print(f"  equipo: {res['equipo']}", flush=True)
    res["reid"] = reid_quality(c, maj, reid_path)
    print(f"  re-ID: {res['reid']}", flush=True)
    Hs = image_cmc(c["frames"])
    E = CNNEmbedder.load(reid_path).embed(crops_for(c["frames"][0].parent, dteam), use_proj=True)
    E = E - E.mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    cfgs = {"ByteTrack + CMC": (None, {}), "+ puerta por equipo": (None, dict(team_gate=True)),
            "+ re-ID": (E, dict(emb_thr=0.25)), "+ re-ID + equipo": (E, dict(emb_thr=0.25, team_gate=True))}
    res["tracking"] = {}
    for name, (EE, kw) in cfgs.items():
        r = track_quality(c, run_bytetrack(c, dteam, Hs, EE, **kw))
        res["tracking"][name] = r
        print(f"  {name:22s} HOTA {r['HOTA']:.3f} AssA {r['AssA']:.3f} DetA {r['DetA']:.3f} IDF1 {r['IDF1']:.3f} "
              f"ids/j {r['ids_por_jugador']:.2f} cambios/j {r['cambios_id_por_jugador']:.1f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--sim", default="outputs/tanda2/clips/partido_s0_f840")
    ap.add_argument("--reid", default="outputs/vast/tanda2/resultados_gpu/reid_mpfb_soft.pt")
    ap.add_argument("--out", default="docs/tracking/real_prueba1.json")
    a = ap.parse_args()
    allr = {}
    c = load_real(Path(a.real))
    for dn in ("mpfb", "maniquies", "coco"):
        p = Path(a.real) / f"dets_{dn}.npy"
        if p.exists():
            print(f"== real, detector {dn}", flush=True)
            allr[f"real | {dn}"] = evaluate(c, dn, np.load(p), a.reid)
    s = load_sim(Path(a.sim))
    print("== sintético (10 fps), detector mpfb", flush=True)
    allr["sintetico | mpfb"] = evaluate(s, "mpfb", s["dets"]["mpfb"], a.reid)
    Path(a.out).write_text(json.dumps(allr, indent=1, default=float))


if __name__ == "__main__":
    main()
