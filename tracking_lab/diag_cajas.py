"""¿Qué errores de las cajas causan los cambios de identidad? Ablación en los clips sintéticos (solo simulación).

Con detecciones perfectas el sistema v3 da HOTA 0,95 en la simulación; con las de RF-DETR, ~0,49. Aquí se corrige
cada tipo de error por separado con el GT del render y se mide cuánto recupera la asociación:

- **L (localización):** cada detección emparejada con un jugador (IoU ≥ 0,5) toma la caja del GT.
- **R (recall):** se añaden las cajas del GT de los jugadores no detectados (todas, o solo con visibilidad ≥ 0,5).
- **P (precisión):** se quitan las detecciones sin pareja (falsos positivos, cajas que juntan a dos, duplicados,
  gente de fuera).

Las detecciones conservan su embedding y su color; las cajas del GT añadidas o corregidas usan el de su recorte.
Mismo sistema v3, mismos parámetros. Nada del vídeo real.

    python -m tracking_lab.diag_cajas --out docs/tracking/sim_diag_cajas.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .trackers.kalman import iou_matrix

SIM = Path("outputs/tanda4/clips/renders")
T6 = Path("outputs/tanda6")
CLIPS = ["partido_s4600", "partido_s4600_B", "rucks_s4601", "rucks_s4601_B", "mele_s4602", "mele_s4602_B",
         "touche_maul_s4603", "touche_maul_s4603_B"]


def gt_clip(n):
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    rd = SIM / n
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    present = gt.present(0.1, 40.0)
    kind = np.array([a["kind"] for a in sim.agents])
    present[:, kind != 0] = False
    vis = np.where(present[..., None], gt.visible, np.nan).astype(np.float32)
    fr = sorted((rd / "frames30").glob("*.jpg"))
    c = {"T": vis.shape[0], "visible": vis, "present": present, "frames": fr, "fps": 30,
         "team_gt": np.array([a["team"] for a in sim.agents])}
    return c, gt


def emparejar(d, c):
    """Por fila de `d`: jugador del GT emparejado (IoU ≥ 0,5, húngaro por frame) o −1; y los (f, i) sin detectar."""
    gid = np.full(len(d), -1)
    fallos = []
    for f in range(c["T"]):
        k = np.nonzero(d[:, 0] == f)[0]
        p = np.nonzero(c["present"][f])[0]
        hit = set()
        if len(k) and len(p):
            iou = iou_matrix(d[k, 1:5], c["visible"][f, p])
            r, cc = linear_sum_assignment(-iou)
            ok = iou[r, cc] >= 0.5
            gid[k[r[ok]]] = p[cc[ok]]
            hit = set(p[cc[ok]].tolist())
        fallos += [(f, i) for i in p if i not in hit]
    return gid, fallos


def cache_gt(n, c, gt):
    """Embedding `clean`, histograma y rasgos de color de la caja del GT de cada jugador presente (caché)."""
    from .eval_render import crops_for
    from .reid import hist_embed
    from .team_classifier import region_features
    p = T6 / "sim" / n / "gt_cache.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    rows = [[f, *c["visible"][f, i], 0.9, -1, 0, 0, i] for f in range(c["T"]) for i in np.nonzero(c["present"][f])[0]]
    R = np.array(rows)
    X = crops_for(SIM / n / "frames30", R[:, :9])
    from .reid_rucklab import RucklabReID
    E = RucklabReID("outputs/real/octubre/reid/clean.pt").embed(X)
    out = {"R": R, "E": E, "H": hist_embed(X), "F": region_features(SIM / n / "frames30", R[:, :9]),
           "vis": np.array([gt.vis[int(f), int(i)] for f, i in zip(R[:, 0], R[:, 9])])}
    np.savez(p, **out)
    return out


def cache_det(n, d):
    from .eval_render import crops_for
    from .reid import hist_embed
    from .team_classifier import region_features
    p = T6 / "sim" / n / "det_cache.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    X = np.load(T6 / "sim" / n / "crops_local.npy") if (T6 / "sim" / n / "crops_local.npy").exists() else \
        crops_for(SIM / n / "frames30", d)
    out = {"H": hist_embed(X), "F": region_features(SIM / n / "frames30", d)}
    np.savez(p, **out)
    return out


def variante(d, E, H, F, gid, G, L, R, P, vis_min=0.0):
    """Detecciones corregidas según (L, R, P). Devuelve d, E, H, F."""
    idx_gt = {(int(f), int(i)): k for k, (f, i) in enumerate(G["R"][:, [0, 9]])}
    keep = np.ones(len(d), bool) if not P else gid >= 0
    dd, EE, HH, FF = d[keep].copy(), E[keep].copy(), H[keep].copy(), F[keep].copy()
    gg = gid[keep]
    if L:
        for j in np.nonzero(gg >= 0)[0]:
            k = idx_gt[(int(dd[j, 0]), int(gg[j]))]
            dd[j, 1:5] = G["R"][k, 1:5]
            EE[j], HH[j], FF[j] = G["E"][k], G["H"][k], G["F"][k]
    if R:
        hit = {(int(f), int(i)) for f, i in zip(dd[:, 0], gg) if i >= 0}
        add = [k for k, (f, i) in enumerate(G["R"][:, [0, 9]]) if (int(f), int(i)) not in hit and G["vis"][k] >= vis_min]
        if add:
            nuevo = G["R"][add, :9].copy()
            dd = np.concatenate([dd, nuevo])
            EE = np.concatenate([EE, G["E"][add]])
            HH = np.concatenate([HH, G["H"][add]])
            FF = np.concatenate([FF, G["F"][add]])
    o = np.argsort(dd[:, 0], kind="stable")
    return dd[o], EE[o], HH[o], FF[o]


def correr(c, d, E, H, F, Hs):
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import track_quality
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .team_classifier import fit_assign
    d = d.copy()
    d[:, 6], _ = fit_assign(d, F)
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    out = np.asarray(best_pipeline_v3(c, d, Ec, H, thr, Hs), float)[:, :6]
    return track_quality(c, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=CLIPS)
    ap.add_argument("--out", default="docs/tracking/sim_diag_cajas.json")
    a = ap.parse_args()
    variantes = [(L, R, P, 0.0) for L, R, P in itertools.product((0, 1), repeat=3)] + [(0, 1, 0, 0.5), (1, 1, 1, 0.5)]
    res = {"clips": {}, "media": {}}
    for n in a.clips:
        c, gt = gt_clip(n)
        d = np.load(T6 / "sim" / n / "dets30_final.npy")
        E = np.load(T6 / "emb" / f"sim_{n}_clean.npy").astype(np.float32)
        Hs = [None] + list(np.load(T6 / "sim" / n / "Hs.npy"))[1:]
        G = cache_gt(n, c, gt)
        D = cache_det(n, d)
        gid, fallos = emparejar(d, c)
        vis_f = np.array([gt.vis[f, i] for f, i in fallos]) if fallos else np.zeros(0)
        info = {"detecciones": int(len(d)), "emparejadas": int((gid >= 0).sum()), "sin_pareja": int((gid < 0).sum()),
                "jugadores_sin_detectar": len(fallos), "sin_detectar_vis>=0.5": int((vis_f >= 0.5).sum()),
                "cajas_gt": int(c["present"].sum())}
        r = {}
        for L, R, P, vm in variantes:
            dd, EE, HH, FF = variante(d, E, D["H"], D["F"], gid, G, L, R, P, vm)
            k = f"L{L}R{R}P{P}" + (f"_vis{vm}" if vm else "")
            r[k] = correr(c, dd, EE, HH, FF, Hs)
            print(f"{n:22s} {k:14s} HOTA {r[k]['HOTA']:.3f} DetA {r[k]['DetA']:.3f} AssA {r[k]['AssA']:.3f} "
                  f"IDF1 {r[k]['IDF1']:.3f} cambios/j {r[k]['cambios_id_por_jugador']:.1f}", flush=True)
        res["clips"][n] = {"info": info, "variantes": r}
        Path(a.out).write_text(json.dumps(res, indent=1))
    for k in res["clips"][a.clips[0]]["variantes"]:
        res["media"][k] = {m: round(float(np.mean([res["clips"][n]["variantes"][k][m] for n in res["clips"]])), 4)
                           for m in ("HOTA", "DetA", "AssA", "IDF1", "cambios_id_por_jugador")}
        print("MEDIA", k, res["media"][k], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
