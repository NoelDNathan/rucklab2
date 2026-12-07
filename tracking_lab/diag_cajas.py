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


def _cubre(a, b):
    """Fracción de cada caja de `b` cubierta por cada caja de `a` (matriz a × b)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :], 1)


TIPOS = ("arbitro", "junta_dos", "duplicado", "mal_colocada", "nada")


def tipos_sin_pareja(n, c, gt, d, gid):
    """Tipo de cada detección sin pareja ('' si la tiene): árbitro o juez de línea (IoU ≥ 0,3 con uno; el GT de
    jugadores no los cuenta), caja que cubre ≥ 60 % de dos jugadores, duplicado (IoU ≥ 0,3 con un jugador que ya tiene
    su detección), mal colocada (IoU ≥ 0,1 con alguno) o nada."""
    from rucksim.tactical.sim import SimResult
    kind = np.array([a["kind"] for a in SimResult.load(SIM / n).agents])
    otros = np.nonzero(kind != 0)[0]
    tipo = np.array([""] * len(d), dtype=object)
    for f in range(c["T"]):
        en_f = d[:, 0] == f
        k = np.nonzero(en_f & (gid < 0))[0]
        if not len(k):
            continue
        vo = otros[gt.vis[f, otros] > 0.05]
        io_o = iou_matrix(d[k, 1:5], gt.visible[f, vo]).max(1) if len(vo) else np.zeros(len(k))
        p = np.nonzero(c["present"][f])[0]
        emp = set(gid[en_f & (gid >= 0)].tolist())
        if len(p):
            G = c["visible"][f, p]
            iou = iou_matrix(d[k, 1:5], G)
            cov = _cubre(d[k, 1:5], G)
        for a, j in enumerate(k):
            if io_o[a] >= 0.3:
                tipo[j] = "arbitro"
            elif not len(p):
                tipo[j] = "nada"
            elif (cov[a] >= 0.6).sum() >= 2:
                tipo[j] = "junta_dos"
            elif iou[a].max() >= 0.3 and p[iou[a].argmax()] in emp:
                tipo[j] = "duplicado"
            elif iou[a].max() >= 0.1:
                tipo[j] = "mal_colocada"
            else:
                tipo[j] = "nada"
    return tipo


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


def variante(d, E, H, F, gid, G, L, R, P, vis_min=0.0, quitar=None):
    """Detecciones corregidas según (L, R, P). `quitar`: máscara de detecciones que se quitan (en vez de P, para
    quitar solo un tipo de las que no tienen pareja). Devuelve d, E, H, F."""
    idx_gt = {(int(f), int(i)): k for k, (f, i) in enumerate(G["R"][:, [0, 9]])}
    keep = np.ones(len(d), bool) if not P else gid >= 0
    if quitar is not None:
        keep &= ~quitar
    dd, EE, HH, FF = d[keep].copy(), E[keep].copy(), H[keep].copy(), F[keep].copy()
    gg = gid[keep]
    if L:                    # 1: caja y apariencia del GT; "caja" o "apariencia": solo una de las dos
        for j in np.nonzero(gg >= 0)[0]:
            k = idx_gt[(int(dd[j, 0]), int(gg[j]))]
            if L != "apariencia":
                dd[j, 1:5] = G["R"][k, 1:5]
            if L != "caja":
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
    ap.add_argument("--solo", nargs="*", default=None, help="con --por-tipo: solo estas variantes")
    ap.add_argument("--por-tipo", action="store_true",
                    help="quitar cada tipo de detección sin pareja por separado (con y sin corregir L)")
    a = ap.parse_args()
    if a.por_tipo:
        return por_tipo(a)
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


def por_tipo(a):
    res = {"clips": {}, "media": {}}
    for n in a.clips:
        c, gt = gt_clip(n)
        d = np.load(T6 / "sim" / n / "dets30_final.npy")
        E = np.load(T6 / "emb" / f"sim_{n}_clean.npy").astype(np.float32)
        Hs = [None] + list(np.load(T6 / "sim" / n / "Hs.npy"))[1:]
        G = cache_gt(n, c, gt)
        D = cache_det(n, d)
        gid, _ = emparejar(d, c)
        tipo = tipos_sin_pareja(n, c, gt, d, gid)
        r = {"fraccion_sin_pareja": {t: float((tipo == t).sum() / max((gid < 0).sum(), 1)) for t in TIPOS}}
        casos = [("base", 0, None), ("P", 0, gid < 0)] + [(f"P_{t}", 0, tipo == t) for t in TIPOS] + \
                [("P_sin_arbitro", 0, (gid < 0) & (tipo != "arbitro")), ("L+P_arbitro", 1, tipo == "arbitro"),
                 ("L_caja", "caja", None), ("L_apariencia", "apariencia", None), ("L", 1, None)]
        if a.solo:
            casos = [x for x in casos if x[0] in a.solo]
        for k, L, q in casos:
            dd, EE, HH, FF = variante(d, E, D["H"], D["F"], gid, G, L, 0, 0, quitar=q)
            r[k] = correr(c, dd, EE, HH, FF, Hs)
            print(f"{n:22s} {k:16s} HOTA {r[k]['HOTA']:.3f} DetA {r[k]['DetA']:.3f} AssA {r[k]['AssA']:.3f} "
                  f"IDF1 {r[k]['IDF1']:.3f} cambios/j {r[k]['cambios_id_por_jugador']:.1f}", flush=True)
        res["clips"][n] = r
        Path(a.out).write_text(json.dumps(res, indent=1))
    for k in [x for x in res["clips"][a.clips[0]] if x != "fraccion_sin_pareja"]:
        res["media"][k] = {m: round(float(np.mean([res["clips"][n][k][m] for n in res["clips"]])), 4)
                           for m in ("HOTA", "DetA", "AssA", "IDF1", "cambios_id_por_jugador")}
        print("MEDIA", k, res["media"][k], flush=True)
    res["media"]["fraccion_sin_pareja"] = {t: round(float(np.mean([res["clips"][n]["fraccion_sin_pareja"][t]
                                                                   for n in res["clips"]])), 3) for t in TIPOS}
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
