"""¿Qué estadísticas de partido salen bien con nuestro tracking, aunque se pierda la identidad en los montones?

Banco: los 8 clips de simulación de la tanda 4 (4 partidos × 2 cámaras, 20 s a 30 fps). Verdad: posiciones de los 30
jugadores en el campo (`tactical.npz`), solo mientras salen en imagen. Medido: pistas de v3 (RF-DETR + tracker), pies
de cada caja proyectados al campo con la calibración de la cámara, equipo por color (`clean_team`). Nada se entrena.

Estadísticas (como `pitch-replay`, adaptadas):
- **de equipo, por frame**: centro, anchura (extensión en y), largo (en x), área de la envolvente convexa; mapa de calor
  del equipo (celdas de 5 m); distancia total recorrida por el equipo;
- **por jugador**: distancia, velocidad máxima (ventana de 0,6 s) y sprints (≥ 7 m/s durante ≥ 1 s), de tres formas:
  - «la pista como jugador»: el analista toma la pista de v3 que más tiempo sigue a cada jugador y le atribuye toda su
    distancia (lo que daría un informe ingenuo);
  - «tramos seguros»: solo los tramos fuera de grupo (puros al 99,7 %); se compara con el mismo jugador en los mismos
    frames, y se mide qué parte de su distancia real queda cubierta;
  - verdad.

    python -m tracking_lab.stats_fiabilidad
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import ConvexHull

from rucksim.camera.model import CameraTrack

from .asociacion import SIM, cargar_sim
from .diag_cajas import emparejar
from .grupos import GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, v3_cache

CLIPS = ["partido_s4600", "partido_s4600_B", "rucks_s4601", "rucks_s4601_B", "mele_s4602", "mele_s4602_B",
         "touche_maul_s4603", "touche_maul_s4603_B"]
FPS = 30
SUAVE = 15          # media móvil de 0,5 s sobre las posiciones antes de medir distancias
VENT = 18           # 0,6 s para la velocidad
SPRINT, SPRINT_S = 5.5, 1.0   # rugby: «alta intensidad» > 5,5 m/s; la simulación no llega a 7
VMAX = 12.0


def _suave(x):
    return uniform_filter1d(x, SUAVE, axis=0, mode="nearest")


def _cinematica(fr, g):
    """Distancia, velocidad máxima y sprints de una serie (frames, posiciones) en tramos contiguos."""
    ok = np.isfinite(g).all(1)
    fr, g = fr[ok], g[ok]
    if len(fr) < 2:
        return 0.0, np.nan, 0
    cortes = np.nonzero(np.diff(fr) > 1)[0] + 1
    dist, vmax, spr = 0.0, np.nan, 0
    for a, b in zip(np.r_[0, cortes], np.r_[cortes, len(fr)]):
        p = g[a:b]
        if len(p) < 3 or not np.isfinite(p).all():
            continue
        p = _suave(p)
        dist += float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        if len(p) > VENT:
            v = np.linalg.norm(p[VENT:] - p[:-VENT], axis=1) / (VENT / FPS)
            v = np.where(v > VMAX, np.nan, v)
            if np.isfinite(v).any():
                vmax = np.nanmax([vmax, np.nanmax(v)]) if np.isfinite(vmax) else float(np.nanmax(v))
            r = 0
            for s in (v >= SPRINT):
                r = r + 1 if s else 0
                if r == int(SPRINT_S * FPS):
                    spr += 1
    return dist, vmax, spr


def _forma(P):
    if len(P) < 4:
        return None
    c = P.mean(0)
    w, l = np.ptp(P[:, 1]), np.ptp(P[:, 0])
    try:
        a = ConvexHull(P).volume
    except Exception:
        a = np.nan
    return c, w, l, a


def clip(n):
    cl = cargar_sim(SIM / n, "clean")
    c, d, Ec = cl[0], cl[1], cl[2]
    out = v3_cache(n, *cl)
    cam = CameraTrack.load(SIM / n / "camera.npz")
    pos = np.load(SIM / n / "tactical.npz")["pos"][..., :2]
    jug = np.nonzero(c["team_gt"] >= 0)[0]
    pres = c["present"]
    # pies al campo
    pies = np.c_[(out[:, 2] + out[:, 4]) / 2, out[:, 5]]
    g = np.full((len(out), 2), np.nan)
    for f in np.unique(out[:, 0]).astype(int):
        k = out[:, 0] == f
        g[k] = cam.image_to_ground(f, pies[k])
    # fuera del campo (+5 m) no se usa: cajas cerca del horizonte o de la banda caen a decenas de metros
    P = pos[:, jug].reshape(-1, 2)
    lo_, hi_ = np.nanmin(P, 0) - 5, np.nanmax(P, 0) + 5
    g[~((g >= lo_) & (g <= hi_)).all(1)] = np.nan
    # equipo por fila y por pista (color, sin GT); se alinea la etiqueta 0/1 con la del GT por mayoría
    from .equipo_pista import clean_team
    from .stitch_img import row_features
    dc, _ = clean_team(d)
    team_r, _, _ = row_features(out, dc, Ec)
    gid, _ = emparejar(np.c_[out[:, 0], out[:, 2:6]], c)
    ids = np.unique(out[:, 1]).astype(int)
    team_p = {}
    for t in ids:
        tv = team_r[(out[:, 1] == t) & (team_r >= 0)]
        team_p[t] = int(np.bincount(tv).argmax()) if len(tv) >= 3 else -1
    ok = (gid >= 0) & (team_r >= 0)
    if ok.any() and np.mean(team_r[ok] == c["team_gt"][gid[ok]]) < 0.5:
        team_p = {t: (1 - v if v >= 0 else v) for t, v in team_p.items()}
    tp = np.array([team_p[int(t)] for t in out[:, 1]])

    # --- equipo, por frame
    err = {k: [] for k in ("centro_m", "anchura_m", "largo_m", "area_rel")}
    heat = {0: [np.zeros((30, 20)), np.zeros((30, 20))], 1: [np.zeros((30, 20)), np.zeros((30, 20))]}
    lo = np.nanmin(pos[:, jug].reshape(-1, 2), 0) - 5

    def _h(P):
        i = np.clip(((P - lo) // 5).astype(int), 0, [29, 19])
        h = np.zeros((30, 20))
        np.add.at(h, (i[:, 0], i[:, 1]), 1)
        return h
    for f in range(c["T"]):
        for e in (0, 1):
            Pg = pos[f, [j for j in jug if pres[f, j] and c["team_gt"][j] == e]]
            k = (out[:, 0] == f) & (tp == e) & np.isfinite(g).all(1)
            Pp = g[k]
            if len(Pg):
                heat[e][0] += _h(Pg)
            if len(Pp):
                heat[e][1] += _h(Pp)
            a, b = _forma(Pg), _forma(Pp)
            if a is None or b is None:
                continue
            err["centro_m"].append(np.linalg.norm(a[0] - b[0]))
            err["anchura_m"].append(abs(a[1] - b[1]))
            err["largo_m"].append(abs(a[2] - b[2]))
            if a[3] > 1:
                err["area_rel"].append(abs(a[3] - b[3]) / a[3])
    heat_r = [float(np.corrcoef(heat[e][0].ravel(), heat[e][1].ravel())[0, 1]) for e in (0, 1)]

    # --- por jugador
    gt = {}
    for j in jug:
        fr = np.nonzero(pres[:, j])[0]
        gt[j] = (fr, pos[fr, j])
    vis = lambda j: _cinematica(*gt[j])          # noqa: E731
    por_pista = {}
    for t in ids:
        k = np.nonzero(out[:, 1] == t)[0]
        k = k[np.argsort(out[k, 0])]
        por_pista[t] = (out[k, 0].astype(int), g[k], gid[k])
    # «la pista como jugador»
    ingenuo = []
    for j in jug:
        cuenta = {t: int((v[2] == j).sum()) for t, v in por_pista.items()}
        t = max(cuenta, key=cuenta.get)
        if cuenta[t] < 30:
            continue
        ingenuo.append((vis(j), _cinematica(*por_pista[t][:2]), cuenta[t] / max(len(gt[j][0]), 1)))
    # «tramos seguros»: fuera de grupo
    lab = eventos(out, **GRUPO_ELEGIDO)
    geo = geometria_eventos(out, lab)
    o2, tr = cortar_grupos(out, lab, geo)
    seguro = {j: [0.0, 0.0] for j in jug}           # distancia medida, distancia real en los mismos frames
    pureza = [0, 0]
    for t in tr:
        if t["lab"] >= 0:
            continue
        k = t["filas"][np.argsort(o2[t["filas"], 0])]
        fr, gg, gi = o2[k, 0].astype(int), g[k], gid[k]
        if len(fr) < 15 or not (gi >= 0).any():
            continue
        j = int(np.bincount(gi[gi >= 0]).argmax())
        pureza[0] += int((gi == j).sum())
        pureza[1] += int((gi >= 0).sum())
        if j not in seguro:
            continue
        seguro[j][0] += _cinematica(fr, gg)[0]
        m = pres[fr, j]
        seguro[j][1] += _cinematica(fr[m], pos[fr[m], j])[0]
    vg = [vis(j) for j in jug]
    return dict(gt_vmax=[x[1] for x in vg], gt_spr=[x[2] for x in vg], err=err, heat_r=heat_r, ingenuo=ingenuo, seguro=seguro, gt_dist={j: vis(j)[0] for j in jug},
                pureza_segura=pureza,
                equipo_dist=[(sum(vis(j)[0] for j in jug if c["team_gt"][j] == e),
                              sum(_cinematica(*por_pista[t][:2])[0] for t in ids if team_p[t] == e)) for e in (0, 1)])


def main(out_json=Path("outputs/stats/fiabilidad.json")):
    out_json.parent.mkdir(parents=True, exist_ok=True)
    R = {}
    for n in CLIPS:
        R[n] = clip(n)
        print(n, "hecho", flush=True)
    E = {k: np.concatenate([R[n]["err"][k] for n in CLIPS]) for k in R[CLIPS[0]]["err"]}
    ing = [x for n in CLIPS for x in R[n]["ingenuo"]]
    rel = lambda a, b: abs(b - a) / max(a, 1e-6)                                   # noqa: E731
    dist_rel = np.array([rel(a[0], b[0]) for a, b, _ in ing])
    vmax_err = np.array([abs(a[1] - b[1]) for a, b, _ in ing if np.isfinite(a[1]) and np.isfinite(b[1])])
    spr_ok = np.mean([a[2] == b[2] for a, b, _ in ing])
    cob = np.array([x for _, _, x in ing])
    seg = [(m, r, R[n]["gt_dist"][j]) for n in CLIPS for j, (m, r) in R[n]["seguro"].items() if R[n]["gt_dist"][j] > 5]
    seg_rel = np.array([rel(r, m) for m, r, _ in seg if r > 5])
    seg_cob = np.array([r / t for _, r, t in seg])
    eq = [(a, b) for n in CLIPS for a, b in R[n]["equipo_dist"]]
    pz = np.sum([R[n]["pureza_segura"] for n in CLIPS], 0)
    res = {
        "equipo_por_frame": {k: {"mediana": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3),
                                 "frames": len(v)} for k, v in E.items()},
        "verdad": {"vmax_mediana": round(float(np.nanmedian([v for n in CLIPS for v in R[n]["gt_vmax"]])), 2),
                   "jugadores_con_sprint": round(float(np.mean([v > 0 for n in CLIPS for v in R[n]["gt_spr"]])), 3)},
        "mapa_calor_equipo_correlacion": round(float(np.mean([r for n in CLIPS for r in R[n]["heat_r"]])), 3),
        "distancia_total_equipo_error_rel": round(float(np.median([rel(a, b) for a, b in eq])), 3),
        "pista_como_jugador": {"jugadores": len(ing), "distancia_error_rel_mediana": round(float(np.median(dist_rel)), 3),
                               "distancia_error_rel_p90": round(float(np.percentile(dist_rel, 90)), 3),
                               "vmax_error_mediana_ms": round(float(np.median(vmax_err)), 2),
                               "sprints_exactos": round(float(spr_ok), 3),
                               "tiempo_del_jugador_que_cubre_su_pista": round(float(np.median(cob)), 3)},
        "tramos_seguros": {"pureza": round(float(pz[0] / pz[1]), 4),
                           "distancia_error_rel_mediana": round(float(np.median(seg_rel)), 3),
                           "distancia_error_rel_p90": round(float(np.percentile(seg_rel, 90)), 3),
                           "parte_de_la_distancia_real_cubierta": round(float(np.median(seg_cob)), 3)},
    }
    print(json.dumps(res, indent=1, ensure_ascii=False))
    out_json.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
