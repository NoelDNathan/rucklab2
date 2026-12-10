"""Fase 0 del plan de identidad (`docs/plan_identidad.md`): bancos para la capa de identidad probabilística.

    python -m tracking_lab.ident_lab ruido       # receta 1 en los 8 clips de render y ajuste del ruido del laboratorio

1. **Ruido de detección.** Se mide la receta 1 (RF-DETR afinado de la tanda 4, `outputs/tanda6/sim/*/dets30_final.npy`)
   frente al GT de los 8 clips de render: recall por visibilidad, precisión con score ≥ 0,5, cajas sobrantes por tipo
   (en un montón, árbitro, sueltas), IoU de los aciertos y fracción de score bajo. Luego se busca el `DetectorNoise`
   que da lo mismo simulando sobre esos mismos 8 clips (mismas trayectorias, cámara y GT): descenso por coordenadas.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .asociacion import COMPROBAR, ELEGIR, SIM, T6

OUT = Path("outputs/ident")
CLIPS = ELEGIR + COMPROBAR
BINS_VIS = [0.1, 0.3, 0.6, 0.9, 1.01]


# ------------------------------------------------------------------------------------------------ GT y estadística
def cargar_gt(rd: Path):
    """(sim, cam, gt, c): c con los jugadores presentes (como `asociacion.cargar_sim`) y además lo necesario para
    clasificar los errores (visibilidad, árbitros)."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.camera.model import CameraTrack
    from rucksim.tactical.sim import SimResult
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    cam = CameraTrack.load(rd / "camera.npz")
    present = gt.present(0.1, 40.0)
    kind = np.array([a["kind"] for a in sim.agents])
    pj = present & (kind == 0)[None]
    c = {"T": gt.vis.shape[0], "fps": 30, "present": pj,
         "visible": np.where(pj[..., None], gt.visible, np.nan).astype(np.float32),
         "vis": gt.vis, "otros": present & (kind != 0)[None], "visible_todo": gt.visible,
         "team_gt": np.array([a["team"] for a in sim.agents]), "number_gt": np.array([a["number"] for a in sim.agents]),
         "kind": kind}
    return sim, cam, gt, c


def _inter_sobre_det(D, G):
    iw = np.clip(np.minimum(D[:, None, 2], G[None, :, 2]) - np.maximum(D[:, None, 0], G[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(D[:, None, 3], G[None, :, 3]) - np.maximum(D[:, None, 1], G[None, :, 1]), 0, None)
    return iw * ih / np.maximum((D[:, 2] - D[:, 0]) * (D[:, 3] - D[:, 1]), 1e-6)[:, None]


def estadistica(d, c, score_min=0.5):
    """Lo que se compara entre la receta 1 y el ruido simulado."""
    from .diag_cajas import emparejar
    from .trackers.kalman import iou_matrix
    low = float((d[:, 5] < score_min).mean()) if len(d) else 0.0
    d = d[d[:, 5] >= score_min]
    gid, _ = emparejar(d, c)
    pres = c["present"]
    hit = np.zeros_like(pres)
    ok = gid >= 0
    hit[d[ok, 0].astype(int), gid[ok]] = True
    v = c["vis"]
    rec = [float(hit[pres & (v >= a) & (v < b)].mean()) for a, b in zip(BINS_VIS[:-1], BINS_VIS[1:])]
    ious, fp = [], {"monton": 0, "arbitro": 0, "suelta": 0}
    for f in np.unique(d[:, 0]).astype(int):
        k = np.nonzero(d[:, 0] == f)[0]
        km = k[ok[k]]
        if len(km):
            ious += list(np.diag(iou_matrix(d[km, 1:5], c["visible"][f, gid[km]])))
        kf = k[~ok[k]]
        if not len(kf):
            continue
        D = d[kf, 1:5]
        o = np.nonzero(c["otros"][f])[0]
        es_arb = (iou_matrix(D, c["visible_todo"][f, o]).max(1) >= 0.5) if len(o) else np.zeros(len(kf), bool)
        p = np.nonzero(pres[f])[0]
        encima = (_inter_sobre_det(D, c["visible"][f, p]).max(1) >= 0.3) if len(p) else np.zeros(len(kf), bool)
        fp["arbitro"] += int(es_arb.sum())
        fp["monton"] += int((~es_arb & encima).sum())
        fp["suelta"] += int((~es_arb & ~encima).sum())
    T = c["T"]
    return {"recall": float(hit[pres].mean()), "recall_vis": rec, "precision": float(ok.mean()) if len(d) else 0.0,
            "iou": float(np.mean(ious)) if ious else 0.0, "score_bajo": low,
            **{f"fp_{k}_pf": v / T for k, v in fp.items()}}


def media(stats):
    return {k: (list(np.mean([s[k] for s in stats], 0)) if isinstance(stats[0][k], list)
                else float(np.mean([s[k] for s in stats]))) for k in stats[0]}


def perdida(s, r):
    """Distancia entre la estadística simulada `s` y la real `r` (cada término en unidades comparables)."""
    e = sum((a - b) ** 2 for a, b in zip(s["recall_vis"], r["recall_vis"]))
    e += 4 * (s["precision"] - r["precision"]) ** 2 + 2 * (s["iou"] - r["iou"]) ** 2
    e += (s["score_bajo"] - r["score_bajo"]) ** 2
    e += sum(((s[k] - r[k]) / max(r[k], 0.3)) ** 2 * 0.05 for k in ("fp_monton_pf", "fp_arbitro_pf", "fp_suelta_pf"))
    return float(e)


# ------------------------------------------------------------------------------------------------ ruido
BUSQUEDA = {
    "vis50": [0.2, 0.3, 0.4, 0.5, 0.6],
    "vis_slope": [6.0, 9.0, 12.0, 18.0],
    "h50": [8.0, 16.0, 30.0, 45.0],
    "h_slope": [0.03, 0.1, 0.35],
    "jitter": [0.02, 0.035, 0.05, 0.07, 0.09],
    "merge_iou": [0.2, 0.3, 0.45, 0.7],
    "pile_extra": [0.0, 0.02, 0.05, 0.1, 0.2],
    "fp_rate": [0.0, 0.25, 0.6, 1.2],
    "p_ref_detect": [0.1, 0.3, 0.6, 0.9],
}


def simular(clips, cfg, seed=0):
    from rucksim.boxsim.noise import noise_from_dict, simulate_detections
    st = []
    for k, (sim, cam, gt, c) in enumerate(clips):
        d = simulate_detections(sim, cam, gt, noise_from_dict({**cfg, "seed": seed + k}))
        st.append(estadistica(d, c))
    return media(st)


def cmd_ruido(a):
    OUT.mkdir(parents=True, exist_ok=True)
    clips = [cargar_gt(SIM / n) for n in CLIPS]
    real = media([estadistica(np.load(T6 / "sim" / n / "dets30_final.npy"), c) for n, (_, _, _, c) in
                  zip(CLIPS, clips)])
    print("receta 1:", json.dumps(real), flush=True)
    from rucksim.boxsim.noise import YOLO11M_1080
    cfg = {**YOLO11M_1080, "level": 1.0}
    s = simular(clips, cfg)
    mejor = perdida(s, real)
    print(f"inicio {mejor:.4f}", json.dumps(s), flush=True)
    for ronda in range(a.rondas):
        for p, vals in BUSQUEDA.items():
            for v in vals:
                if cfg.get(p) == v:
                    continue
                prueba = {**cfg, p: v}
                s2 = simular(clips, prueba)
                e = perdida(s2, real)
                if e < mejor:
                    mejor, cfg, s = e, prueba, s2
                    print(f"r{ronda} {p}={v} -> {e:.4f}", flush=True)
    # comprobar con otra semilla que no es suerte
    s_otra = simular(clips, cfg, seed=100)
    res = {"receta1": real, "ruido": cfg, "simulado": s, "simulado_otra_semilla": s_otra, "perdida": mejor,
           "perdida_otra_semilla": perdida(s_otra, real), "clips": CLIPS}
    (OUT / "ruido_receta1.json").write_text(json.dumps(res, indent=1))
    print("FINAL", json.dumps(res, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------ partidos largos
LARGOS = Path("outputs/ident/largos")
SEMILLAS = [7100, 7101, 7102]
# A: en alto tras una barandilla (como el iPhone de Hospitalet); B: a ras de campo en la banda opuesta (el Nothing).
# 1280×720 como el render donde se ajustó el ruido (sus umbrales están en píxeles).
CAM_A = dict(width=1280, height=720, height_m=[4.0, 8.0], setback=[3.0, 10.0])
CAM_B = dict(width=1280, height=720, side="lateral_opuesta", height_m=[1.8, 2.5], setback=[2.0, 5.0])


def generar_uno(seed, dur_s=600):
    from rucksim.boxsim.render import render_boxes
    from rucksim.camera.model import CameraTrack
    from rucksim.pipeline import generate_sequence
    sd = LARGOS / f"partido_s{seed}"
    if (sd / "boxes_b.npz").exists():
        return str(sd)
    scn = {"tactical": {"duration_s": dur_s, "start_phase": "kickoff"}, "camera": CAM_A, "camera_b": CAM_B,
           "detectors": {}, "raster_scale": 0.5}
    sim, _, _, _ = generate_sequence(scn, seed, sd, export=False)
    render_boxes(sim, CameraTrack.load(sd / "camera_b.npz"), scale=0.5).save(sd / "boxes_b.npz")
    return str(sd)


def cmd_generar(a):
    from multiprocessing import Pool
    LARGOS.mkdir(parents=True, exist_ok=True)
    with Pool(len(a.semillas)) as p:
        for r in p.imap_unordered(generar_uno, a.semillas):
            print("hecho", r, flush=True)


# ------------------------------------------------------------------------------------------------ pistas sintéticas
H_MIN_DORSAL = 100 * 720 / 1080          # caja ≥ 100 px a 1080p (Hospitalet) = 67 px a 720p
P_LEE = 0.6                              # de las cajas legibles, cuántas lee el lector
PREC_09 = 0.71                           # precisión del lector de Hospitalet con confianza ≥ 0,9
SIMILAR = {0: 8, 1: 7, 2: 7, 3: 8, 4: 1, 5: 6, 6: 8, 7: 1, 8: 3, 9: 8}


def _q_lector():
    """P(acierto) del lector para que la precisión con confianza ≥ 0,9 sea PREC_09 (aciertos ~ Beta(9; 1,2), fallos
    ~ Beta(5; 2))."""
    from scipy.stats import beta
    a, b = beta(9, 1.2).sf(0.9), beta(5, 2).sf(0.9)
    return PREC_09 * b / (a * (1 - PREC_09) + PREC_09 * b)


def _numero_mal(n, rng):
    u = rng.random()
    if u < 0.4 and n >= 10:
        return int(str(n)[rng.integers(0, 2)])                 # se pierde una cifra
    if u < 0.7:
        s = str(n)
        k = rng.integers(0, len(s))
        return int(s[:k] + str(SIMILAR[int(s[k])]) + s[k + 1:]) or 1
    return int(rng.integers(1, 24))


def pistas(sim, cam, gt, d, seed=0, sig_s=0.6, sig_f=0.5, sig_team=1.0, dim=64, dim_h=32, tau_s=4.0, k_id=0.6):
    """Pruebas sintéticas por detección (filas de `d`), como las de verdad pero con su verdad al lado.

    Cada caja mezcla a los agentes que cubre con peso w_j = (área de la caja tapada por la parte visible de j) / área de
    la caja: así la contaminación en los contactos sale de la geometría.
    - re-ID `E`: Σ w_j (prototipo_j + ruido lento_j(t)) + ruido rápido; prototipos cerca de los de su equipo
      (compañeros con coseno ~0,6 con k_id 0,6). El ruido lento (AR(1), τ = `tau_s`) no se cancela al promediar un
      tramo.
    - histograma `Hh` (para la unión de v3): lo mismo, casi solo equipo.
    - dorsal (número, confianza): fuente elegida ∝ w entre los que dan la espalda; legible si visibilidad ≥ 0,6 y caja
      ≥ H_MIN_DORSAL. Lector con precisión PREC_09 a confianza ≥ 0,9; algunas lecturas espurias de cajas ilegibles.
    - color: P(equipo 1) = σ(3 Σ w_j s_j + ruido), s = ±1 por equipo; P(árbitro) con el verde.
    Devuelve dict de arrays alineados con `d` y la verdad (dueño, su peso, número leído de quién, si el dueño es
    legible: para el oráculo de dorsal perfecto)."""
    from rucksim.boxsim.noise import back_visible
    rng = np.random.default_rng(seed)
    N = gt.vis.shape[1]
    kind = np.array([a["kind"] for a in sim.agents])
    team = np.array([a["team"] for a in sim.agents])
    num = np.array([a["number"] for a in sim.agents])
    present = gt.present(0.1, 40.0)

    def unit(x):
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

    def protos(d_, k_team, k_id):
        tdir = unit(rng.standard_normal((3, d_)))               # equipo 0, equipo 1, árbitros
        g = np.where(kind == 0, team.clip(0, 1), 2)
        return unit(k_team * tdir[g] + k_id * unit(rng.standard_normal((N, d_))))

    P, Ph = protos(dim, 0.8, k_id), protos(dim_h, 0.95, 0.3)
    alpha = np.exp(-1 / (tau_s * 30))
    S, Sh = np.zeros((N, dim)), np.zeros((N, dim_h))
    q = _q_lector()
    M = len(d)
    E = np.zeros((M, dim), np.float32)
    Hh = np.zeros((M, dim_h), np.float32)
    dor = np.full((M, 2), -1.0, np.float32)
    col = np.zeros((M, 2), np.float32)
    dueno = np.full(M, -1)
    w_dueno = np.zeros(M, np.float32)
    fuente = np.full(M, -1)
    leg_dueno = np.zeros(M, bool)               # el dueño de la caja se ve de espaldas y es legible (oráculo)
    orden = np.argsort(d[:, 0], kind="stable")
    cortes = np.searchsorted(d[orden, 0], np.arange(gt.vis.shape[0] + 1))
    for f in range(gt.vis.shape[0]):
        S = alpha * S + np.sqrt(1 - alpha ** 2) * rng.standard_normal(S.shape) * sig_s / np.sqrt(dim)
        Sh = alpha * Sh + np.sqrt(1 - alpha ** 2) * rng.standard_normal(Sh.shape) * 1.2 * sig_s / np.sqrt(dim_h)
        k = orden[cortes[f]:cortes[f + 1]]
        if not len(k):
            continue
        p = np.nonzero(present[f])[0]
        W = _inter_sobre_det(d[k, 1:5], gt.visible[f, p]) if len(p) else np.zeros((len(k), 0))
        W = W / np.maximum(W.sum(1, keepdims=True), 1.0)
        E[k] = W @ (P[p] + S[p]) + sig_f / np.sqrt(dim) * rng.standard_normal((len(k), dim))
        Hh[k] = W @ (Ph[p] + Sh[p]) + sig_f / np.sqrt(dim_h) * rng.standard_normal((len(k), dim_h))
        s = W @ np.where(kind[p] == 0, 2.0 * team[p].clip(0, 1) - 1, 0.0) if len(p) else np.zeros(len(k))
        col[k, 0] = 1 / (1 + np.exp(-(3.0 * s + sig_team * rng.standard_normal(len(k)))))
        wr = W @ (kind[p] != 0).astype(float) if len(p) else np.zeros(len(k))
        col[k, 1] = 1 / (1 + np.exp(-(5.0 * wr - 2.5 + rng.standard_normal(len(k)))))
        for a, r in enumerate(k):
            if not W.shape[1] or W[a].max() < 0.3:
                continue
            j = p[int(W[a].argmax())]
            dueno[r], w_dueno[r] = j, W[a].max()
            espalda = [(p[b], W[a, b]) for b in np.nonzero(W[a] >= 0.2)[0]
                       if kind[p[b]] == 0 and back_visible(sim, cam, f, p[b])]
            legible = False
            bj = gt.visible[f, j]
            leg_dueno[r] = (any(x[0] == j for x in espalda) and gt.vis[f, j] >= 0.6
                            and (bj[3] - bj[1]) >= H_MIN_DORSAL)
            if espalda:
                ws = np.array([x[1] for x in espalda])
                src = espalda[rng.choice(len(espalda), p=ws / ws.sum())][0]
                b = gt.visible[f, src]
                legible = gt.vis[f, src] >= 0.6 and (b[3] - b[1]) >= H_MIN_DORSAL
            if legible and rng.random() < P_LEE:
                bien = rng.random() < q
                dor[r] = [num[src] if bien else _numero_mal(int(num[src]), rng),
                          rng.beta(9, 1.2) if bien else rng.beta(5, 2)]
                fuente[r] = src
            elif kind[j] == 0 and rng.random() < 0.03:
                dor[r] = [int(rng.integers(1, 24)), rng.beta(5, 2)]
    E = unit(E - E.mean(0))
    Hh = unit(Hh - Hh.mean(0))
    return {"E": E, "Hh": Hh, "dorsal": dor, "color": col, "dueno": dueno, "w_dueno": w_dueno, "fuente": fuente,
            "legible_dueno": leg_dueno}


def equipo_col(col, umbral=0.7):
    """Columna de equipo para el tracker (como el clasificador de color con rechazo): 0, 1 o −1."""
    t = np.full(len(col), -1.0, np.float32)
    t[col[:, 0] >= umbral] = 1
    t[col[:, 0] <= 1 - umbral] = 0
    t[col[:, 1] >= 0.5] = -1
    return t


# ------------------------------------------------------------------------------------------------ v3 y tramos
def _recortar(gt, T):
    import copy
    g = copy.copy(gt)
    for k in ("vis", "visible", "amodal", "area", "in_frame"):
        setattr(g, k, getattr(gt, k)[:T])
    return g


def cargar_largo(sd: Path, camara="A", T=None):
    """(sim, cam, gt, c) de un partido largo y una cámara, como `cargar_gt`."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.camera.model import CameraTrack
    from rucksim.tactical.sim import SimResult
    sim = SimResult.load(sd)
    cam = CameraTrack.load(sd / ("camera.npz" if camara == "A" else "camera_b.npz"))
    gt = BoxGT.load(sd / ("boxes.npz" if camara == "A" else "boxes_b.npz"))
    if T:
        gt = _recortar(gt, T)
    present = gt.present(0.1, 40.0)
    kind = np.array([a["kind"] for a in sim.agents])
    pj = present & (kind == 0)[None]
    c = {"T": gt.vis.shape[0], "fps": 30, "present": pj,
         "visible": np.where(pj[..., None], gt.visible, np.nan).astype(np.float32), "vis": gt.vis,
         "otros": present & (kind != 0)[None], "visible_todo": gt.visible,
         "team_gt": np.array([a["team"] for a in sim.agents]), "number_gt": np.array([a["number"] for a in sim.agents]),
         "kind": kind}
    return sim, cam, gt, c


def ruido_ajustado():
    return json.loads((OUT / "ruido_receta1.json").read_text())["ruido"]


def correr_v3(sim, cam, gt, c, ruido, seed, sig_s, sig_team=1.0, grupo=None, tau_s=4.0, k_id=0.6):
    """Detecciones con el ruido de la receta 1, pistas sintéticas, v3, eventos de grupo y tramos."""
    from rucksim.boxsim.noise import noise_from_dict, simulate_detections

    from .eval_mejoras import best_pipeline_v3
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .grupos import GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, info_tramos
    d = simulate_detections(sim, cam, gt, noise_from_dict({**ruido, "seed": seed}))
    pz = pistas(sim, cam, gt, d, seed=seed + 1, sig_s=sig_s, sig_team=sig_team, tau_s=tau_s, k_id=k_id)
    d[:, 6] = equipo_col(pz["color"])
    d[:, 7] = -1                                  # el número va aparte, con su lector simulado
    Hs = [None] + [cam.image_to_image(f - 1, f) for f in range(1, c["T"])]
    thr, _ = eer_threshold(*self_pairs(d, pz["E"]))
    out = np.asarray(best_pipeline_v3(c, d, pz["E"], pz["Hh"], thr, Hs), float)[:, :6]
    lab = eventos(out, **(grupo or GRUPO_ELEGIDO))
    geo = geometria_eventos(out, lab)
    o, tr = cortar_grupos(out, lab, geo)
    info_tramos(o, tr, geo, d, pz["E"])
    return d, pz, out, lab, o, tr


def auc_largo(c, d, pz, E=None, dt_s=30.0, n=200_000, seed=0):
    """AUC del coseno del re-ID entre cajas de compañeros separadas ≥ `dt_s` (como la prueba 0 de Hospitalet:
    `clean` 0,57–0,60): positivos = mismo jugador."""
    from sklearn.metrics import roc_auc_score
    E = pz["E"] if E is None else E
    jug = (pz["dueno"] >= 0) & (pz["w_dueno"] >= 0.5) & (c["kind"][pz["dueno"].clip(0)] == 0)
    k = np.flatnonzero(jug)
    rng = np.random.default_rng(seed)
    i, j = rng.choice(k, n), rng.choice(k, n)
    du, tg = pz["dueno"], c["team_gt"]
    ok = (np.abs(d[i, 0] - d[j, 0]) >= dt_s * c["fps"]) & (tg[du[i]] == tg[du[j]])
    i, j = i[ok], j[ok]
    y = du[i] == du[j]
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, np.sum(E[i] * E[j], 1)))


def medir(c, d, pz, out, o, tr):
    from .eval_real import track_quality
    from .grupos import acierto_salida, resumen
    from .oraculo_cortes import pureza
    pur = pureza(c, o)
    maj = {t["id"]: pur.get(t["id"], (0, 0, -1))[2] for t in tr}
    ok, m, az = acierto_salida(o, tr, maj)
    tg = c["team_gt"]
    jug = (pz["dueno"] >= 0) & (pz["w_dueno"] >= 0.5) & (c["kind"][pz["dueno"].clip(0)] == 0)
    acc_col = float(((pz["color"][jug, 0] > 0.5) == (tg[pz["dueno"][jug]] == 1)).mean())
    lect = pz["dorsal"][:, 0] >= 0
    alta = lect & (pz["dorsal"][:, 1] >= 0.9)
    num = c["number_gt"]
    bien = lect & (pz["fuente"] >= 0) & (pz["dorsal"][:, 0] == num[pz["fuente"].clip(0)])
    del_dueno = lect & (pz["dueno"] >= 0) & (pz["dorsal"][:, 0] == num[pz["dueno"].clip(0)])
    pur_v = [v[0] / max(v[1], 1) for v in pur.values()] if pur else [0]
    return {"v3": resumen(track_quality(c, out)), "salida": [ok, m, round(az, 2)],
            "auc_largo": round(auc_largo(c, d, pz), 3),
            "acierto_salida": round(ok / max(m, 1), 3), "tramos": len(tr),
            "color_acierto": round(acc_col, 3), "lecturas_por_caja": round(float(lect.mean()), 4),
            "precision_lector_09": round(float(bien[alta].sum() / max(alta.sum(), 1)), 3),
            "lectura_del_dueno_09": round(float(del_dueno[alta].sum() / max(alta.sum(), 1)), 3)}


OBJ_SALIDA, OBJ_AUC = 0.68, 0.585       # clean: acierto a la salida en el render; AUC entre compañeros en Hospitalet


def _cal_uno(args):
    s, tau, kid, sig_team, frames, partidos = args
    filas = []
    for k, sd in enumerate(sorted(LARGOS.glob("partido_s*"))[:partidos]):
        sim, cam, gt, c = cargar_largo(sd, "A", T=frames)
        d, pz, out, lab, o, tr = correr_v3(sim, cam, gt, c, ruido_ajustado(), 11 + k, s, sig_team, tau_s=tau, k_id=kid)
        filas.append(medir(c, d, pz, out, o, tr))
    ok = sum(f["salida"][0] for f in filas)
    m = sum(f["salida"][1] for f in filas)
    return f"{s}_{tau}_{kid}", {"sig_s": s, "tau_s": tau, "k_id": kid, "acierto_salida": round(ok / max(m, 1), 3),
                                "casos": m, "auc_largo": round(float(np.nanmean([f["auc_largo"] for f in filas])), 3),
                                "color": round(float(np.mean([f["color_acierto"] for f in filas])), 3),
                                "filas": filas}


def cmd_calibrar(a):
    """Re-ID sintético: (σ, τ) del ruido lento para el acierto a la salida de `clean` (0,68, azar ~0,15) y k_id (lo
    que se parecen los compañeros) para su AUC entre compañeros a ≥ 30 s (Hospitalet, prueba 0: 0,57–0,60)."""
    import itertools
    from multiprocessing import Pool
    tareas = [(s, t, k, a.sig_team, a.frames, a.partidos)
              for s, t, k in itertools.product(a.sigmas, a.taus, a.kids)]
    res = {}
    with Pool(a.procesos) as p:
        for n, r in p.imap_unordered(_cal_uno, tareas):
            res[n] = r
            print(n, "salida", r["acierto_salida"], "auc", r["auc_largo"], "color", r["color"],
                  "HOTA", [f["v3"]["HOTA"] for f in r["filas"]], flush=True)
            (OUT / "calibrar_reid.json").write_text(json.dumps(res, indent=1))
    s = min(res, key=lambda k: abs(res[k]["acierto_salida"] - OBJ_SALIDA) / 0.05
            + abs(res[k]["auc_largo"] - OBJ_AUC) / 0.03)
    r = res[s]
    elegido = {"sig_s": r["sig_s"], "tau_s": r["tau_s"], "k_id": r["k_id"], "sig_team": a.sig_team,
               "acierto_salida": r["acierto_salida"], "auc_largo": r["auc_largo"], "color": r["color"],
               "objetivo": "acierto a la salida 0,68 (clean, render); AUC entre compañeros ≥ 30 s 0,57–0,60 "
                           "(clean, Hospitalet); color 0,92"}
    (OUT / "pistas.json").write_text(json.dumps(elegido, indent=1))
    print("ELEGIDO", elegido, flush=True)


def tramos_uno(args):
    import pickle
    k, sd, cam_n = args
    cal = json.loads((OUT / "pistas.json").read_text())
    sim, cam, gt, c = cargar_largo(Path(sd), cam_n)
    d, pz, out, lab, o, tr = correr_v3(sim, cam, gt, c, ruido_ajustado(), 100 + 10 * k + (cam_n == "B"),
                                       cal["sig_s"], cal["sig_team"], tau_s=cal["tau_s"], k_id=cal["k_id"])
    np.savez_compressed(Path(sd) / f"ident_{cam_n}.npz", d=d, out=out, lab=lab, o=o, **pz)
    with open(Path(sd) / f"tramos_{cam_n}.pkl", "wb") as f:
        pickle.dump(tr, f)
    return f"{Path(sd).name}_{cam_n}", medir(c, d, pz, out, o, tr)


def cmd_tramos(a):
    """Los 3 partidos × 2 cámaras listos para la fase 1: detecciones, pruebas, v3, eventos de grupo y tramos."""
    from multiprocessing import Pool
    tareas = [(k, str(sd), cn) for k, sd in enumerate(sorted(LARGOS.glob("partido_s*"))) for cn in ("A", "B")]
    res = {}
    with Pool(a.procesos) as p:
        for n, m in p.imap_unordered(tramos_uno, tareas):
            res[n] = m
            print(n, json.dumps(m), flush=True)
    (OUT / "tramos_largos.json").write_text(json.dumps(dict(sorted(res.items())), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="orden", required=True)
    r = sp.add_parser("ruido")
    r.add_argument("--rondas", type=int, default=2)
    g = sp.add_parser("generar")
    g.add_argument("--semillas", type=int, nargs="+", default=SEMILLAS)
    c = sp.add_parser("calibrar")
    c.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    c.add_argument("--taus", type=float, nargs="+", default=[0.5, 1.0])
    c.add_argument("--kids", type=float, nargs="+", default=[0.3, 0.6])
    c.add_argument("--sig-team", type=float, default=2.0)
    c.add_argument("--frames", type=int, default=5400)
    c.add_argument("--partidos", type=int, default=1)
    c.add_argument("--procesos", type=int, default=3)
    t = sp.add_parser("tramos")
    t.add_argument("--procesos", type=int, default=3)
    a = ap.parse_args()
    {"ruido": cmd_ruido, "generar": cmd_generar, "calibrar": cmd_calibrar, "tramos": cmd_tramos}[a.orden](a)


if __name__ == "__main__":
    main()
