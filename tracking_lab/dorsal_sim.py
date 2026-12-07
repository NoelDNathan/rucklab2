"""El dorsal como pista de identidad, medido en el banco de simulación (8 clips de la tanda 4, 720p, cámara baja,
detecciones RF-DETR de la tanda 6).

1. `leer`: el lector de dorsales (`tracking_lab.dorsal`, entrenado en la tanda 2 con personas MPFB) sobre cada
   detección → `outputs/tanda6/sim/<clip>/dorsal.npy` (número, p_legible, confianza).
2. `medir`: precisión de las lecturas frente al dorsal verdadero (detección emparejada con el GT, IoU ≥ 0,5), por
   umbral y por alto de caja. El umbral (confianza y alto mínimo) se elige en ELEGIR —la máxima cantidad de lecturas
   buenas con precisión ≥ 0,95— y se comprueba en COMPROBAR. Cobertura por jugador en ventanas de 5 s.
3. `union`: el dorsal dentro de la asociación, frente a v3:
   - identidad global por dorsal (`identidad_dorsal.relabel_by_numbers`) sobre la salida de v3;
   - cortar en los contactos + unir (`asociacion.unir`) con un término de dorsal (rebaja si coincide, veto si no);
   - oráculos: el número verdadero en las cajas que el lector da por legibles (lector perfecto) y en todas las
     cajas emparejadas (dorsal siempre visible), para saber cuánto vale mejorar el lector.

    python -m tracking_lab.dorsal_sim leer --modelo outputs/modelos/dorsal_mpfb/dorsal.pt
    python -m tracking_lab.dorsal_sim medir --out docs/tracking/sim_dorsal_lecturas.json
    python -m tracking_lab.dorsal_sim union --lecturas docs/tracking/sim_dorsal_lecturas.json \
        --out docs/tracking/sim_dorsal_union.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .asociacion import COMPROBAR, ELEGIR, SIM, T6, cargar_sim, cortar_v2, tramos_info
from .trackers.kalman import iou_matrix

UMBRALES = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99)
ALTOS = (0, 40, 50, 60, 80, 100)
BINS_ALTO = (0, 40, 60, 80, 120, 10_000)
MODOS = ("lector", "lector_perfecto", "geometria", "siempre")


# ------------------------------------------------------------------------------------------------ lectura
def leer_clip(n, modelo, bs=512, sufijo="", alto_min=0):
    """`alto_min`: solo se leen las cajas con ese alto o más (las demás quedan como no legibles: número −1)."""
    from .dorsal import DorsalNet, torso_crop
    rd, t6 = SIM / n, T6 / "sim" / n
    d = np.load(t6 / "dets30_final.npy")
    fr = sorted((rd / "frames30").glob("*.jpg"))
    net = DorsalNet.load(modelo)
    P = np.zeros((len(d), 3), np.float32)
    P[:, 0] = -1
    orden = np.argsort(d[:, 0], kind="stable")
    orden = orden[(d[orden, 4] - d[orden, 2]) >= alto_min]
    X, idx, cur, img = [], [], -1, None
    for j in orden:
        f = int(d[j, 0])
        if f != cur:
            cur, img = f, cv2.imread(str(fr[f]))
        X.append(torso_crop(img, d[j, 1:5], size=net.size))
        idx.append(j)
        if len(X) == bs:
            P[idx] = net.predict(np.array(X))
            X, idx = [], []
    if X:
        P[idx] = net.predict(np.array(X))
    np.save(t6 / f"dorsal{sufijo}.npy", P)
    return P


# ------------------------------------------------------------------------------------------------ verdad
def verdad(n):
    """Por detección: jugador del GT (−1 si no empareja), su dorsal y equipo, ángulo de la espalda a la cámara."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    rd = SIM / n
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    present = gt.present(0.1, 40.0)
    kind = np.array([a["kind"] for a in sim.agents])
    present[:, kind != 0] = False
    d = np.load(T6 / "sim" / n / "dets30_final.npy")
    gid = np.full(len(d), -1)
    for f in range(present.shape[0]):
        k = np.nonzero(d[:, 0] == f)[0]
        p = np.nonzero(present[f])[0]
        if not len(k) or not len(p):
            continue
        iou = iou_matrix(d[k, 1:5], gt.visible[f, p])
        r, c = linear_sum_assignment(-iou)
        ok = iou[r, c] >= 0.5
        gid[k[r[ok]]] = p[c[ok]]
    num = np.array([a["number"] for a in sim.agents])
    team = np.array([a["team"] for a in sim.agents])
    cam = np.load(rd / "camera.npz")["center"][:2]
    z = np.load(rd / "tactical.npz")
    ang = np.full(len(d), np.nan)
    m = gid >= 0
    f, g = d[m, 0].astype(int), gid[m]
    h = z["heading"][f, g]
    a_cam = cam[None] - z["pos"][f, g, :2]
    a_cam /= np.linalg.norm(a_cam, axis=1, keepdims=True) + 1e-9
    espalda = -np.c_[np.cos(h), np.sin(h)]
    ang[m] = np.degrees(np.arccos(np.clip((espalda * a_cam).sum(1), -1, 1)))
    vis = np.zeros(len(d))
    vis[m] = gt.vis[f, g]
    return {"d": d, "gid": gid, "num": np.where(m, num[np.maximum(gid, 0)], -1),
            "team": np.where(m, team[np.maximum(gid, 0)], -1), "ang": ang, "vis": vis, "present": present,
            "alto": d[:, 4] - d[:, 2]}


def _usa(P, thr, hmin, alto):
    return (P[:, 1] >= 0.5) & (P[:, 2] >= thr) & (alto >= hmin)


def tabla(V, P, thr, hmin):
    u = _usa(P, thr, hmin, V["alto"])
    m = V["gid"] >= 0
    ok = u & m & (P[:, 0] == V["num"])
    return {"lecturas": int(u.sum()), "fraccion": float(u.mean()), "buenas": int(ok.sum()),
            "precision_emparejadas": float(ok.sum() / max((u & m).sum(), 1)),
            "lecturas_sin_emparejar": int((u & ~m).sum())}


def cobertura(V, P, thr, hmin, ventana=150, min_presente=30):
    """Ventanas de 5 s de cada jugador presente ≥ 1 s: con alguna lectura (buena) suya."""
    u = _usa(P, thr, hmin, V["alto"]) & (V["gid"] >= 0)
    ok = u & (P[:, 0] == V["num"])
    pres = V["present"]
    T = pres.shape[0]
    n = alguna = buena = 0
    f = V["d"][:, 0].astype(int)
    for w0 in range(0, T - ventana + 1, ventana):
        en = (f >= w0) & (f < w0 + ventana)
        for g in np.nonzero(pres[w0:w0 + ventana].sum(0) >= min_presente)[0]:
            s = en & (V["gid"] == g)
            n += 1
            alguna += int(u[s].any())
            buena += int(ok[s].any())
    return {"ventanas": n, "con_lectura": alguna / max(n, 1), "con_lectura_buena": buena / max(n, 1)}


def cmd_medir(a):
    res = {"clips": {}, "rejilla_elegir": []}
    data = {}
    for n in ELEGIR + COMPROBAR:
        V = verdad(n)
        P = np.load(T6 / "sim" / n / f"dorsal{a.sufijo}.npy")
        data[n] = (V, P)
        m = V["gid"] >= 0
        r = {"detecciones": int(len(P)), "emparejadas": int(m.sum()),
             "espalda_le_75": float(np.nanmean(V["ang"][m] <= 75)),
             "p_legible_media": float(P[:, 1].mean()),
             "umbral": {str(t): tabla(V, P, t, 0) for t in UMBRALES}}
        # legibilidad según el lector frente a la geometría (espalda a la cámara)
        leg = P[:, 1] >= 0.5
        r["lector_legible_con_espalda"] = float(leg[m & (V["ang"] <= 75)].mean()) if (m & (V["ang"] <= 75)).any() \
            else None
        r["lector_legible_de_frente"] = float(leg[m & (V["ang"] > 105)].mean()) if (m & (V["ang"] > 105)).any() \
            else None
        res["clips"][n] = r
        print(n, {t: (r["umbral"][str(t)]["fraccion"], round(r["umbral"][str(t)]["precision_emparejadas"], 3))
                  for t in (0.5, 0.9, 0.99)}, flush=True)

    def junta(clips, thr, hmin):
        q = [tabla(*data[n], thr, hmin) for n in clips]
        b = sum(x["buenas"] for x in q)
        e = sum(x["lecturas"] - x["lecturas_sin_emparejar"] for x in q)
        tot = sum(len(data[n][1]) for n in clips)
        return {"thr": thr, "hmin": hmin, "lecturas": sum(x["lecturas"] for x in q), "buenas": b,
                "precision": b / max(e, 1), "fraccion": sum(x["lecturas"] for x in q) / max(tot, 1),
                "sin_emparejar": sum(x["lecturas_sin_emparejar"] for x in q)}

    for thr, hmin in itertools.product(UMBRALES, ALTOS):
        res["rejilla_elegir"].append(junta(ELEGIR, thr, hmin))
    validos = [r for r in res["rejilla_elegir"] if r["precision"] >= a.precision_min and r["buenas"] > 0]
    if validos:
        best = max(validos, key=lambda r: r["buenas"])
    else:                                  # ninguna llega: la de más precisión
        best = max(res["rejilla_elegir"], key=lambda r: (r["precision"], r["buenas"]))
    res["elegido"] = {"thr": best["thr"], "hmin": best["hmin"], "precision_min": a.precision_min,
                      "elegir": best, "comprobar": junta(COMPROBAR, best["thr"], best["hmin"])}
    print("ELEGIDO", res["elegido"], flush=True)
    # precisión por alto de caja con el umbral elegido, y cobertura por jugador
    res["por_alto"] = {}
    for lo, hi in zip(BINS_ALTO[:-1], BINS_ALTO[1:]):
        b = l_ = e = 0
        for n in ELEGIR + COMPROBAR:
            V, P = data[n]
            s = (V["alto"] >= lo) & (V["alto"] < hi)
            u = _usa(P, best["thr"], 0, V["alto"]) & s
            m = V["gid"] >= 0
            b += int((u & m & (P[:, 0] == V["num"])).sum())
            e += int((u & m).sum())
            l_ += int(s.sum())
        res["por_alto"][f"{lo}-{hi}"] = {"cajas": l_, "lecturas": e, "fraccion": e / max(l_, 1),
                                         "precision": b / max(e, 1)}
    res["cobertura"] = {n: cobertura(*data[n], best["thr"], best["hmin"]) for n in ELEGIR + COMPROBAR}
    print("por alto", res["por_alto"], flush=True)
    print("cobertura", {n: round(v["con_lectura_buena"], 3) for n, v in res["cobertura"].items()}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ unión
def lecturas_en_dets(d, P, V, modo, thr, hmin):
    """Columna 7 de las detecciones: dorsal leído (−1 si no se usa). `modo`:
    - `lector`: lo que lee el lector con el umbral elegido;
    - `lector_perfecto`: el número verdadero donde el lector dice «legible» con ese umbral;
    - `geometria`: el número verdadero de espaldas a la cámara (≤ 60°), caja ≥ 60 px y visible ≥ 60 %: lo que
      se lee a ojo en estos renders (`docs/real_prueba1.md`), o sea, un lector bueno;
    - `siempre`: el número verdadero de toda caja emparejada."""
    d = d.copy()
    alto = d[:, 4] - d[:, 2]
    if modo == "lector":
        d[:, 7] = np.where(_usa(P, thr, hmin, alto), P[:, 0], -1)
    elif modo == "lector_perfecto":                 # el lector acierta siempre que dice «legible»
        d[:, 7] = np.where(_usa(P, thr, hmin, alto) & (V["gid"] >= 0), V["num"], -1)
    elif modo == "geometria":
        ok = (V["gid"] >= 0) & (V["ang"] <= 60) & (alto >= 60) & (V["vis"] >= 0.6)
        d[:, 7] = np.where(ok, V["num"], -1)
    elif modo == "siempre":                          # el dorsal de toda caja emparejada
        d[:, 7] = np.where(V["gid"] >= 0, V["num"], -1)
    return d


def dorsal_tramos(o, d, min_reads=3, purity=0.7):
    from .identidad_dorsal import _majority, reads_for_tracks
    _, num = reads_for_tracks(o, d)
    lab = {}
    for t in np.unique(o[:, 1]).astype(int):
        lab[t] = _majority(num[o[:, 1] == t], min_reads, purity)
    return lab


def unir_dorsal(o, info, fps, lab, w_dorsal=1.0, veto=True, max_gap_dorsal_s=None, **kw):
    """`asociacion.unir` con el dorsal del tramo: rebaja `w_dorsal` si coincide; veto (o +w_dorsal) si difiere.
    Con `max_gap_dorsal_s`, dos tramos con el mismo dorsal se pueden unir con huecos más largos y sin límite de
    distancia (el dorsal y el equipo ya los identifican)."""
    from .asociacion import unir
    ids = sorted(info)
    nums = np.array([lab.get(t, -1) for t in ids])
    tm = np.array([info[t]["team"] for t in ids])
    f0 = np.array([info[t]["f0"] for t in ids], float)
    f1 = np.array([info[t]["f1"] for t in ids], float)
    ambos = (nums[:, None] >= 0) & (nums[None, :] >= 0)
    igual = ambos & (nums[:, None] == nums[None, :])
    difiere = ambos & ~igual
    extra = np.where(igual, -w_dorsal, np.where(difiere, w_dorsal, 0.0))
    permitir = None
    if max_gap_dorsal_s:
        gap = f0[None, :] - f1[:, None]
        compat = ~((tm[:, None] >= 0) & (tm[None, :] >= 0) & (tm[:, None] != tm[None, :]))
        permitir = igual & compat & (gap <= max_gap_dorsal_s * fps)
    return unir(o, info, fps, coste_extra=extra, permitir=permitir, vetar=difiere if veto else None, **kw)


def cmd_union(a):
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import track_quality
    from .identidad_dorsal import relabel_by_numbers
    sel = json.loads(Path(a.lecturas).read_text())["elegido"]
    thr, hmin = sel["thr"], sel["hmin"]
    cfg = json.loads(Path(a.asociacion).read_text())["elegida"]
    res = {"thr": thr, "hmin": hmin, "asociacion": cfg, "modo_rejilla": a.modo_rejilla, "clips": {}}
    clips = {}
    for n in ELEGIR + COMPROBAR:
        c, d, Ec, Hh, thr_e, Hs = cargar_sim(SIM / n, a.emb)
        V = verdad(n)
        P = np.load(T6 / "sim" / n / f"dorsal{a.sufijo}.npy")
        out = np.asarray(best_pipeline_v3(c, d, Ec, Hh, thr_e, Hs), float)[:, :6]
        o, tipo = cortar_v2(out, **cfg["corte"])
        info = tramos_info(o, tipo, d, Ec, Hs, 30)
        clips[n] = (c, d, V, P, out, o, info)
        print("cargado", n, flush=True)

    def q(c, x):
        r = track_quality(c, x)
        return {k: float(r[k]) for k in ("HOTA", "AssA", "DetA", "IDF1", "cambios_id_por_jugador")}

    # rejilla en ELEGIR con las lecturas de `a.modo_rejilla` (por defecto `geometria`, un lector bueno: con el lector
    # actual casi no hay lecturas y la rejilla no distinguiría nada); los demás modos se miden con lo elegido
    rej = []
    combos = [dict(w_dorsal=w, veto=v, max_gap_dorsal_s=g, min_reads=mr)
              for w, v, g, mr in itertools.product((0.5, 1.0, 2.0), (True, False), (None, 20.0), (2, 3, 5))]
    D = {n: {m: lecturas_en_dets(clips[n][1], clips[n][3], clips[n][2], m, thr, hmin)
             for m in MODOS} for n in clips}
    labs = {}
    for n in clips:
        for m in D[n]:
            for mr in (2, 3, 5):
                labs[n, m, mr] = dorsal_tramos(clips[n][5], D[n][m], min_reads=mr)
    for cb in combos:
        mr = cb["min_reads"]
        kw = {k: v for k, v in cb.items() if k != "min_reads"}
        v = [q(clips[n][0], unir_dorsal(clips[n][5], clips[n][6], 30, labs[n, a.modo_rejilla, mr], **kw,
                                                    **cfg["union"]))
             for n in ELEGIR]
        rej.append({**cb, **{k: float(np.mean([x[k] for x in v])) for k in v[0]}})
    rej.sort(key=lambda r: -(r["HOTA"] + r["IDF1"]))
    res["rejilla_union"] = rej
    best = {k: rej[0][k] for k in ("w_dorsal", "veto", "max_gap_dorsal_s", "min_reads")}
    print("mejor unión con dorsal en ELEGIR:", rej[0], flush=True)
    res["union_elegida"] = best
    kw = {k: v for k, v in best.items() if k != "min_reads"}
    from .asociacion import unir
    for n, (c, d, V, P, out, o, info) in clips.items():
        r = {"v3": q(c, out), "cortar_unir": q(c, unir(o, info, 30, **cfg["union"]))}
        for m in MODOS:
            r[f"v3+identidad_{m}"] = q(c, relabel_by_numbers(out, D[n][m]))
            r[f"cortar_unir_dorsal_{m}"] = q(c, unir_dorsal(o, info, 30, labs[n, m, best["min_reads"]], **kw,
                                                            **cfg["union"]))
        r["tramos_con_dorsal"] = {m: float(np.mean([v >= 0 for v in labs[n, m, best["min_reads"]].values()]))
                                  for m in MODOS}
        r["filas_con_lectura"] = {m: float((D[n][m][:, 7] >= 0).mean()) for m in MODOS}
        res["clips"][n] = r
        print(n, {k: round(v["HOTA"], 3) for k, v in r.items() if "HOTA" in v}, flush=True)
    for nombre, grupo in (("elegir", ELEGIR), ("comprobar", COMPROBAR)):
        claves = [k for k, v in res["clips"][grupo[0]].items() if "HOTA" in v]
        res[f"media_{nombre}"] = {k: {x: float(np.mean([res["clips"][n][k][x] for n in grupo]))
                                      for x in ("HOTA", "AssA", "IDF1", "cambios_id_por_jugador")} for k in claves}
        print("MEDIA", nombre, {k: (round(v["HOTA"], 3), round(v["IDF1"], 3)) for k, v in
                                res[f"media_{nombre}"].items()}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ reentrenar
DIGITO = 0.12      # alto de las cifras / alto de la caja (medido a ojo en los renders veo2)


def angulo_espalda(heading, pos, cam):
    a_cam = cam[None] - pos[:, :2]
    a_cam /= np.linalg.norm(a_cam, axis=1, keepdims=True) + 1e-9
    espalda = -np.c_[np.cos(heading), np.sin(heading)]
    return np.degrees(np.arccos(np.clip((espalda * a_cam).sum(1), -1, 1)))


def muestras_lote(renders, max_neg_por_pos=1.0, seed=0):
    """Recortes del torso etiquetados por geometría en el lote de la tanda 4 (veo2, 720p, 2 fps): legible si está de
    espaldas (≤ 60°), visible ≥ 60 %, la caja mide ≥ 60 px y la camiseta es lisa; no legible si está de frente
    (≥ 105°) o la caja mide < 40 px. Lo de en medio no se usa. Se guarda un trozo de imagen alrededor de la caja
    (JPEG) para el aumento."""
    from rucksim.boxsim.render import BoxGT
    rng = np.random.default_rng(seed)
    S_ = []
    for rd in sorted(Path(renders).glob("*/render_meta.json")):
        rd = rd.parent
        fr = sorted((rd / "frames_movil").glob("*.jpg"))
        if not fr:
            continue
        gt = BoxGT.load(rd / "boxes.npz")
        t = json.loads((rd / "tactical.json").read_text())
        z = np.load(rd / "tactical.npz")
        cam = np.load(rd / "camera.npz")["center"][:2]
        kind = np.array([x["kind"] for x in t["agents"]])
        num = np.array([x["number"] for x in t["agents"]])
        team = np.array([x["team"] for x in t["agents"]])
        # el número es blanco o negro según la camiseta, pero las rayas/aros/mitades (segundo color desconocido)
        # lo pueden tapar: «legible» solo en camisetas lisas; en las demás solo se usan los «no legible»
        lisa = [k["pattern"] == "liso" for k in json.loads((rd / "render_meta.json").read_text())["kits"]]
        for f, p in enumerate(fr):
            if f >= gt.visible.shape[0]:
                break
            ids = np.nonzero((kind == 0) & (gt.vis[f] >= 0.3) & gt.in_frame[f].astype(bool))[0]
            if not len(ids):
                continue
            ang = angulo_espalda(z["heading"][f, ids], z["pos"][f, ids], cam)
            img = None
            for i, an in zip(ids, ang):
                x1, y1, x2, y2 = gt.visible[f, i]
                h = y2 - y1
                if an <= 60 and gt.vis[f, i] >= 0.6 and h >= 60:
                    if not lisa[team[i]]:
                        continue
                    leg = True
                elif an >= 105 or h < 40:
                    leg = False
                else:
                    continue
                if img is None:
                    img = cv2.imread(str(p))
                m = 0.6 * max(h, x2 - x1)
                X1, Y1 = int(max(0, x1 - m)), int(max(0, y1 - m))
                X2, Y2 = int(min(img.shape[1], x2 + m)), int(min(img.shape[0], y2 + m))
                sub = cv2.imencode(".jpg", img[Y1:Y2, X1:X2], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
                S_.append({"sub": sub, "box": [x1 - X1, y1 - Y1, x2 - X1, y2 - Y1], "num": int(num[i]),
                           "leg": leg, "h": float(h), "seq": rd.name})
    pos = [s for s in S_ if s["leg"]]
    neg = [s for s in S_ if not s["leg"]]
    k = min(len(neg), int(max_neg_por_pos * len(pos)))
    neg = [neg[j] for j in rng.choice(len(neg), k, replace=False)]
    return pos + neg


def arrays(samples, rng, augment, size):
    from .dorsal import degrade, torso_crop
    X, leg, dec, uni = [], [], [], []
    for s in samples:
        img = cv2.imdecode(s["sub"], cv2.IMREAD_COLOR)
        c = torso_crop(img, s["box"], jitter=0.06 if augment else None, rng=rng, size=size)
        lg = s["leg"]
        if augment:
            c, sc = degrade(c, rng)
            # el aumento solo quita detalle si baja de la resolución original del torso (≈ medio alto de la caja)
            px = DIGITO * s["h"]
            if lg and min(px, px * size * sc / max(0.5 * s["h"], 1)) < 5:
                lg = False
        X.append(c)
        leg.append(int(lg))
        dec.append(s["num"] // 10)
        uni.append(s["num"] % 10)
    return np.array(X), np.array(leg), np.array(dec), np.array(uni)


def cmd_entrenar(a):
    """Afina el lector de dorsales (desde los pesos de la tanda 2) con recortes del lote veo2."""
    import time

    from .dorsal import DorsalNet, evaluate
    rng = np.random.default_rng(0)
    S_ = []
    for r in a.renders:
        S_ += muestras_lote(r)
    seqs = sorted({s["seq"].removesuffix("_B") for s in S_})
    val = set(seqs[::7])                                   # partidos enteros (las dos cámaras) para validar
    tr = [s for s in S_ if s["seq"].removesuffix("_B") not in val]
    va = [s for s in S_ if s["seq"].removesuffix("_B") in val]
    print(f"{len(seqs)} partidos; {len(tr)} recortes de entrenamiento ({sum(s['leg'] for s in tr)} legibles), "
          f"{len(va)} de validación", flush=True)
    net = DorsalNet.load(a.init) if a.init else DorsalNet()
    torch = net.torch
    torch.manual_seed(0)
    Xv, lv, dv, uv = arrays(va, rng, False, net.size)
    opt = torch.optim.AdamW(net.params(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epocas * a.pasos)
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    log, t0 = [], time.time()
    for ep in range(a.epocas):
        net.backbone.train()
        tot = 0.0
        for _ in range(a.pasos):
            X, lg, dc, un = arrays([tr[i] for i in rng.integers(0, len(tr), a.bs)], rng, True, net.size)
            o = net.forward(net._to_t(X))
            lg_t, dc_t, un_t = (torch.from_numpy(v).long() for v in (lg, dc, un))
            w = lg_t.float()
            loss = ce(o["leg"], lg_t).mean() + ((ce(o["dec"], dc_t) + ce(o["uni"], un_t)) * w).sum() / \
                w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        ev = evaluate(net, Xv, lv, dv * 10 + uv)
        log.append({"epoca": ep + 1, "perdida": tot / a.pasos, "s": round(time.time() - t0), **ev})
        print(f"época {ep + 1}: pérdida {tot / a.pasos:.3f} | acierto en legibles {ev['acierto_numero_en_legibles']:.3f}"
              f" | precisión@0.9 {ev['umbral_0.9']['precision']} lecturas {ev['umbral_0.9']['lecturas_por_recorte']:.2f}"
              f" ({time.time() - t0:.0f} s)", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    net.save(out / "dorsal.pt")
    (out / "entrenamiento.json").write_text(json.dumps({"partidos": len(seqs), "validacion": sorted(val),
                                                        "n_train": len(tr), "n_val": len(va), "log": log}, indent=1))


def cmd_real(a):
    """Clip real (sin usar su GT): cuántas detecciones lee el lector con el umbral elegido en la simulación, y una
    hoja de recortes con lo leído para mirarla a ojo."""
    from .dorsal import DorsalNet, torso_crop
    from .eval_real_octubre import band_filter
    sel = json.loads(Path(a.lecturas).read_text())["elegido"]
    src = Path("outputs/real/prueba1-corte")
    d = band_filter(np.load(src / "dets30_rfdetr.npy")[:, :9],
                    json.loads(Path("outputs/real/prueba1-corte-equipos/lines.json").read_text()))
    fr = sorted((src / "frames30").glob("*.jpg"))
    net = DorsalNet.load(a.modelo)
    X, cur, img = [], -1, None
    for r in d:
        if int(r[0]) != cur:
            cur, img = int(r[0]), cv2.imread(str(fr[int(r[0])]))
        X.append(torso_crop(img, r[1:5], size=net.size))
    X = np.array(X)
    P = net.predict(X)
    alto = d[:, 4] - d[:, 2]
    u = _usa(P, sel["thr"], sel["hmin"], alto)
    res = {"detecciones": int(len(d)), "alto_mediano": float(np.median(alto)), "p_legible_media": float(P[:, 1].mean()),
           "lecturas": int(u.sum()), "fraccion": float(u.mean()),
           "fraccion_conf_0.9": float(_usa(P, 0.9, 0, alto).mean()),
           "numeros_leidos": {int(k): int(v) for k, v in zip(*np.unique(P[u, 0], return_counts=True))}}
    print(res, flush=True)
    k = np.nonzero(u)[0]
    rng = np.random.default_rng(0)
    k = np.sort(rng.choice(k, min(48, len(k)), replace=False)) if len(k) else k
    if len(k):
        tiles = []
        for j in k:
            t = cv2.resize(X[j], (128, 128))
            cv2.putText(t, f"{int(P[j, 0])} {P[j, 2]:.2f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(t)
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        hoja = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        cv2.imwrite(a.hoja, hoja)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("leer")
    s.add_argument("--sufijo", default="", help="lecturas en dorsal<sufijo>.npy (otro modelo)")
    s.add_argument("--modelo", default="outputs/modelos/dorsal_mpfb/dorsal.pt")
    s.add_argument("--clips", nargs="*", default=ELEGIR + COMPROBAR)
    s.add_argument("--alto-min", type=float, default=0, help="no leer cajas más bajas (px)")
    s = sub.add_parser("medir")
    s.add_argument("--sufijo", default="", help="lecturas en dorsal<sufijo>.npy (otro modelo)")
    s.add_argument("--precision-min", type=float, default=0.95)
    s.add_argument("--out", default="docs/tracking/sim_dorsal_lecturas.json")
    s = sub.add_parser("union")
    s.add_argument("--sufijo", default="", help="lecturas en dorsal<sufijo>.npy (otro modelo)")
    s.add_argument("--lecturas", default="docs/tracking/sim_dorsal_lecturas.json")
    s.add_argument("--asociacion", default="docs/tracking/sim_asociacion_clean.json")
    s.add_argument("--emb", default="clean")
    s.add_argument("--modo-rejilla", default="geometria", choices=MODOS)
    s.add_argument("--out", default="docs/tracking/sim_dorsal_union.json")
    s = sub.add_parser("entrenar")
    s.add_argument("--renders", nargs="+", default=["outputs/tanda4/lote_dorsal/lote/renders"])
    s.add_argument("--init", default="outputs/modelos/dorsal_mpfb/dorsal.pt")
    s.add_argument("--epocas", type=int, default=10)
    s.add_argument("--pasos", type=int, default=150)
    s.add_argument("--bs", type=int, default=64)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--out", default="outputs/modelos/dorsal_veo2")
    s = sub.add_parser("real")
    s.add_argument("--modelo", default="outputs/modelos/dorsal_mpfb/dorsal.pt")
    s.add_argument("--lecturas", default="docs/tracking/sim_dorsal_lecturas.json")
    s.add_argument("--hoja", default="outputs/tanda6/dorsal_real_hoja.jpg")
    s.add_argument("--out", default="docs/tracking/real_prueba1_dorsal_lecturas.json")
    a = ap.parse_args()
    if a.cmd == "leer":
        import time
        for n in a.clips:
            t0 = time.time()
            P = leer_clip(n, a.modelo, sufijo=a.sufijo, alto_min=a.alto_min)
            print(f"{n}: {len(P)} detecciones, legibles {np.mean(P[:, 1] >= 0.5):.3f}, "
                  f"conf≥0,9 {np.mean((P[:, 1] >= 0.5) & (P[:, 2] >= 0.9)):.3f} ({time.time() - t0:.0f} s)",
                  flush=True)
    elif a.cmd == "medir":
        cmd_medir(a)
    elif a.cmd == "real":
        cmd_real(a)
    elif a.cmd == "entrenar":
        cmd_entrenar(a)
    else:
        cmd_union(a)


if __name__ == "__main__":
    main()
