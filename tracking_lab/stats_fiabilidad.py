"""¿Qué estadísticas de partido salen bien con nuestro tracking, y cómo mejorarlas?

Banco: los 8 clips de simulación de la tanda 4 (4 partidos × 2 cámaras, 20 s a 30 fps). Verdad: posiciones de los 30
jugadores en el campo (`tactical.npz`) mientras salen en imagen. Las opciones se eligen en ELEGIR (partido y rucks) y se
comprueban en COMPROBAR (melé y touche-maul). Nada se entrena.

Fuentes de posiciones (de mejor a peor):
- `cajas_gt` (oráculo): las cajas visibles del GT, con su identidad; solo error de proyectar los pies.
- `det_idgt` (oráculo): nuestras cajas, con la identidad del GT; error de nuestras cajas y de la proyección.
- `v3`, `final` (v3 + grupos con la salida de SAM 3): nuestras pistas, con equipo por color.
- `seguros`: tramos de v3 fuera de los grupos (casi puros), cada tramo como un trozo de jugador.

Posiciones: pies de cada caja al campo con la calibración. Suavizado (elegido en ELEGIR con `det_idgt`):
- `crudo`; `media` (media móvil);
- `rts`: Kalman de velocidad constante con suavizado hacia atrás; el ruido de cada medida sale de un ruido en píxeles
  (s0 aislado, s1 si la caja toca a otra: el pie está tapado) llevado al campo con la jacobiana de la proyección (con
  cámara baja, la profundidad es mucho más ruidosa que el lateral). Rellena huecos de hasta 2 s dentro de una pista.

Estadísticas: forma del equipo por frame (centro; largo y ancho entre extremos y entre percentiles 10–90; área),
mapa de calor (5 m), distancia del equipo, y por jugador distancia, velocidad máxima (0,6 s) y sprints (≥ 5,5 m/s
durante ≥ 1 s).

    python -m tracking_lab.stats_fiabilidad
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import ConvexHull, QhullError

from rucksim.camera.model import CameraTrack

from .asociacion import SIM, cargar_sim
from .diag_cajas import emparejar
from .grupos import GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, v3_cache
from .team_classifier import isolation

ELEGIR = ["partido_s4600", "partido_s4600_B", "rucks_s4601", "rucks_s4601_B"]
COMPROBAR = ["mele_s4602", "mele_s4602_B", "touche_maul_s4603", "touche_maul_s4603_B"]
FPS = 30
VENT = 18                       # 0,6 s para la velocidad
SPRINT, SPRINT_S = 5.5, 1.0     # rugby: alta intensidad > 5,5 m/s; la simulación no pasa de 7
VMAX = 12.0
MIN_DIST = 20.0                 # jugadores con al menos 20 m recorridos a la vista (error relativo)
HUECO = 2 * FPS                 # huecos que se rellenan dentro de una pista
CONTACTO_IOU = 0.15
OPCIONES = ([("crudo",), ("media", 0.5), ("media", 1.0)]
            + [("rts", q, s0, s1) for q in (1.0, 3.0, 10.0) for s0 in (2.0, 5.0) for s1 in (10.0, 30.0)])
OUT = Path("outputs/stats")


# ---------------------------------------------------------------- filas y proyección
def _jacobianas(cam, f, uv):
    """Jacobiana 2×2 (metros por píxel) de la proyección al suelo en cada punto."""
    g0 = cam.image_to_ground(f, uv)
    gu = cam.image_to_ground(f, uv + [1.0, 0.0]) - g0
    gv = cam.image_to_ground(f, uv + [0.0, 1.0]) - g0
    return g0, np.stack([gu, gv], axis=2)                   # (n, 2, 2): columnas = d/du, d/dv


def _filas(cam, f, tid, boxes, team, gid, lo, hi):
    f = f.astype(int)
    pies = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
    xy = np.full((len(f), 2), np.nan)
    J = np.full((len(f), 2, 2), np.nan)
    for x in np.unique(f):
        k = f == x
        xy[k], J[k] = _jacobianas(cam, int(x), pies[k])
    fuera = ~((xy >= lo) & (xy <= hi)).all(1)
    xy[fuera] = np.nan
    iso = isolation(np.c_[f, boxes])
    return dict(f=f, tid=tid.astype(int), xy=xy, J=J, team=team.astype(int), gid=gid.astype(int),
                cont=iso > CONTACTO_IOU, aislada=iso <= 0.05)


def _color_filas(o, d, Ec, gid, team_gt):
    """Equipo por color de cada fila (−1: sin color fiable o tercer grupo de color, p. ej. el árbitro). Las etiquetas
    0/1 se nombran como las del GT (en un partido real se nombran por la equipación)."""
    from .equipo_pista import clean_team
    from .stitch_img import row_features
    dc, _ = clean_team(d)
    team_r, _, _ = row_features(o, dc, Ec)
    ok = (gid >= 0) & (team_r >= 0)
    if ok.any() and np.mean(team_r[ok] == team_gt[gid[ok]]) < 0.5:
        team_r = np.where(team_r >= 0, 1 - team_r, team_r)
    return team_r


def _equipo_pistas(tid, team_r, min_color=0.0, min_mayoria=0.0, aislada=None):
    """Equipo de cada pista por mayoría del color de sus filas. Con `min_color` (fracción de sus filas aisladas que
    tienen color de algún equipo: el árbitro aislado cae en el tercer grupo de color) y `min_mayoria` (fracción del
    equipo mayoritario), las dudosas quedan en −1."""
    tp = {}
    for t in np.unique(tid):
        k = tid == t
        tr = team_r[k]
        tv = tr[tr >= 0]
        ta = tr[aislada[k]] if aislada is not None else tr
        if len(tv) < 3 or (min_color > 0 and (len(ta) < 5 or np.mean(ta >= 0) < min_color)):
            tp[t] = -1
            continue
        b = np.bincount(tv, minlength=2)
        tp[t] = int(b.argmax()) if b.max() / len(tv) >= min_mayoria else -1
    return np.array([tp[t] for t in tid])


def preparar(n):
    from .sam_cajas import _final_sim
    cl = cargar_sim(SIM / n, "clean")
    c, d, Ec = cl[0], cl[1], cl[2]
    cam = CameraTrack.load(SIM / n / "camera.npz")
    pos = np.load(SIM / n / "tactical.npz")["pos"][..., :2]
    jug = np.nonzero(c["team_gt"] >= 0)[0]
    pres = c["present"]
    P = pos[:, jug].reshape(-1, 2)
    lo, hi = np.nanmin(P, 0) - 5, np.nanmax(P, 0) + 5
    F = {}
    ff, jj = np.nonzero(pres[:, jug])
    jj = jug[jj]
    F["verdad"] = dict(f=ff, tid=jj, xy=pos[ff, jj], J=None, team=c["team_gt"][jj], gid=jj,
                       cont=np.zeros(len(ff), bool))
    F["cajas_gt"] = _filas(cam, ff, jj, c["visible"][ff, jj], c["team_gt"][jj], jj, lo, hi)
    out = v3_cache(n, *cl)
    lab = eventos(out, **GRUPO_ELEGIDO)
    gid, _ = emparejar(np.c_[out[:, 0], out[:, 2:6]], c)
    m = gid >= 0
    F["det_idgt"] = _filas(cam, out[m, 0], gid[m], out[m, 2:6], c["team_gt"][gid[m]], gid[m], lo, hi)
    tr_ = _color_filas(out, d, Ec, gid, c["team_gt"])
    F["v3"] = _filas(cam, out[:, 0], out[:, 1], out[:, 2:6], _equipo_pistas(out[:, 1].astype(int), tr_), gid, lo, hi)
    F["v3"]["team_r"] = tr_
    fin = _final_sim(n, d, Ec)(out, lab)
    gf, _ = emparejar(np.c_[fin[:, 0], fin[:, 2:6]], c)
    tf_ = _color_filas(fin, d, Ec, gf, c["team_gt"])
    F["final"] = _filas(cam, fin[:, 0], fin[:, 1], fin[:, 2:6], _equipo_pistas(fin[:, 1].astype(int), tf_), gf, lo, hi)
    F["final"]["team_r"] = tf_
    # tramos fuera de grupo de v3 (cada uno, un trozo de jugador)
    _, tr = cortar_grupos(out, lab, geometria_eventos(out, lab))
    sel = np.zeros(len(out), int) - 1
    for t in tr:
        if t["lab"] < 0 and len(t["filas"]) >= 15:
            sel[t["filas"]] = t["id"]
    k = sel >= 0
    F["seguros"] = {q: (v[k] if v is not None else None) for q, v in F["v3"].items()}
    F["seguros"]["tid"] = sel[k]
    from rucksim.tactical.sim import SimResult
    pt = SimResult.load(SIM / n).pitch           # en un partido real, de la calibración por líneas
    return dict(n=n, pos=pos, jug=jug, pres=pres, team_gt=c["team_gt"], F=F, lo=lo,
                campo=(pt.length / 2 + pt.in_goal, pt.width / 2))


# ---------------------------------------------------------------- filtros (sin GT)
FILTROS = {"ninguno": None,
           "banda+cortas": dict(banda=True, min_s=1.0, min_color=0.0, min_mayoria=0.0),
           "banda+cortas+arbitro_0.5": dict(banda=True, min_s=1.0, min_color=0.5, min_mayoria=0.0),
           "banda+cortas+arbitro_0.7": dict(banda=True, min_s=1.0, min_color=0.7, min_mayoria=0.0)}


def filtrar(F, regla, campo):
    """Quita pistas que no son jugadores: en la banda o fuera del campo casi todo el clip (jueces de línea, público,
    suplentes), cortas, y (con equipo estricto) las de color dudoso, como el árbitro."""
    if regla is None:
        return F
    lx, hw = campo
    tid = F["tid"]
    team = _equipo_pistas(tid, F["team_r"], regla["min_color"], regla["min_mayoria"], F["aislada"])
    quitar = np.zeros(len(tid), bool)
    for t in np.unique(tid):
        k = tid == t
        xy = F["xy"][k]
        xy = xy[np.isfinite(xy).all(1)]
        if k.sum() < regla["min_s"] * FPS or not len(xy):
            quitar[k] = True
            continue
        if regla["banda"]:
            fuera = (np.abs(xy[:, 1]) > hw - 3.0) | (np.abs(xy[:, 0]) > lx)
            if fuera.mean() >= 0.8:
                quitar[k] = True
    G = {q: (v[~quitar] if isinstance(v, np.ndarray) else v) for q, v in F.items()}
    G["team"] = team[~quitar]
    return G


# ---------------------------------------------------------------- suavizado
def _rts(fr, z, Rs, q):
    """Kalman de velocidad constante + suavizado RTS. `fr` crecientes (con huecos), z (n,2) con NaN = sin medida."""
    n = len(fr)
    H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    xs, Ps, xp, Pp, Fs = (np.zeros((n, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4)), np.zeros((n, 4, 4)),
                          np.zeros((n, 4, 4)))
    i0 = int(np.argmax(np.isfinite(z).all(1)))
    x = np.r_[z[i0], 0.0, 0.0]
    P = np.diag([4.0, 4.0, 25.0, 25.0])
    for i in range(n):
        if i > 0:
            dt = (fr[i] - fr[i - 1]) / FPS
            Fm = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            a, b, cq = dt ** 3 / 3, dt ** 2 / 2, dt
            Q = q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, cq, 0], [0, b, 0, cq]])
            x = Fm @ x
            P = Fm @ P @ Fm.T + Q
            Fs[i] = Fm
        xp[i], Pp[i] = x, P
        if np.isfinite(z[i]).all():
            S = P[:2, :2] + Rs[i]
            K = P[:, :2] @ np.linalg.inv(S)
            x = x + K @ (z[i] - x[:2])
            P = (np.eye(4) - K @ H) @ P
        xs[i], Ps[i] = x, P
    for i in range(n - 2, -1, -1):
        C = Ps[i] @ Fs[i + 1].T @ np.linalg.inv(Pp[i + 1])
        xs[i] = xs[i] + C @ (xs[i + 1] - xp[i + 1])
        Ps[i] = Ps[i] + C @ (Ps[i + 1] - Pp[i + 1]) @ C.T
    return xs[:, :2]


def suavizar(F, opc):
    """Devuelve filas (f, tid, xy, team, gid) con las posiciones suavizadas (y huecos rellenos con `rts`)."""
    if opc[0] == "crudo" or F["J"] is None:
        k = np.isfinite(F["xy"]).all(1)
        return {q: F[q][k] for q in ("f", "tid", "xy", "team", "gid")}
    res = {q: [] for q in ("f", "tid", "xy", "team", "gid")}
    for t in np.unique(F["tid"]):
        k = np.nonzero(F["tid"] == t)[0]
        k = k[np.argsort(F["f"][k], kind="stable")]
        k = k[np.r_[True, np.diff(F["f"][k]) > 0]]           # una fila por frame
        k = k[np.isfinite(F["xy"][k]).all(1)]
        if len(k) < 2:
            continue
        fr = F["f"][k]
        cortes = np.nonzero(np.diff(fr) > (HUECO if opc[0] == "rts" else 1))[0] + 1
        for a, b in zip(np.r_[0, cortes], np.r_[cortes, len(k)]):
            kk = k[a:b]
            fr_ = F["f"][kk]
            if opc[0] == "media":
                w = max(1, int(round(opc[1] * FPS)))
                xy = uniform_filter1d(F["xy"][kk], w, axis=0, mode="nearest")
                ff, gg = fr_, F["gid"][kk]
            else:
                _, q, s0, s1 = opc
                ff = np.arange(fr_[0], fr_[-1] + 1)
                z = np.full((len(ff), 2), np.nan)
                Rs = np.tile(np.eye(2), (len(ff), 1, 1))
                ii = fr_ - fr_[0]
                z[ii] = F["xy"][kk]
                s = np.where(F["cont"][kk], s1, s0)
                J = F["J"][kk]
                Rs[ii] = (J * (s ** 2)[:, None, None]) @ np.transpose(J, (0, 2, 1)) + 0.01 * np.eye(2)
                xy = _rts(ff, z, Rs, q)
                gg = np.full(len(ff), -1)
                gg[ii] = F["gid"][kk]
            res["f"].append(ff)
            res["tid"].append(np.full(len(ff), t))
            res["xy"].append(xy)
            res["team"].append(np.full(len(ff), np.bincount(F["team"][kk] + 1).argmax() - 1))
            res["gid"].append(gg)
    return {q: (np.concatenate(v) if v else np.zeros((0, 2) if q == "xy" else 0)) for q, v in res.items()}


# ---------------------------------------------------------------- estadísticas
def _cinematica(fr, p):
    """Distancia, velocidad máxima y sprints de una serie ordenada (sin suavizar aquí); corta en los huecos."""
    if len(fr) < 2:
        return 0.0, np.nan, 0
    cortes = np.nonzero(np.diff(fr) > 1)[0] + 1
    dist, vmax, spr = 0.0, np.nan, 0
    for a, b in zip(np.r_[0, cortes], np.r_[cortes, len(fr)]):
        q = p[a:b]
        if len(q) < 3:
            continue
        paso = np.linalg.norm(np.diff(q, axis=0), axis=1)
        dist += float(paso[paso < VMAX / FPS].sum())
        if len(q) > VENT:
            v = np.linalg.norm(q[VENT:] - q[:-VENT], axis=1) / (VENT / FPS)
            v = np.where(v > VMAX, np.nan, v)
            if np.isfinite(v).any():
                vmax = float(np.nanmax([vmax, np.nanmax(v)])) if np.isfinite(vmax) else float(np.nanmax(v))
            r = 0
            for s in (v >= SPRINT):
                r = r + 1 if s else 0
                if r == int(SPRINT_S * FPS):
                    spr += 1
    return dist, vmax, spr


def _forma(P):
    if len(P) < 4:
        return None
    try:
        area = ConvexHull(P).volume
    except QhullError:
        area = np.nan
    p10, p90 = np.percentile(P, [10, 90], axis=0)
    return dict(centro=P.mean(0), centro_med=np.median(P, 0), largo=np.ptp(P[:, 0]), ancho=np.ptp(P[:, 1]), largo_r=p90[0] - p10[0],
                ancho_r=p90[1] - p10[1], area=area)


def _por_frame(R):
    out = {}
    orden = np.lexsort((R["team"], R["f"]))
    f, e, xy = R["f"][orden], R["team"][orden], R["xy"][orden]
    claves = np.c_[f, e]
    cortes = np.nonzero((np.diff(claves, axis=0) != 0).any(1))[0] + 1
    for a, b in zip(np.r_[0, cortes], np.r_[cortes, len(f)]):
        if e[a] < 0:
            continue
        x = _forma(xy[a:b])
        if x is not None:
            out[(int(f[a]), int(e[a]))] = (x, xy[a:b])
    return out


def _series(R):
    s = {}
    for t in np.unique(R["tid"]):
        k = np.nonzero(R["tid"] == t)[0]
        k = k[np.argsort(R["f"][k], kind="stable")]
        s[int(t)] = (R["f"][k], R["xy"][k], R["gid"][k], R["team"][k])
    return s


def comparar(V, R, por_jugador="identidad", verdad_frames=None):
    """Errores de las estadísticas de R frente a la verdad V (ambas ya suavizadas)."""
    fv, fr = verdad_frames, _por_frame(R)
    e = {k: [] for k in ("centro", "centro_med", "largo", "ancho", "largo_r", "ancho_r", "area_rel")}
    lo = np.nanmin(V["xy"], 0) - 5

    def _h(P):
        i = np.clip(((P - lo) // 5).astype(int), 0, [29, 19])
        h = np.zeros((30, 20))
        np.add.at(h, (i[:, 0], i[:, 1]), 1)
        return h
    heat = {t: [np.zeros((30, 20)), np.zeros((30, 20))] for t in (0, 1)}
    for k, (a, Pa) in fv.items():
        heat[k[1]][0] += _h(Pa)
        if k in fr:
            b, Pb = fr[k]
            heat[k[1]][1] += _h(Pb)
            e["centro"].append(float(np.linalg.norm(a["centro"] - b["centro"])))
            e["centro_med"].append(float(np.linalg.norm(a["centro_med"] - b["centro_med"])))
            for q in ("largo", "ancho", "largo_r", "ancho_r"):
                e[q].append(abs(a[q] - b[q]))
            if a["area"] > 1:
                e["area_rel"].append(abs(a["area"] - b["area"]) / a["area"])
    heat_r = [float(np.corrcoef(heat[t][0].ravel(), heat[t][1].ravel())[0, 1]) for t in (0, 1)]
    sv, sr = _series(V), _series(R)
    cv = {j: _cinematica(*sv[j][:2]) for j in sv}
    cr = {t: _cinematica(*sr[t][:2]) for t in sr}
    eq = [(sum(cv[j][0] for j in sv if sv[j][3][0] == t), sum(cr[x][0] for x in sr if sr[x][3][0] == t),
           sum(len(sv[j][0]) for j in sv if sv[j][3][0] == t), sum(len(sr[x][0]) for x in sr if sr[x][3][0] == t))
          for t in (0, 1)]                       # (distancia verdad, medida, jugador-frames verdad, medida)
    jug = []                     # (verdad, medida, parte de su tiempo cubierta)
    if por_jugador == "identidad":
        for j in sv:
            if j in cr:
                jug.append((cv[j], cr[j], len(sr[j][0]) / max(len(sv[j][0]), 1)))
    elif por_jugador == "pista":         # la pista que más le sigue = el jugador
        for j in sv:
            cuenta = {t: int((x[2] == j).sum()) for t, x in sr.items()}
            t = max(cuenta, key=cuenta.get) if cuenta else None
            if t is None or cuenta[t] < FPS:
                continue
            jug.append((cv[j], cr[t], cuenta[t] / max(len(sv[j][0]), 1)))
    else:                                # trozos: cada tramo contra su jugador en los mismos frames
        tot = {}
        for t, (f_, xy_, g_, _) in sr.items():
            if not (g_ >= 0).any():
                continue
            j = int(np.bincount(g_[g_ >= 0]).argmax())
            if j not in sv:
                continue
            m = np.isin(sv[j][0], f_)
            a = tot.setdefault(j, [0.0, 0.0])
            a[0] += cr[t][0]
            a[1] += _cinematica(sv[j][0][m], sv[j][1][m])[0]
        for j, (med, ver) in tot.items():
            jug.append(((ver, np.nan, 0), (med, np.nan, 0), ver / max(cv[j][0], 1e-6)))
    return dict(e=e, heat=heat_r, eq=eq, jug=jug)


def resumir(rs):
    """Junta los resultados de varios clips."""
    E = {k: np.concatenate([r["e"][k] for r in rs]) if rs else np.zeros(0) for k in rs[0]["e"]}
    jug = [x for r in rs for x in r["jug"]]
    rel = np.array([(b[0] - a[0]) / a[0] for a, b, _ in jug if a[0] >= MIN_DIST])
    vm = np.array([abs(a[1] - b[1]) for a, b, _ in jug if np.isfinite(a[1]) and np.isfinite(b[1])])
    spr = [a[2] == b[2] for a, b, _ in jug if np.isfinite(a[1])]
    eq = np.array([(b - a) / a for r in rs for a, b, _, _ in r["eq"] if a > 0])
    tiempo = np.array([tb / ta for r in rs for _, _, ta, tb in r["eq"] if ta > 0])
    ritmo = np.array([(b / tb) / (a / ta) - 1 for r in rs for a, b, ta, tb in r["eq"] if a > 0 and tb > 0])
    med = lambda x: round(float(np.median(x)), 3) if len(x) else None
    return {"centro_m": med(E["centro"]), "centro_mediana_m": med(E["centro_med"]), "largo_m": med(E["largo"]), "ancho_m": med(E["ancho"]),
            "largo_p10_90_m": med(E["largo_r"]), "ancho_p10_90_m": med(E["ancho_r"]),
            "ancho_p90_m": round(float(np.percentile(E["ancho"], 90)), 2) if len(E["ancho"]) else None,
            "ancho_p10_90_p90_m": round(float(np.percentile(E["ancho_r"], 90)), 2) if len(E["ancho_r"]) else None,
            "area_rel": med(E["area_rel"]), "mapa_calor_r": round(float(np.mean([h for r in rs for h in r["heat"]])), 3),
            "dist_equipo_sesgo": med(eq), "dist_equipo_error": med(np.abs(eq)),
            "equipo_tiempo_rel": med(tiempo), "equipo_ritmo_sesgo": med(ritmo),
            "jugadores": len(rel), "dist_jugador_error": med(np.abs(rel)), "dist_jugador_sesgo": med(rel),
            "dist_jugador_error_p90": round(float(np.percentile(np.abs(rel), 90)), 3) if len(rel) else None,
            "vmax_error_ms": med(vm), "sprints_exactos": round(float(np.mean(spr)), 3) if spr else None,
            "tiempo_cubierto": med([x for _, _, x in jug])}


def _clave(o):
    return "_".join(map(str, o))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips = {n: preparar(n) for n in ELEGIR + COMPROBAR}
    print("preparados", flush=True)
    V = {n: suavizar(clips[n]["F"]["verdad"], ("crudo",)) for n in clips}
    VF = {n: _por_frame(V[n]) for n in clips}

    def medir(ns, fuente, opc, filtro="ninguno", modo="pista", cambio=None):
        rs = []
        for n in ns:
            F = filtrar(clips[n]["F"][fuente], FILTROS[filtro], clips[n]["campo"])
            if cambio is not None:
                F = cambio(clips[n], F)
            rs.append(comparar(V[n], suavizar(F, opc), modo, VF[n]))
        return resumir(rs)
    res = {"opciones": {}, "filtros": {}, "ELEGIR": {}, "COMPROBAR": {}}
    # 1) suavizado: en ELEGIR, con nuestras cajas e identidad del GT (solo error de posición); criterio fijado antes:
    #    error mediano de la distancia por jugador
    for opc in OPCIONES:
        res["opciones"][_clave(opc)] = r = medir(ELEGIR, "det_idgt", opc, modo="identidad")
        print("ELEGIR det_idgt", _clave(opc), {q: r[q] for q in ("dist_jugador_error", "dist_jugador_sesgo",
                                                                   "centro_m", "vmax_error_ms")}, flush=True)
    eleg = min(OPCIONES[1:], key=lambda o: res["opciones"][_clave(o)]["dist_jugador_error"])
    res["suavizado_elegido"] = _clave(eleg)
    # 2) filtros: en ELEGIR, v3 con ese suavizado; criterio: suma de los errores medianos de centro, largo y ancho
    #    (p10–90) del equipo
    for fl in FILTROS:
        res["filtros"][fl] = r = medir(ELEGIR, "v3", eleg, fl)
        print("ELEGIR v3 filtro", fl, {q: r[q] for q in ("centro_m", "largo_p10_90_m", "ancho_p10_90_m")}, flush=True)
    crit = lambda r: sum(r[q] if r[q] is not None else 99 for q in ("centro_m", "largo_p10_90_m", "ancho_p10_90_m"))
    fl_e = min(FILTROS, key=lambda f: crit(res["filtros"][f]))
    res["filtro_elegido"] = fl_e
    print("elegidos", res["suavizado_elegido"], fl_e, flush=True)

    def equipo_gt(cl, F):                         # oráculo: equipo verdadero en las filas emparejadas
        G = dict(F)
        G["team"] = np.where(F["gid"] >= 0, cl["team_gt"][np.maximum(F["gid"], 0)], F["team"])
        return G
    # 3) antes → después, en ELEGIR y COMPROBAR
    casos = {
        "oraculo_cajas_gt": ("cajas_gt", eleg, "ninguno", "identidad", None),
        "oraculo_identidad_gt": ("det_idgt", eleg, "ninguno", "identidad", None),
        "v3_antes": ("v3", ("media", 0.5), "ninguno", "pista", None),
        "v3_crudo": ("v3", ("crudo",), "ninguno", "pista", None),
        "v3_mejorado": ("v3", eleg, fl_e, "pista", None),
        "final_mejorado": ("final", eleg, fl_e, "pista", None),
        "seguros_antes": ("seguros", ("media", 0.5), "ninguno", "trozos", None),
        "seguros_mejorado": ("seguros", eleg, "ninguno", "trozos", None),
        "oraculo_v3_mejorado_equipo_gt": ("v3", eleg, fl_e, "pista", equipo_gt),
    }
    for parte, ns in (("ELEGIR", ELEGIR), ("COMPROBAR", COMPROBAR)):
        for k, (fu, opc, fl, modo, cambio) in casos.items():
            res[parte][k] = r = medir(ns, fu, opc, fl, modo, cambio)
            print(parte, k, r, flush=True)
    (OUT / "fiabilidad.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))




# ---------------------------------------------------------------- comprobación en real (prueba1, solo medir)
def cmd_real():
    """prueba1 (30 s, etiquetado a 10 fps): referencia = cajas etiquetadas a mano, proyectadas con la calibración por
    líneas y suavizadas como las nuestras; equipo de referencia = color mayoritario de cada pista etiquetada. Se usa el
    suavizado y el filtro elegidos en la simulación; aquí no se ajusta nada."""
    global FPS, VENT, HUECO
    from .eval_detectores import CLIPS, alinear, dedup_clases, filtro_banda
    from .eval_real import load_real
    from .eval_real30 import to10
    from .eval_reid_dorsal import CACHE, DETS, UMBRAL, embeber
    from .eval_render import crops_for
    from .sam_cajas import OUT as SAMOUT
    from .sam_cajas import _final_sim
    from .team_classifier import fit_assign, iou_matrix, region_features
    sim = json.loads((OUT / "fiabilidad.json").read_text())
    eleg = tuple(x if i == 0 else float(x) for i, x in enumerate(sim["suavizado_elegido"].split("_")))
    C = CLIPS["prueba1"]
    src = Path(C["src"])
    c = load_real(Path(C["real"]))
    c["present"] = c["present"] & (c["cls"] == 1)[None]          # jugadores (la clase 2 es el árbitro)
    lp = Path(C["lines"])
    d = filtro_banda(alinear(np.load(DETS.format(clip="prueba1")), UMBRAL), json.loads(lp.read_text())
                     if lp.exists() else {}, C["start"])
    d = d[dedup_clases(d)]
    d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
    E = embeber("clean", crops_for(src / "frames30", d), CACHE / "prueba1_clean.npy")
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    cal = np.load(src / "calib.npz")
    Hg, W = cal["H_ground"], float(cal["W"])
    mitad = np.array([45.0, W / 2])                               # origen en el centro: campo de ~90 × W m

    class Cam:                                                    # misma interfaz que CameraTrack (frames a 10 fps)
        @staticmethod
        def image_to_ground(k, uv):
            h = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(Hg[3 * k]).T
            return h[:, :2] / h[:, 2:3] - mitad
    cam = Cam()
    lo, hi = np.array([-60.0, -W / 2 - 10]), np.array([60.0, W / 2 + 10])
    campo = (55.0, W / 2)
    # referencia
    ff, jj = np.nonzero(c["present"])
    votos = {}
    for k in np.unique(ff):                                       # color de las detecciones que casan con cada caja
        dk = d[(d[:, 0] == 3 * k) & (d[:, 6] >= 0)]
        jk = jj[ff == k]
        if not len(dk):
            continue
        iou = iou_matrix(c["visible"][k, jk], dk[:, 1:5])
        for a, j in enumerate(jk):
            b = int(iou[a].argmax())
            if iou[a, b] >= 0.5:
                votos.setdefault(j, []).append(int(dk[b, 6]))
    team_ref = np.array([np.bincount(votos[j]).argmax() if len(votos.get(j, [])) >= 5 else -1
                         for j in range(c["visible"].shape[1])])
    ref = _filas(cam, ff, jj, c["visible"][ff, jj], team_ref[jj], jj, lo, hi)
    # nuestras pistas (v3 y final), con el equipo por color de cada fila a 30 fps
    out = np.load(SAMOUT / "prueba1" / "v3.npy")
    lab = eventos(out, **GRUPO_ELEGIDO)
    fin = _final_sim("prueba1", d, Ec)(out, lab)
    fuentes = {}
    for nom, o in (("v3", out), ("final", fin)):
        tr30 = _color_filas(o, d, Ec, np.full(len(o), -1), np.zeros(1, int))
        m = np.isclose(o[:, 0] % 3, 0)
        o10 = to10(o)
        gid, _ = emparejar(np.c_[o10[:, 0], o10[:, 2:6]], c)
        tr_ = tr30[m]
        ok = (gid >= 0) & (tr_ >= 0) & (team_ref[np.maximum(gid, 0)] >= 0)
        if ok.any() and np.mean(tr_[ok] == team_ref[gid[ok]]) < 0.5:   # nombrar 0/1 como la referencia
            tr_ = np.where(tr_ >= 0, 1 - tr_, tr_)
        F = _filas(cam, o10[:, 0], o10[:, 1], o10[:, 2:6], _equipo_pistas(o10[:, 1].astype(int), tr_), gid, lo, hi)
        F["team_r"] = tr_
        fuentes[nom] = F
    # tramos fuera de grupo de v3
    _, tr = cortar_grupos(out, lab, geometria_eventos(out, lab))
    sel = np.full(len(out), -1)
    for t in tr:
        if t["lab"] < 0 and len(t["filas"]) >= 15:
            sel[t["filas"]] = t["id"]
    m = np.isclose(out[:, 0] % 3, 0)
    k = sel[m] >= 0
    fuentes["seguros"] = {q: (v[k] if isinstance(v, np.ndarray) else v) for q, v in fuentes["v3"].items()}
    fuentes["seguros"]["tid"] = sel[m][k]
    FPS, VENT, HUECO = 10, 6, 20
    try:
        V = suavizar(ref, eleg)
        VF = _por_frame(V)
        casos = {"v3_antes": ("v3", ("media", 0.5), "ninguno", "pista"),
                 "v3_mejorado": ("v3", eleg, sim["filtro_elegido"], "pista"),
                 "final_mejorado": ("final", eleg, sim["filtro_elegido"], "pista"),
                 "seguros_antes": ("seguros", ("media", 0.5), "ninguno", "trozos"),
                 "seguros_mejorado": ("seguros", eleg, "ninguno", "trozos")}
        res = {"referencia": "cajas etiquetadas a mano + calibración por líneas; equipo = color mayoritario",
               "equipos_referencia": np.bincount(team_ref + 1, minlength=3).tolist()}
        for nom, (fu, opc, fl, modo) in casos.items():
            R = suavizar(filtrar(fuentes[fu], FILTROS[fl] if isinstance(fl, str) else fl, campo), opc)
            res[nom] = r = resumir([comparar(V, R, modo, VF)])
            print("prueba1", nom, r, flush=True)
    finally:
        FPS, VENT, HUECO = 30, 18, 2 * 30
    (OUT / "fiabilidad_real.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    cmd_real() if sys.argv[1:] == ["real"] else main()
