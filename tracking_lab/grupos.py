"""Montones como grupo: cortar las pistas al entrar y al salir de una melé, ruck o maul y volver a emparejar quién sale
con quién entró (solo con la simulación; el clip real se mide una vez al final).

El 97–100 % de los cambios de id ocurren en contactos, y en las melés el sistema v3 se queda en HOTA ~0,44 incluso
cuando el resto va bien. La unión global de tramos cortados en *todos* los contactos (`asociacion.py`) no superó a v3:
había demasiados candidatos. Aquí el corte es solo en los **grupos** (≥ `min_tam` jugadores juntos durante ≥
`min_dur` s), y un tramo que acaba en un grupo solo puede seguir con otro que empieza en ese mismo grupo (conjunto
cerrado: quien entra en la melé es quien sale de ella).

1. **Grupos por frame:** dos cajas se tocan si sus pies están a la misma profundidad (|y2a − y2b| < `k_y` · alto) y
   cerca en horizontal (hueco < `k_x` · ancho), o, en el modo «imagen», si las cajas agrandadas se solapan. Con la
   cámara baja, el solape en la imagen no implica contacto. Componentes conexas de tamaño ≥ `min_tam`, enlazadas
   entre frames cuando comparten pistas; un evento debe durar ≥ `min_dur`.
2. **Cortes:** cada pista se parte en rachas dentro y fuera de cada evento (los huecos cortos fuera se rellenan). Una
   pista que muere o nace junto a un grupo (a menos de una altura de un miembro) cuenta como de ese grupo.
3. **Unión:** húngaro global finales × principios con la opción «no unir» (β). Solo se pueden enlazar tramos que
   acaban y empiezan en el mismo evento, o el trozo siguiente de la misma pista de v3 (rebaja `w_orig`). Coste:
   apariencia (prototipo del tramo), posición relativa al grupo (centro y escala del grupo en ese frame) y hueco.
   Los equipos distintos se vetan.

Oráculos (el GT de la simulación solo para medir): `oraculo` = cortes de grupo y uniones perfectas dentro de cada
grupo (el techo de este enfoque); `perfecto` = cortes de grupo y unión perfecta sin restricciones.

Resultado (2026-12-07, `docs/real_prueba1.md`): con el re-ID actual empata con v3 (sim y real); con un re-ID que
acierte ≥ 0,9 la decisión a la salida, ganaría unos +0,02–0,03 de HOTA.

    python -m tracking_lab.grupos oraculo                 # techos y nº de eventos por clip
    python -m tracking_lab.grupos sim                     # rejilla en ELEGIR y comprobación en COMPROBAR
    python -m tracking_lab.grupos reid                    # barrido de re-ID sintético (v3 y v3 + grupos)
    python -m tracking_lab.grupos salida --emb A_base     # acierto a la salida de los grupos por re-ID
    python -m tracking_lab.grupos real --config docs/tracking/sim_grupos.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .asociacion import COMPROBAR, ELEGIR, SIM, T6, cargar_sim
from .trackers.kalman import iou_matrix

BIG = 1e6


# ------------------------------------------------------------------------------------------------ grupos
def adyacencia(B, modo="pies", k_y=0.4, k_x=0.3, crece=0.10):
    """Matriz n × n de contacto entre las cajas de un frame."""
    w, h = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
    if modo == "imagen":
        G = B.copy()
        G[:, 0] -= crece / 2 * w
        G[:, 2] += crece / 2 * w
        G[:, 1] -= crece / 2 * h
        G[:, 3] += crece / 2 * h
        A = iou_matrix(G, G) > 0
    else:
        hm = (h[:, None] + h[None]) / 2
        wm = (w[:, None] + w[None]) / 2
        dy = np.abs(B[:, None, 3] - B[None, :, 3])
        gx = np.maximum(0, np.maximum(B[:, None, 0], B[None, :, 0]) - np.minimum(B[:, None, 2], B[None, :, 2]))
        A = (dy < k_y * hm) & (gx < k_x * wm)
    np.fill_diagonal(A, False)
    return A


def eventos(out, modo="pies", k_y=0.4, k_x=0.3, crece=0.10, min_tam=4, min_dur_s=1.0, fps=30, tol=5):
    """Etiqueta de evento por fila (−1 fuera de todo grupo)."""
    frames = np.unique(out[:, 0]).astype(int)
    nodos = []                                  # (frame, filas, ids de pista)
    for f in frames:
        k = np.nonzero(out[:, 0] == f)[0]
        if len(k) < min_tam:
            continue
        A = adyacencia(out[k, 2:6], modo, k_y, k_x, crece)
        nc, lab = connected_components(csr_matrix(A), directed=False)
        for g in range(nc):
            m = k[lab == g]
            if len(m) >= min_tam:
                nodos.append((f, m, set(out[m, 1].astype(int))))
    if not nodos:
        return np.full(len(out), -1)
    # enlazar nodos de frames cercanos que comparten pistas (unión-búsqueda)
    padre = list(range(len(nodos)))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    por_f: dict = {}
    for i, (f, _, _) in enumerate(nodos):
        por_f.setdefault(f, []).append(i)
    for i, (f, _, ids) in enumerate(nodos):
        for g in range(f + 1, f + tol + 1):
            for j in por_f.get(g, []):
                if ids & nodos[j][2]:
                    padre[raiz(i)] = raiz(j)
    ev = {}
    for i in range(len(nodos)):
        ev.setdefault(raiz(i), []).append(i)
    lab = np.full(len(out), -1)
    e = 0
    for miembros in ev.values():
        fs = [nodos[i][0] for i in miembros]
        if max(fs) - min(fs) + 1 < min_dur_s * fps:
            continue
        for i in miembros:
            lab[nodos[i][1]] = e
        e += 1
    return lab


def geometria_eventos(out, lab):
    """Por evento: frames ordenados, centro (mediana de los pies) y escala (mediana de las alturas) en cada uno."""
    geo = {}
    for e in np.unique(lab[lab >= 0]):
        m = np.nonzero(lab == e)[0]
        fs = np.unique(out[m, 0]).astype(int)
        cen, esc = [], []
        for f in fs:
            k = m[out[m, 0] == f]
            cen.append([np.median((out[k, 2] + out[k, 4]) / 2), np.median(out[k, 5])])
            esc.append(np.median(out[k, 5] - out[k, 3]))
        geo[int(e)] = (fs, np.array(cen), np.array(esc))
    return geo


def _rel(geo, e, f, pie):
    fs, cen, esc = geo[e]
    i = int(np.clip(np.searchsorted(fs, f), 0, len(fs) - 1))
    if i > 0 and abs(fs[i - 1] - f) < abs(fs[i] - f):
        i -= 1
    return (pie - cen[i]) / max(esc[i], 1.0), abs(fs[i] - f)


def cortar_grupos(out, lab, geo, relleno=15, borde=True, borde_h=1.0, borde_tol=10, salto=None, ventana=None):
    """Tramos: rachas de la misma etiqueta de cada pista. Devuelve (o con ids nuevos, lista de tramos).
    Cada tramo: filas, pista, orden, etiqueta, ev_ini (evento donde empieza) y ev_fin (evento donde acaba).
    Dentro de un grupo se puede cortar además cuando la caja salta (`salto`, alturas por frame) o cada `ventana`
    frames."""
    o = out.copy()
    tramos = []
    for t in np.unique(out[:, 1]).astype(int):
        k = np.nonzero(out[:, 1] == t)[0]
        k = k[np.argsort(out[k, 0])]
        L = lab[k].copy()
        fr = out[k, 0].astype(int)
        # rellenar huecos cortos fuera (−1) entre dos rachas del mismo evento
        i = 0
        while i < len(L):
            if L[i] >= 0:
                j = i + 1
                while j < len(L) and L[j] == -1:
                    j += 1
                if j < len(L) and L[j] == L[i] and j > i + 1 and fr[j] - fr[i] <= relleno:
                    L[i + 1:j] = L[i]
                i = j
            else:
                i += 1
        # rachas
        ini = [0]
        for j in range(1, len(L)):
            if L[j] != L[j - 1] or (L[j] >= 0 and (
                    (salto is not None and _salta(out, k[j - 1], k[j], salto)) or
                    (ventana is not None and fr[j] - fr[ini[-1]] >= ventana))):
                ini.append(j)
        fin = ini[1:] + [len(L)]
        for orden, (a, b) in enumerate(zip(ini, fin)):
            tramos.append(dict(filas=k[a:b], pista=t, orden=orden, lab=int(L[a]), n_pista=len(ini)))
    for n, tr in enumerate(tramos):
        tr["id"] = n + 1
        o[tr["filas"], 1] = n + 1
    # evento al empezar y al acabar
    por_pista: dict = {}
    for tr in tramos:
        por_pista.setdefault(tr["pista"], []).append(tr)
    for lista in por_pista.values():
        for i, tr in enumerate(lista):
            prev = lista[i - 1] if i > 0 else None
            nxt = lista[i + 1] if i + 1 < len(lista) else None
            tr["ev_ini"] = tr["lab"] if tr["lab"] >= 0 else (prev["lab"] if prev is not None and prev["lab"] >= 0
                                                              else None)
            tr["ev_fin"] = tr["lab"] if tr["lab"] >= 0 else (nxt["lab"] if nxt is not None and nxt["lab"] >= 0
                                                              else None)
            if borde and geo:
                if prev is None and tr["ev_ini"] is None:            # nace junto a un grupo
                    tr["ev_ini"] = _junto(out, tr["filas"][0], geo, borde_h, borde_tol, -1)
                if nxt is None and tr["ev_fin"] is None:             # muere junto a un grupo
                    tr["ev_fin"] = _junto(out, tr["filas"][-1], geo, borde_h, borde_tol, +1)
    return o, tramos


def _salta(out, a, b, salto):
    h = max(out[a, 5] - out[a, 3], 1)
    pa = np.array([(out[a, 2] + out[a, 4]) / 2, out[a, 5]])
    pb = np.array([(out[b, 2] + out[b, 4]) / 2, out[b, 5]])
    return np.linalg.norm(pb - pa) / h > salto * max(out[b, 0] - out[a, 0], 1)


def _junto(out, j, geo, borde_h, borde_tol, sentido):
    """Evento cuyo grupo está a menos de `borde_h` alturas de la caja j en los `borde_tol` frames siguientes
    (sentido +1, al morir) o anteriores (−1, al nacer)."""
    f = int(out[j, 0])
    pie = np.array([(out[j, 2] + out[j, 4]) / 2, out[j, 5]])
    h = max(out[j, 5] - out[j, 3], 1)
    mejor, dmin = None, np.inf
    for e, (fs, cen, esc) in geo.items():
        ok = (fs - f) * sentido
        sel = (ok >= 0) & (ok <= borde_tol)
        if not sel.any():
            continue
        # distancia al centro menos el radio del grupo (≈ escala): aproximación barata al miembro más cercano
        dd = np.linalg.norm(cen[sel] - pie, axis=1) / h - esc[sel] / h
        if dd.min() < borde_h and dd.min() < dmin:
            mejor, dmin = e, dd.min()
    return mejor


# ------------------------------------------------------------------------------------------------ unión
def info_tramos(o, tramos, geo, d, Ec):
    from .equipo_pista import clean_team
    from .stitch_img import row_features
    dc, _ = clean_team(d)
    team, F, has = row_features(o, dc, Ec)
    for tr in tramos:
        m = tr["filas"]
        tr["f0"], tr["f1"] = int(o[m[0], 0]), int(o[m[-1], 0])
        pie = np.c_[(o[m, 2] + o[m, 4]) / 2, o[m, 5]]
        tv = team[m][team[m] >= 0]
        tr["team"] = int(np.bincount(tv).argmax()) if len(tv) >= 3 and np.bincount(tv).max() / len(tv) >= 0.7 else -1
        a = F[m][has[m]]
        ap = a.mean(0) if len(a) else None
        tr["app"] = ap / (np.linalg.norm(ap) + 1e-9) if ap is not None else None
        tr["rel0"] = _rel(geo, tr["ev_ini"], tr["f0"], pie[0])[0] if tr["ev_ini"] is not None else None
        tr["rel1"] = _rel(geo, tr["ev_fin"], tr["f1"], pie[-1])[0] if tr["ev_fin"] is not None else None
    return tramos


def candidatos(tramos, max_gap=None, separar=False):
    """Matriz de enlaces posibles a → b (a acaba, b empieza después) y la de «trozo siguiente de la misma pista».
    Con `separar`, los tramos de dentro de un grupo no se enlazan con nada (cada uno con su id) y el de antes de
    entrar se puede enlazar con el de después de salir; «sigue» pasa a ser «misma pista, más adelante»."""
    n = len(tramos)
    f0 = np.array([t["f0"] for t in tramos])
    f1 = np.array([t["f1"] for t in tramos])
    ei = np.array([-1 if t["ev_ini"] is None else t["ev_ini"] for t in tramos])
    ef = np.array([-1 if t["ev_fin"] is None else t["ev_fin"] for t in tramos])
    pista = np.array([t["pista"] for t in tramos])
    orden = np.array([t["orden"] for t in tramos])
    gap = f0[None, :] - f1[:, None]
    if separar:
        fuera = np.array([t["lab"] < 0 for t in tramos])
        sigue = (pista[:, None] == pista[None, :]) & (orden[None, :] > orden[:, None]) & fuera[:, None] & fuera[None]
        sigue &= (orden[None, :] - orden[:, None] <= 2)
    else:
        fuera = np.ones(n, bool)
        sigue = (pista[:, None] == pista[None, :]) & (orden[None, :] == orden[:, None] + 1)
    mismo = (ef[:, None] >= 0) & (ef[:, None] == ei[None, :]) & fuera[:, None] & fuera[None]
    ok = (gap > 0) & (mismo | sigue)
    if max_gap is not None:
        ok &= (gap <= max_gap) | sigue
    np.fill_diagonal(ok, False)
    return ok, sigue, gap


def enlazar(o, tramos, C, beta):
    """Recubrimiento por caminos de coste mínimo (húngaro con «no unir» a precio β)."""
    n = len(tramos)
    M = np.full((2 * n, 2 * n), BIG)
    M[:n, :n] = C
    M[:n, n:][np.diag_indices(n)] = beta
    M[n:, :n][np.diag_indices(n)] = beta
    M[n:, n:] = 0
    r, c = linear_sum_assignment(M)
    nxt = {i: j for i, j in zip(r, c) if i < n and j < n and C[i, j] < BIG}
    prev = set(nxt.values())
    newid = {}
    for i in range(n):
        if i in prev:
            continue
        cur = i
        while cur is not None:
            newid[cur] = i
            cur = nxt.get(cur)
    out = o.copy()
    for i, tr in enumerate(tramos):
        out[tr["filas"], 1] = newid.get(i, i) + 1
    return out


def unir_grupos(o, tramos, fps=30, w_app=1.0, w_pos=0.5, w_gap=0.1, w_orig=1.0, beta=1.0, max_gap_s=None,
                app_falta=0.5, pos_max=3.0, separar=False, extra=None):
    """`extra`: matriz n×n que se suma al coste (p. ej. una rebaja para el enlace que propone SAM a la salida)."""
    ok, sigue, gap = candidatos(tramos, None if max_gap_s is None else max_gap_s * fps, separar)
    dim = next((len(t["app"]) for t in tramos if t["app"] is not None), 1)
    ap = np.array([t["app"] if t["app"] is not None else np.zeros(dim) for t in tramos])
    tiene = np.array([t["app"] is not None for t in tramos])
    da = 1 - ap @ ap.T
    da = np.where(tiene[:, None] & tiene[None, :], da, app_falta)
    r1 = np.array([t["rel1"] if t["rel1"] is not None else [np.nan, np.nan] for t in tramos])
    r0 = np.array([t["rel0"] if t["rel0"] is not None else [np.nan, np.nan] for t in tramos])
    dp = np.linalg.norm(r1[:, None, :] - r0[None, :, :], axis=2)
    dp = np.where(np.isnan(dp), pos_max / 2, np.minimum(dp, pos_max))
    tm = np.array([t["team"] for t in tramos])
    choca = (tm[:, None] >= 0) & (tm[None, :] >= 0) & (tm[:, None] != tm[None, :]) & ~sigue
    C = w_app * da + w_pos * dp + w_gap * gap / fps - w_orig * sigue
    if extra is not None:
        C = C + extra
    C = np.where(ok & ~choca, C, BIG)
    return enlazar(o, tramos, C, beta)


def unir_oraculo(o, tramos, pur, restringido=True, separar=False):
    """Uniones perfectas (jugador mayoritario del GT de cada tramo), solo entre candidatos si `restringido`."""
    ok, sigue, gap = candidatos(tramos, separar=separar)
    if not restringido:
        ok = gap > 0
    maj = np.array([pur.get(t["id"], (0, 0, -1))[2] for t in tramos])
    igual = (maj[:, None] == maj[None, :]) & (maj[:, None] >= 0)
    C = np.where(ok & igual, 0.0, BIG)
    return enlazar(o, tramos, C, 0.5)


# ------------------------------------------------------------------------------------------------ métrica de cruces
GRUPO_GT = dict(modo="imagen", min_tam=3, min_dur_s=0.5)


def cruces(c, out, gcfg=GRUPO_GT, ventana=10):
    """¿Sale cada jugador de un grupo con el mismo id con el que entró? Grupos del GT (cajas visibles del render, la
    misma definición para todos los sistemas). Por cada paso de un jugador por un grupo: id mayoritario en los
    `ventana` frames fuera de grupo antes de entrar y después de salir. Devuelve (aciertos, cruces medidos, cruces)."""
    from .eval.metrics import match_per_frame
    T, P = c["present"].shape
    f, p = np.nonzero(c["present"])
    g = np.c_[f, p, c["visible"][f, p]]
    lab = eventos(g, **gcfg)
    L = np.full((T, P), -2)                       # −2 no está, −1 fuera de grupo, ≥ 0 evento
    L[f, p] = lab
    M = match_per_frame(c["visible"], c["present"], out, T)
    ok = medidos = total = 0
    for j in range(P):
        fs = np.nonzero(L[:, j] >= 0)[0]
        if not len(fs):
            continue
        for e in np.unique(L[fs, j]):
            fe = np.nonzero(L[:, j] == e)[0]
            a, b = fe[0], fe[-1]
            total += 1
            antes = [t for t in range(max(0, a - 3 * ventana), a) if L[t, j] == -1][-ventana:]
            despues = [t for t in range(b + 1, min(T, b + 1 + 3 * ventana)) if L[t, j] == -1][:ventana]
            ia = [M[t, j] for t in antes if M[t, j] >= 0]
            ib = [M[t, j] for t in despues if M[t, j] >= 0]
            if len(ia) < 3 or len(ib) < 3:
                continue
            medidos += 1
            ok += int(Counter(ia).most_common(1)[0][0] == Counter(ib).most_common(1)[0][0])
    return ok, medidos, total


# ------------------------------------------------------------------------------------------------ banco
def v3_cache(n, c, d, Ec, Hh, thr, Hs):
    p = T6 / "sim" / n / "v3_clean.npy"
    if p.exists():
        return np.load(p)
    from .eval_mejoras import best_pipeline_v3
    out = np.asarray(best_pipeline_v3(c, d, Ec, Hh, thr, Hs), float)[:, :6]
    np.save(p, out)
    return out


def fases(n):
    z = np.load(SIM / n / "tactical.npz")
    ph = z["phase"]
    return ph


def resumen(q):
    return {k: round(float(q[k]), 4) for k in ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "HOTA", "DetA", "AssA", "IDF1",
                                                "cambios_id_por_jugador")}


GRUPO_DEF = dict(modo="pies", k_y=0.4, k_x=0.3, min_tam=4, min_dur_s=1.0)
GRUPO_ELEGIDO = dict(modo="imagen", min_tam=3, min_dur_s=1.5)     # el de la rejilla en ELEGIR
REJILLA_GRUPO = [dict(modo="pies", k_y=ky, k_x=kx, min_tam=mt, min_dur_s=md)
                 for (ky, kx), mt, md in itertools.product(((0.25, 0.2), (0.4, 0.3), (0.6, 0.5)), (3, 4, 6),
                                                           (0.5, 1.5))] + \
                [dict(modo="imagen", min_tam=mt, min_dur_s=md) for mt, md in itertools.product((3, 4, 6), (0.5, 1.5))]
REJILLA_UNION = [dict(w_app=wa, w_pos=wp, w_orig=wo, beta=b)
                 for wa, wp, wo, b in itertools.product((0.0, 1.0, 2.0), (0.0, 0.5, 1.0), (0.5, 1.0, 2.0),
                                                        (0.5, 1.0, 2.0))]


def preparar(n, clip, gcfg, corte=None):
    c, d, Ec, Hh, thr, Hs = clip
    out = v3_cache(n, c, d, Ec, Hh, thr, Hs)
    lab = eventos(out, **gcfg)
    geo = geometria_eventos(out, lab)
    o, tramos = cortar_grupos(out, lab, geo, **(corte or {}))
    info_tramos(o, tramos, geo, d, Ec)
    return out, lab, o, tramos


def cmd_oraculo(a):
    """Techos (GT de la simulación solo para medir): cortes de grupo a la entrada y la salida, o además cada
    `ventana` frames dentro, con uniones perfectas restringidas al grupo o libres; y «caja negra» (quitar lo de
    dentro de los grupos)."""
    from .eval_real import track_quality
    from .oraculo_cortes import pureza, unir_perfecto
    res = {"grupo": a.grupo, "clips": {}}
    for n in a.clips:
        clip = cargar_sim(SIM / n, "clean")
        c, d, Ec = clip[0], clip[1], clip[2]
        out = v3_cache(n, *clip)
        lab = eventos(out, **a.grupo)
        geo = geometria_eventos(out, lab)
        ph = fases(n)
        en = np.isin(ph[out[:, 0].astype(int)], (2, 3, 5))       # filas en ruck, melé o maul (fase del simulador)
        fila = out.copy()
        fila[:, 1] = np.arange(len(out)) + 1
        r = {"eventos": int(lab.max() + 1), "filas_en_grupo": round(float((lab >= 0).mean()), 3),
             "filas_fase_monton_en_grupo": round(float((lab[en] >= 0).mean()), 3) if en.any() else None,
             "filas_fuera_de_fase_en_grupo": round(float((lab[~en] >= 0).mean()), 3) if (~en).any() else None,
             "v3": resumen(track_quality(c, out)),
             "v3_pistas_unidas_perfecto": resumen(track_quality(c, unir_perfecto(out, pureza(c, out)))),
             "asociacion_perfecta": resumen(track_quality(c, unir_perfecto(fila, pureza(c, fila))))}
        for nombre, corte in (("entrada_salida", {}), ("ventana15", dict(ventana=15))):
            o, tr = cortar_grupos(out, lab, geo, **corte)
            info_tramos(o, tr, geo, d, Ec)
            p = pureza(c, o)
            r[f"{nombre}_tramos"] = len(tr)
            r[f"{nombre}_oraculo_grupo"] = resumen(track_quality(c, unir_oraculo(o, tr, p)))
            r[f"{nombre}_oraculo_libre"] = resumen(track_quality(c, unir_perfecto(o, p)))
            if nombre == "entrada_salida":
                r["caja_negra_oraculo_grupo"] = resumen(track_quality(c, unir_oraculo(o, tr, p)[lab < 0]))
        res["clips"][n] = r
        print(n, {k: (v["HOTA"] if isinstance(v, dict) else v) for k, v in r.items()}, flush=True)
    claves = [k for k, v in res["clips"][a.clips[0]].items() if isinstance(v, dict)]
    res["media"] = {k: {m: round(float(np.mean([res["clips"][n][k][m] for n in a.clips])), 4)
                        for m in ("HOTA", "AssA", "IDF1")} for k in claves}
    for k, v in res["media"].items():
        print("MEDIA", k, v, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def acierto_salida(o, tramos, maj):
    """Para cada tramo de fuera que empieza al salir de un grupo: ¿el prototipo más parecido entre los tramos de fuera
    que acabaron al entrar en ese grupo antes (equipo compatible) es el del mismo jugador? Solo cuenta cuando el
    jugador está entre los candidatos y hay al menos dos jugadores distintos. Devuelve (aciertos, casos, azar)."""
    ok = m = 0
    azar = 0.0
    for b in tramos:
        e = b["ev_ini"]
        if e is None or b["lab"] >= 0 or maj[b["id"]] < 0 or b["app"] is None:
            continue
        cand = [x for x in tramos if x["ev_fin"] == e and x["f1"] < b["f0"] and x["lab"] < 0 and x["app"] is not None
                and maj[x["id"]] >= 0 and not (x["team"] >= 0 and b["team"] >= 0 and x["team"] != b["team"])]
        jug = {maj[x["id"]] for x in cand}
        if len(jug) < 2 or maj[b["id"]] not in jug:
            continue
        s = [float(x["app"] @ b["app"]) for x in cand]
        m += 1
        ok += int(maj[cand[int(np.argmax(s))]["id"]] == maj[b["id"]])
        azar += 1 / len(cand)
    return ok, m, azar


def cmd_salida(a):
    """Acierto de la decisión a la salida de los grupos con el re-ID real y con los sintéticos: la medida con la que
    validar un re-ID nuevo (en la simulación) antes de meterlo en el tracker."""
    from .oraculo_cortes import pureza
    res = {"grupo": a.grupo, "clips": {}, "total": {}}
    fuentes = ["real"] + [f"sintetico_{s}" for s in a.sigmas] + [f"emb_{e}" for e in a.emb]
    for n in ELEGIR + COMPROBAR:
        c, d, Ec, Hh, thr, Hs = cargar_sim(SIM / n, "clean")
        out = v3_cache(n, c, d, Ec, Hh, thr, Hs)
        lab = eventos(out, **a.grupo)
        geo = geometria_eventos(out, lab)
        o, tr = cortar_grupos(out, lab, geo)
        pur = pureza(c, o)
        maj = {t["id"]: pur.get(t["id"], (0, 0, -1))[2] for t in tr}
        res["clips"][n] = {}
        for f in fuentes:
            if f == "real":
                E = Ec
            elif f.startswith("sintetico_"):
                E = emb_sintetico(c, d, float(f.split("_")[1]))
            else:
                E = np.load(T6 / "emb" / f"sim_{n}_{f[4:]}.npy").astype(np.float32)
                E = E - E.mean(0)
                E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
            info_tramos(o, tr, geo, d, E)
            ok, m, az = acierto_salida(o, tr, maj)
            res["clips"][n][f] = [ok, m, round(az, 2)]
            t = res["total"].setdefault(f, [0, 0, 0.0])
            t[0] += ok
            t[1] += m
            t[2] += az
            print(f"{n:22s} {f:16s} {ok}/{m} = {ok / max(m, 1):.3f} (azar {az / max(m, 1):.3f})", flush=True)
    for f, (ok, m, az) in res["total"].items():
        res["total"][f] = {"aciertos": ok, "casos": m, "acierto": round(ok / max(m, 1), 3),
                           "azar": round(az / max(m, 1), 3)}
        print("TOTAL", f, res["total"][f], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_sim(a):
    from .eval_real import track_quality
    clips = {n: cargar_sim(SIM / n, "clean") for n in ELEGIR + COMPROBAR}
    res = {"rejilla": [], "elegida": None}
    base = {n: resumen(track_quality(clips[n][0], v3_cache(n, *clips[n]))) for n in clips}
    res["v3"] = base
    # etapa 1: grupos con la unión por defecto (ELEGIR)
    prep = {}
    filas = []
    for gi, gcfg in enumerate(REJILLA_GRUPO):
        q = []
        for n in ELEGIR:
            prep[gi, n] = preparar(n, clips[n], gcfg)
            q.append(track_quality(clips[n][0], unir_grupos(prep[gi, n][2], prep[gi, n][3])))
        m = {x: float(np.mean([r[x] for r in q])) for x in ("HOTA", "AssA", "IDF1", "cambios_id_por_jugador")}
        filas.append((gi, m))
        print("grupo", gi, gcfg, {k: round(v, 4) for k, v in m.items()}, flush=True)
    filas.sort(key=lambda x: -(x[1]["HOTA"] + x[1]["IDF1"]))
    res["etapa1"] = [{"grupo": REJILLA_GRUPO[gi], **m} for gi, m in filas]
    # etapa 2: unión en los 3 mejores grupos
    for gi, _ in filas[:3]:
        for cu in REJILLA_UNION:
            q = [track_quality(clips[n][0], unir_grupos(prep[gi, n][2], prep[gi, n][3], **cu)) for n in ELEGIR]
            m = {x: float(np.mean([r[x] for r in q])) for x in ("HOTA", "AssA", "IDF1", "cambios_id_por_jugador")}
            res["rejilla"].append({"grupo": REJILLA_GRUPO[gi], "union": cu, **m})
        print("etapa 2 grupo", gi, "hecha", flush=True)
    res["rejilla"].sort(key=lambda r: -(r["HOTA"] + r["IDF1"]))
    best = res["rejilla"][0]
    v3m = {x: float(np.mean([base[n][x] for n in ELEGIR])) for x in ("HOTA", "AssA", "IDF1", "cambios_id_por_jugador")}
    res["elegir_media_v3"] = v3m
    print("ELEGIR v3:", v3m, "\nmejor:", best, flush=True)
    cfg = {"grupo": best["grupo"], "union": best["union"]}
    comp = {}
    for n in COMPROBAR:
        _, _, o, tramos = preparar(n, clips[n], cfg["grupo"])
        comp[n] = {"v3": base[n], "grupos": resumen(track_quality(clips[n][0], unir_grupos(o, tramos, **cfg["union"])))}
        print(f"COMPROBAR {n:22s} v3 {comp[n]['v3']['HOTA']:.3f}/{comp[n]['v3']['IDF1']:.3f} grupos "
              f"{comp[n]['grupos']['HOTA']:.3f}/{comp[n]['grupos']['IDF1']:.3f}", flush=True)
    res["comprobacion"] = comp
    for k in ("v3", "grupos"):
        res[f"comprobacion_media_{k}"] = {x: round(float(np.mean([comp[n][k][x] for n in comp])), 4)
                                          for x in ("HOTA", "AssA", "IDF1", "cambios_id_por_jugador")}
        print("COMPROBAR media", k, res[f"comprobacion_media_{k}"], flush=True)
    res["elegida"] = cfg
    Path(a.out).write_text(json.dumps(res, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def cmd_real(a):
    """Medida ÚNICA en el clip real con lo elegido en la simulación (nada se ajusta aquí)."""
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import image_cmc, load_real, track_quality
    from .eval_real30 import to10
    from .eval_real_octubre import band_filter
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_render import crops_for
    from .hota_por_iou import hota_curves
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    cfg = json.loads(Path(a.config).read_text())["elegida"]
    src = Path("outputs/real/prueba1-corte")
    c10 = load_real(Path("outputs/real/prueba1-80s"))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    d = band_filter(np.load(src / "dets30_rfdetr.npy")[:, :9],
                    json.loads(Path("outputs/real/prueba1-corte-equipos/lines.json").read_text()))
    d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
    Hh = hist_embed(crops_for(src / "frames30", d))
    E = np.load(T6 / "emb" / "real_clean.npy").astype(np.float32)
    assert len(E) == len(d)
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    out = np.asarray(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), float)[:, :6]
    lab = eventos(out, **cfg["grupo"])
    geo = geometria_eventos(out, lab)
    o, tramos = cortar_grupos(out, lab, geo)
    info_tramos(o, tramos, geo, d, Ec)
    res = {"config": cfg, "eventos": int(lab.max() + 1), "filas_en_grupo": round(float((lab >= 0).mean()), 3)}
    for nombre, x in (("v3", out), ("grupos", unir_grupos(o, tramos, **cfg["union"]))):
        o10 = to10(x)
        r = resumen(track_quality(c10, o10))
        h = hota_curves(c10, o10)
        r["HOTA@0.5"] = round(float(h["HOTA"][9]), 4) if isinstance(h, dict) else None
        res[nombre] = r
        print(f"{nombre:8s} HOTA {r['HOTA']:.3f} HOTA@0,5 {r['HOTA@0.5']} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} "
              f"cambios/j {r['cambios_id_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def emb_sintetico(c, d, sigma, dim_ruido=32, seed=0):
    """Embeddings de un re-ID imaginario: equipo + identidad del jugador emparejado (IoU ≥ 0,5) + ruido σ por
    dimensión. Las cajas sin jugador llevan solo ruido. Centrados y normalizados como los de verdad."""
    from .diag_cajas import emparejar
    gid, _ = emparejar(d, c)
    P = c["present"].shape[1]
    rng = np.random.default_rng(seed)
    E = np.zeros((len(d), 2 + P + dim_ruido), np.float32)
    ok = gid >= 0
    E[ok, c["team_gt"][gid[ok]].clip(0, 1)] = 1.0
    E[ok, 2 + gid[ok]] = 1.0
    E += sigma * rng.standard_normal(E.shape).astype(np.float32)
    E -= E.mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return E


UNION_REID = [dict(w_app=wa, w_pos=0.0, w_orig=wo, beta=b)
              for wa, wo, b in itertools.product((1.0, 3.0, 6.0), (0.5, 2.0), (0.75, 1.5))]


def cmd_reid(a):
    """¿Cuánto mejoran v3 y v3 + grupos con un re-ID mejor? Barrido de σ del re-ID sintético (oráculo de la sim)."""
    from .asociacion import rank1_sim
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import track_quality
    from .eval_real_reidtrack import eer_threshold, self_pairs
    clips = {n: cargar_sim(SIM / n, "clean") for n in ELEGIR + COMPROBAR}
    res = {"grupo": a.grupo, "sigmas": {}}
    for s in a.sigmas:
        filas = {}
        for n, (c, d, Ec, Hh, thr, Hs) in clips.items():
            if s < 0:                                   # el re-ID «clean» de verdad
                E, th, out = Ec, thr, v3_cache(n, c, d, Ec, Hh, thr, Hs)
            else:
                E = emb_sintetico(c, d, s)
                th, _ = eer_threshold(*self_pairs(d, E))
                out = np.asarray(best_pipeline_v3(c, d, E, Hh, th, Hs), float)[:, :6]
            lab = eventos(out, **a.grupo)
            geo = geometria_eventos(out, lab)
            o, tr = cortar_grupos(out, lab, geo)
            info_tramos(o, tr, geo, d, E)
            q = track_quality(c, out)
            fila = {"rank1": round(rank1_sim(c, d, E)[0], 3), "v3": {**resumen(q), "cruces": cruces(c, out)},
                    "grupos": {}}
            for k, cu in enumerate(UNION_REID):
                x = unir_grupos(o, tr, **cu)
                fila["grupos"][k] = {**resumen(track_quality(c, x)), "cruces": cruces(c, x)}
            filas[n] = fila
            print(f"σ {s} {n:22s} rank1 {fila['rank1']:.3f} v3 {fila['v3']['HOTA']:.3f}/{fila['v3']['IDF1']:.3f} "
                  f"cruces {fila['v3']['cruces'][0]}/{fila['v3']['cruces'][1]}", flush=True)
        # unión elegida en ELEGIR, comprobada en COMPROBAR
        def media(ns, f):
            return float(np.mean([f(filas[n]) for n in ns]))
        k = max(range(len(UNION_REID)), key=lambda k: media(ELEGIR, lambda r: r["grupos"][k]["HOTA"] +
                                                            r["grupos"][k]["IDF1"]))
        r = {"union": UNION_REID[k], "clips": filas}
        for parte, ns in (("elegir", ELEGIR), ("comprobar", COMPROBAR)):
            def cr(sel):
                ok = sum(sel(filas[n])["cruces"][0] for n in ns)
                med = sum(sel(filas[n])["cruces"][1] for n in ns)
                return round(ok / max(med, 1), 3)
            r[parte] = {"rank1": round(media(ns, lambda x: x["rank1"]), 3),
                        "v3": {m: round(media(ns, lambda x: x["v3"][m]), 4) for m in ("HOTA", "AssA", "IDF1")},
                        "grupos": {m: round(media(ns, lambda x: x["grupos"][k][m]), 4) for m in ("HOTA", "AssA",
                                                                                                "IDF1")}}
            r[parte]["v3"]["cruces"] = cr(lambda x: x["v3"])
            r[parte]["grupos"]["cruces"] = cr(lambda x: x["grupos"][k])
            print(f"σ {s} {parte:9s} rank1 {r[parte]['rank1']:.3f} v3 {r[parte]['v3']} grupos {r[parte]['grupos']}",
                  flush=True)
        res["sigmas"][str(s)] = r
        Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reid")
    p.add_argument("--sigmas", type=float, nargs="+", default=[-1, 0.5, 0.3, 0.2, 0.1, 0.05])
    p.add_argument("--grupo", type=json.loads, default=dict(modo="imagen", min_tam=3, min_dur_s=0.5))
    p.add_argument("--out", default="docs/tracking/sim_grupos_reid.json")
    p = sub.add_parser("oraculo")
    p.add_argument("--clips", nargs="+", default=ELEGIR + COMPROBAR)
    p.add_argument("--grupo", type=json.loads, default=GRUPO_ELEGIDO)
    p.add_argument("--out", default="docs/tracking/sim_grupos_oraculo.json")
    p = sub.add_parser("salida")
    p.add_argument("--grupo", type=json.loads, default=GRUPO_ELEGIDO)
    p.add_argument("--sigmas", type=float, nargs="*", default=[0.5, 0.3])
    p.add_argument("--emb", nargs="*", default=[], help="otros embeddings sim_<clip>_<nombre>.npy de la tanda 6")
    p.add_argument("--out", default="docs/tracking/sim_grupos_salida.json")
    p = sub.add_parser("sim")
    p.add_argument("--out", default="docs/tracking/sim_grupos.json")
    p = sub.add_parser("real")
    p.add_argument("--config", default="docs/tracking/sim_grupos.json")
    p.add_argument("--out", default="docs/tracking/real_prueba1_grupos.json")
    a = ap.parse_args()
    {"oraculo": cmd_oraculo, "sim": cmd_sim, "real": cmd_real, "reid": cmd_reid, "salida": cmd_salida}[a.cmd](a)


if __name__ == "__main__":
    main()
