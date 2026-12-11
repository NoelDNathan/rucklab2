"""Corta y une las pistas de Hospitalet con el dorsal, sin GT.

0. **Lecturas válidas**: seguras (legible ≥ 0,9, confianza ≥ 0,9, caja ≥ 100 px) y **limpias**: la caja no comparte
   más de `max_solape` de su área con otra caja de ese frame. Si no, el recorte del torso ve a menudo la espalda del
   vecino (el jugador de detrás «lee» el dorsal del de delante) y aparecen dos pistas con el mismo número a la vez.
1. **Cortar**: una pista cuyas lecturas válidas pasan de un número a otro (cada lado con ≥ 3 lecturas del suyo,
   pureza ≥ 0,8 y al menos 1 s entre la primera y la última) es casi seguro un cambio de identidad del tracker.
   Se corta entre la última lectura del primer número y la primera del segundo, en el frame donde la caja más se
   solapa con otra (los cambios ocurren en contactos). Recursivo: una pista puede partirse más de una vez.
2. **Recortar solapes**: dos trozos del mismo equipo y número a la vez (más de `solape` frames comunes) en los que
   solo uno tiene lecturas del número dentro del solape: el otro sigue a otra persona en ese tramo. Ese tramo pasa a
   un trozo nuevo, y lo que viene después también (su número se decide aparte).
3. **Número por trozo**: el de `hosp_cvat.dorsal_pista` (≥ 3 lecturas válidas y mayoría del 70 %).
4. **Conflictos**: si aun así dos trozos del mismo equipo y número comparten más de `solape` frames, se queda el
   número el que tiene más lecturas; los otros lo pierden (`pista_conflicto`).
5. **Unir**: los trozos que quedan con el mismo (equipo, número) pasan a ser una sola pista (con huecos). Si comparten
   algún frame (≤ `solape`), se queda la caja del trozo más largo.

El equipo de cada trozo se recalcula con el equipo de sus cajas (la misma regla de `hosp_track`).

Salida por vídeo, con las mismas claves que `hosp_track` (para `hosp_cvat --pistas`), más `pista_origen` (pistas del
tracker de cada pista nueva, JSON), `caja_origen` (pista del tracker de cada caja), `pista_numero` (−1 sin número) y
`pista_conflicto`, y `color_pistas.json` rehecho
para las pistas nuevas. Las lecturas del dorsal van con la pista nueva en `pista_dorsal`.

    python -m tracking_lab.hosp_dorsal_unir --t8 outputs/tanda8 --dorsales outputs/tanda8/dorsal_v2 \
        --out outputs/tanda8/unidas
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .hosp_cvat import cerca_camara, dorsal_pista


# umbrales de una lectura segura; `--pl`/`--conf` los cambian para otro lector (p. ej. el VLM, elegidos en hosp_1200)
UMBRAL = {"pl": 0.9, "conf": 0.9, "h_min": 100}


def seguras(D, pl=None, conf=None, h_min=None):
    u = UMBRAL
    return ((D[:, 3] >= (u["pl"] if pl is None else pl)) & (D[:, 4] >= (u["conf"] if conf is None else conf))
            & (D[:, 5] >= (u["h_min"] if h_min is None else h_min)))


class PorFrame:
    """Índice de las filas de C por frame (C no cambia de orden ni de cajas, solo de pista)."""

    def __init__(self, C):
        self.C = C
        self.o = np.argsort(C[:, 0], kind="stable")
        self.f = C[self.o, 0]

    def filas(self, f):
        return self.o[np.searchsorted(self.f, f):np.searchsorted(self.f, f, "right")]

    def solape_max(self, x, propio=True):
        """Máximo de (intersección / área propia) —o IoU si `propio` es False— de la fila x con otra caja."""
        b = self.C[x, 2:6]
        ab = (b[2] - b[0]) * (b[3] - b[1])
        m = 0.0
        for y in self.filas(self.C[x, 0]):
            if y == x:
                continue
            o = self.C[y, 2:6]
            iw = min(b[2], o[2]) - max(b[0], o[0])
            ih = min(b[3], o[3]) - max(b[1], o[1])
            if iw > 0 and ih > 0:
                inter = iw * ih
                den = ab if propio else ab + (o[2] - o[0]) * (o[3] - o[1]) - inter
                m = max(m, inter / den)
        return m


def limpias(C, D, idx, max_solape=0.2):
    """Lecturas cuya caja no comparte más de `max_solape` de su área con otra caja del frame."""
    key = C[:, 1].astype(np.int64) * 10_000_000 + C[:, 0].astype(np.int64)
    o = np.argsort(key)
    ks = key[o]
    kr = D[:, 0].astype(np.int64) * 10_000_000 + D[:, 1].astype(np.int64)
    p = np.minimum(np.searchsorted(ks, kr), len(ks) - 1)
    hay = ks[p] == kr
    out = np.zeros(len(D), bool)
    for i in np.flatnonzero(hay & seguras(D)):
        out[i] = idx.solape_max(o[p[i]]) <= max_solape
    return out


def mejor_corte(f, n, min_lado=3, pureza=0.8, min_span=30):
    """Lecturas (frames `f` ordenados, números `n`) → (k, a, b): las k primeras son de `a` y el resto de `b`; None si
    no hay un cambio claro."""
    best, res = 0, None
    for k in range(min_lado, len(n) - min_lado + 1):
        L, R = n[:k], n[k:]
        a, b = np.bincount(L).argmax(), np.bincount(R).argmax()
        if a == b:
            continue
        la, rb = L == a, R == b
        if la.sum() < min_lado or rb.sum() < min_lado or la.mean() < pureza or rb.mean() < pureza:
            continue
        if np.ptp(f[:k][la]) < min_span or np.ptp(f[k:][rb]) < min_span:
            continue
        s = la.sum() + rb.sum()
        if s > best:
            best, res = s, (k, int(a), int(b))
    return res


def cortar(C, D, ok, idx, candidatas, **kw):
    """Corta en C (columna 1 = pista, se modifica) y en D (lecturas, columna 0) las pistas con cambio de dorsal en las
    lecturas válidas `ok`. Devuelve la lista de cortes (pista, pista_nueva, frame, a, b)."""
    nueva = int(max(C[:, 1].max(), D[:, 0].max() if len(D) else 0)) + 1
    cortes = []
    pend = [int(g) for g in candidatas]
    while pend:
        g = pend.pop()
        m = ok & (D[:, 0] == g)
        if m.sum() < 6:
            continue
        o = np.argsort(D[m, 1])
        f, n = D[m, 1][o], D[m, 2][o].astype(int)
        r = mejor_corte(f, n, **kw)
        if r is None:
            continue
        k, a, b = r
        f0, f1 = f[k - 1], f[k]
        filas = np.flatnonzero((C[:, 1] == g) & (C[:, 0] > f0) & (C[:, 0] <= f1))
        if len(filas):
            iou = np.array([idx.solape_max(x, propio=False) for x in filas])
            corte = int(C[filas[iou.argmax()], 0])           # el frame de más contacto pasa al trozo nuevo
        else:
            corte = int(f1)
        C[(C[:, 1] == g) & (C[:, 0] >= corte), 1] = nueva
        D[(D[:, 0] == g) & (D[:, 1] >= corte), 0] = nueva
        cortes.append((g, nueva, corte, a, b))
        pend += [g, nueva]
        nueva += 1
    return cortes


def equipo_cajas(v):
    """Equipo de una pista con el equipo de sus cajas (la regla de `hosp_track.resumen_pistas`)."""
    v = v[v >= 0].astype(int)
    if len(v) >= 3 and np.bincount(v).max() / len(v) >= 0.7:
        return int(np.bincount(v).argmax())
    return -1


def _grupos(C, D, ok, excl):
    """{(equipo, número): [trozos]} con el número de las lecturas válidas y el equipo de las cajas."""
    num = dorsal_pista(D[ok], pl=UMBRAL["pl"], conf=UMBRAL["conf"], h_min=UMBRAL["h_min"])
    g = C[:, 1].astype(int)
    grupos: dict = {}
    for k, x in num.items():
        if excl(k):
            continue
        e = equipo_cajas(C[g == k, 7])
        if e >= 0:
            grupos.setdefault((e, x), []).append(k)
    return num, grupos


def recortar_solapes(C, D, ok, excl, solape=15, max_vueltas=10):
    """Paso 2. Devuelve la lista de recortes (trozo, frame inicial, frame final, número)."""
    nueva = int(max(C[:, 1].max(), D[:, 0].max())) + 1
    hechos = []
    for _ in range(max_vueltas):
        _, grupos = _grupos(C, D, ok, excl)
        g = C[:, 1].astype(int)
        tocados, cambios = set(), 0
        for (e, x), ks in grupos.items():
            fr = {k: np.unique(C[g == k, 0].astype(int)) for k in ks}
            for i, a in enumerate(ks):
                for b in ks[i + 1:]:
                    if a in tocados or b in tocados:
                        continue
                    com = np.intersect1d(fr[a], fr[b], assume_unique=True)
                    if len(com) <= solape:
                        continue
                    o0, o1 = com[0], com[-1]
                    dentro = [int((ok & (D[:, 0] == k) & (D[:, 2] == x) & (D[:, 1] >= o0) & (D[:, 1] <= o1)).sum())
                              for k in (a, b)]
                    if (dentro[0] > 0) == (dentro[1] > 0):
                        continue                    # las dos (o ninguna) leen el número en el solape: conflicto
                    p = b if dentro[0] else a
                    for lo, hi in ((o0, o1), (o1 + 1, np.inf)):
                        mc = (C[:, 1] == p) & (C[:, 0] >= lo) & (C[:, 0] <= hi)
                        if mc.any():
                            C[mc, 1] = nueva
                            D[(D[:, 0] == p) & (D[:, 1] >= lo) & (D[:, 1] <= hi), 0] = nueva
                            nueva += 1
                    hechos.append((p, int(o0), int(o1), x))
                    tocados |= {a, b}
                    cambios += 1
        if not cambios:
            break
    return hechos


def unir(C, D, ok, excl, solape=15):
    """Pasos 3–5. Devuelve {trozo: (equipo, número)} aceptados, conflictos [(trozo, equipo, número)] y uniones
    [(equipo, número, [trozos por orden])]."""
    num, grupos = _grupos(C, D, ok, excl)
    g = C[:, 1].astype(int)
    apoyo = {k: int((ok & (D[:, 0] == k) & (D[:, 2] == x)).sum()) for k, x in num.items()}
    aceptadas, conflictos, uniones = {}, [], []
    for (e, x), gs in grupos.items():
        gs.sort(key=lambda k: -apoyo[k])
        fr = {k: set(C[g == k, 0].astype(int).tolist()) for k in gs}
        dentro = []
        for k in gs:
            if all(len(fr[k] & fr[h]) <= solape for h in dentro):
                dentro.append(k)
            else:
                conflictos.append((k, e, x))
        for k in dentro:
            aceptadas[k] = (e, x)
        if len(dentro) > 1:
            uniones.append((e, x, sorted(dentro, key=lambda k: min(fr[k]))))
    return aceptadas, conflictos, uniones


def equipo_por_color(C, color, n_min=3):
    """Rellena el equipo de las cajas sin equipo (−1) con el de su pista según el color del torso (R − B medio de la
    pista, `color_pistas.json`). Umbral por vídeo: punto medio entre el R − B medio de las pistas de cada equipo
    (equipo de cajas). Devuelve (C nuevo, cajas rellenadas)."""
    C = C.copy()
    g = C[:, 1].astype(int)
    o = np.argsort(g, kind="stable")
    cortes = np.searchsorted(g[o], np.arange(g.max() + 2))
    rb: dict = {0: [], 1: []}
    for pid, (c, n) in color.items():
        k = int(pid)
        if k > g.max():
            continue
        e = equipo_cajas(C[o[cortes[k]:cortes[k + 1]], 7])
        if e in rb and n >= n_min:
            rb[e].append(c)
    if not rb[0] or not rb[1]:
        return C, 0
    m0, m1 = np.median(rb[0]), np.median(rb[1])
    thr, alto = (m0 + m1) / 2, int(m1 > m0)
    total = 0
    for pid, (c, n) in color.items():
        k = int(pid)
        if n < n_min or k > g.max():
            continue
        filas = o[cortes[k]:cortes[k + 1]]
        vacias = filas[C[filas, 7] < 0]
        C[vacias, 7] = alto if c > thr else 1 - alto
        total += len(vacias)
    return C, total


def quitar_arbitro(z, D, arb, iou_min=0.5):
    """Cajas de jugadores que son el árbitro (`hosp_arbitro2`, revisado por el usuario): pasan a una pista nueva
    marcada como árbitro (T5), que no se corta ni se une; sus lecturas del dorsal van con ella. Así el árbitro deja
    de mezclarse con jugadores en sus pistas. Devuelve (z, D, cajas movidas)."""
    z = {k: z[k] for k in z.files} if hasattr(z, "files") else dict(z)
    C = z["cajas"].copy()
    D = D.copy()
    fa, ca = arb["frame"], arb["caja"]
    ok = ~np.isnan(ca[:, 0])
    fa, ca = fa[ok], ca[ok]
    pos = {int(f): i for i, f in enumerate(fa)}
    nueva = int(max(C[:, 1].max(), D[:, 0].max() if len(D) else 0)) + 1
    idx = PorFrame(C)
    movidas = []
    for f, i in pos.items():
        filas = idx.filas(f)
        if not len(filas):
            continue
        B = C[filas, 2:6]
        b = ca[i]
        x1, y1 = np.maximum(B[:, 0], b[0]), np.maximum(B[:, 1], b[1])
        x2, y2 = np.minimum(B[:, 2], b[2]), np.minimum(B[:, 3], b[3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        u = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        io = inter / np.maximum(u, 1e-9)
        j = int(np.argmax(io))
        if io[j] >= iou_min:
            movidas.append(filas[j])
    movidas = np.array(movidas, int)
    if len(movidas):
        kc = C[movidas, 1].astype(np.int64) * 10_000_000 + C[movidas, 0].astype(np.int64)
        kd = D[:, 0].astype(np.int64) * 10_000_000 + D[:, 1].astype(np.int64)
        D[np.isin(kd, kc), 0] = nueva
        C[movidas, 1] = nueva
    n = nueva + 1
    def ext(a, fill):
        out = np.zeros((n, *a.shape[1:]), a.dtype)
        out[:len(a)] = a
        out[len(a):] = fill
        return out
    z["pista_t5"] = ext(z["pista_t5"], 0)
    z["pista_t5"][nueva] = [0, 10, 0]
    z["pista_equipo"] = ext(z["pista_equipo"], -1)
    z["pista_emb"] = ext(z["pista_emb"], 0)
    z["pista_n_frames"] = np.bincount(C[:, 1].astype(int), minlength=n)[:n].astype(z["pista_n_frames"].dtype)
    z["cajas"] = C
    return z, D, len(movidas)


def procesar(z, D, color, solape=15, max_solape=0.2, eq_color=False):
    C = z["cajas"].astype(np.float64).copy()
    rellenas = 0
    if eq_color:
        C, rellenas = equipo_por_color(C, color)
    D = D.astype(np.float64).copy()
    g_orig = C[:, 1].astype(int)
    nf0, t5_0, emb0 = z["pista_n_frames"], z["pista_t5"], z["pista_emb"].astype(np.float32)
    tot = t5_0.sum(1)
    arb0 = (tot >= 2) & (t5_0[:, 1] >= 0.6 * np.maximum(tot, 1e-9))
    lejos0 = cerca_camara(z)
    idx = PorFrame(C)
    ok = limpias(C, D, idx, max_solape)
    # árbitro, espectadores pegados a la cámara y pistas cortas no se cortan ni se unen
    malas = set(np.flatnonzero(arb0 | lejos0).tolist())
    cortes = cortar(C, D, ok, idx, np.flatnonzero(~arb0 & ~lejos0 & (nf0 >= 30)))
    origen_fila = g_orig                      # la pista del tracker de cada caja (no cambia)

    def origen_de(k):
        m = C[:, 1] == k
        return int(origen_fila[m][0]) if m.any() else -1

    cache: dict = {}

    def excl(k):
        if k not in cache:
            cache[k] = origen_de(k) in malas
        return cache[k]

    recortes = recortar_solapes(C, D, ok, excl, solape)
    aceptadas, conflictos, uniones = unir(C, D, ok, excl, solape)
    g = C[:, 1].astype(int)
    ng = int(max(g.max(), D[:, 0].max())) + 1
    nf = np.bincount(g, minlength=ng)
    origen = np.full(ng, -1)
    origen[g] = origen_fila
    # trozos sin cajas (lecturas huérfanas): no existen
    destino = np.arange(ng)
    for e, x, gs in uniones:
        for h in gs[1:]:
            destino[h] = gs[0]
    # cajas repetidas en un mismo frame dentro de una unión: se queda la del trozo más largo
    nuevo = destino[g]
    clave = nuevo.astype(np.int64) * 10_000_000 + C[:, 0].astype(np.int64)
    o = np.lexsort((-nf[g], clave))
    dup = np.zeros(len(C), bool)
    dup[o[1:]] = clave[o[1:]] == clave[o[:-1]]
    C, g, nuevo, fila_origen = C[~dup], g[~dup], nuevo[~dup], origen_fila[~dup]
    usados = np.unique(nuevo)
    renum = np.full(ng, -1)
    renum[usados] = np.arange(len(usados))
    C[:, 1] = renum[nuevo]
    D[:, 0] = renum[destino[D[:, 0].astype(int)]]
    D = D[D[:, 0] >= 0]
    m = len(usados)
    nf_n = np.bincount(C[:, 1].astype(int), minlength=m)
    gn = C[:, 1].astype(int)
    oo = np.argsort(gn, kind="stable")
    eq_n = np.full(m, -1)
    for s in np.split(oo, np.flatnonzero(np.diff(gn[oo])) + 1):
        eq_n[gn[s[0]]] = equipo_cajas(C[s, 7])
    t5_n = np.zeros((m, 3))
    emb_n = np.zeros((m, emb0.shape[1]))
    num_n = np.full(m, -1)
    conf_n = np.zeros(m, bool)
    orig_n = [set() for _ in range(m)]
    col_n: dict = {}
    conf_set = {c[0] for c in conflictos}
    for k in range(ng):
        j = renum[destino[k]]
        if j < 0 or origen[k] < 0:
            continue
        p = origen[k]
        frac = nf[k] / max(nf0[p], 1)
        t5_n[j] += t5_0[p] * frac
        emb_n[j] += nf[k] * emb0[p]
        orig_n[j].add(int(p))
        if k in aceptadas:
            num_n[j] = aceptadas[k][1]
        conf_n[j] |= k in conf_set
        c = color.get(str(int(p)))
        if c is not None:
            a, n = col_n.get(int(j), (0.0, 0))
            col_n[int(j)] = (a + c[0] * c[1] * frac, n + c[1] * frac)
    emb_n /= np.linalg.norm(emb_n, axis=1, keepdims=True) + 1e-9
    col_n = {str(j): [round(a / max(n, 1e-9), 2), round(n)] for j, (a, n) in col_n.items()}
    out = {"cajas": C.astype(np.float32), "trozos": z["trozos"], "pista_n_frames": nf_n, "pista_equipo": eq_n,
           "pista_t5": t5_n, "pista_emb": emb_n.astype(np.float16), "pista_dorsal": D.astype(np.float32),
           "pista_numero": num_n, "pista_conflicto": conf_n, "caja_origen": fila_origen.astype(np.int32),
           "pista_origen": np.array(json.dumps([sorted(x) for x in orig_n]))}
    info = {"cortes": cortes, "recortes": recortes, "conflictos": conflictos, "uniones": uniones,
            "emb_trozo": emb0[np.maximum(origen, 0)], "aceptadas": aceptadas, "origen": origen,
            "lecturas_validas": int(ok.sum()), "lecturas_seguras": int(seguras(D).sum()), "cajas_con_equipo_color": rellenas}
    return out, col_n, info


def auc(pos, neg):
    """P(parecido de un par unido > el de un par con otro número), empates a medias."""
    if not pos or not neg:
        return None
    p, n = np.asarray(pos), np.asarray(neg)
    r = np.searchsorted(np.sort(n), p, "left") + np.searchsorted(np.sort(n), p, "right")
    return round(float(r.sum() / (2 * len(p) * len(n))), 3)


def medidas(z, D):
    """Sin GT: pistas con número, mezclas y conflictos (como `hosp_stats`, con todas las lecturas seguras) y
    tiempo-jugador con número."""
    C = z["cajas"]
    g = C[:, 1].astype(int)
    nf, eq, t5 = z["pista_n_frames"], z["pista_equipo"], z["pista_t5"]
    tot = t5.sum(1)
    arb = (tot >= 2) & (t5[:, 1] >= 0.6 * np.maximum(tot, 1e-9))
    pos = (nf >= 30) & (eq >= 0) & ~arb & ~cerca_camara(z)
    S = D[seguras(D)]
    S = S[pos[S[:, 0].astype(int)]]
    num = dorsal_pista(S, pl=UMBRAL["pl"], conf=UMBRAL["conf"], h_min=UMBRAL["h_min"])
    if "pista_numero" in z:              # después de unir: el número que quedó (los conflictos lo perdieron)
        num = {int(k): int(x) for k, x in enumerate(z["pista_numero"]) if x >= 0 and pos[k]}
    mezcla = 0
    for k in np.unique(S[:, 0]).astype(int):
        x = S[S[:, 0] == k, 2].astype(int)
        top = np.sort(np.bincount(x))[::-1]
        if len(x) >= 3 and len(top) > 1 and top[1] >= 3 and top[1] >= 0.25 * len(x):
            mezcla += 1
    fr = {k: set(C[g == k, 0].astype(int).tolist()) for k in num}
    grupos: dict = {}
    for k, x in num.items():
        grupos.setdefault((int(eq[k]), x), []).append(k)
    conflictos = sum(len(fr[a] & fr[b]) > 15 for ks in grupos.values() for i, a in enumerate(ks) for b in ks[i + 1:])
    tiempo = nf[pos].sum()
    con_num = sum(nf[k] for k in num if pos[k])
    return {"pistas": int(pos.sum()), "pistas_con_numero": len(num), "mezclas": mezcla, "conflictos": int(conflictos),
            "jugadores_con_numero": len(grupos), "pistas_por_numero": round(len(num) / max(len(grupos), 1), 2),
            "tiempo_jugador_con_numero": round(float(con_num / max(tiempo, 1)), 3),
            "frames_jugador": int(tiempo), "frames_jugador_con_numero": int(con_num)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--dorsales", default="outputs/tanda8/dorsal_v2")
    ap.add_argument("--colores", default="outputs/tanda8/color_pistas.json")
    ap.add_argument("--out", default="outputs/tanda8/unidas")
    ap.add_argument("--solape", type=int, default=15)
    ap.add_argument("--max-solape-caja", type=float, default=0.2)
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--pl", type=float, default=0.9, help="p_legible mínima de una lectura segura")
    ap.add_argument("--conf", type=float, default=0.9, help="confianza mínima de una lectura segura")
    ap.add_argument("--arbitro", help="carpeta de hosp_arbitro2: sus cajas salen de las pistas de jugadores")
    ap.add_argument("--equipo-color", action="store_true",
                    help="cajas sin equipo: el de su pista según el color del torso (equipo_por_color)")
    a = ap.parse_args()
    UMBRAL.update(pl=a.pl, conf=a.conf)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    colores = json.loads(Path(a.colores).read_text())
    col_out, res, detalle, pares_si, pares_no = {}, {}, {}, {}, {}
    for p in sorted((Path(a.t8) / "pistas").glob("*.npz")):
        v = p.stem
        if a.videos and v not in a.videos:
            continue
        z = np.load(p)
        D = np.load(Path(a.dorsales) / f"{v}.npy")
        movidas = 0
        if a.arbitro and (Path(a.arbitro) / f"{v}.npz").exists():
            z, D, movidas = quitar_arbitro(z, D, np.load(Path(a.arbitro) / f"{v}.npz"))
        antes = medidas(z, D)
        nz, col, info = procesar(z, D, colores.get(v, {}), a.solape, a.max_solape_caja, a.equipo_color)
        np.savez_compressed(out / f"{v}.npz", **nz)
        col_out[v] = col
        despues = medidas(nz, nz["pista_dorsal"])
        # parecido (embedding medio de la pista del tracker) entre trozos unidos frente a trozos del mismo equipo
        # con otro número; los trozos de una misma pista del tracker no cuentan (mismo embedding)
        E, org = info["emb_trozo"], info["origen"]
        si = [float(E[gs[i]] @ E[gs[j]]) for _, _, gs in info["uniones"] for i in range(len(gs))
              for j in range(i + 1, len(gs)) if org[gs[i]] != org[gs[j]]]
        acc = info["aceptadas"]
        ks = list(acc)
        no = [float(E[ks[i]] @ E[ks[j]]) for i in range(len(ks)) for j in range(i + 1, len(ks))
              if acc[ks[i]][0] == acc[ks[j]][0] and acc[ks[i]][1] != acc[ks[j]][1] and org[ks[i]] != org[ks[j]]]
        res[v] = {"antes": antes, "despues": despues, "lecturas_seguras": info["lecturas_seguras"],
                  "lecturas_validas": info["lecturas_validas"],
                  "cajas_con_equipo_color": info["cajas_con_equipo_color"], "cortes": len(info["cortes"]),
                  "recortes": len(info["recortes"]), "conflictos_quitados": len(info["conflictos"]),
                  "grupos_unidos": len(info["uniones"]), "trozos_unidos": int(sum(len(x[2]) for x in info["uniones"])),
                  "parecido_auc": auc(si, no), "cajas_arbitro_quitadas": movidas}
        pares_si[v], pares_no[v] = si, no
        detalle[v] = {"cortes": [list(map(int, c)) for c in info["cortes"]],
                      "recortes": [list(map(int, c)) for c in info["recortes"]],
                      "conflictos": [list(map(int, c)) for c in info["conflictos"]],
                      "uniones": [[int(e), int(x), [int(h) for h in gs]] for e, x, gs in info["uniones"]]}
        print(v, json.dumps(res[v], ensure_ascii=False), flush=True)
    si = [x for v in pares_si.values() for x in v]
    no = [x for v in pares_no.values() for x in v]
    res["_total"] = {"parecido_auc": auc(si, no), "pares_unidos": len(si), "pares_otro_numero": len(no),
                     **{k: sum(r[k] for r in res.values()) for k in ("cortes", "recortes", "conflictos_quitados",
                                                                    "grupos_unidos", "trozos_unidos")}}
    print("_total", json.dumps(res["_total"], ensure_ascii=False))
    (out / "color_pistas.json").write_text(json.dumps(col_out))
    (out / "resumen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (out / "detalle.json").write_text(json.dumps(detalle))


if __name__ == "__main__":
    main()
