"""Fase 1 del plan de identidad (`docs/plan_identidad.md`): identidad probabilística por tramo.

**Etiquetas** (K = 48): equipo 0 o 1 × dorsal 1–23, árbitro (también jueces de línea) y «otra persona» (cajas
sobrantes, duplicados, público). **Unidad:** el tramo, es decir, una pista de v3 cortada al entrar y al salir de los
grupos (`grupos.cortar_grupos`; fuera de los contactos la pureza es 0,997).

**Pruebas por tramo** (log-verosimilitud sobre las K etiquetas):
- **Dorsal:** cada lectura (n, confianza) da P(n | dorsal d) = η·[n = d] + (1 − η)/23. η = P(la lectura es el número
  del dueño de la caja) por confianza y solape de la caja: la contaminación del vecino sale de ahí. Se aprende en un
  partido de entrenamiento (`ModeloLectura`).
- **Color:** el logit del clasificador de equipo sumado en el tramo, con un máximo de `n_col` cajas efectivas (las
  cajas seguidas no son independientes). Lo mismo para el árbitro. «Otra persona» = mezcla de los dos equipos.

**Enlaces blandos** entre tramos (técnica 2): los candidatos de `grupos.candidatos` (mismo grupo, trozo siguiente de
la misma pista) y las reapariciones sin grupo (hueco ≤ `reap_s`, distancia en la imagen compensando la cámara). El coste
es el de `unir_grupos` (apariencia, hueco, misma pista, veto por equipo). La afinidad exp(−coste/τ), con «nuevo» y
«fin» a precio β, se hace doblemente estocástica con Sinkhorn: cada tramo sigue en uno como mucho.

**Inferencia** (escalera de la fase 1):
- `adelante`: creencia = mezcla de las de los antecesores (o la plantilla si es nuevo) × pruebas (técnica 2).
- `suavizado`: + mensaje hacia atrás: un dorsal después del contacto informa antes (técnica 3).
- `exclusividad`: dos tramos a la vez no son el mismo jugador; mensaje de campo medio Π (1 − q_j(k)), iterado con
  amortiguación (técnica 4).
- `plantilla`: la distribución previa de las etiquetas se reestima con las creencias (EM, técnica 5).
- `map`: etiqueta final por programación entera con la exclusividad (técnica 7), frente a la más probable por tramo.

**Bases:** v3, v3 + grupos y las reglas duras (`identidad_dorsal.relabel_by_numbers`, y la cadena de
`hosp_dorsal_unir`: lecturas seguras y limpias, cortar, recortar solapes, unir). Cada pista se nombra con ≥ 3 lecturas
seguras y una mayoría del 70 %.

**Oráculos:** dorsal perfecto donde el dueño es legible; enlaces perfectos (salida de los grupos y reapariciones).

**Métricas** (`medir`): identidad con nombre correcta (fracción del tiempo de jugador), precisión de los nombres, ECE,
cobertura con precisión ≥ 0,95, IDF1, HOTA y cambios de id.

    python -m tracking_lab.identidad_prob ajustar        # τ, β, λ, n_col y exclusividad en el partido de entrenamiento
    python -m tracking_lab.identidad_prob lab            # escalera, bases y oráculos en los partidos largos
    python -m tracking_lab.identidad_prob render         # lo mismo en los 8 clips de render (ajuste en ELEGIR)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp

NUM = 23
K = 2 * NUM + 2
ARB, OTRO = 2 * NUM, 2 * NUM + 1
OUT = Path("outputs/ident/fase1")
AJUSTE_LAB = OUT / "ajuste.json"           # λ, n_col, τ y β del partido de entrenamiento (`ajustar`)
LARGOS = Path("outputs/ident/largos")
ENTRENO = ("partido_s7100", "A")          # el read-model y los parámetros se ajustan aquí; se mide en el resto
# métricas de tracking que se informan siempre; la principal es HOTA_050_075 (media de α 0,50…0,75, decisión del
# 2026-12-10); el HOTA estándar (0,05…0,95) queda solo como referencia
TRACKING = ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "IDF1", "cambios_id_por_jugador", "HOTA", "AssA")


def etiqueta(team, num):
    team, num = np.asarray(team), np.asarray(num)
    ok = ((team == 0) | (team == 1)) & (num >= 1) & (num <= NUM)
    return np.where(ok, team.clip(0, 1) * NUM + num.clip(1, NUM) - 1, OTRO)


def nombre(k):
    k = int(k)
    return "árbitro" if k == ARB else "otra" if k == OTRO else f"{'AB'[k // NUM]}{k % NUM + 1}"


# ------------------------------------------------------------------------------------------------ datos
def por_frame(o):
    orden = np.argsort(o[:, 0], kind="stable")
    f = o[orden, 0].astype(int)
    T = int(f.max()) + 1 if len(f) else 0
    cortes = np.searchsorted(f, np.arange(T + 1))
    return orden, cortes


def fila_det(o, d, min_iou=0.6):
    """Detección (fila de `d`) de cada fila de `o` por IoU, o −1."""
    from .trackers.kalman import iou_matrix
    res = np.full(len(o), -1)
    oo, co = por_frame(o)
    od, cd = por_frame(d)
    for f in range(min(len(co), len(cd)) - 1):
        a, b = oo[co[f]:co[f + 1]], od[cd[f]:cd[f + 1]]
        if not len(a) or not len(b):
            continue
        iou = iou_matrix(o[a, 2:6], d[b, 1:5])
        j = iou.argmax(1)
        ok = iou[np.arange(len(a)), j] >= min_iou
        res[a[ok]] = b[j[ok]]
    return res


def solape_filas(o):
    """Máximo de intersección / área propia de cada fila con otra caja del mismo frame."""
    res = np.zeros(len(o))
    oo, co = por_frame(o)
    for f in range(len(co) - 1):
        a = oo[co[f]:co[f + 1]]
        if len(a) < 2:
            continue
        B = o[a, 2:6]
        iw = np.clip(np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0]), 0, None)
        ih = np.clip(np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1]), 0, None)
        r = iw * ih / np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1e-6)[:, None]
        np.fill_diagonal(r, 0)
        res[a] = r.max(1)
    return res


def verdad_filas(c, o):
    """Etiqueta verdadera de cada fila de `o` (emparejada con el GT por frame, IoU ≥ 0,5) y el jugador (o −1)."""
    from .eval.metrics import match_per_frame
    key = o[:, 0].astype(np.int64) * 1_000_000 + o[:, 1].astype(np.int64)
    orden = np.argsort(key)
    ks = key[orden]

    def filas(M):
        f, p = np.nonzero(M >= 0)
        pos = np.searchsorted(ks, f.astype(np.int64) * 1_000_000 + M[f, p])
        return orden[pos], p

    lab = np.full(len(o), OTRO)
    jug = np.full(len(o), -1)
    if c["otros"].any():
        r, _ = filas(match_per_frame(c["visible_todo"], c["otros"], o, c["T"]))
        lab[r] = ARB
    r, p = filas(match_per_frame(c["visible"], c["present"], o, c["T"]))
    lab[r] = etiqueta(c["team_gt"][p], c["number_gt"][p])
    jug[r] = p
    return lab, jug


def dorsal_lab(sd: Path, cam: str, dorsal):
    """Lecturas del laboratorio: las independientes del npz o, con `RUCK_LECTOR_LAB=pegajoso`, las de errores
    pegajosos de la fase 2 (`ident_fase2 correlar`)."""
    import os
    v = os.environ.get("RUCK_LECTOR_LAB")
    return np.load(sd / f"dorsal_{v}_{cam}.npy") if v else dorsal


def cargar(sd: Path, cam: str):
    """Banco de un partido largo y una cámara (lo que deja `ident_lab tramos`)."""
    from .ident_lab import cargar_largo
    sim, camt, gt, c = cargar_largo(sd, cam)
    z = dict(np.load(sd / f"ident_{cam}.npz"))
    z["dorsal"] = dorsal_lab(sd, cam, z["dorsal"])
    with open(sd / f"tramos_{cam}.pkl", "rb") as f:
        tr = pickle.load(f)
    o = z["o"]
    b = {"nombre": f"{sd.name}_{cam}", "c": c, "o": o, "out": z["out"], "d": z["d"], "tr": tr,
         "dorsal": z["dorsal"], "color": z["color"], "dueno": z["dueno"], "legible_dueno": z["legible_dueno"],
         "camara": camt, "sim": sim}
    b["fd"] = fila_det(o, z["d"])
    b["sol"] = solape_filas(o)
    b["verdad"], b["jug"] = verdad_filas(c, o)
    b["v_tramo"] = np.array([np.bincount(b["verdad"][t["filas"]], minlength=K).argmax() for t in tr])
    return b


# ------------------------------------------------------------------------------------------------ pruebas
CONF_B = np.array([0.0, 0.5, 0.7, 0.85, 0.95, 1.01])
SOL_B = np.array([0.0, 0.1, 0.3, 0.5, 1.01])


class ModeloLectura:
    """η(confianza, solape) = P(la lectura es el número del dueño de la caja), por casillas."""

    def __init__(self, eta=None):
        self.eta = eta

    def ajustar(self, bancos):
        n = np.zeros((len(CONF_B) - 1, len(SOL_B) - 1))
        ok = np.zeros_like(n)
        for b in bancos:
            j = b["fd"]
            r = np.flatnonzero((j >= 0) & (b["verdad"] < 2 * NUM))
            r = r[b["dorsal"][j[r], 0] >= 0]
            ci = np.digitize(b["dorsal"][j[r], 1], CONF_B) - 1
            si = np.digitize(b["sol"][r], SOL_B) - 1
            bien = b["dorsal"][j[r], 0] == b["verdad"][r] % NUM + 1
            np.add.at(n, (ci, si), 1)
            np.add.at(ok, (ci, si), bien)
        marg = (ok.sum(1) + 1) / (n.sum(1) + 2)
        self.eta = np.where(n >= 20, (ok + 1) / (n + 2), marg[:, None])
        self.n = n
        return self

    def __call__(self, conf, sol):
        ci = np.clip(np.digitize(conf, CONF_B) - 1, 0, len(CONF_B) - 2)
        si = np.clip(np.digitize(sol, SOL_B) - 1, 0, len(SOL_B) - 2)
        return np.clip(self.eta[ci, si], 1e-3, 0.999)


def pruebas(b, modelo, n_col=10.0, lam=1.0, dorsal=None, eta_fijo=None, extra=None, n_dor=None):
    """Log-verosimilitud (tramos × K) con el dorsal y el color de cada tramo. `extra`: filas → lecturas añadidas
    (oráculo de dos cámaras). `n_dor`: máximo de lecturas efectivas por tramo (los errores del lector se repiten
    dentro de un tramo: en el render, el 69–80 % de los pares de lecturas erróneas dan el mismo número)."""
    tr, fd = b["tr"], b["fd"]
    dor = b["dorsal"] if dorsal is None else dorsal
    col = b["color"]
    L = np.zeros((len(tr), K))
    for i, t in enumerate(tr):
        j = fd[t["filas"]]
        ok = j >= 0
        jj = j[ok]
        if len(jj):
            p1 = np.clip(col[jj, 0], 1e-3, 1 - 1e-3)
            pr = np.clip(col[jj, 1], 1e-3, 1 - 1e-3)
            w = min(1.0, n_col / len(jj))
            nr = w * np.log(1 - pr).sum()
            L[i, :NUM] += w * np.log(1 - p1).sum() + nr
            L[i, NUM:2 * NUM] += w * np.log(p1).sum() + nr
            L[i, ARB] += w * np.log(pr).sum()
            L[i, OTRO] += w * len(jj) * np.log(0.5) + nr
            lee = dor[jj, 0] >= 0
            if lee.any():
                n_r = dor[jj[lee], 0].astype(int)
                eta = (np.full(lee.sum(), eta_fijo) if eta_fijo is not None
                       else modelo(dor[jj[lee], 1], b["sol"][t["filas"][ok][lee]]))
                wd = min(1.0, n_dor / len(n_r)) if n_dor else 1.0
                _sumar_lecturas(L[i], n_r, eta, lam * wd)
        if extra is not None and i in extra:
            n_r, eta = extra[i]
            _sumar_lecturas(L[i], n_r, eta, lam)
    return L


def evidencia(b, modelo, cfg, dorsal=None, eta_fijo=None, extra=None, extra_tramo=None):
    """Fase 2 (`cfg["evidencia"]`, una `ident_fase2.EvidenciaTramo`): dorsal y color aprendidos por tramo. Si no,
    las pruebas de la fase 1 (caja a caja, con los topes `n_col` y `n_dor`). `extra_tramo` (oráculo A↔B por tramo)
    solo existe en la fase 2."""
    ev = cfg.get("evidencia")
    if ev is not None and not isinstance(ev, str):
        return ev(b, dorsal, eta_fijo, extra, extra_tramo)
    if extra_tramo is not None:
        raise ValueError("extra_tramo necesita la evidencia de la fase 2")
    return pruebas(b, modelo, cfg["n_col"], cfg["lam"], dorsal, eta_fijo, extra, n_dor=cfg.get("n_dor"))


def _sumar_lecturas(Li, n_r, eta, lam):
    base = np.log((1 - eta) / NUM)
    Li[:2 * NUM] += lam * base.sum()
    Li[ARB] += lam * len(n_r) * np.log(1 / NUM)
    Li[OTRO] += lam * len(n_r) * np.log(1 / NUM)
    v = (n_r >= 1) & (n_r <= NUM)
    gan = lam * (np.log(eta[v] + (1 - eta[v]) / NUM) - base[v])
    np.add.at(Li, n_r[v] - 1, gan)
    np.add.at(Li, NUM + n_r[v] - 1, gan)


# ------------------------------------------------------------------------------------------------ enlaces
def homografias(camt, T):
    G = [np.eye(3)]
    for f in range(1, T):
        G.append(G[-1] @ np.linalg.inv(camt.image_to_image(f - 1, f)))
    return np.array(G)


def candidatos_todos(b, reap_s=5.0, fps=30, w_app=2.0, w_gap=0.1, w_orig=1.0, w_pos_reap=0.5, app_falta=0.5,
                     G=None, max_reap=8, campo=None, w_m=0.3, v_max=9.5):
    """Lista de enlaces (a, b, coste) entre tramos: los de `grupos.candidatos` y las reapariciones sin grupo.
    Con `campo` ({"ini", "fin"}: posición en metros al empezar y al acabar cada tramo, NaN si no hay), las
    reapariciones se buscan por distancia alcanzable en el campo (≤ 2 m + v_max · hueco) y todos los enlaces pagan
    w_m · distancia / (1 + hueco): el oráculo 22."""
    from .grupos import candidatos
    tr = b["tr"]
    n = len(tr)
    ok, sigue, gap = candidatos(tr)
    A, B = np.nonzero(ok)
    f0 = np.array([t["f0"] for t in tr])
    f1 = np.array([t["f1"] for t in tr])
    sin_fin = np.array([t["ev_fin"] is None for t in tr])
    sin_ini = np.array([t["ev_ini"] is None for t in tr])
    # reapariciones: a acaba sin grupo, b empieza sin grupo después (hueco ≤ reap_s)
    o = b["o"]
    orden = np.argsort(f0)
    ra, rb, rd = [], [], []
    for a in np.flatnonzero(sin_fin):
        lo, hi = np.searchsorted(f0[orden], [f1[a] + 1, f1[a] + reap_s * fps], side="left")
        cand = orden[lo:hi + 1]
        cand = cand[sin_ini[cand] & (f0[cand] > f1[a]) & (f0[cand] <= f1[a] + reap_s * fps) & ~ok[a, cand]]
        if not len(cand):
            continue
        ua = o[tr[a]["filas"][-1]]
        pa = np.array([(ua[2] + ua[4]) / 2, ua[5], 1.0])
        h = max(ua[5] - ua[3], 1.0)
        mios = []
        for c_ in cand:
            gs = (f0[c_] - f1[a]) / fps
            if campo is not None and np.isfinite(campo["fin"][a]).all() and np.isfinite(campo["ini"][c_]).all():
                dm = float(np.linalg.norm(campo["fin"][a] - campo["ini"][c_]))
                if dm <= 2.0 + v_max * gs:
                    mios.append((dm / (1 + gs), c_))
                continue
            ub = o[tr[c_]["filas"][0]]
            pb = np.array([(ub[2] + ub[4]) / 2, ub[5]])
            if G is not None:
                q = np.linalg.solve(G[int(ub[0])], G[int(ua[0])] @ pa)
                q = q[:2] / q[2]
            else:
                q = pa[:2]
            dist = np.linalg.norm(q - pb) / h
            if dist <= 1.5 + 3.0 * gs:
                mios.append((dist / (1 + gs), c_))
        for dd, c_ in sorted(mios)[:max_reap]:
            ra.append(a)
            rb.append(c_)
            rd.append(dd)
    A = np.r_[A, ra].astype(int)
    B = np.r_[B, rb].astype(int)
    dpos = np.r_[np.zeros(len(A) - len(ra)), rd]
    if campo is not None:                       # la distancia en el campo sustituye a la de la imagen
        dm = np.linalg.norm(campo["fin"][A] - campo["ini"][B], axis=1) / (1 + (f0[B] - f1[A]) / fps)
        dpos = np.where(np.isfinite(dm), w_m * dm / max(w_pos_reap, 1e-9), dpos)
    dim = next((len(t["app"]) for t in tr if t["app"] is not None), 1)
    ap = np.array([t["app"] if t["app"] is not None else np.zeros(dim) for t in tr])
    tiene = np.array([t["app"] is not None for t in tr])
    da = np.where(tiene[A] & tiene[B], 1 - np.sum(ap[A] * ap[B], 1), app_falta)
    sg = sigue[A, B]
    tm = np.array([t["team"] for t in tr])
    choca = (tm[A] >= 0) & (tm[B] >= 0) & (tm[A] != tm[B]) & ~sg
    C = w_app * da + w_gap * gap[A, B] / fps - w_orig * sg + w_pos_reap * dpos
    k = ~choca
    return A[k], B[k], C[k], n


def sinkhorn(S, s_fin, s_nuevo, iters=60):
    """S (na × nb) en log con −inf donde no hay enlace; devuelve P (na+1 × nb+1) con «fin» y «nuevo»."""
    na, nb = S.shape
    Z = np.full((na + 1, nb + 1), -np.inf)
    Z[:na, :nb] = S
    Z[:na, nb] = s_fin
    Z[na, :nb] = s_nuevo
    Z[na, nb] = 0.0
    lmu = np.r_[np.zeros(na), np.log(nb)]
    lnu = np.r_[np.zeros(nb), np.log(na)]
    u, v = np.zeros(na + 1), np.zeros(nb + 1)
    for _ in range(iters):
        u = lmu - logsumexp(Z + v[None], axis=1)
        v = lnu - logsumexp(Z + u[:, None], axis=0)
    return np.exp(Z + u[:, None] + v[None])


class Enlaces:
    """Enlaces blandos: pre[b] = [(a, p)], suc[a] = [(b, p)], nuevo[b], fin[a]."""

    def __init__(self, n):
        self.n = n
        self.pre = [[] for _ in range(n)]
        self.suc = [[] for _ in range(n)]
        self.nuevo = np.ones(n)
        self.fin = np.ones(n)

    @classmethod
    def blandos(cls, A, B, C, n, tau=0.3, beta=1.0):
        e = cls(n)
        if not len(A):
            return e
        # componentes del grafo bipartito (finales a, principios n + b)
        g = coo_matrix((np.ones(len(A)), (A, n + B)), shape=(2 * n, 2 * n))
        nc, lab = connected_components(g, directed=False)
        orden = np.argsort(lab[A], kind="stable")
        cortes = np.searchsorted(lab[A][orden], np.arange(nc + 1))
        for comp in range(nc):
            k = orden[cortes[comp]:cortes[comp + 1]]
            if not len(k):
                continue
            ua, ia = np.unique(A[k], return_inverse=True)
            ub, ib = np.unique(B[k], return_inverse=True)
            S = np.full((len(ua), len(ub)), -np.inf)
            S[ia, ib] = -C[k] / tau
            P = sinkhorn(S, -beta / tau, -beta / tau)
            filas = P[:len(ua)]
            filas = filas / filas.sum(1, keepdims=True)         # para el mensaje hacia atrás (cada a: 1)
            for x, a in enumerate(ua):
                e.fin[a] = filas[x, -1]
                for y in np.flatnonzero(np.isfinite(S[x])):
                    e.suc[a].append((ub[y], filas[x, y]))
            for y, bb in enumerate(ub):
                e.nuevo[bb] = P[-1, y]
                for x in np.flatnonzero(np.isfinite(S[:, y])):
                    e.pre[bb].append((ua[x], P[x, y]))
        return e

    @classmethod
    def oraculo(cls, A, B, C, n, v_tramo, jug_tramo):
        """Enlaces perfectos entre candidatos: a → b si son el mismo jugador (el más cercano en el tiempo)."""
        from scipy.optimize import linear_sum_assignment
        e = cls(n)
        igual = (jug_tramo[A] == jug_tramo[B]) & (jug_tramo[A] >= 0)
        A, B, C = A[igual], B[igual], C[igual]
        if not len(A):
            return e
        ua, ia = np.unique(A, return_inverse=True)
        ub, ib = np.unique(B, return_inverse=True)
        M = np.full((len(ua), len(ub)), 1e6)
        M[ia, ib] = C
        r, c = linear_sum_assignment(M)
        for x, y in zip(r, c):
            if M[x, y] < 1e6:
                a, bb = ua[x], ub[y]
                e.suc[a].append((bb, 1.0))
                e.pre[bb].append((a, 1.0))
                e.fin[a] = 0.0
                e.nuevo[bb] = 0.0
        return e


# ------------------------------------------------------------------------------------------------ inferencia
def solapes(tr):
    """Matriz dispersa (n × n) de tramos que coinciden en el tiempo."""
    f0 = np.array([t["f0"] for t in tr])
    f1 = np.array([t["f1"] for t in tr])
    orden = np.argsort(f0)
    fs = f0[orden]
    I, J = [], []
    for i in range(len(tr)):
        hi = np.searchsorted(fs, f1[i], side="right")
        lo = np.searchsorted(fs, f0[i], side="left")
        js = orden[lo:hi]
        js = js[js != i]
        I.append(np.full(len(js), i))
        J.append(js)
    I, J = np.concatenate(I), np.concatenate(J)
    M = coo_matrix((np.ones(len(I)), (I, J)), shape=(len(tr), len(tr))).tocsr()
    return ((M + M.T) > 0).astype(float)


def _norm(lv):
    return np.exp(lv - logsumexp(lv))


def niveles(enl, tr):
    """Matrices dispersas de los enlaces y niveles del grafo (hacia delante: profundidad desde los tramos sin
    antecesor; hacia atrás: altura desde los que no tienen sucesor). Los tramos de un nivel se procesan de golpe."""
    n = enl.n
    if getattr(enl, "_niv", None) is not None:
        return enl._niv
    I, J, V = [], [], []
    for bb in range(n):
        for a, p in enl.pre[bb]:
            I.append(a)
            J.append(bb)
            V.append(p)
    Ppre = csr_matrix((V, (I, J)), shape=(n, n)).tocsc()
    I, J, V = [], [], []
    for a in range(n):
        for bb, p in enl.suc[a]:
            I.append(a)
            J.append(bb)
            V.append(p)
    Psuc = csr_matrix((V, (I, J)), shape=(n, n))
    prof = np.zeros(n, int)
    for bb in np.argsort([t["f0"] for t in tr], kind="stable"):
        if enl.pre[bb]:
            prof[bb] = 1 + max(prof[a] for a, _ in enl.pre[bb])
    alt = np.zeros(n, int)
    for a in np.argsort([-t["f1"] for t in tr], kind="stable"):
        if enl.suc[a]:
            alt[a] = 1 + max(alt[bb] for bb, _ in enl.suc[a])
    grupos = lambda v: [np.flatnonzero(v == k) for k in range(v.max() + 1)] if n else []   # noqa: E731
    enl._niv = (Ppre, Psuc, grupos(prof), grupos(alt))
    return enl._niv


def adelante_v(E, enl, tr, pi):
    Ppre, _, niv, _ = niveles(enl, tr)
    n = len(E)
    alfa = np.zeros((n, K))
    filt = np.zeros((n, K))
    for B in niv:
        m = enl.nuevo[B, None] * pi[None] + Ppre[:, B].T @ filt
        alfa[B] = m / m.sum(1, keepdims=True)
        lv = np.log(alfa[B] + 1e-300) + E[B]
        filt[B] = np.exp(lv - logsumexp(lv, axis=1, keepdims=True))
    return alfa, filt


def atras_v(E, enl, tr, pi):
    _, Psuc, _, niv = niveles(enl, tr)
    n = len(E)
    beta = np.ones((n, K))
    R = np.zeros((n, K))
    lpi = np.log(pi + 1e-300)
    for A in niv:
        m = enl.fin[A, None] + Psuc[A] @ R
        beta[A] = m / m.max(1, keepdims=True)
        lw = E[A] + np.log(beta[A] + 1e-300)
        R[A] = np.exp(lw - logsumexp(lpi[None] + lw, axis=1, keepdims=True))
    return beta


def adelante(E, enl, orden0, pi):
    n = len(E)
    alfa = np.zeros((n, K))
    filt = np.zeros((n, K))
    for b in orden0:
        m = enl.nuevo[b] * pi
        for a, p in enl.pre[b]:
            m = m + p * filt[a]
        alfa[b] = m / m.sum()
        filt[b] = _norm(np.log(alfa[b] + 1e-300) + E[b])
    return alfa, filt


def atras(E, enl, orden1, pi):
    n = len(E)
    beta = np.ones((n, K))
    lpi = np.log(pi + 1e-300)
    for a in orden1:
        m = np.full(K, enl.fin[a])
        for bb, p in enl.suc[a]:
            lw = E[bb] + np.log(beta[bb] + 1e-300)
            m = m + p * np.exp(lw - logsumexp(lpi + lw))
        beta[a] = m / m.max()
    return beta


def inferir(L, tr, enl, modo="plantilla", iters=10, amort=0.5, pi0=None, O=None, alfa_dir=0.5, excl=1.0):
    """Creencias por tramo (n × K). Modos en orden: adelante, suavizado, exclusividad, plantilla."""
    escalera = ["adelante", "suavizado", "exclusividad", "plantilla"]
    nivel = escalera.index(modo)
    n = len(L)
    pi = np.r_[np.full(2 * NUM, 0.8 / (2 * NUM)), 0.05, 0.15] if pi0 is None else pi0.copy()
    X = np.zeros((n, K))
    if nivel >= 2 and O is None:
        O = solapes(tr)
    post = None
    for _ in range(iters if nivel >= 2 else 1):
        E = L + X
        alfa, filt = adelante_v(E, enl, tr, pi)
        if nivel == 0:
            post = filt
        else:
            beta = atras_v(E, enl, tr, pi)
            lp = np.log(alfa + 1e-300) + E + np.log(beta + 1e-300)
            post = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
        if nivel >= 2:
            Xn = excl * (O @ np.log1p(-np.clip(post[:, :2 * NUM], 0, 0.995)))
            X[:, :2 * NUM] = amort * X[:, :2 * NUM] + (1 - amort) * Xn
        if nivel >= 3:
            pi = alfa_dir + post.sum(0)
            pi = pi / pi.sum()
    return post, pi


def cliques_maximales(tr):
    """Conjuntos maximales de tramos simultáneos (grafo de intervalos, barrido)."""
    ev = []
    for i, t in enumerate(tr):
        ev.append((t["f0"], 0, i))
        ev.append((t["f1"], 1, i))
    ev.sort()
    activos, res, ultimo_inicio = set(), [], False
    for _, tipo, i in ev:
        if tipo == 0:
            activos.add(i)
            ultimo_inicio = True
        else:
            if ultimo_inicio and len(activos) > 1:
                res.append(sorted(activos))
            ultimo_inicio = False
            activos.discard(i)
    return res


def map_entero(post, tr, min_p=0.02, limite_s=120):
    """Etiqueta por tramo que maximiza Σ duración · log P con la exclusividad (milp de HiGHS)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    n = len(post)
    w = np.array([len(t["filas"]) for t in tr], float)
    var_i, var_k = [], []
    for i in range(n):
        ks = np.flatnonzero(post[i, :2 * NUM] >= min_p)
        ks = np.r_[ks, ARB, OTRO]
        var_i += [i] * len(ks)
        var_k += list(ks)
    var_i, var_k = np.array(var_i), np.array(var_k)
    nv = len(var_i)
    coste = -w[var_i] * np.log(np.clip(post[var_i, var_k], 1e-9, 1))
    filas, cols = [var_i], [np.arange(nv)]
    lo, hi = [np.ones(n)], [np.ones(n)]
    r0 = n
    idx = {}
    for v, (i, k) in enumerate(zip(var_i, var_k)):
        idx.setdefault(i, {})[k] = v
    extra_r, extra_c = [], []
    for q in cliques_maximales(tr):
        por_k: dict = {}
        for i in q:
            for k, v in idx[i].items():
                if k < 2 * NUM:
                    por_k.setdefault(k, []).append(v)
        for k, vs in por_k.items():
            if len(vs) > 1:
                extra_r += [r0] * len(vs)
                extra_c += vs
                r0 += 1
    filas.append(np.array(extra_r, int))
    cols.append(np.array(extra_c, int))
    lo.append(np.zeros(r0 - n))
    hi.append(np.ones(r0 - n))
    Acon = csr_matrix((np.ones(sum(len(x) for x in cols)), (np.concatenate(filas), np.concatenate(cols))),
                      shape=(r0, nv))
    res = milp(coste, constraints=LinearConstraint(Acon, np.concatenate(lo), np.concatenate(hi)),
               integrality=np.ones(nv), bounds=Bounds(0, 1), options={"time_limit": limite_s})
    lab = post.argmax(1)
    if res.x is not None:
        sel = res.x > 0.5
        lab = np.full(n, OTRO)
        lab[var_i[sel]] = var_k[sel]
    return lab, {"estado": int(res.status), "variables": nv, "restricciones": r0}


# ------------------------------------------------------------------------------------------------ salida
def ids_tramos(b, lab, conf, enl=None, umbral=0.5, respaldo="pista"):
    """Ids para IDF1/HOTA: los tramos con nombre (confianza ≥ umbral) comparten id; el resto conserva la pista de v3
    (`respaldo="pista"`: con umbral 1,01 sale v3 tal cual) o sigue las cadenas de enlaces seguros, p > 0,5
    (`respaldo="enlaces"`: en el render fragmentaban más que v3)."""
    tr = b["tr"]
    n = len(tr)
    if respaldo == "pista":
        out = b["o"].copy()
        for i, t in enumerate(tr):
            ok = lab[i] < 2 * NUM and conf[i] >= umbral
            out[t["filas"], 1] = 1_000_000 + lab[i] if ok else 2_000_000 + t["pista"]
        return out
    padre = np.arange(n)

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    if enl is not None:
        for a in range(n):
            for bb, p in enl.suc[a]:
                if p > 0.5:
                    padre[raiz(bb)] = raiz(a)
    out = b["o"].copy()
    for i, t in enumerate(tr):
        if lab[i] < 2 * NUM and conf[i] >= umbral:
            out[t["filas"], 1] = 1_000_000 + lab[i]
        else:
            out[t["filas"], 1] = 2_000_000 + raiz(i)
    return out


def nombrar_pistas(b, ids, min_lect=3, frac=0.7, conf_min=0.9):
    """Bases: por pista (ids por fila de `o`), número con ≥ 3 lecturas seguras y mayoría del 70 %, equipo por color.
    Devuelve etiqueta por fila y confianza = lecturas que apoyan el número (para ordenar, no es una probabilidad)."""
    from .ident_lab import equipo_col
    fd, dor = b["fd"], b["dorsal"]
    lab = np.full(len(ids), OTRO)
    conf = np.zeros(len(ids))
    eq = np.full(len(ids), -1.0)
    eq[fd >= 0] = equipo_col(b["color"][fd[fd >= 0]])
    orden = np.argsort(ids, kind="stable")
    for s in np.split(orden, np.flatnonzero(np.diff(ids[orden])) + 1):
        j = fd[s]
        j = j[j >= 0]
        r = j[(dor[j, 0] >= 1) & (dor[j, 1] >= conf_min)]
        e = eq[s][eq[s] >= 0].astype(int)
        if len(r) < min_lect or len(e) < 3:
            continue
        cn = np.bincount(dor[r, 0].astype(int))
        ce = np.bincount(e)
        if cn.max() < frac * len(r) or ce.max() < 0.7 * len(e):
            continue
        lab[s] = etiqueta(ce.argmax(), cn.argmax())
        conf[s] = cn.max()
    return lab, conf


def base_hosp(b, out):
    """La cadena de `hosp_dorsal_unir` (lecturas seguras y limpias, cortar, recortar solapes, unir) sobre v3."""
    from .hosp_dorsal_unir import PorFrame, cortar, limpias, recortar_solapes, unir
    from .ident_lab import equipo_col
    fd, dor = b["fd"], b["dorsal"]
    C = np.zeros((len(out), 8))
    C[:, :6] = out[:, :6]
    C[:, 7] = -1
    C[fd >= 0, 7] = equipo_col(b["color"][fd[fd >= 0]])
    r = np.flatnonzero((fd >= 0))
    r = r[dor[fd[r], 0] >= 1]
    escala = 1080 / 720
    D = np.c_[out[r, 1], out[r, 0], dor[fd[r], 0], np.ones(len(r)), dor[fd[r], 1],
              (out[r, 5] - out[r, 3]) * escala]
    idx = PorFrame(C)
    ok = limpias(C, D, idx, 0.2)
    nf = np.bincount(C[:, 1].astype(int))
    cortar(C, D, ok, idx, np.flatnonzero(nf >= 30))
    recortar_solapes(C, D, ok, lambda k: False)
    aceptadas, _, uniones = unir(C, D, ok, lambda k: False)
    g = C[:, 1].astype(int)
    destino = {}
    for _, _, gs in uniones:
        for h in gs[1:]:
            destino[h] = gs[0]
    ids = np.array([destino.get(x, x) for x in g])
    lab = np.full(len(out), OTRO)
    conf = np.zeros(len(out))
    for k, (e, x) in aceptadas.items():
        m = g == k
        lab[m] = etiqueta(e, x)
        conf[m] = int((ok & (D[:, 0] == k) & (D[:, 2] == x)).sum())
    return ids, lab, conf


# ------------------------------------------------------------------------------------------------ métricas
def medir(b, lab_fila, conf_fila, ids_fila=None, probabilidad=True, conf_cal=None):
    """`conf_fila` ordena (cobertura); `conf_cal` (calibrada) da el ECE. Sin calibrar, el ECE es el de `conf_fila`."""
    c = b["c"]
    v = b["verdad"]
    total = int(c["present"].sum())
    nom = lab_fila < 2 * NUM
    bien = nom & (lab_fila == v)
    res = {"nombre_correcto": round(bien.sum() / max(total, 1), 4),
           "precision_nombres": round(bien.sum() / max(nom.sum(), 1), 4),
           "con_nombre": round(nom.sum() / max(total, 1), 4)}
    # cobertura con precisión ≥ 0,95 (ordenando por confianza)
    o = np.argsort(-conf_fila[nom], kind="stable")
    ac = bien[nom][o]
    prec = np.cumsum(ac) / np.arange(1, len(ac) + 1)
    ok = np.flatnonzero(prec >= 0.95)
    res["cobertura_095"] = round(float(np.cumsum(ac)[ok[-1]] / max(total, 1)), 4) if len(ok) else 0.0
    if probabilidad and nom.any():
        cf, a = (conf_fila if conf_cal is None else conf_cal)[nom], bien[nom]
        bins = np.minimum((cf * 10).astype(int), 9)
        ece = sum(abs(a[bins == q].mean() - cf[bins == q].mean()) * (bins == q).sum() for q in range(10)
                  if (bins == q).any()) / len(cf)
        res["ECE"] = round(float(ece), 4)
    if ids_fila is not None:
        from .eval_real import track_quality
        o2 = b["o"].copy()
        o2[:, 1] = ids_fila
        q = track_quality(c, o2)
        res.update({k: round(q[k], 4) for k in TRACKING})
        res["HOTA_alfa"] = [round(x, 4) for x in q["HOTA_alfa"]]
    return res


def por_filas(b, lab_t, conf_t):
    lf = np.full(len(b["o"]), OTRO)
    cf = np.zeros(len(b["o"]))
    for i, t in enumerate(b["tr"]):
        lf[t["filas"]] = lab_t[i]
        cf[t["filas"]] = conf_t[i]
    return lf, cf


# ------------------------------------------------------------------------------------------------ calibración
class Calibrador:
    """Confianza → probabilidad de acierto (isotónica), ajustada en el partido de entrenamiento."""

    def __init__(self):
        self.iso = None

    def ajustar(self, conf, bien):
        from sklearn.isotonic import IsotonicRegression
        if len(conf) >= 50:
            self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(conf, bien.astype(float))
        return self

    def __call__(self, conf):
        return self.iso.predict(conf) if self.iso is not None else conf


def nll_enlaces(b, A, B, C, n, tau, beta, jt=None):
    """−log P(antecesor verdadero) media por tramo de jugador: el antecesor verdadero es cualquier candidato del mismo
    jugador; si no hay ninguno, «nuevo»."""
    jt = jug_tramo(b) if jt is None else jt
    enl = Enlaces.blandos(A, B, C, n, tau, beta)
    nll = []
    for bb in range(n):
        if jt[bb] < 0:
            continue
        p = sum(q for a, q in enl.pre[bb] if jt[a] == jt[bb])
        hay = any(jt[a] == jt[bb] for a, _ in enl.pre[bb])
        nll.append(-np.log(max(p if hay else enl.nuevo[bb], 1e-6)))
    return float(np.mean(nll))


# ------------------------------------------------------------------------------------------------ banco
def capa(b, modelo, cfg, modo="plantilla", enl=None, dorsal=None, eta_fijo=None, extra=None, usar_map=True,
         G=None, cal=None, salida=None, extra_tramo=None):
    """Corre la capa y la mide. `cal`: {variante: Calibrador}; sin él devuelve también (conf, acierto) por fila para
    ajustarlo. `salida` (dict): guarda (etiqueta, confianza sin calibrar) por tramo de argmax y map."""
    t0 = time.time()
    L = evidencia(b, modelo, cfg, dorsal, eta_fijo, extra, extra_tramo)
    if enl is None:
        A, B, C, n = candidatos_todos(b, cfg["reap_s"], G=G)
        enl = Enlaces.blandos(A, B, C, n, cfg["tau"], cfg["beta"])
    post, pi = inferir(L, b["tr"], enl, modo, cfg["iters"], cfg["amort"], excl=cfg.get("excl", 1.0))
    res, crudo = {}, {}
    variantes = {"argmax": post.argmax(1)}
    if usar_map and modo != "adelante":
        variantes["map"], info = map_entero(post, b["tr"])
    for v, lab in variantes.items():
        cm = post[np.arange(len(post)), lab]
        if salida is not None:
            salida[v] = (lab, cm)
        lf, cf = por_filas(b, lab, cm)
        nom = lf < 2 * NUM
        crudo[v] = (cf[nom], (lf == b["verdad"])[nom])
        cc = cal[v](cm) if cal and v in cal else cm
        ids = ids_tramos(b, lab, cc, enl, cfg["umbral_id"])[:, 1]
        res[v] = medir(b, lf, cf, ids, conf_cal=por_filas(b, lab, cc)[1])
        if v == "map":
            res[v]["milp"] = info
    res["s"] = round(time.time() - t0, 1)
    return res, post, enl, crudo


CFG = {"n_col": 10.0, "lam": 1.0, "reap_s": 5.0, "tau": 0.3, "beta": 1.0, "iters": 10, "amort": 0.5,
       "umbral_id": 0.5, "excl": 1.0, "reap_campo_s": 30.0, "w_m": {"exacto": 0.3, "pies": 0.3}, "map": False}
# Salida final: la etiqueta más probable por tramo. El MAP entero con la exclusividad (técnica 7) perdió en el partido
# de entrenamiento en todas las variantes (plantilla: nombre correcto 0,338 frente a 0,360; IDF1 0,351 frente a 0,385:
# deja tramos como «otra» para no violar la exclusividad) y HiGHS no acababa en los bancos de prueba pese al límite.
FINAL = "argmax"


def bases(b):
    from .grupos import unir_grupos
    from .identidad_dorsal import relabel_by_numbers
    from .ident_lab import equipo_col
    res = {}
    out = b["out"]
    lab, conf = nombrar_pistas(b, out[:, 1].astype(int))
    res["v3"] = medir(b, lab, conf, out[:, 1], probabilidad=False)
    og = unir_grupos(b["o"], b["tr"], w_app=2.0, w_pos=0.0, w_orig=1.0, beta=1.0)
    lab, conf = nombrar_pistas(b, og[:, 1].astype(int))
    res["v3+grupos"] = medir(b, lab, conf, og[:, 1], probabilidad=False)
    dn = b["d"].copy()
    dn[:, 6] = equipo_col(b["color"])
    dn[:, 7] = np.where(b["dorsal"][:, 1] >= 0.9, b["dorsal"][:, 0], -1)
    orb = relabel_by_numbers(out, dn)
    lab, conf = nombrar_pistas(b, orb[:, 1].astype(int))
    res["reglas_dorsal"] = medir(b, lab, conf, orb[:, 1], probabilidad=False)
    ids, lab, conf = base_hosp(b, out)
    res["reglas_hosp"] = medir(b, lab, conf, ids, probabilidad=False)
    return res


def jug_tramo(b):
    return np.array([np.bincount(b["jug"][t["filas"]] + 1).argmax() - 1 for t in b["tr"]])


def dorsal_oraculo(b):
    dor = np.full_like(b["dorsal"], -1.0)
    m = b["legible_dueno"] & (b["dueno"] >= 0)
    dor[m, 0] = b["c"]["number_gt"][b["dueno"][m]]
    dor[m, 1] = 1.0
    return dor


def preparar(b, cfg):
    G = b["G"] if b.get("G") is not None else homografias(b["camara"], b["c"]["T"])
    A, B, C, n = candidatos_todos(b, cfg["reap_s"], G=G)
    return A, B, C, n


def campo_tramos(b, modo):
    """Posición en el campo (m) al empezar y al acabar cada tramo: «exacto» (la del jugador mayoritario en el
    simulador; NaN si el tramo no es de un jugador) o «pies» (borde inferior de la caja por la homografía del suelo,
    con el sesgo de las cajas cortadas en los montones)."""
    tr, o = b["tr"], b["o"]
    n = len(tr)
    ini, fin = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    if modo == "exacto":
        jt = jug_tramo(b)
        for i, t in enumerate(tr):
            if jt[i] >= 0:
                ini[i] = b["sim"].pos[t["f0"], jt[i], :2]
                fin[i] = b["sim"].pos[t["f1"], jt[i], :2]
    else:
        cam = b["camara"]
        for i, t in enumerate(tr):
            for dst, r in ((ini, o[t["filas"][0]]), (fin, o[t["filas"][-1]])):
                dst[i] = cam.image_to_ground(int(r[0]), np.array([(r[2] + r[4]) / 2, r[5]]))
    return {"ini": ini, "fin": fin}


def _filas_otra(b, otra):
    """Correspondencia A↔B perfecta: para cada tramo, las detecciones con lectura de la otra cámara cuyo dueño es el
    jugador mayoritario del tramo, en los mismos frames. Devuelve (solape de las cajas de la otra cámara,
    {tramo: índices})."""
    d2, dor2, du2 = otra["d"], otra["dorsal"], otra["dueno"]
    sol2 = solape_filas(np.c_[d2[:, :1], np.zeros(len(d2)), d2[:, 1:5]])
    lee = (dor2[:, 0] >= 0) & (du2 >= 0)
    clave = {}
    for j in np.flatnonzero(lee):
        clave.setdefault((int(d2[j, 0]), int(du2[j])), []).append(j)
    jt = jug_tramo(b)
    res = {}
    for i, t in enumerate(b["tr"]):
        if jt[i] < 0:
            continue
        js = [j for f in np.unique(b["o"][t["filas"], 0]).astype(int) for j in clave.get((f, int(jt[i])), [])]
        if js:
            res[i] = np.array(js)
    return sol2, res


def lecturas_otra_camara(b, otra, modelo):
    """Oráculo 3.0, lectura a lectura (fase 1): las lecturas de dorsal que la otra cámara hace del mismo jugador en
    los mismos frames, con su η. {tramo: (números, η)}. Las suma como independientes: con errores que se repiten se
    hunde (laboratorio con lector pegajoso: nombre correcto 0,223 → 0,121)."""
    sol2, filas = _filas_otra(b, otra)
    dor2 = otra["dorsal"]
    return {i: (dor2[js, 0].astype(int), modelo(dor2[js, 1], sol2[js])) for i, js in filas.items()}


def tramos_otra_camara(b, otra, ev, union=False):
    """Oráculo 3.0 por tramo (fase 2): las lecturas de la otra cámara del mismo jugador en los frames del tramo se
    tratan como **un tramo más** y dan una sola evidencia con la regresión de la fase 2 (`EvidenciaTramo.dorsal_tramo`:
    P de cada número leído, tope 0,98), en vez de sumarlas una a una. `union=True`: junta en un solo conjunto las
    lecturas del tramo en las dos cámaras y su evidencia sustituye a la del tramo. {tramo: (números, P, sustituye)}."""
    sol2, filas = _filas_otra(b, otra)
    dor2 = otra["dorsal"]
    res = {}
    for i, js in filas.items():
        dor, sol = dor2[js], sol2[js]
        if union:
            t = b["tr"][i]
            j = b["fd"][t["filas"]]
            ok = j >= 0
            dor = np.vstack([b["dorsal"][j[ok]], dor])
            sol = np.concatenate([b["sol"][t["filas"][ok]], sol])
        n = len(dor)
        r = ev.dorsal_tramo({"fd": np.arange(n), "dorsal": dor, "sol": sol}, {"filas": np.arange(n)})
        if r is not None:
            res[i] = (*r, union)
    return res


VARIANTES = ("adelante", "suavizado", "exclusividad", "plantilla", "oraculo_dorsal", "oraculo_enlaces",
             "oraculo_ambos", "oraculo_campo_exacto", "oraculo_campo_pies", "oraculo_AB", "oraculo_AB_tramo",
             "oraculo_AB_tramo_pl", "oraculo_AB_union")
# Oráculo A↔B por tramo (solo con la evidencia de la fase 2): «tramo» y «union» con el suavizado, el mejor paso de la
# escalera en la fase 2; «tramo_pl» con la plantilla, para compararlo con el de lectura a lectura.
MODO_VARIANTE = {"oraculo_AB_tramo": "suavizado", "oraculo_AB_union": "suavizado"}


def correr_variantes(b, modelo, cfg, cal=None, cand=None, otra=None, posts=None):
    """Todas las variantes de la capa en un banco. Devuelve (resultados, crudo por variante para calibrar).
    `otra`: el banco de la otra cámara del mismo partido (oráculo A↔B); los oráculos de campo necesitan la cámara y
    el simulador (solo en el laboratorio). `posts` (dict): guarda ({argmax, map: (etiqueta, conf)}, enlaces) de la
    variante «plantilla», para elegir el umbral de los ids."""
    A, B, C, n = preparar(b, cfg) if cand is None else cand
    enl = Enlaces.blandos(A, B, C, n, cfg["tau"], cfg["beta"])
    enl_o = None
    res, crudo = {}, {}
    for v in VARIANTES:
        kw = {}
        modo = v if v in ("adelante", "suavizado", "exclusividad", "plantilla") else MODO_VARIANTE.get(v, "plantilla")
        if v in ("oraculo_dorsal", "oraculo_ambos"):
            kw = {"dorsal": dorsal_oraculo(b), "eta_fijo": 0.999}
        e = enl
        if v in ("oraculo_enlaces", "oraculo_ambos"):
            enl_o = enl_o or Enlaces.oraculo(A, B, C, n, b["v_tramo"], jug_tramo(b))
            e = enl_o
        if v.startswith("oraculo_campo"):
            if b.get("sim") is None:
                continue
            mc = v.rsplit("_", 1)[1]
            campo = campo_tramos(b, mc)
            e = Enlaces.blandos(*candidatos_todos(b, cfg["reap_campo_s"], G=b.get("G"), campo=campo,
                                                  w_m=cfg["w_m"][mc]), cfg["tau"], cfg["beta"])
        if v == "oraculo_AB":
            if otra is None:
                continue
            kw = {"extra": lecturas_otra_camara(b, otra, modelo)}
        if v.startswith("oraculo_AB_"):
            ev = cfg.get("evidencia")
            if otra is None or ev is None or isinstance(ev, str):
                continue
            kw = {"extra_tramo": tramos_otra_camara(b, otra, ev, union=v.endswith("union"))}
        sal = {} if posts is not None and v == "plantilla" else None
        usar_map = cfg.get("map", False) and modo in ("exclusividad", "plantilla")
        r, _, _, cr = capa(b, modelo, cfg, modo, enl=e, usar_map=usar_map, cal=(cal or {}).get(v), salida=sal, **kw)
        if sal is not None:
            posts[v] = (sal, e)
        res[v] = r
        crudo[v] = cr
        print(b["nombre"], v, json.dumps(r), flush=True)
    return res, crudo


AJUSTE = {"tau": [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0], "beta": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]}
AJUSTE2 = {"lam": [0.25, 0.5, 1.0], "n_col": [5.0, 10.0, 30.0], "excl": [0.5, 1.0]}


def cmd_ajustar(a):
    """En el partido de entrenamiento: τ y β por log-verosimilitud de los enlaces; λ, n_col y la fuerza de la
    exclusividad por la cobertura con precisión ≥ 0,95 (modo plantilla)."""
    OUT.mkdir(parents=True, exist_ok=True)
    sd = LARGOS / ENTRENO[0]
    b = cargar(sd, ENTRENO[1])
    modelo = ModeloLectura().ajustar([b])
    cfg = dict(CFG)
    A, B, C, n = preparar(b, cfg)
    jt = jug_tramo(b)
    tabla = {}
    for tau in AJUSTE["tau"]:
        for beta in AJUSTE["beta"]:
            tabla[f"{tau}_{beta}"] = nll_enlaces(b, A, B, C, n, tau, beta, jt)
            print("enlaces", tau, beta, round(tabla[f"{tau}_{beta}"], 4), flush=True)
    tau, beta = map(float, min(tabla, key=tabla.get).split("_"))
    cfg.update(tau=tau, beta=beta)
    # peso de la distancia en el campo de los oráculos 22 (por log-verosimilitud de los enlaces)
    G = homografias(b["camara"], b["c"]["T"])
    cfg["w_m"] = {}
    for mc in ("exacto", "pies"):
        campo = campo_tramos(b, mc)
        t_m = {w: nll_enlaces(b, *candidatos_todos(b, cfg["reap_campo_s"], G=G, campo=campo, w_m=w), tau, beta, jt)
               for w in (0.03, 0.1, 0.3, 1.0)}
        cfg["w_m"][mc] = min(t_m, key=t_m.get)
        tabla[f"campo_{mc}"] = t_m
        print("campo", mc, {k: round(v, 4) for k, v in t_m.items()}, flush=True)
    enl = Enlaces.blandos(A, B, C, n, tau, beta)
    tabla2 = {}
    for p in AJUSTE2:
        mejor = None
        for v in AJUSTE2[p]:
            prueba = {**cfg, p: v}
            r = capa(b, modelo, prueba, "plantilla", enl=enl, usar_map=False)[0]["argmax"]
            tabla2[f"{p}={v}"] = r
            print(p, v, json.dumps(r), flush=True)
            clave = (r["cobertura_095"], r["nombre_correcto"])
            if mejor is None or clave > mejor[0]:
                mejor = (clave, v)
        cfg[p] = mejor[1]
    res = {"cfg": cfg, "nll_enlaces": {k: v for k, v in tabla.items()}, "rejilla": tabla2, "entreno": f"{ENTRENO[0]}_{ENTRENO[1]}",
           "enlaces": len(A), "tramos": n}
    (OUT / "ajuste.json").write_text(json.dumps(res, indent=1))
    print("CFG", json.dumps(cfg, default=str), flush=True)


UMBRALES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.01)


def curva_umbral(b, lab, conf_cal, enl, umbrales=UMBRALES):
    """HOTA, IDF1 y cambios de los ids de la capa según el umbral de confianza (calibrada) para dar nombre al tramo
    (por debajo, el tramo sigue las cadenas de enlaces seguros). 1,01 = no nombrar nunca."""
    from .eval_real import track_quality
    res = {}
    for u in umbrales:
        q = track_quality(b["c"], ids_tramos(b, lab, conf_cal, enl, u))
        res[u] = {k: round(float(q[k]), 4) for k in TRACKING}
    return res


def elegir_umbral(curvas):
    """El umbral con mejor IDF1 medio en los bancos de ajuste."""
    med = {u: float(np.mean([c[u]["IDF1"] for c in curvas])) for u in curvas[0]}
    return max(med, key=med.get), med


def otra_camara(sd: Path, cam: str):
    o = "B" if cam == "A" else "A"
    p = sd / f"ident_{o}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {"d": z["d"], "dorsal": dorsal_lab(sd, o, z["dorsal"]), "dueno": z["dueno"]}


def _banco_lab(args):
    sd, cam, cfg, eta, cal, bases_prev = args
    b = cargar(Path(sd), cam)
    modelo = ModeloLectura(np.array(eta))
    r = {"tramos": len(b["tr"]), "bases": bases_prev or bases(b)}      # las bases no dependen de cfg
    print(b["nombre"], "bases", json.dumps(r["bases"]), flush=True)
    r.update(correr_variantes(b, modelo, cfg, cal, otra=otra_camara(Path(sd), cam))[0])
    return b["nombre"], r


def cmd_lab(a):
    """Bases, escalera y oráculos en los partidos largos. Todo lo que se ajusta (modelo de lectura, cfg y calibración
    isotónica de cada variante) sale del partido de entrenamiento."""
    import pickle as pk
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(AJUSTE_LAB.read_text())["cfg"] if AJUSTE_LAB.exists() else dict(CFG)
    ent = f"{ENTRENO[0]}_{ENTRENO[1]}"
    b = cargar(LARGOS / ENTRENO[0], ENTRENO[1])
    modelo = ModeloLectura().ajustar([b])
    (OUT / "modelo_lectura.json").write_text(json.dumps({"eta": modelo.eta.round(3).tolist(),
                                                          "n": modelo.n.tolist(), "conf": CONF_B.tolist(),
                                                          "solape": SOL_B.tolist(), "entreno": ent}, indent=1))
    print("η por confianza × solape:\n", modelo.eta.round(2), flush=True)
    if a.evidencia == "fase2":
        cfg["evidencia"], _ = ajustar_evidencia([b], modelo, cfg, [preparar(b, cfg)])
    posts = {}
    r_ent, crudo = correr_variantes(b, modelo, cfg, otra=otra_camara(LARGOS / ENTRENO[0], ENTRENO[1]), posts=posts)
    cal = {v: {k: Calibrador().ajustar(*x) for k, x in cr.items()} for v, cr in crudo.items()}
    with open(OUT / "calibradores.pkl", "wb") as f:
        pk.dump(cal, f)
    # umbral para dar nombre (ids de IDF1/HOTA), con la confianza calibrada, en el partido de entrenamiento
    sal, e = posts["plantilla"]
    lab_m, cm = sal[FINAL]
    curva = curva_umbral(b, lab_m, cal["plantilla"][FINAL](cm), e)
    cfg["umbral_id"], _ = elegir_umbral([curva])
    print("umbral de nombre", cfg["umbral_id"], json.dumps({str(k): v for k, v in curva.items()}), flush=True)
    (OUT / "umbral_lab.json").write_text(json.dumps({"entreno": ent, "elegido": cfg["umbral_id"],
                                                     "curva": {str(k): v for k, v in curva.items()}}, indent=1))
    del b
    prev = {}
    if a.reusar_bases and Path(a.reusar_bases).exists():
        prev = {k: v.get("bases") for k, v in json.loads(Path(a.reusar_bases).read_text()).items()}
    tareas = [(str(sd), cam, cfg, modelo.eta.tolist(), cal, prev.get(f"{sd.name}_{cam}"))
              for sd in sorted(LARGOS.glob("partido_s*")) for cam in a.camaras if (sd / f"ident_{cam}.npz").exists()]
    res = {}
    with Pool(a.procesos) as p:
        for nb, r in p.imap_unordered(_banco_lab, tareas):
            r["entreno"] = nb == ent
            res[nb] = r
            (OUT / "lab.json").write_text(json.dumps(dict(sorted(res.items())), indent=1, default=str))
    resumen_lab(res)


METRICAS = ("nombre_correcto", "precision_nombres", "cobertura_095", "ECE") + TRACKING


def resumen_lab(res, archivo="lab_resumen.json"):
    """Media de los bancos de prueba (sin los de entrenamiento) por método."""
    filas = {}
    for nb, r in res.items():
        if r.get("entreno"):
            continue
        for k, v in r["bases"].items():
            filas.setdefault(k, []).append(v)
        for vnt in VARIANTES:
            for m in ("argmax", "map"):
                if m in r.get(vnt, {}):
                    filas.setdefault(f"{vnt}/{m}", []).append(r[vnt][m])
    tabla = {k: {m: round(float(np.mean([x[m] for x in v if m in x])), 4) for m in METRICAS
                 if any(m in x for x in v)} for k, v in filas.items()}
    (OUT / archivo).write_text(json.dumps(tabla, indent=1))
    for k, v in tabla.items():
        print(f"{k:28s}", " ".join(f"{m[:12]}={v[m]:.3f}" for m in METRICAS if m in v))
    return tabla


# ------------------------------------------------------------------------------------------------ banco de render
SIM_R = Path("outputs/tanda4/clips/renders")
T6 = Path("outputs/tanda6")


def color_render(rd, d, seed=0):
    """Color blando por detección con el k-means del clasificador de equipo (k = 3): s_equipo ∈ [−1, 1] (> 0: más
    cerca del segundo equipo) y s_arb (> 0: más cerca del tercer grupo que de los equipos). Caché por clip."""
    from .team_classifier import region_features
    cache = T6 / "sim" / rd.name / "color_feats.npy"
    if not cache.exists():
        np.save(cache, region_features(rd / "frames30", d))
    return color_k3(np.load(cache), d, seed)


def color_k3(feats, d, seed=0):
    import cv2

    from .team_classifier import isolation
    wv = np.repeat(np.asarray((1.0, 0.5), np.float32), 3)[: feats.shape[1]]
    F = np.nan_to_num(feats * wv, nan=0.0)
    ok = np.isfinite(feats[:, 0])
    limpia = ok & (d[:, 5] >= 0.5) & (d[:, 4] - d[:, 2] >= 28) & (isolation(d) <= 0.05)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    cv2.setRNGSeed(seed)
    _, _, Cn = cv2.kmeans(F[limpia], 3, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    D = np.linalg.norm(F[:, None, :] - Cn[None], axis=2)
    tam = np.bincount(D[limpia].argmin(1), minlength=3)
    big, ter = np.argsort(-tam)[:2], np.argsort(-tam)[2]
    s_eq = (D[:, big[0]] - D[:, big[1]]) / (D[:, big[0]] + D[:, big[1]] + 1e-6)
    dm = D[:, big].min(1)
    s_arb = (dm - D[:, ter]) / (dm + D[:, ter] + 1e-6)
    s_eq[~ok], s_arb[~ok] = 0.0, -1.0
    return s_eq, s_arb


def dueno_dets(c, d, sim, gt, thr=0.5):
    """Agente (jugador u oficial) de cada detección por frame (húngaro, IoU ≥ 0,5), o −1."""
    from scipy.optimize import linear_sum_assignment

    from .trackers.kalman import iou_matrix
    pres = gt.present(0.1, 40.0)
    res = np.full(len(d), -1)
    od, cd = por_frame(d)
    for f in range(min(c["T"], len(cd) - 1)):
        k = od[cd[f]:cd[f + 1]]
        P = np.flatnonzero(pres[f])
        if not len(k) or not len(P):
            continue
        iou = iou_matrix(gt.visible[f, P], d[k, 1:5])
        r, q = linear_sum_assignment(-iou)
        ok = iou[r, q] >= thr
        res[k[q[ok]]] = P[r[ok]]
    return res


def cargar_render(n):
    """Banco de un clip de render (tanda 4): RF-DETR, `clean`, v3, lecturas de `dorsal_veo2` y color del k-means.
    El color queda en «s» (sin calibrar): `calibrar_color` lo convierte en probabilidades."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult

    from .asociacion import cargar_sim
    from .grupos import GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, info_tramos, v3_cache
    from .stitch_img import cumulative
    rd = SIM_R / n
    c, d, Ec, Hh, thr, Hs = cargar_sim(rd, "clean")
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    kind = np.array([a["kind"] for a in sim.agents])
    pres = gt.present(0.1, 40.0)
    c.update(otros=pres & (kind != 0)[None], visible_todo=gt.visible, kind=kind,
             number_gt=np.array([a["number"] for a in sim.agents]))
    out = v3_cache(n, c, d, Ec, Hh, thr, Hs)
    lab = eventos(out, **GRUPO_ELEGIDO)
    geo = geometria_eventos(out, lab)
    o, tr = cortar_grupos(out, lab, geo)
    info_tramos(o, tr, geo, d, Ec)
    # lector del dorsal: `dorsal_veo2` por defecto; RUCK_LECTOR_RENDER=_vlm usa dorsal_vlm.npy (lectores.py a_render)
    R = np.load(T6 / "sim" / n / f"dorsal{os.environ.get('RUCK_LECTOR_RENDER', '_veo2')}.npy")
    dor = np.full((len(d), 2), -1.0, np.float32)
    lee = R[:, 1] >= 0.5
    dor[lee, 0] = np.round(R[lee, 0])
    dor[lee, 1] = R[lee, 2]
    dueno = dueno_dets(c, d, sim, gt)
    s_eq, s_arb = color_render(rd, d)
    b = {"nombre": n, "c": c, "o": o, "out": out, "d": d, "tr": tr, "dorsal": dor, "dueno": dueno,
         "legible_dueno": lee & (dueno >= 0) & (kind[dueno.clip(0)] == 0), "camara": None,
         "G": np.array(cumulative(Hs)), "s_eq": s_eq, "s_arb": s_arb}
    b["fd"] = fila_det(o, d)
    b["sol"] = solape_filas(o)
    b["verdad"], b["jug"] = verdad_filas(c, o)
    b["v_tramo"] = np.array([np.bincount(b["verdad"][t["filas"]], minlength=K).argmax() for t in tr])
    # el grupo de color que es el equipo 1 del GT (como decir qué equipación es de quién)
    dj = dueno >= 0
    eq_gt = np.where(dj, c["team_gt"][dueno.clip(0)], -1)
    m = dj & (kind[dueno.clip(0)] == 0)
    if m.any() and np.mean((s_eq[m] > 0) == (eq_gt[m] == 1)) < 0.5:
        b["s_eq"] = -s_eq
    b["eq_gt"], b["arb_gt"] = eq_gt, dj & (kind[dueno.clip(0)] != 0)
    return b


def calibrar_color(bancos):
    """Regresión logística (en los clips de ajuste) de s_equipo → P(equipo 1) y s_arb → P(árbitro)."""
    from sklearn.linear_model import LogisticRegression
    X1, y1, X2, y2 = [], [], [], []
    for b in bancos:
        m = (b["eq_gt"] >= 0) & ~b["arb_gt"]
        X1.append(b["s_eq"][m])
        y1.append(b["eq_gt"][m] == 1)
        m2 = b["dueno"] >= 0
        X2.append(b["s_arb"][m2])
        y2.append(b["arb_gt"][m2])
    m1 = LogisticRegression().fit(np.concatenate(X1)[:, None], np.concatenate(y1))
    m2 = LogisticRegression(class_weight="balanced").fit(np.concatenate(X2)[:, None], np.concatenate(y2))
    return m1, m2


def poner_color(b, m1, m2):
    b["color"] = np.c_[m1.predict_proba(b["s_eq"][:, None])[:, 1], m2.predict_proba(b["s_arb"][:, None])[:, 1]]


AJUSTE_DOR = {"n_col": [1.0, 2.0, 4.0, 10.0], "lam": [0.25, 0.5, 1.0], "n_dor": [1.0, 3.0, 10.0, None]}


def nll_etiquetas(b, modelo, cfg, cand):
    """−log P(etiqueta verdadera) de la capa (modo plantilla), media por fila de los tramos de jugador: mide a la vez
    acierto y calibración del nombre. Sin los tramos de «otra» (cajas sobrantes con color de equipo), que dominaban
    la media y no dependen del dorsal."""
    L = evidencia(b, modelo, cfg)
    enl = Enlaces.blandos(*cand, cfg["tau"], cfg["beta"])
    post, _ = inferir(L, b["tr"], enl, "plantilla", cfg["iters"], cfg["amort"], excl=cfg.get("excl", 1.0))
    w = np.array([len(t["filas"]) for t in b["tr"]], float) * (b["v_tramo"] < 2 * NUM)
    p = post[np.arange(len(post)), b["v_tramo"]]
    return float(np.sum(w * -np.log(np.clip(p, 1e-6, 1))) / w.sum())


AJUSTE_EV = {"lam_d": [0.25, 0.5, 1.0], "lam_c": [0.25, 0.5, 1.0]}


def ajustar_evidencia(bancos, modelo, cfg, cand):
    """Fase 2: ajusta `EvidenciaTramo` en los bancos de ajuste y elige λ_dorsal y λ_color por la NLL de la etiqueta
    verdadera tras la inferencia (las pruebas de tramos del mismo jugador están correlacionadas: hay que templarlas)."""
    from .ident_fase2 import EvidenciaTramo
    ev = EvidenciaTramo().ajustar(bancos, modelo)
    tabla = {}
    for ld in AJUSTE_EV["lam_d"]:
        for lc in AJUSTE_EV["lam_c"]:
            ev.lam_d, ev.lam_c = ld, lc
            tabla[f"{ld}_{lc}"] = float(np.mean([nll_etiquetas(b, modelo, {**cfg, "evidencia": ev}, c)
                                                 for b, c in zip(bancos, cand)]))
    ld, lc = map(float, min(tabla, key=tabla.get).split("_"))
    ev.lam_d, ev.lam_c = ld, lc
    print("evidencia fase 2", ev.n, "NLL (λd_λc)", {k: round(v, 3) for k, v in sorted(tabla.items(),
                                                                                        key=lambda x: x[1])},
          flush=True)
    return ev, tabla


def cmd_render(a):
    """Banco de render: el modelo de lectura, el color, τ/β y los calibradores se ajustan en ELEGIR; se mide en
    COMPROBAR. λ, n_col y la exclusividad vienen del ajuste del laboratorio."""
    from .asociacion import COMPROBAR, ELEGIR
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(AJUSTE_LAB.read_text())["cfg"] if AJUSTE_LAB.exists() else dict(CFG)
    bancos = {}
    for n in ELEGIR + COMPROBAR:
        t0 = time.time()
        bancos[n] = cargar_render(n)
        print("cargado", n, len(bancos[n]["tr"]), "tramos", f"{time.time() - t0:.0f} s", flush=True)
    m1, m2 = calibrar_color([bancos[n] for n in ELEGIR])
    for b in bancos.values():
        poner_color(b, m1, m2)
    modelo = ModeloLectura().ajustar([bancos[n] for n in ELEGIR])
    print("η (render, ELEGIR):\n", modelo.eta.round(2), flush=True)
    cand = {n: candidatos_todos(b, cfg["reap_s"], G=b["G"]) for n, b in bancos.items()}
    tabla = {}
    for tau in AJUSTE["tau"]:
        for beta in AJUSTE["beta"]:
            tabla[f"{tau}_{beta}"] = float(np.mean([nll_enlaces(bancos[n], *cand[n], tau, beta) for n in ELEGIR]))
    if a.evidencia == "fase2":                  # la rejilla de la fase 1 solo hace falta como referencia
        AJUSTE_DOR.update(n_col=[1.0], lam=[0.25], n_dor=[10.0])
    tau, beta = map(float, min(tabla, key=tabla.get).split("_"))
    cfg = {**cfg, "tau": tau, "beta": beta}
    # topes de cajas de color y de lecturas efectivas por tramo y peso del dorsal, por log-verosimilitud de la etiqueta
    # verdadera (en ELEGIR): en el render los errores de color y de dorsal se repiten dentro del tramo
    t_ev = {}
    for nc in AJUSTE_DOR["n_col"]:
        for lam in AJUSTE_DOR["lam"]:
            for nd in AJUSTE_DOR["n_dor"]:
                c2 = {**cfg, "n_col": nc, "lam": lam, "n_dor": nd}
                t_ev[f"{nc}_{lam}_{nd}"] = float(np.mean([nll_etiquetas(bancos[n], modelo, c2, cand[n])
                                                          for n in ELEGIR]))
    nc, lam, nd = min(t_ev, key=t_ev.get).split("_")
    cfg.update(n_col=float(nc), lam=float(lam), n_dor=None if nd == "None" else float(nd))
    if a.evidencia == "fase2":
        cfg["evidencia"], t_ev2 = ajustar_evidencia([bancos[n] for n in ELEGIR], modelo, cfg,
                                                    [cand[n] for n in ELEGIR])
        t_ev = {**t_ev, **{f"fase2_{k}": v for k, v in t_ev2.items()}}
    print("NLL etiquetas (n_col_λ_n_dor)", {k: round(v, 3) for k, v in sorted(t_ev.items(), key=lambda x: x[1])[:12]},
          flush=True)
    print("cfg render", json.dumps(cfg, default=str), flush=True)
    crudo_t: dict = {}
    res = {"cfg": cfg, "nll_enlaces": tabla, "nll_etiquetas": t_ev, "eta": modelo.eta.round(3).tolist(), "clips": {}}
    posts = {}
    for n in ELEGIR:
        posts[n] = {}
        r, cr = correr_variantes(bancos[n], modelo, cfg, cand=cand[n], posts=posts[n])
        for v, x in cr.items():
            for k, (cf, ok) in x.items():
                t = crudo_t.setdefault(v, {}).setdefault(k, [[], []])
                t[0].append(cf)
                t[1].append(ok)
    cal = {v: {k: Calibrador().ajustar(np.concatenate(cf), np.concatenate(ok)) for k, (cf, ok) in x.items()}
           for v, x in crudo_t.items()}
    curvas = []
    for n in ELEGIR:
        sal, e = posts[n]["plantilla"]
        lab_m, cm = sal[FINAL]
        curvas.append(curva_umbral(bancos[n], lab_m, cal["plantilla"][FINAL](cm), e))
    cfg["umbral_id"], med = elegir_umbral(curvas)
    res["cfg"], res["umbral"] = cfg, {"elegido": cfg["umbral_id"], "idf1_medio": {str(k): v for k, v in med.items()}}
    print("umbral de nombre (ELEGIR)", cfg["umbral_id"], {k: round(v, 4) for k, v in med.items()}, flush=True)
    with open(OUT / "render_modelos.pkl", "wb") as f:       # para medir en real sin ajustar nada allí
        pickle.dump({"cfg": cfg, "cal": cal, "color": (m1, m2), "eta": modelo.eta}, f)
    for n in ELEGIR + COMPROBAR:
        b = bancos[n]
        r = {"tramos": len(b["tr"]), "entreno": n in ELEGIR, "bases": bases(b)}
        print(n, "bases", json.dumps(r["bases"]), flush=True)
        par = n[:-2] if n.endswith("_B") else f"{n}_B"           # la otra cámara de la misma escena (oráculo A↔B)
        otra = {k: bancos[par][k] for k in ("d", "dorsal", "dueno")} if par in bancos else None
        r.update(correr_variantes(b, modelo, cfg, cal, cand=cand[n], otra=otra)[0])
        res["clips"][n] = r
        (OUT / "render.json").write_text(json.dumps(res, indent=1, default=str))
    tabla = resumen_lab(res["clips"], "render_resumen.json")


# ------------------------------------------------------------------------------------------------ partidos reales
def cargar_real(clip, m1, m2):
    """prueba1 o Gòtics con el sistema de `eval_reid_dorsal real` (detector D1, `clean`, v3) cortado en grupos, color
    blando con la regresión del render y sin dorsal (el lector no lee nada útil con estas cajas)."""
    from .eval_detectores import CLIPS, alinear, dedup_clases, filtro_banda
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import image_cmc, load_real
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_render import crops_for
    from .eval_reid_dorsal import CACHE, DETS, UMBRAL, embeber
    from .grupos import GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, info_tramos
    from .reid import hist_embed
    from .stitch_img import cumulative
    from .team_classifier import fit_assign, region_features
    C = CLIPS[clip]
    src = Path(C["src"])
    c = load_real(Path(C["real"]))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lp = Path(C["lines"])
    lines = json.loads(lp.read_text()) if lp.exists() else {}
    d = filtro_banda(alinear(np.load(DETS.format(clip=clip)), UMBRAL), lines, C["start"])
    d = d[dedup_clases(d)]
    X = crops_for(src / "frames30", d)
    feats = region_features(src / "frames30", d)
    d[:, 6], _ = fit_assign(d, feats)
    Hh = hist_embed(X)
    E = embeber("clean", X, CACHE / f"{clip}_clean.npy")
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    out = np.asarray(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), float)[:, :6]
    lab = eventos(out, **GRUPO_ELEGIDO)
    geo = geometria_eventos(out, lab)
    o, tr = cortar_grupos(out, lab, geo)
    info_tramos(o, tr, geo, d, Ec)
    s_eq, s_arb = color_k3(feats, d)
    b = {"nombre": clip, "c": c, "o": o, "out": out, "d": d, "tr": tr, "G": np.array(cumulative(Hs)),
         "dorsal": np.full((len(d), 2), -1.0, np.float32), "s_eq": s_eq, "s_arb": s_arb, "paso": C["paso"],
         "ignorar": C["ignorar"]}
    poner_color(b, m1, m2)
    b["fd"] = fila_det(o, d)
    b["sol"] = solape_filas(o)
    return b


def cmd_real(a):
    """Criterio de la fase 1 en los partidos etiquetados (solo medir, una vez): con color y re-ID, la capa no debe
    bajar HOTA@0,5 ni IDF1 más de 0,01 frente a v3. Todo (cfg, umbral, calibradores, color) viene del render."""
    from .eval_reid_dorsal import medidas
    from .grupos import unir_grupos
    with open(OUT / "render_modelos.pkl", "rb") as f:
        M = pickle.load(f)
    cfg, cal = M["cfg"], M["cal"]["plantilla"]
    modelo = ModeloLectura(M["eta"])
    sg = json.loads(Path("docs/tracking/sim_grupos.json").read_text())["elegida"]
    res = {"cfg": cfg, "clips": {}}
    for clip in a.clips:
        t0 = time.time()
        b = cargar_real(clip, *M["color"])
        print(clip, len(b["tr"]), "tramos", f"{time.time() - t0:.0f} s", flush=True)
        A, B, C, n = candidatos_todos(b, cfg["reap_s"], G=b["G"])
        enl = Enlaces.blandos(A, B, C, n, cfg["tau"], cfg["beta"])
        L = evidencia(b, modelo, cfg)
        post, _ = inferir(L, b["tr"], enl, "plantilla", cfg["iters"], cfg["amort"], excl=cfg.get("excl", 1.0))
        lab_m = post.argmax(1)
        cc = cal[FINAL](post[np.arange(len(post)), lab_m])
        sal = {"v3": b["out"], "v3+grupos": unir_grupos(b["o"], b["tr"], **sg["union"]),
               "capa": ids_tramos(b, lab_m, cc, enl, cfg["umbral_id"]), "capa_sin_nombres": ids_tramos(b, lab_m, cc, enl, 1.01)}
        r = {k: medidas(b["c"], o, b["paso"], b["ignorar"]) for k, o in sal.items()}
        r.update({
             "con_nombre": round(float(np.mean((cc >= cfg["umbral_id"]) & (lab_m < 2 * NUM))), 4)})
        res["clips"][clip] = r
        for k, q in r.items():
            if isinstance(q, dict):
                print(f"{clip:8s} {k:18s} HOTA[0,5–0,75] {q['HOTA_050_075']:.3f} @0,5 {q['HOTA@0.5']:.3f} "
                      f"@0,75 {q['HOTA@0.75']:.3f} IDF1 {q['IDF1']:.3f} "
                      f"cambios/j {q['cambios_id_por_jugador']:.2f}", flush=True)
        (OUT / "real.json").write_text(json.dumps(res, indent=1, default=str))
    res["media"] = {k: {q: round(float(np.mean([res["clips"][cl][k][q] for cl in a.clips])), 4)
                        for q in ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "IDF1", "cambios_id_por_jugador", "HOTA")}
                    for k in ("v3", "v3+grupos", "capa", "capa_sin_nombres")}
    for k, q in res["media"].items():
        print("MEDIA", k, q, flush=True)
    (OUT / "real.json").write_text(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="orden", required=True)
    sp.add_parser("ajustar")
    sp.add_parser("render")
    lb = sp.add_parser("lab")
    lb.add_argument("--camaras", nargs="+", default=["A", "B"])
    lb.add_argument("--procesos", type=int, default=3)
    lb.add_argument("--reusar-bases", default=None, help="lab.json anterior: sus bases (no dependen de cfg)")
    rl = sp.add_parser("real")
    rl.add_argument("--clips", nargs="+", default=["prueba1", "gotics"])
    for x in (lb, rl, sp.choices["render"]):
        x.add_argument("--evidencia", choices=["fase1", "fase2"], default="fase1",
                       help="fase2: dorsal y color por tramo (`ident_fase2.EvidenciaTramo`)")
        x.add_argument("--out", default=None, help="carpeta de resultados (por defecto outputs/ident/fase1)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    {"lab": cmd_lab, "ajustar": cmd_ajustar, "render": cmd_render, "real": cmd_real}[a.orden](a)


if __name__ == "__main__":
    main()
