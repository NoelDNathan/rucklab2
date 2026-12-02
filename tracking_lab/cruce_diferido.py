"""Decisión diferida en los cruces: revisar las identidades cuando los jugadores ya se han separado.

El tracker decide frame a frame, justo cuando las cajas se tapan y la apariencia está contaminada. Aquí,
sobre la salida ya hecha (post-proceso, sin etiquetas):

1. episodios de contacto: grupos de tracks cuyas cajas se solapan (IoU > `iou_contacto`) en frames
   seguidos; un episodio puede juntar a 3 o más jugadores (agrupamientos);
2. para cada track del episodio, un prototipo de apariencia ANTES (los `ventana_s` segundos previos) y
   otro DESPUÉS, usando solo recortes limpios (la detección no se solapa con ninguna otra);
3. emparejamiento húngaro antes → después con similitud coseno; si mejora a «nadie cambia» en más de
   `margen`, se reetiqueta la parte posterior al centro del episodio.

Los episodios van en orden temporal y cada corrección se aplica antes de mirar el siguiente.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .trackers.kalman import iou_matrix


def _row_embeddings(out, dets, emb, min_iou=0.6, clean_iou=0.05):
    """Para cada fila de `out`: embedding de su detección y si el recorte es limpio."""
    E = np.zeros((len(out), emb.shape[1]), np.float32)
    clean = np.zeros(len(out), bool)
    by_f: dict[int, list] = {}
    for i, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(i)
    for f in np.unique(out[:, 0]).astype(int):
        io = np.nonzero(out[:, 0] == f)[0]
        idd = by_f.get(f)
        if not idd:
            continue
        idd = np.asarray(idd)
        iou = iou_matrix(out[io, 2:6], dets[idd, 1:5])
        j = iou.argmax(1)
        ok = iou[np.arange(len(io)), j] >= min_iou
        dd = iou_matrix(dets[idd, 1:5], dets[idd, 1:5])
        np.fill_diagonal(dd, 0)
        iso = dd.max(1) < clean_iou if len(idd) > 1 else np.ones(len(idd), bool)
        E[io[ok]] = emb[idd[j[ok]]]
        clean[io[ok]] = iso[j[ok]]
    return E, clean


def contact_episodes(out, iou_contacto=0.1, hueco=3):
    """Lista de (f_ini, f_fin, set de ids) con las parejas en contacto unidas en grupos."""
    pairs: dict[tuple, list] = {}
    for f in np.unique(out[:, 0]).astype(int):
        io = np.nonzero(out[:, 0] == f)[0]
        if len(io) < 2:
            continue
        iou = iou_matrix(out[io, 2:6], out[io, 2:6])
        a, b = np.nonzero(np.triu(iou, 1) > iou_contacto)
        for x, y in zip(a, b):
            p = tuple(sorted((int(out[io[x], 1]), int(out[io[y], 1]))))
            pairs.setdefault(p, []).append(f)
    # intervalos por pareja (tolerando huecos cortos)
    ivs = []
    for p, fs in pairs.items():
        fs = sorted(fs)
        s = e = fs[0]
        for f in fs[1:]:
            if f - e > hueco:
                ivs.append([s, e, set(p)])
                s = f
            e = f
        ivs.append([s, e, set(p)])
    # episodio = una pareja en contacto + quien toque a cualquiera de los dos mientras dura (grupos).
    # Sin cierre transitivo: si no, los contactos encadenados de un ruck lo juntan todo en un episodio.
    eps = set()
    for s, e, ids in ivs:
        grp = set(ids)
        for s2, e2, ids2 in ivs:
            if s2 <= e and e2 >= s and ids2 & ids:
                grp |= ids2
        eps.add((s, e, frozenset(grp)))
    return sorted(eps, key=lambda v: (v[1], v[0]))


def _near(out, m, ids, fe):
    """¿Nace el track `m` cerca (menos de 1,5 alturas de caja) de algún participante del episodio?"""
    r0 = out[np.nonzero(m)[0][np.argmin(out[m, 0])]]
    c0 = np.array([(r0[2] + r0[4]) / 2, r0[5]])
    h = r0[5] - r0[3]
    near = (out[:, 0] >= fe - 2) & (out[:, 0] <= fe) & np.isin(out[:, 1], ids)
    if not near.any():
        return False
    c = np.stack([(out[near, 2] + out[near, 4]) / 2, out[near, 5]], 1)
    return bool((np.linalg.norm(c - c0, axis=1) < 1.5 * h).any())


def _proto(E, clean, rows, n_min):
    rows = rows[clean[rows]]
    if len(rows) < n_min:
        return None
    v = E[rows].mean(0)
    return v / (np.linalg.norm(v) + 1e-9)


def deferred_fix(out, dets, emb, fps, ventana_s=1.5, margen=0.15, iou_contacto=0.1, n_min=4,
                 return_log=False):
    """Copia de `out` con las identidades revisadas en cada episodio de contacto."""
    out = out.copy()
    if not len(out):
        return (out, []) if return_log else out
    E, clean = _row_embeddings(out, dets, emb)
    W = int(round(ventana_s * fps))
    next_id = int(out[:, 1].max()) + 1
    log = []
    frames = out[:, 0].astype(int)
    done_until = -1
    pending = [e for e in contact_episodes(out, iou_contacto)]
    while pending:
        fs, fe, grp = pending.pop(0)
        if fe < done_until:
            continue
        ids = np.array(sorted(grp))
        before, after = {}, {}
        for t in ids:
            m = out[:, 1] == t
            pb = _proto(E, clean, np.nonzero(m & (frames >= fs - W) & (frames < fs))[0], n_min)
            pa = _proto(E, clean, np.nonzero(m & (frames > fe) & (frames <= fe + W))[0], n_min)
            if pb is not None:
                before[t] = pb
            if pa is not None:
                after[t] = pa
        # también tracks nuevos que nacen justo después (pueden ser alguien del episodio con id nuevo)
        born = np.unique(out[(frames > fe) & (frames <= fe + W // 2), 1]).astype(int)
        for t in born:
            if t in after or t in ids:
                continue
            m = out[:, 1] == t
            if frames[m].min() <= fs or not _near(out, m, ids, fe):
                continue
            pa = _proto(E, clean, np.nonzero(m & (frames > fe) & (frames <= fe + W))[0], n_min)
            if pa is not None:
                after[t] = pa
        B, A = list(before), list(after)
        if len(B) < 2 or len(A) < 1:
            continue
        S = np.array([[before[b] @ after[a] for a in A] for b in B])
        r, c = linear_sum_assignment(-S)
        best = S[r, c].sum()
        ident = sum(S[B.index(t), A.index(t)] for t in B if t in after)
        # comparar con «nadie cambia» sobre el mismo número de parejas
        ident_pairs = sum(1 for t in B if t in after)
        if ident_pairs == len(r):
            gain = best - ident
        else:
            gain = (best / len(r)) - (ident / max(1, ident_pairs)) if ident_pairs else best
        mapping = {A[j]: B[i] for i, j in zip(r, c) if A[j] != B[i]}
        if not mapping or gain <= margen:
            continue
        cut = (fs + fe) // 2
        post = frames > cut
        old = out[:, 1].copy()
        targets = set(mapping.values())
        # ids posteriores que se quedan sin dueño: id nuevo (si su etiqueta la toma otro)
        for t in ids:
            if t in targets and t not in mapping and np.any(post & (old == t)):
                mapping[t] = next_id
                next_id += 1
        for a, b in mapping.items():
            out[post & (old == a), 1] = b
        log.append({"frames": (int(fs), int(fe)), "cambio": {int(k): int(v) for k, v in mapping.items()},
                    "ganancia": float(gain)})
        # las etiquetas posteriores han cambiado: rehacer los episodios que terminan después de este
        done_until = fe
        pending = [e for e in contact_episodes(out, iou_contacto) if e[1] > fe or (e[1] == fe and e[0] > fs)]
    return (out, log) if return_log else out
