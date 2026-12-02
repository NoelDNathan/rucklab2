"""Unión global de tramos (tracklets): la explicación más probable de todo el clip.

Sustituye a la unión por parejas de `PitchTracker._stitch`:

- **Nodos:** los tramos que da el tracker online. Si se pide, antes se cortan los tramos en los
  momentos dudosos («tramos puros»): al recuperar un track tras un hueco y cuando pasa muy cerca de otro.
- **Enlaces** i → j (j empieza después de que i acabe):
  - con coste por movimiento (posición prevista frente a la real, con la incertidumbre del hueco),
    equipo, dorsal, altura estimada y duración del hueco;
  - o con un coste **aprendido** (regresión logística entrenada con jugadas simuladas).
- **Entrada y salida:** crear o terminar un jugador cuesta β, así que «no unir» es una opción con precio.
- **Reglas:**
  - cada tramo tiene como mucho un sucesor y un predecesor;
  - como mucho `max_por_equipo` jugadores distintos por equipo en el clip (blanda, con penalización
    alta por exceso, porque el equipo de un tramo puede estar mal);
  - **un jugador no puede llevar dos dorsales ni dos equipos**: si un camino los junta, se añade una
    restricción que lo prohíbe y se vuelve a resolver (restricciones perezosas);
  - al final, los caminos con el mismo equipo y dorsal que no coinciden en el tiempo se unen.

Se resuelve como programa lineal entero con HiGHS (`scipy.optimize.milp`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Tramo:
    id: int
    rows: np.ndarray            # filas de `out` (frame, id, x1, y1, x2, y2)
    f0: int
    f1: int
    p0: np.ndarray              # posición (m) al empezar y al acabar
    p1: np.ndarray
    v0: np.ndarray              # velocidad (m/s) al empezar y al acabar
    v1: np.ndarray
    team: int
    nums: Counter
    height: float
    gt: int = -1                # jugador de verdad mayoritario (solo para entrenar/diagnosticar)
    extra: dict = field(default_factory=dict)

    @property
    def num(self):
        if not self.nums:
            return -1
        n, c = self.nums.most_common(1)[0]
        return n if c >= 2 and c / sum(self.nums.values()) >= 0.7 else -1


def _vel(fr, xy, fps, head):
    k = slice(0, 12) if head else slice(-12, None)
    f, p = fr[k], xy[k]
    if len(f) < 3 or f[-1] == f[0]:
        return np.zeros(2)
    A = np.c_[f - f.mean()]
    v = np.linalg.lstsq(A, p - p.mean(0), rcond=None)[0][0] * fps
    sp = np.linalg.norm(v)
    return v * (9.0 / sp) if sp > 9.0 else v


def _height(rows, pos_by_f, cam, W, H):
    """Altura (m) del jugador: altura de la caja frente a lo que mide 1 m en ese punto del campo."""
    hs = []
    for r in rows[:: max(1, len(rows) // 60)]:
        f = int(r[0])
        g = pos_by_f.get(f)
        if g is None or r[3] < 4 or r[5] > H - 4:
            continue
        uv, dep = cam.project(f, np.array([[g[0], g[1], 0.0], [g[0], g[1], 1.0]]))
        if (dep < 1).any():
            continue
        ppm = abs(uv[0, 1] - uv[1, 1])
        if ppm > 2:
            hs.append((r[5] - r[3]) / ppm)
    return float(np.percentile(hs, 80)) if len(hs) >= 5 else float("nan")


def _episode_cuts(events, cuts):
    """events {tid: [(frame, score)]}: un corte por episodio (frames seguidos), en el de menor score."""
    for tid, lst in events.items():
        lst.sort()
        ep = [lst[0]]
        for f, d in lst[1:] + [(10 ** 9, 0)]:
            if f - ep[-1][0] > 3:
                cuts.setdefault(tid, []).append(min(ep, key=lambda e: e[1])[0])
                ep = []
            ep.append((f, d))


def build_tramos(out, ground, dets, cam, fps, cut_gap=None, cut_close=None, cut_overlap=None, gt_match=None):
    """Tramos a partir de la salida del tracker sin unión (`out`, `ground` = ground_tracks()).

    cut_gap: corta un track cuando se recupera tras ≥ cut_gap frames sin medida.
    cut_close: corta (en el punto de máxima cercanía) cuando pasa a menos de cut_close m de otro track.
    cut_overlap: corta (en el punto de máximo solape) cuando su caja se solapa con la de otro track con
        IoU > cut_overlap en la imagen: ahí es donde se intercambian, aunque estén lejos en el campo.
    gt_match: (T, N) de match_per_frame, para etiquetar cada tramo con su jugador de verdad.
    """
    from .identidad_dorsal import reads_for_tracks
    team_r, num_r = reads_for_tracks(out, dets)
    pos = {}
    for tid, h in ground.items():
        for f, x, y in h:
            pos[(int(tid), int(f))] = (x, y)
    ids = out[:, 1].astype(int)
    fr = out[:, 0].astype(int)
    # cortes
    piece = np.zeros(len(out), int)
    next_piece = 0
    cuts = {}
    if cut_close:
        by_f: dict = {}
        for (tid, f), p in pos.items():
            by_f.setdefault(f, []).append((tid, p))
        close: dict = {}
        for f, lst in by_f.items():
            if len(lst) < 2:
                continue
            P = np.array([p for _, p in lst])
            D = np.linalg.norm(P[:, None] - P[None], axis=2)
            np.fill_diagonal(D, 1e9)
            for a, (tid, _) in enumerate(lst):
                if D[a].min() < cut_close:
                    close.setdefault(tid, []).append((f, D[a].min()))
        _episode_cuts(close, cuts)
    if cut_overlap:
        from .eval.metrics import iou_matrix
        ov: dict = {}
        order = np.argsort(out[:, 0], kind="stable")
        fs = out[order, 0].astype(int)
        bounds_ = np.r_[0, np.nonzero(np.diff(fs))[0] + 1, len(fs)]
        for a, b in zip(bounds_[:-1], bounds_[1:]):
            rows = order[a:b]
            if len(rows) < 2:
                continue
            io = iou_matrix(out[rows, 2:6], out[rows, 2:6])
            np.fill_diagonal(io, 0.0)
            mx = io.max(1)
            for r, v in zip(rows[mx > cut_overlap], mx[mx > cut_overlap]):
                ov.setdefault(int(out[r, 1]), []).append((int(out[r, 0]), -float(v)))
        _episode_cuts(ov, cuts)
    for tid in np.unique(ids):
        m = np.nonzero(ids == tid)[0]
        m = m[np.argsort(fr[m])]
        cs = set(cuts.get(int(tid), []))
        if cut_gap:
            d = np.diff(fr[m])
            cs |= {int(fr[m][k + 1]) for k in np.nonzero(d >= cut_gap)[0]}
        edges = sorted(cs)
        k = np.searchsorted(edges, fr[m], side="right")
        for v in np.unique(k):
            piece[m[k == v]] = next_piece
            next_piece += 1
    W = cam.width
    H = cam.height
    tramos = []
    for pid in range(next_piece):
        m = np.nonzero(piece == pid)[0]
        if not len(m):
            continue
        m = m[np.argsort(fr[m])]
        tid = int(ids[m[0]])
        f_ = fr[m]
        xy = np.array([pos.get((tid, int(f)), (np.nan, np.nan)) for f in f_])
        ok = np.isfinite(xy[:, 0])
        if ok.sum() == 0:
            continue
        fo, xo = f_[ok], xy[ok]
        tm = team_r[m]
        tv = Counter(int(t) for t in tm if t >= 0)
        team = -1
        if tv:
            t, c = tv.most_common(1)[0]
            team = t if c >= 3 and c / sum(tv.values()) >= 0.7 else -1
        nums = Counter(int(n) for n in num_r[m] if n >= 0)
        pos_f = {int(f): p for f, p in zip(fo, xo)}
        tr = Tramo(id=len(tramos), rows=m, f0=int(f_[0]), f1=int(f_[-1]), p0=xo[0], p1=xo[-1],
                   v0=_vel(fo, xo, fps, True), v1=_vel(fo, xo, fps, False), team=team, nums=nums,
                   height=_height(out[m], pos_f, cam, W, H))
        if gt_match is not None:
            g = Counter()
            for r in out[m][:: max(1, len(m) // 40)]:
                hit = np.nonzero(gt_match[int(r[0])] == int(r[1]))[0]
                if len(hit):
                    g[int(hit[0])] += 1
            tr.gt = g.most_common(1)[0][0] if g else -1
        tramos.append(tr)
    return tramos


# ----------------------------------------------------------------------------- costes

FEATS = ["r_norm", "r_norm2", "gap_s", "log_gap", "team_same", "team_unk", "num_same", "num_unk",
         "dh", "dh_unk", "short_a", "short_b", "speed"]


def pair_features(a: Tramo, b: Tramo, fps):
    gap = (b.f0 - a.f1) / fps
    g = min(gap, 1.5)
    pred = a.p1 + a.v1 * g
    sigma = 0.8 + 1.2 * gap ** 0.75
    r = np.linalg.norm(b.p0 - pred) / sigma
    ts = 1.0 if (a.team >= 0 and a.team == b.team) else 0.0
    tu = 1.0 if (a.team < 0 or b.team < 0) else 0.0
    ns = 1.0 if (a.num >= 0 and a.num == b.num) else 0.0
    nu = 1.0 if (a.num < 0 or b.num < 0) else 0.0
    hu = 1.0 if not (np.isfinite(a.height) and np.isfinite(b.height)) else 0.0
    dh = 0.0 if hu else min(abs(a.height - b.height) / 0.1, 4.0)
    return np.array([r, r * r, gap, np.log1p(gap), ts, tu, ns, nu, dh, hu,
                     float(a.f1 - a.f0 < fps), float(b.f1 - b.f0 < fps), np.linalg.norm(a.v1)])


def compatible(a: Tramo, b: Tramo, fps, max_gap_s, vmax=9.0, margin=3.0):
    gap = b.f0 - a.f1
    if gap <= 0 or gap > max_gap_s * fps:
        return False
    if a.team >= 0 and b.team >= 0 and a.team != b.team:
        return False
    if a.num >= 0 and b.num >= 0 and a.num != b.num:
        return False
    return np.linalg.norm(b.p0 - a.p1) <= vmax * gap / fps + margin


def hand_cost(a: Tramo, b: Tramo, fps, use_height=True, w_num=3.0):
    x = pair_features(a, b, fps)
    r, gap = x[0], x[2]
    c = 0.5 * r * r + np.log(0.8 + 1.2 * gap ** 0.75) + 0.08 * gap
    if x[5]:
        c += 0.7                       # equipo desconocido en alguno
    if x[6]:
        c -= w_num                     # mismo dorsal leído
    if use_height and not x[9]:
        c += 0.5 * x[8] ** 2
    return float(c)


class LearnedCost:
    """Regresión logística sobre FEATS: P(i y j son el mismo jugador | candidatos compatibles)."""

    def __init__(self, w=None, mu=None, sd=None):
        self.w, self.mu, self.sd = w, mu, sd

    def fit(self, X, y, l2=1.0):
        from scipy.optimize import minimize
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        pw = (len(y) - y.sum()) / max(y.sum(), 1)       # equilibrio de clases

        def f(w):
            z = Z @ w
            lw = np.where(y > 0, pw, 1.0)
            ll = lw * (np.logaddexp(0, z) - y * z)
            g = Z.T @ (lw * (1 / (1 + np.exp(-z)) - y))
            return ll.sum() + l2 * (w[:-1] @ w[:-1]), g + 2 * l2 * np.r_[w[:-1], 0]
        self.w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        self.prior = np.log(pw)                           # deshace el equilibrio al predecir
        return self

    def logit(self, x):
        return float(np.r_[(x - self.mu) / self.sd, 1.0] @ self.w) - self.prior

    def save(self, path):
        np.savez(path, w=self.w, mu=self.mu, sd=self.sd, prior=self.prior)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        c = cls(z["w"], z["mu"], z["sd"])
        c.prior = float(z["prior"])
        return c


# ----------------------------------------------------------------------------- resolución


def solve(tramos, fps, max_gap_s=30.0, beta=4.0, max_por_equipo=15, lam=6.0, use_height=True,
          learned: LearnedCost | None = None, use_numbers=True, max_iter=6, top_k=8):
    """Devuelve {id de tramo: etiqueta de jugador}."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    n = len(tramos)
    if n == 0:
        return {}
    order = sorted(range(n), key=lambda i: tramos[i].f0)
    starts = np.array([tramos[i].f0 for i in order])
    links, cost = [], []
    for a in range(n):
        A = tramos[a]
        lo = np.searchsorted(starts, A.f1 + 1)
        hi = np.searchsorted(starts, A.f1 + max_gap_s * fps, side="right")
        for k in range(lo, hi):
            b = order[k]
            B = tramos[b]
            if not use_numbers:
                ok = compatible(_nonum(A), _nonum(B), fps, max_gap_s)
            else:
                ok = compatible(A, B, fps, max_gap_s)
            if not ok:
                continue
            if learned is not None:
                c = -learned.logit(pair_features(A, B, fps))
            else:
                c = hand_cost(A, B, fps, use_height, w_num=3.0 if use_numbers else 0.0)
            links.append((a, b))
            cost.append(c)
    # poda: enlazar ahorra un final y un inicio (2β), así que un enlace más caro nunca compensa; y de
    # los que quedan, solo los `top_k` mejores de cada tramo (salientes o entrantes)
    save = 2 * beta if learned is None else beta
    cost = np.asarray(cost, float)
    keep = cost < save
    if top_k and keep.any():
        idx = np.nonzero(keep)[0]
        best = set()
        for side in (0, 1):
            by: dict = {}
            for k in idx:
                by.setdefault(links[k][side], []).append(k)
            for ks in by.values():
                best.update(sorted(ks, key=lambda k: cost[k])[:top_k])
        keep[:] = False
        keep[list(best)] = True
    links = [links[k] for k in np.nonzero(keep)[0]]
    cost = cost[keep]
    L = len(links)
    nv = L + 2 * n + 2
    c = np.r_[np.asarray(cost, float), np.full(n, beta), np.full(n, beta), lam, lam]
    if learned is not None:
        c[L:L + 2 * n] = beta / 2       # con coste en log-odds, enlazar si P > ~0,5 corregida
    rows = []
    A = lil_matrix((2 * n + 2, nv))
    for k, (a, b) in enumerate(links):
        A[n + a, k] = 1          # salida de a
        A[b, k] = 1              # entrada de b
    for i in range(n):
        A[i, L + i] = 1          # inicio de i
        A[n + i, L + n + i] = 1  # final de i
    lb = np.r_[np.ones(2 * n), -np.inf, -np.inf]
    ub = np.r_[np.ones(2 * n), max_por_equipo, max_por_equipo]
    for t in (0, 1):
        for i in range(n):
            if tramos[i].team == t:
                A[2 * n + t, L + i] = 1
        A[2 * n + t, L + 2 * n + t] = -1
    cons = [LinearConstraint(A.tocsr(), lb, ub)]
    integ = np.r_[np.ones(L + 2 * n), 0, 0]
    bounds = Bounds(np.zeros(nv), np.r_[np.ones(L + 2 * n), np.inf, np.inf])
    def conflicts(sol):
        """Trozos de camino (índices de enlace) que juntan dos equipos o dos dorsales distintos."""
        nxt = {links[k][0]: (links[k][1], k) for k in range(L) if sol[k] > 0.5}
        prv = {b: a for a, (b, _) in nxt.items()}
        bad = []
        for s in range(n):
            if s in prv:
                continue
            path, ks = [s], []
            while path[-1] in nxt:
                b, k = nxt[path[-1]]
                path.append(b)
                ks.append(k)
            seen_t, seen_n = {}, {}
            for pos_i, i in enumerate(path):
                T_ = tramos[i]
                for val, seen in ((T_.team, seen_t), (T_.num if use_numbers else -1, seen_n)):
                    if val < 0:
                        continue
                    other = [p for v, p in seen.items() if v != val]
                    if other:
                        bad.append(ks[max(other):pos_i])
                    seen[val] = pos_i
        return bad

    extra = []
    sol = None
    for _ in range(max_iter):
        res = milp(c, constraints=cons + extra, integrality=integ, bounds=bounds,
                   options={"time_limit": 30, "mip_rel_gap": 1e-3})
        if res.x is None:
            break
        sol = res.x
        bad = conflicts(sol)
        if not bad:
            break
        # restricción perezosa: no todos los enlaces de ese trozo a la vez
        from scipy.sparse import csr_matrix
        bad = [ks for ks in bad if ks]
        if not bad:
            break
        r_ = np.concatenate([np.full(len(ks), i) for i, ks in enumerate(bad)])
        c_ = np.concatenate([np.asarray(ks) for ks in bad])
        M_ = csr_matrix((np.ones(len(r_)), (r_, c_)), shape=(len(bad), nv))
        extra.append(LinearConstraint(M_, -np.inf, np.array([len(ks) - 1 for ks in bad], float)))
    if sol is None:
        return {t.id: t.id for t in tramos}
    # lo que quede tras max_iter vueltas: cortar el enlace más caro de cada trozo en conflicto
    sol = sol.copy()
    bad = conflicts(sol)
    while bad:
        for ks in bad:
            if ks and all(sol[k] > 0.5 for k in ks):
                sol[max(ks, key=lambda k: c[k])] = 0.0
        bad = conflicts(sol)
    nxt = {links[k][0]: links[k][1] for k in range(L) if sol[k] > 0.5}
    prv = {b: a for a, b in nxt.items()}
    label = {}
    for s in range(n):
        if s in prv:
            continue
        j = s
        while j is not None:
            label[j] = s
            j = nxt.get(j)
    for i in range(n):
        label.setdefault(i, i)
    if use_numbers:
        label = _merge_same_number(tramos, label)
    return label


def _nonum(t: Tramo):
    import copy
    t2 = copy.copy(t)
    t2.nums = Counter()
    return t2


def _merge_same_number(tramos, label):
    """Caminos con el mismo equipo y dorsal que no coinciden en el tiempo: el mismo jugador."""
    paths: dict = {}
    for i, l in label.items():
        paths.setdefault(l, []).append(i)
    info = {}
    for l, ids in paths.items():
        nums = Counter()
        tv = Counter()
        frames = set()
        for i in ids:
            nums.update(tramos[i].nums)
            if tramos[i].team >= 0:
                tv[tramos[i].team] += tramos[i].f1 - tramos[i].f0
            frames.update(range(tramos[i].f0, tramos[i].f1 + 1))
        num = nums.most_common(1)[0][0] if nums and nums.most_common(1)[0][1] >= 3 else -1
        team = tv.most_common(1)[0][0] if tv else -1
        info[l] = (team, num, frames, sum(nums.values()))
    owner: dict = {}
    remap = {}
    for l in sorted(info, key=lambda l: -info[l][3]):
        team, num, frames, _ = info[l]
        if num < 0 or team < 0:
            continue
        key = (team, num)
        if key in owner:
            o = owner[key]
            if not (info[o][2] & frames):
                remap[l] = o
                info[o] = (team, num, info[o][2] | frames, info[o][3])
        else:
            owner[key] = l
    return {i: remap.get(l, l) for i, l in label.items()}


def apply(out, tramos, label, offset=100000):
    out = out.copy()
    for t in tramos:
        out[t.rows, 1] = offset + label[t.id]
    return out
