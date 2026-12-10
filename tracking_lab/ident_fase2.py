"""Fase 2 del plan de identidad (`docs/plan_identidad.md`): dorsal y color por tramo, con la incertidumbre calibrada.

Lo que motivó la fase (resultados de la fase 1, `docs/identidad_resultados.md`): sumar las lecturas de un tramo como si
fueran independientes da confianzas desorbitadas, porque **los errores del lector se repiten dentro de la pista**.

    python -m tracking_lab.ident_fase2 hosp          # cuánto se repiten en Hospitalet (verdad: subagentes)
    python -m tracking_lab.ident_fase2 lab-medir     # lo mismo en el laboratorio, con la misma definición
    python -m tracking_lab.ident_fase2 correlar --rho 0.8 --tau 60   # errores pegajosos en las lecturas del laboratorio

**Medida** (la misma en Hospitalet y en el laboratorio): por pista de v3 se toma su número verdadero (Hospitalet: el
que leen los subagentes en sus recortes; laboratorio: el del jugador dueño de la mayoría de sus cajas). De las
lecturas con confianza ≥ 0,9 que no son ese número, se cuentan los pares dentro de la misma pista que dan **el mismo
número equivocado** (separados ≤ 5 s, para que pese poco que la pista cambie de jugador), y se compara con lo que saldría si fueran independientes (Σ p² de la distribución global de
números equivocados). Incluye, como en Hospitalet, las lecturas del vecino y los tramos impuros de la pista.

**Errores pegajosos** (`correlar`): cada jugador tiene un «número equivocado del momento» m_j, que cambia con un
tiempo medio τ. Cuando una lectura suya es errónea (o espuria, de una caja ilegible suya), con probabilidad ρ se
cambia por m_j. Solo se tocan esas lecturas (con un generador aparte): aciertos, confianzas, re-ID, color, v3 y tramos
quedan igual. Se guardan en `dorsal_pegajoso_<cámara>.npy`; la capa los usa con `RUCK_LECTOR_LAB=pegajoso`.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("outputs/ident/fase2")
LARGOS = Path("outputs/ident/largos")
T8 = Path("outputs/tanda8")
CONSULTAS = Path("outputs/tanda9_cpu/consultas/etiquetas.json")


VENTANA_S = 5.0          # solo pares separados ≤ 5 s: así pesa poco que la pista cambie de jugador


def pares_mismo(grupos_err, ventana_s=VENTANA_S, fps=30):
    """grupos_err: lista de (números equivocados, frames) por pista → (pares, mismos, azar). Solo cuenta pares a
    ≤ `ventana_s` (None: todos)."""
    pares = mismo = 0
    glob = Counter()
    for m, t in grupos_err:
        glob.update(Counter(m.tolist()))
        if ventana_s is None:
            c = Counter(m.tolist())
            pares += len(m) * (len(m) - 1) // 2
            mismo += sum(k * (k - 1) // 2 for k in c.values())
            continue
        o = np.argsort(t, kind="stable")
        m, t = m[o], t[o] / fps
        fin = np.searchsorted(t, t + ventana_s, side="right")
        for i in range(len(m)):
            pares += fin[i] - i - 1
            mismo += int((m[i + 1:fin[i]] == m[i]).sum())
    tot = sum(glob.values())
    azar = sum((k / tot) ** 2 for k in glob.values()) if tot else float("nan")
    return pares, mismo, azar


def resumen_pares(grupos_err, n_ok, n_mal):
    pares, mismo, azar = pares_mismo(grupos_err)
    return {"lecturas": int(n_ok + n_mal), "precision": round(n_ok / max(1, n_ok + n_mal), 3),
            "pistas_con_errores": int(sum(len(g[0]) > 0 for g in grupos_err)), "pares": int(pares),
            "mismo_numero": round(mismo / max(1, pares), 3), "si_independientes": round(azar, 3)}


# ------------------------------------------------------------------------------------------------ Hospitalet
def verdad_hosp():
    """{(vídeo, pista): número} por mayoría de lo que leen los subagentes (solo recortes con número)."""
    et = json.loads(CONSULTAS.read_text())
    v = defaultdict(list)
    for e in et:
        if e.get("llm") is not None:
            v[(e["video"], int(e["pista"]))].append(int(e["llm"]))
    return {k: Counter(x).most_common(1)[0][0] for k, x in v.items()}


def lecturas_hosp(fuente="veo2"):
    """Lecturas por vídeo [pista, frame, número, p_legible, confianza, alto]. `veo2`: el lector de la tanda 8 (no ha
    visto Hospitalet); `afinado`: el afinado con las lecturas de los subagentes (sesgado aquí: solo referencia);
    `vlm`: Qwen3-VL sin entrenar (tanda 10, `hosp_dorsal_releer --lecturas`)."""
    out = {}
    for f in sorted((T8 / "pistas").glob("*.npz")):
        if fuente == "veo2":
            out[f.stem] = np.load(f)["pista_dorsal"]
        else:
            d = {"afinado": "outputs/tanda9_cpu/dorsal_v2", "vlm": "outputs/tanda8/dorsal_vlm"}[fuente]
            p = Path(d) / f"{f.stem}.npy"
            if p.exists():
                out[f.stem] = np.load(p)
    return out


def cmd_hosp(a):
    verdad = verdad_hosp()
    res = {"pistas_con_verdad": len(verdad)}
    for fuente in ("veo2", "afinado", "vlm"):
        L = lecturas_hosp(fuente)
        if not L:
            continue
        for umbral in (0.5, 0.9):
            grupos, n_ok, n_mal = [], 0, 0
            for (vid, p), n in verdad.items():
                x = L.get(vid)
                if x is None:
                    continue
                r = x[(x[:, 0] == p) & (x[:, 4] >= umbral)]
                num = r[:, 2].astype(int)
                n_ok += int((num == n).sum())
                n_mal += int((num != n).sum())
                grupos.append((num[num != n], r[num != n, 1]))
            res[f"{fuente}_conf{umbral}"] = resumen_pares(grupos, n_ok, n_mal)
            print(fuente, umbral, res[f"{fuente}_conf{umbral}"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "correlacion_hosp.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ laboratorio
def _banco(sd: Path, cam: str):
    z = dict(np.load(sd / f"ident_{cam}.npz"))
    from .identidad_prob import fila_det
    from .ident_lab import cargar_largo
    _, _, _, c = cargar_largo(sd, cam)
    z["fd_out"] = fila_det(z["out"], z["d"])
    return z, c


def medir_lab(z, c, dorsal=None, umbral=0.9):
    """La medida de Hospitalet sobre las pistas de v3 (`out`) de un banco del laboratorio."""
    dor = z["dorsal"] if dorsal is None else dorsal
    out, fd, du = z["out"], z["fd_out"], z["dueno"]
    num = c["number_gt"]
    kind = c["kind"]
    grupos, n_ok, n_mal = [], 0, 0
    ids = out[:, 1].astype(int)
    orden = np.argsort(ids, kind="stable")
    cortes = np.flatnonzero(np.diff(ids[orden])) + 1
    for filas in np.split(orden, cortes):
        j = fd[filas]
        j = j[j >= 0]
        if not len(j):
            continue
        dj = du[j]
        dj = dj[(dj >= 0)]
        dj = dj[kind[dj] == 0]
        if not len(dj):
            continue
        verdad = num[np.bincount(dj).argmax()]
        r = j[(dor[j, 0] >= 0) & (dor[j, 1] >= umbral)]
        if not len(r):
            continue
        n = dor[r, 0].astype(int)
        n_ok += int((n == verdad).sum())
        n_mal += int((n != verdad).sum())
        grupos.append((n[n != verdad], z["d"][r[n != verdad], 0]))
    return resumen_pares(grupos, n_ok, n_mal)


def pegajosos(z, c, rho, tau_s, seed=0, fps=30, espurias=True):
    """Lecturas con errores pegajosos (ver el docstring del módulo), a partir de las independientes del npz."""
    from .ident_lab import _numero_mal
    dor = np.array(z["dorsal"], copy=True)
    fu, d, du = z["fuente"], z["d"], z["dueno"]
    num = c["number_gt"]
    kind = c["kind"]
    lee = dor[:, 0] >= 0
    mal = (lee & (fu >= 0) & (dor[:, 0] != num[fu.clip(0)]))
    # lecturas espurias de cajas ilegibles: también pegajosas, por el dueño de la caja (si es jugador)
    espuria = lee & (fu < 0) & (du >= 0) & (kind[du.clip(0)] == 0) if espurias else np.zeros(len(fu), bool)
    quien = np.where(fu >= 0, fu, du)
    mal = np.flatnonzero(mal | espuria)
    mal = mal[np.argsort(d[mal, 0], kind="stable")]
    rng = np.random.default_rng(10_000 + seed)
    m_j, t_j = {}, {}
    for r in mal:
        j, t = int(quien[r]), d[r, 0] / fps
        if j not in m_j or rng.random() > np.exp(-(t - t_j[j]) / tau_s):
            m_j[j] = _numero_mal(int(num[j]), rng)
        t_j[j] = t
        if rng.random() < rho:
            dor[r, 0] = m_j[j]
    return dor


def bancos_lab():
    return [(sd, cam) for sd in sorted(LARGOS.glob("partido_s*")) for cam in ("A", "B")]


def cmd_lab_medir(a):
    res = {}
    for sd, cam in bancos_lab()[:a.n]:
        z, c = _banco(sd, cam)
        n = f"{sd.name}_{cam}"
        res[n] = {"independiente": medir_lab(z, c)}
        for rho in a.rhos:
            for tau in a.taus:
                res[n][f"rho{rho}_tau{tau}"] = medir_lab(z, c, pegajosos(z, c, rho, tau))
        print(n, json.dumps(res[n]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "correlacion_lab.json").write_text(json.dumps(res, indent=1))


def cmd_correlar(a):
    """Escribe `dorsal_pegajoso_<cámara>.npy` junto a cada ident_*.npz del laboratorio (no se reescriben los npz, que
    pesan ~1 GB en total). La capa los usa con `RUCK_LECTOR_LAB=pegajoso`."""
    res = {}
    for k, (sd, cam) in enumerate(bancos_lab()):
        z, c = _banco(sd, cam)
        nuevo = pegajosos(z, c, a.rho, a.tau, seed=k)
        np.save(sd / f"dorsal_pegajoso_{cam}.npy", nuevo)
        res[f"{sd.name}_{cam}"] = {"independiente": medir_lab(z, c), "pegajoso": medir_lab(z, c, nuevo)}
        print(sd.name, cam, json.dumps(res[f"{sd.name}_{cam}"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lector_pegajoso.json").write_text(json.dumps({"rho": a.rho, "tau_s": a.tau, "bancos": res}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="orden", required=True)
    sp.add_parser("hosp")
    p = sp.add_parser("lab-medir")
    p.add_argument("--n", type=int, default=1, help="cuántos bancos (el primero es el de entrenamiento)")
    p.add_argument("--rhos", type=float, nargs="*", default=[])
    p.add_argument("--taus", type=float, nargs="*", default=[60.0])
    p = sp.add_parser("correlar")
    p.add_argument("--rho", type=float, required=True)
    p.add_argument("--tau", type=float, default=60.0)
    a = ap.parse_args()
    {"hosp": cmd_hosp, "lab-medir": cmd_lab_medir, "correlar": cmd_correlar}[a.orden](a)


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------------------------------------ evidencia por tramo
def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


class EvidenciaTramo:
    """Evidencia de dorsal y de color **por tramo**, aprendida y calibrada en los bancos de entrenamiento, en vez de
    sumar caja a caja como si fueran independientes.

    - **Dorsal:** para cada número leído en el tramo, P(es el número del tramo | rasgos), con una regresión logística
      sobre: suma de ganancias de log-verosimilitud con η (lo de la fase 1), cuántas lecturas con confianza ≥ 0,9,
      qué fracción del peso η del tramo se lleva ese número, si es el primero, el margen con el segundo, el total de
      lecturas, cuántos números distintos se leen y el solape medio de sus cajas. El resto de la masa se reparte entre
      los números no leídos. La evidencia es log(P(n)·23) (frente a no saber nada); árbitro y «otra» reciben la de un
      número no leído.
    - **Color:** P(equipo 1 | tramo) y P(árbitro | tramo) con dos regresiones logísticas sobre la media y la
      desviación del logit de cada caja, la fracción de cajas que votan equipo 1 y el número de cajas. La evidencia es
      log(P / previa).
    Los oráculos de dorsal (`dorsal` con `eta_fijo`) y las lecturas de la otra cámara (`extra`) siguen el camino de
    la fase 1, sumadas a esta evidencia de color. `extra_tramo` ({tramo: (números, P, sustituye)}, oráculo A↔B por
    tramo): una evidencia de dorsal más por tramo con la misma fórmula, que se suma a la del tramo o la sustituye."""

    P_MAX = 0.98

    def __init__(self, lam_d=1.0, lam_c=1.0):
        self.lam_d, self.lam_c = lam_d, lam_c

    # rasgos -----------------------------------------------------------------------------------------------------
    def _filas(self, b, t):
        j = b["fd"][t["filas"]]
        ok = j >= 0
        return j[ok], t["filas"][ok]

    def rasgos_dorsal(self, b, t, modelo):
        from .identidad_prob import NUM
        jj, ff = self._filas(b, t)
        if not len(jj):
            return None, None
        dor = b["dorsal"]
        lee = dor[jj, 0] >= 0
        if not lee.any():
            return None, None
        n_r = dor[jj[lee], 0].astype(int)
        conf = dor[jj[lee], 1]
        sol = b["sol"][ff[lee]]
        eta = modelo(conf, sol)
        v = (n_r >= 1) & (n_r <= NUM)
        if not v.any():
            return None, None
        n_r, conf, sol, eta = n_r[v], conf[v], sol[v], eta[v]
        gan = np.log(eta + (1 - eta) / NUM) - np.log((1 - eta) / NUM)
        cand = np.unique(n_r)
        g = np.array([gan[n_r == n].sum() for n in cand])
        alt = np.array([(conf[n_r == n] >= 0.9).sum() for n in cand])
        frac = np.array([eta[n_r == n].sum() for n in cand]) / eta.sum()
        sol_m = np.array([sol[n_r == n].mean() for n in cand])
        orden = np.sort(g)[::-1]
        segundo = orden[1] if len(orden) > 1 else 0.0
        X = np.c_[g, np.log1p(alt), frac, g >= orden[0], g - np.where(g >= orden[0], segundo, orden[0]),
                  np.full(len(cand), np.log1p(len(n_r))), np.full(len(cand), np.log(len(cand))), sol_m]
        return cand, X

    def rasgos_color(self, b, t):
        jj, _ = self._filas(b, t)
        if not len(jj):
            return None
        col = b["color"]
        l1, lr = _logit(col[jj, 0]), _logit(col[jj, 1])
        return np.array([l1.mean(), l1.std(), (col[jj, 0] > 0.5).mean() - 0.5, np.log(len(jj)) * np.sign(l1.mean()),
                         lr.mean(), lr.std(), np.log(len(jj))])

    # ajuste -----------------------------------------------------------------------------------------------------
    def ajustar(self, bancos, modelo):
        from sklearn.linear_model import LogisticRegression
        from .identidad_prob import NUM, ARB
        self.modelo = modelo
        Xd, yd, Xc, yc, Xr, yr = [], [], [], [], [], []
        for b in bancos:
            for i, t in enumerate(b["tr"]):
                v = b["v_tramo"][i]
                jug = v < 2 * NUM
                cand, X = self.rasgos_dorsal(b, t, modelo)
                if cand is not None:
                    Xd.append(X)
                    yd.append((cand == v % NUM + 1) & jug)
                xc = self.rasgos_color(b, t)
                if xc is not None:
                    Xr.append(xc)
                    yr.append(v == ARB)
                    if jug:
                        Xc.append(xc)
                        yc.append(v // NUM == 1)
        Xd, yd = np.vstack(Xd), np.concatenate(yd)
        self.ld = LogisticRegression(C=1.0, max_iter=2000).fit(Xd, yd)
        Xc, yc = np.array(Xc), np.array(yc)
        self.lc = LogisticRegression(C=1.0, max_iter=2000).fit(Xc, yc)
        self.prev_c = float(yc.mean())
        Xr, yr = np.array(Xr), np.array(yr)
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xr, yr) if yr.any() and not yr.all() else None
        self.prev_r = float(yr.mean())
        self.n = {"dorsal": int(len(yd)), "dorsal_pos": int(yd.sum()), "color": int(len(yc)), "arbitro": int(yr.sum())}
        return self

    # evidencia --------------------------------------------------------------------------------------------------
    def dorsal_tramo(self, b, t):
        """(números candidatos, P de cada uno) o None."""
        cand, X = self.rasgos_dorsal(b, t, self.modelo)
        if cand is None:
            return None
        p = self.ld.predict_proba(X)[:, 1]
        if p.sum() > self.P_MAX:
            p = p * self.P_MAX / p.sum()
        return cand, p

    def _ev_dorsal(self, L, i, cand, p):
        from .identidad_prob import ARB, NUM, OTRO
        resto = (1 - p.sum()) / max(NUM - len(cand), 1)
        ev = np.full(NUM, np.log(resto * NUM))
        ev[cand - 1] = np.log(np.maximum(p, 1e-4) * NUM)
        L[i, :NUM] += self.lam_d * ev
        L[i, NUM:2 * NUM] += self.lam_d * ev
        L[i, ARB] += self.lam_d * np.log(resto * NUM)
        L[i, OTRO] += self.lam_d * np.log(resto * NUM)

    def __call__(self, b, dorsal=None, eta_fijo=None, extra=None, extra_tramo=None):
        from .identidad_prob import ARB, K, NUM, _sumar_lecturas, pruebas
        tr = b["tr"]
        L = np.zeros((len(tr), K))
        oraculo = dorsal is not None
        if oraculo:                         # dorsal perfecto: el camino de la fase 1, solo con las lecturas
            sin_color = dict(b, color=np.full_like(b["color"], 0.5))
            L += pruebas(sin_color, self.modelo, n_col=0.0, lam=1.0, dorsal=dorsal, eta_fijo=eta_fijo)
        for i, t in enumerate(tr):
            xc = self.rasgos_color(b, t)
            if xc is not None:
                p1 = float(np.clip(self.lc.predict_proba(xc[None])[0, 1], 0.01, 0.99))
                L[i, :NUM] += self.lam_c * np.log((1 - p1) / (1 - self.prev_c))
                L[i, NUM:2 * NUM] += self.lam_c * np.log(p1 / self.prev_c)
                if self.lr is not None:
                    pr = float(np.clip(self.lr.predict_proba(xc[None])[0, 1], 0.005, 0.995))
                    L[i, :2 * NUM] += self.lam_c * np.log((1 - pr) / (1 - self.prev_r))
                    L[i, ARB] += self.lam_c * np.log(pr / self.prev_r)
            xt = extra_tramo.get(i) if extra_tramo is not None else None
            if not oraculo and not (xt is not None and xt[2]):
                r = self.dorsal_tramo(b, t)
                if r is not None:
                    self._ev_dorsal(L, i, *r)
            if xt is not None:
                self._ev_dorsal(L, i, xt[0], xt[1])
            if extra is not None and i in extra:
                n_r, eta = extra[i]
                _sumar_lecturas(L[i], n_r, eta, 1.0)
        return L
