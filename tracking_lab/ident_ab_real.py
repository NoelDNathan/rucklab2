"""Fase 3b: oráculo A↔B por tramo con una correspondencia **realista** entre cámaras (laboratorio, solo CPU).

El oráculo del filtro 3.0 (`identidad_prob.tramos_otra_camara`) sabía qué detección de la otra cámara era el mismo
jugador (por su dueño en el simulador). Aquí se empareja como se haría en un partido real: por la **posición en el
campo**.

- Posición de cada caja: los pies (centro del borde inferior) llevados al suelo con la homografía de su cámara. Ya
  lleva el error de las cajas (cortadas en los montones, tapadas).
- **Error de calibración** de la otra cámara: un desplazamiento que cambia despacio (Ornstein-Uhlenbeck, τ = 30 s) con
  error cuadrático medio `σ` metros, más una parte que crece con la distancia al centro de su campo visual (escala y
  giro mal estimados, la mitad de la varianza). `σ` = 0 es la homografía exacta.
- Equipo: el del jugador en el simulador (se supone acertado; en Hospitalet el color acierta ≥ 92 %).
- **Duro**: en cada frame del tramo, la caja de la otra cámara del mismo equipo más cercana a los pies, si está a
  menos de `puerta` m y es recíproca (de las cajas de este equipo en esta cámara, la más cercana a ella es esta).
- **Probabilístico** (técnica 18): P(misma persona) gaussiana con s = √(σ² + s0²) frente a todas las del equipo y una
  opción «ninguna»; entra la lectura si P ≥ `p_min`.

Lo que entra son las lecturas del dorsal de las cajas emparejadas; con ellas se hace un tramo más
(`EvidenciaTramo.dorsal_tramo`), igual que el oráculo. Se mide con la capa en modo suavizado (el mejor del filtro
3.0). Todo lo ajustado (modelo de lectura, evidencia, calibradores, umbral) sale del partido de entrenamiento.

    RUCK_LECTOR_LAB=pegajoso python -m tracking_lab.ident_ab_real --procesos 3 --out outputs/ident/fase3/ab_real
"""
from __future__ import annotations

import argparse
import json
import pickle
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import identidad_prob as ip

SIGMAS = (0.0, 0.5, 1.0, 2.0, 4.0)
S0 = 1.0            # error típico de los pies proyectados (m), sin calibración
FPS = 30
_G: dict = {}


def pies(cam, f, cajas):
    """Pies (m) de cajas [x1, y1, x2, y2] de frames `f`."""
    out = np.full((len(f), 2), np.nan)
    uv = np.c_[(cajas[:, 0] + cajas[:, 2]) / 2, cajas[:, 3]]
    for fr in np.unique(f):
        m = f == fr
        out[m] = cam.image_to_ground(int(fr), uv[m])
    return out


def error_calibracion(T, sigma, rng, tau_s=30.0):
    """(T, 2) desplazamiento y (T, 2, 2) parte lineal (por cada 30 m desde el centro), OU en el tiempo."""
    if sigma == 0:
        return np.zeros((T, 2)), np.zeros((T, 2, 2))
    a = np.exp(-1 / (tau_s * FPS))
    x = np.zeros((T, 6))
    x[0] = rng.normal(size=6)
    ruido = rng.normal(size=(T, 6)) * np.sqrt(1 - a * a)
    for t in range(1, T):
        x[t] = a * x[t - 1] + ruido[t]
    s = sigma / np.sqrt(2)                       # la mitad de la varianza en el desplazamiento
    return x[:, :2] * s / np.sqrt(2), x[:, 2:].reshape(T, 2, 2) * s / 2


def preparar_otra(sd: Path, cam_otra: str, c):
    from .ident_lab import cargar_largo
    _, cam, _, _ = cargar_largo(sd, cam_otra)
    z = np.load(sd / f"ident_{cam_otra}.npz")
    d = z["d"]
    dor = ip.dorsal_lab(sd, cam_otra, z["dorsal"])
    du = z["dueno"]
    p = pies(cam, d[:, 0].astype(int), d[:, 1:5])
    eq = np.where(du >= 0, c["team_gt"][np.maximum(du, 0)], -1)
    # tramo (pista partida del tracker) de cada detección de la otra cámara, −1 si no está en ninguno
    with open(sd / f"tramos_{cam_otra}.pkl", "rb") as f:
        tr = pickle.load(f)
    fd = ip.fila_det(z["o"], d)
    tramo = np.full(len(d), -1)
    for k, t in enumerate(tr):
        j = fd[t["filas"]]
        tramo[j[j >= 0]] = k
    return {"d": d, "dorsal": dor, "dueno": du, "pos": p, "eq": eq, "tramo": tramo}


def pos_otra(b, otra, sigma, rng):
    """Pies de la otra cámara con el error de calibración σ."""
    T = b["c"]["T"]
    off, lin = error_calibracion(T, sigma, rng)
    f2 = otra["d"][:, 0].astype(int)
    pos2 = otra["pos"].copy()
    ok2 = np.isfinite(pos2).all(1)
    cen = np.zeros((T, 2))
    for fr in np.unique(f2[ok2]):
        cen[fr] = np.median(pos2[ok2 & (f2 == fr)], 0)
    rel = (pos2 - cen[f2]) / 30.0
    return pos2 + off[f2] + np.einsum("nij,nj->ni", lin[f2], np.nan_to_num(rel))


def filas_tramo(b, otra, sigma, rng, sep_m=3.0, peso_junto=0.1, margen=2.0, min_sep_frames=30, puerta=None):
    """Voto por tramo: cada pista (tramo) de la otra cámara del mismo equipo suma un voto por cada frame en que está a
    menos de `puerta` m; los frames en que el jugador tiene un compañero a menos de `sep_m` m (en esta cámara) pesan
    `peso_junto`. Gana la de más votos si supera a la segunda `margen` veces y tiene ≥ `min_sep_frames` frames
    separados; pasan las lecturas de esa pista en el tiempo del tramo. {tramo: índices}."""
    T = b["c"]["T"]
    pos2 = pos_otra(b, otra, sigma, rng)
    f2 = otra["d"][:, 0].astype(int)
    lee = otra["dorsal"][:, 0] >= 0
    tr2 = otra["tramo"]
    orden = np.argsort(f2, kind="stable")
    cortes = np.searchsorted(f2[orden], np.arange(T + 1))
    o = b["o"]
    fa = o[:, 0].astype(int)
    if "pos_o" not in b:
        b["pos_o"] = pies(b["camara"], fa, o[:, 2:6])
    posa = b["pos_o"]
    jug = b["jug"]
    eqa = np.where(jug >= 0, b["c"]["team_gt"][np.maximum(jug, 0)], -1)
    oa = np.argsort(fa, kind="stable")
    ca = np.searchsorted(fa[oa], np.arange(T + 1))
    jt = ip.jug_tramo(b)
    puerta = puerta if puerta is not None else 2.5 * np.hypot(sigma, S0)
    # lecturas de la otra cámara por tramo de la otra cámara
    por_tr2: dict = {}
    for j in np.flatnonzero(lee & (tr2 >= 0)):
        por_tr2.setdefault(int(tr2[j]), []).append(j)
    por_tr2 = {k: np.array(v) for k, v in por_tr2.items()}
    res = {}
    for i, t in enumerate(b["tr"]):
        if jt[i] < 0:
            continue
        e = b["c"]["team_gt"][jt[i]]
        votos: dict = {}
        sep_n: dict = {}
        for r in t["filas"]:
            fr, pa = fa[r], posa[r]
            if not np.isfinite(pa).all():
                continue
            aa = oa[ca[fr]:ca[fr + 1]]
            aa = aa[(aa != r) & (eqa[aa] == e) & np.isfinite(posa[aa]).all(1)]
            solo = not len(aa) or np.hypot(*(posa[aa] - pa).T).min() >= sep_m
            cand = orden[cortes[fr]:cortes[fr + 1]]
            cand = cand[(otra["eq"][cand] == e) & (tr2[cand] >= 0) & np.isfinite(pos2[cand]).all(1)]
            if not len(cand):
                continue
            dd = np.hypot(*(pos2[cand] - pa).T)
            for j in cand[dd < puerta]:
                k = int(tr2[j])
                votos[k] = votos.get(k, 0.0) + (1.0 if solo else peso_junto)
                sep_n[k] = sep_n.get(k, 0) + int(solo)
        if not votos:
            continue
        orden_v = sorted(votos, key=votos.get, reverse=True)
        g = orden_v[0]
        seg = votos[orden_v[1]] if len(orden_v) > 1 else 0.0
        if votos[g] < margen * seg or sep_n[g] < min_sep_frames or g not in por_tr2:
            continue
        js = por_tr2[g]
        f0, f1 = fa[t["filas"]].min(), fa[t["filas"]].max()
        js = js[(f2[js] >= f0) & (f2[js] <= f1)]
        if len(js):
            res[i] = js
    return res


def filas_real(b, otra, sigma, modo, rng, puerta=None, p_min=0.9):
    """{tramo: índices de la otra cámara con lectura} emparejando por posición (duro o probabilístico)."""
    T = b["c"]["T"]
    off, lin = error_calibracion(T, sigma, rng)
    f2 = otra["d"][:, 0].astype(int)
    pos2 = otra["pos"].copy()
    ok2 = np.isfinite(pos2).all(1)
    cen = np.zeros((T, 2))
    for fr in np.unique(f2[ok2]):
        cen[fr] = np.median(pos2[ok2 & (f2 == fr)], 0)
    rel = (pos2 - cen[f2]) / 30.0
    pos2 = pos2 + off[f2] + np.einsum("nij,nj->ni", lin[f2], np.nan_to_num(rel))
    lee = otra["dorsal"][:, 0] >= 0
    orden = np.argsort(f2, kind="stable")
    cortes = np.searchsorted(f2[orden], np.arange(T + 1))
    # esta cámara: pies y equipo de cada fila de o
    o = b["o"]
    fa = o[:, 0].astype(int)
    if "pos_o" not in b:
        b["pos_o"] = pies(b["camara"], fa, o[:, 2:6])
    posa = b["pos_o"]
    jug = b["jug"]
    eqa = np.where(jug >= 0, b["c"]["team_gt"][np.maximum(jug, 0)], -1)
    oa = np.argsort(fa, kind="stable")
    ca = np.searchsorted(fa[oa], np.arange(T + 1))
    jt = ip.jug_tramo(b)
    s = np.hypot(sigma, S0)
    puerta = puerta if puerta is not None else 2.5 * s
    res = {}
    for i, t in enumerate(b["tr"]):
        if jt[i] < 0:
            continue
        e = b["c"]["team_gt"][jt[i]]
        js = []
        for r in t["filas"]:
            fr, pa = fa[r], posa[r]
            if not np.isfinite(pa).all():
                continue
            cand = orden[cortes[fr]:cortes[fr + 1]]
            cand = cand[(otra["eq"][cand] == e) & np.isfinite(pos2[cand]).all(1)]
            if not len(cand):
                continue
            dd = np.hypot(*(pos2[cand] - pa).T)
            if modo == "duro":
                k = int(dd.argmin())
                if dd[k] > puerta or not lee[cand[k]]:
                    continue
                aa = oa[ca[fr]:ca[fr + 1]]
                aa = np.union1d(aa[(eqa[aa] == e) & np.isfinite(posa[aa]).all(1)], [r])
                if aa[np.hypot(*(posa[aa] - pos2[cand[k]]).T).argmin()] != r:
                    continue
                js.append(cand[k])
            else:
                w = np.exp(-0.5 * (dd / s) ** 2)
                nada = np.exp(-0.5 * (puerta / s) ** 2)
                pw = w / (w.sum() + nada)
                k = int(pw.argmax())
                if pw[k] >= p_min and lee[cand[k]]:
                    js.append(cand[k])
        if js:
            res[i] = np.unique(js)
    return res


def evidencia_real(b, otra, ev, filas):
    sol2 = _G.setdefault(("sol", b["nombre"]), ip.solape_filas(np.c_[otra["d"][:, :1], np.zeros(len(otra["d"])),
                                                                      otra["d"][:, 1:5]]))
    res = {}
    for i, js in filas.items():
        n = len(js)
        r = ev.dorsal_tramo({"fd": np.arange(n), "dorsal": otra["dorsal"][js], "sol": sol2[js]},
                            {"filas": np.arange(n)})
        if r is not None:
            res[i] = (*r, False)
    return res


def pureza(b, otra, filas):
    """Fracción de lecturas emparejadas que son de verdad del jugador del tramo."""
    jt = ip.jug_tramo(b)
    bien = tot = 0
    for i, js in filas.items():
        bien += int((otra["dueno"][js] == jt[i]).sum())
        tot += len(js)
    return bien / max(tot, 1), tot


def _banco(args):
    sd, cam = args
    sd = Path(sd)
    cfg, modelo, cal = _G["cfg"], _G["modelo"], _G["cal"]
    b = ip.cargar(sd, cam)
    otra = preparar_otra(sd, "B" if cam == "A" else "A", b["c"])
    enl = ip.Enlaces.blandos(*ip.preparar(b, cfg), cfg["tau"], cfg["beta"])
    ev = cfg["evidencia"]
    res = {}

    def medir(nombre, xt, extra=None):
        r = ip.capa(b, modelo, cfg, "suavizado", enl=enl, usar_map=False, cal=cal.get("oraculo_AB_tramo"),
                    extra_tramo=xt)[0]
        r.update(extra or {})
        res[nombre] = r
        print(b["nombre"], nombre, json.dumps(r), flush=True)

    medir("suavizado", None)
    medir("oraculo", ip.tramos_otra_camara(b, {k: otra[k] for k in ("d", "dorsal", "dueno")}, ev))
    sem = lambda sg: np.random.default_rng(zlib.crc32(f"{sd.name}{cam}{sg}".encode()))   # noqa: E731
    f = filas_real(b, otra, 1.0, "duro", sem(1.0))
    pz, n = pureza(b, otra, f)
    medir("duro_s1.0", evidencia_real(b, otra, ev, f), {"pureza_lecturas": round(pz, 4), "lecturas": n,
                                                          "tramos_con_lectura": len(f)})
    if _G.get("solo_combinado"):
        variantes = []
        for nombre, kw in (("combinado_s1.0", {}), ("combinado_flojo_s1.0", {"margen": 1.5, "min_sep_frames": 10})):
            fv = filas_tramo(b, otra, 1.0, sem(1.0), **kw)
            fc = {**f, **fv}                       # el voto manda donde decide; frame a frame en el resto
            pz, n = pureza(b, otra, fc)
            medir(nombre, evidencia_real(b, otra, ev, fc),
                  {"pureza_lecturas": round(pz, 4), "lecturas": n, "tramos_con_lectura": len(fc)})
    else:
        variantes = [(f"voto_s{sg}", sg, {}) for sg in SIGMAS if sg != 0.5]
        variantes += [("voto_todos_s1.0", 1.0, {"peso_junto": 1.0}), ("voto_m1.5_s1.0", 1.0, {"margen": 1.5}),
                      ("voto_m3_s1.0", 1.0, {"margen": 3.0}),
                      ("voto_flojo_s1.0", 1.0, {"margen": 1.5, "min_sep_frames": 10})]
    for nombre, sg, kw in variantes:
        f = filas_tramo(b, otra, sg, sem(sg), **kw)
        pz, n = pureza(b, otra, f)
        medir(nombre, evidencia_real(b, otra, ev, f),
              {"pureza_lecturas": round(pz, 4), "lecturas": n, "tramos_con_lectura": len(f)})
    return b["nombre"], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=3)
    ap.add_argument("--out", default="outputs/ident/fase3/ab_real")
    ap.add_argument("--solo-combinado", action="store_true")
    ap.add_argument("--cal", default="outputs/ident/fase3/lab_ab/calibradores.pkl")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(ip.AJUSTE_LAB.read_text())["cfg"]
    b = ip.cargar(ip.LARGOS / ip.ENTRENO[0], ip.ENTRENO[1])
    modelo = ip.ModeloLectura().ajustar([b])
    cfg["evidencia"], _ = ip.ajustar_evidencia([b], modelo, cfg, [ip.preparar(b, cfg)])
    del b
    class _Lector(pickle.Unpickler):      # el pkl se guardó con identidad_prob como __main__
        def find_class(self, mod, nombre):
            return getattr(ip, nombre) if mod == "__main__" else super().find_class(mod, nombre)

    with open(a.cal, "rb") as f:
        _G.update(cfg=cfg, modelo=modelo, cal=_Lector(f).load(), solo_combinado=a.solo_combinado)
    ent = f"{ip.ENTRENO[0]}_{ip.ENTRENO[1]}"
    tareas = [(str(sd), cam) for sd in sorted(ip.LARGOS.glob("partido_s*")) for cam in "AB"
              if (sd / f"ident_{cam}.npz").exists() and f"{sd.name}_{cam}" != ent]
    res = {}
    with Pool(a.procesos) as p:
        for nb, r in p.imap_unordered(_banco, tareas):
            res[nb] = r
            (out / "ab_real.json").write_text(json.dumps(dict(sorted(res.items())), indent=1))
    (out / "ab_real_resumen.json").write_text(json.dumps(resumir(res), indent=1))


def resumir(res):
    K = ("nombre_correcto", "precision_nombres", "IDF1", "HOTA_050_075", "HOTA@0.5", "HOTA@0.75",
         "cambios_id_por_jugador")
    med = {}
    for v in next(iter(res.values())):
        m = {k: round(float(np.mean([r[v]["argmax"][k] for r in res.values()])), 4) for k in K}
        for k in ("pureza_lecturas", "lecturas", "tramos_con_lectura"):
            if k in next(iter(res.values()))[v]:
                m[k] = round(float(np.mean([r[v][k] for r in res.values()])), 3)
        d = [r[v]["argmax"]["nombre_correcto"] - r["suavizado"]["argmax"]["nombre_correcto"] for r in res.values()]
        m["delta_nombre_por_banco"] = [round(x, 3) for x in d]
        med[v] = m
        print(v, json.dumps(m), flush=True)
    return med


if __name__ == "__main__":
    main()
