"""Fase 5 del plan de identidad: preguntar solo lo dudoso (aprendizaje activo), medido en el laboratorio.

Pregunta: «¿qué dorsal lleva este tramo?» (en la práctica, un subagente mira los mejores recortes del tramo). Un
**oráculo que contesta** hace de subagente: si el dueño del tramo es legible en alguna de sus cajas, contesta su
número con un `--error` de probabilidad de equivocarse (número al azar); si no, «no se ve» (no aporta nada). Una
respuesta entra como una lectura más del tramo con η = 1 − error, sin tope de lecturas.

Estrategias para elegir las preguntas (por rondas de `--por-ronda`, rehaciendo la inferencia entre rondas):
- `incertidumbre`: (1 − P de la etiqueta más probable) × duración del tramo: cuánto tiempo de jugador está en duda;
- `largos`: los tramos más largos sin nombre seguro (P < 0,95);
- `azar`: tramos al azar (de los que no son «otra persona» con seguridad).

Bancos: los 3 partidos de 10 min del laboratorio con el lector de errores repetidos (`RUCK_LECTOR_LAB=pegajoso`);
la configuración es la de `outputs/ident/fase1/ajuste.json` (ajustada en s7100 A) y el modelo de lectura se ajusta en
s7100 A; se informa de los otros 5 bancos. Medida: nombre correcto y precisión de nombres (fracción del tiempo de
jugador) tras 0, 100, 200 y 400 preguntas, en modo `suavizado`.

    RUCK_LECTOR_LAB=pegajoso python -m tracking_lab.ident_preguntas
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import identidad_prob as ip


def respuestas(b, rng, error):
    """Lo que contestaría el oráculo para cada tramo: número del dueño (con error) o −1 si no se ve."""
    leg = b["legible_dueno"] & (b["dueno"] >= 0)
    num = b["c"]["number_gt"]
    out = np.full(len(b["tr"]), -1)
    for i, t in enumerate(b["tr"]):
        j = b["fd"][t["filas"]]
        j = j[j >= 0]
        j = j[leg[j]]
        if not len(j):
            continue
        n = int(np.bincount(num[b["dueno"][j]].astype(int)).argmax())
        out[i] = n if rng.random() >= error else int(rng.integers(1, ip.NUM + 1))
    return out


def medir_post(b, post):
    lab = post.argmax(1)
    cm = post[np.arange(len(post)), lab]
    lf, cf = ip.por_filas(b, lab, cm)
    return ip.medir(b, lf, cf, probabilidad=False)


def correr(b, modelo, cfg, estrategia, rondas, error, seed=0):
    rng = np.random.default_rng(seed)
    resp = respuestas(b, rng, error)
    A, B, C, n = ip.preparar(b, cfg)
    enl = ip.Enlaces.blandos(A, B, C, n, cfg["tau"], cfg["beta"])
    L0 = ip.pruebas(b, modelo, cfg["n_col"], cfg["lam"])
    dur = np.array([len(t["filas"]) for t in b["tr"]], float)
    preguntado = np.zeros(len(b["tr"]), bool)
    extra = np.zeros_like(L0)
    eta = 1 - error
    res = {}
    hechas = 0
    for objetivo in rondas:
        while hechas < objetivo:
            post, _ = ip.inferir(L0 + extra, b["tr"], enl, "suavizado", cfg["iters"], cfg["amort"])
            pm = post.max(1)
            otra_segura = (post.argmax(1) == ip.OTRO) & (pm >= 0.95)
            libre = ~preguntado & ~otra_segura
            if estrategia == "incertidumbre":
                s = (1 - pm) * dur
            elif estrategia == "largos":
                s = np.where(pm < 0.95, dur, 0.0)
            else:
                s = rng.random(len(dur))
            s = np.where(libre, s, -np.inf)
            k = min(objetivo - hechas, 50)
            elegidos = np.argsort(-s)[:k]
            for i in elegidos:
                preguntado[i] = True
                if resp[i] >= 1:
                    fila = np.zeros(ip.K)
                    ip._sumar_lecturas(fila, np.array([resp[i]]), np.array([eta]), 1.0)
                    extra[i] += fila
            hechas += k
        post, _ = ip.inferir(L0 + extra, b["tr"], enl, "suavizado", cfg["iters"], cfg["amort"])
        res[objetivo] = medir_post(b, post)
        res[objetivo]["contestadas"] = int((resp[preguntado] >= 1).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rondas", type=int, nargs="+", default=[0, 100, 200, 400])
    ap.add_argument("--error", type=float, default=0.03)
    ap.add_argument("--estrategias", nargs="+", default=["incertidumbre", "largos", "azar"])
    ap.add_argument("--out", default="outputs/ident/fase5")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(ip.AJUSTE_LAB.read_text())["cfg"]
    ent = ip.cargar(ip.LARGOS / ip.ENTRENO[0], ip.ENTRENO[1])
    modelo = ip.ModeloLectura().ajustar([ent])
    del ent
    res = {}
    for sd in sorted(ip.LARGOS.glob("partido_s*")):
        for cam in ("A", "B"):
            if (sd.name, cam) == ip.ENTRENO or not (sd / f"ident_{cam}.npz").exists():
                continue
            b = ip.cargar(sd, cam)
            nb = b["nombre"]
            res[nb] = {}
            for e in a.estrategias:
                res[nb][e] = correr(b, modelo, cfg, e, a.rondas, a.error)
                print(nb, e, json.dumps({k: [v["nombre_correcto"], v["precision_nombres"], v["contestadas"]]
                                         for k, v in res[nb][e].items()}), flush=True)
                (out / "lab.json").write_text(json.dumps(res, indent=1))
    media = {e: {str(k): {m: round(float(np.mean([res[nb][e][k][m] for nb in res])), 4)
                          for m in ("nombre_correcto", "precision_nombres", "contestadas")}
                 for k in a.rondas} for e in a.estrategias}
    res["_media"] = media
    (out / "lab.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(media, indent=1))


if __name__ == "__main__":
    main()
