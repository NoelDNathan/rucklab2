"""Fase 2, prueba 0 (`docs/plan_identidad.md`): ¿separan la cabeza, las piernas y la talla a los compañeros de equipo?

Con los 1.601 recortes de 23 jugadores identificados por dorsal en Hospitalet (`outputs/reid_dorsal/datos.npz`):
- **Pares de compañeros**: positivos = mismo jugador con ≥ 30 s de diferencia o de otro vídeo (sin el atajo de «mismo
  tramo, mismo fondo»); negativos = compañeros distintos del mismo equipo.
- **Descriptores**: `clean` (cuerpo entero); cabeza (histograma HSV del 15 % de arriba, columnas centrales); piernas
  (el 30 % de abajo); talla relativa (alto de la caja / mediana de los vecinos a la misma profundidad del mismo
  frame, en `outputs/tanda8/unidas`); y todo junto con una regresión logística validada por jugadores (los jugadores
  de prueba no se ven al entrenar).
- **Tamaño de la cabeza**: ~13 % del alto de la caja; fracción ≥ 15 px por cámara.

Separa dos explicaciones: que la información no esté en los píxeles o que nuestros modelos no la aprovechen.

    python -m tracking_lab.cabeza_talla
    python -m tracking_lab.cabeza_talla generico     # DINOv2 y CLIP sin afinar, cabeza y cuerpo
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DATOS = Path("outputs/reid_dorsal/datos.npz")
UNIDAS = Path("outputs/tanda8/unidas")
CLEAN = Path("outputs/real/octubre/reid/clean.pt")
OUT = Path("outputs/ident/prueba0")
CAM_A = {"1era parte", "2da parte A"}


def hist_hsv(X, r0, r1, c0=16, c1=48, bins=(8, 3, 3)):
    """Histograma HSV normalizado (raíz cuadrada: el coseno es la afinidad de Bhattacharyya) de una franja."""
    H = []
    for x in X:
        hsv = cv2.cvtColor(np.ascontiguousarray(x[r0:r1, c0:c1]), cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
        H.append(np.sqrt(h / max(h.sum(), 1)))
    return np.array(H, np.float32)


GENERICOS = {"dinov2": "vit_base_patch14_dinov2.lvd142m", "clip": "vit_base_patch16_clip_224.openai"}


def generico(X, nombre, r0, r1, c0, c1, lote=64):
    """Embedding de un modelo preentrenado sin afinar (caché de HF) de una zona del recorte, ampliada a 224 px."""
    import timm
    import torch
    kw = {"img_size": 224} if nombre == "dinov2" else {}
    m = timm.create_model(GENERICOS[nombre], pretrained=True, num_classes=0, **kw).eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    mu, sd = np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)
    E = []
    with torch.inference_mode():
        for i in range(0, len(X), lote):
            b = [cv2.resize(np.ascontiguousarray(x[r0:r1, c0:c1, ::-1]), (224, 224), interpolation=cv2.INTER_CUBIC)
                 for x in X[i:i + lote]]
            t = torch.from_numpy(((np.stack(b).astype(np.float32) / 255 - mu) / sd).transpose(0, 3, 1, 2))
            E.append(m(t).numpy())
    E = np.concatenate(E).astype(np.float32)
    E -= E.mean(0)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def cmd_generico():
    """¿Separa la cabeza con un modelo genérico (DINOv2, CLIP) en vez de un histograma de color?"""
    z = dict(np.load(DATOS))
    X = z["crops"]
    I, J, y = pares(z)
    camA = np.isin(z["videos"][z["video"]], list(CAM_A))
    res = {}
    zonas = {"cabeza": (0, 24, 12, 52), "cuerpo": (0, 128, 0, 64)}
    for nombre in GENERICOS:
        for zona, (r0, r1, c0, c1) in zonas.items():
            cache = OUT / f"{nombre}_{zona}.npy"
            if not cache.exists():
                np.save(cache, generico(X, nombre, r0, r1, c0, c1))
            E = np.load(cache)
            s = np.sum(E[I] * E[J], 1)
            k = f"{nombre}_{zona}"
            res[k] = auc(s, y)
            for cam, m in (("A", camA[I] & camA[J]), ("B", ~camA[I] & ~camA[J])):
                res[f"{k}_cam{cam}"] = auc(s[m], y[m])
            print(k, res[k], flush=True)
    r = json.loads((OUT / "resultado.json").read_text())
    r["auc_generico"] = res
    (OUT / "resultado.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(res, indent=1))


def talla_relativa(z):
    """Alto de la caja / mediana del alto de los demás a la misma profundidad (pies a < 8 % del alto) en ese frame."""
    T = np.full(len(z["alto"]), np.nan)
    cache = {}
    for i, (v, f, h) in enumerate(zip(z["video"], z["frame"], z["alto"])):
        nombre = str(z["videos"][v])
        if nombre not in cache:
            C = np.load(UNIDAS / f"{nombre}.npz")["cajas"]
            cache[nombre] = (C, np.argsort(C[:, 0], kind="stable"))
        C, o = cache[nombre]
        r = o[np.searchsorted(C[o, 0], f):np.searchsorted(C[o, 0], f, "right")]
        if not len(r):
            continue
        alto = C[r, 5] - C[r, 3]
        yo = np.argmin(np.abs(alto - h))
        if abs(alto[yo] - h) > 1.0:
            continue
        vec = np.abs(C[r, 5] - C[r[yo], 5]) < 0.08 * h
        vec[yo] = False
        if vec.sum() >= 2:
            T[i] = h / np.median(alto[vec])
    return T


def pares(z, min_dt=30.0):
    ident, eq, vid, t = z["ident"], z["equipo"], z["video"], z["t"]
    I, J = np.triu_indices(len(ident), 1)
    mismo_eq = eq[I] == eq[J]
    lejos = (vid[I] != vid[J]) | (np.abs(t[I] - t[J]) >= min_dt)
    pos = mismo_eq & (ident[I] == ident[J]) & lejos
    neg = mismo_eq & (ident[I] != ident[J])
    k = pos | neg
    return I[k], J[k], pos[k]


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return round(float(roc_auc_score(y[ok], s[ok])), 3), int(ok.sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(DATOS))
    X = z["crops"]
    cache = OUT / "clean.npy"
    if not cache.exists():
        from .reid_rucklab import RucklabReID
        f = RucklabReID(CLEAN, device="cpu").embed
        np.save(cache, np.concatenate([f(X[i:i + 256]) for i in range(0, len(X), 256)]))
    E = np.load(cache).astype(np.float32)
    E -= E.mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    Hc = hist_hsv(X, 0, 19)                  # cabeza (≈ 15 % de arriba)
    Hp = hist_hsv(X, 90, 128, 8, 56)         # piernas: medias, vendas, botas
    T = talla_relativa(z)
    I, J, y = pares(z)
    camA = np.isin(z["videos"][z["video"]], list(CAM_A))
    s = {"clean": np.sum(E[I] * E[J], 1), "cabeza": np.sum(Hc[I] * Hc[J], 1), "piernas": np.sum(Hp[I] * Hp[J], 1),
         "talla": -np.abs(np.log(T[I]) - np.log(T[J]))}
    res = {"recortes": len(X), "jugadores": int(len(np.unique(z["ident"]))), "pares_pos": int(y.sum()),
           "pares_neg": int((~y).sum()), "talla_medida": round(float(np.isfinite(T).mean()), 3), "auc": {}}
    for k, v in s.items():
        res["auc"][k] = auc(v, y)
        for nombre, m in (("A", camA[I] & camA[J]), ("B", ~camA[I] & ~camA[J])):
            res["auc"][f"{k}_cam{nombre}"] = auc(v[m], y[m])
    # todo junto: regresión logística validada por jugadores (5 bloques de jugadores)
    from sklearn.linear_model import LogisticRegression
    F = np.c_[s["clean"], s["cabeza"], s["piernas"], np.nan_to_num(s["talla"], nan=-1.0), np.isfinite(s["talla"])]
    ids = np.unique(z["ident"])
    rng = np.random.default_rng(0)
    bloque = dict(zip(ids, rng.permutation(len(ids)) % 5))
    bI, bJ = np.vectorize(bloque.get)(z["ident"][I]), np.vectorize(bloque.get)(z["ident"][J])
    p_todo, p_clean = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for b in range(5):
        tr, te = (bI != b) & (bJ != b), (bI == b) & (bJ == b)
        if te.sum() < 10 or len(np.unique(y[te])) < 2:
            continue
        p_todo[te] = LogisticRegression(class_weight="balanced", max_iter=1000).fit(F[tr], y[tr]).decision_function(
            F[te])
        p_clean[te] = s["clean"][te]
    res["auc"]["todo_validado_por_jugadores"] = auc(p_todo, y)
    res["auc"]["clean_mismos_pares"] = auc(p_clean, y)
    cab_px = 0.13 * z["alto"]
    res["cabeza_px"] = {c: {"mediana": round(float(np.median(cab_px[m])), 1),
                            "frac_ge_15px": round(float((cab_px[m] >= 15).mean()), 3)}
                        for c, m in (("A", camA), ("B", ~camA))}
    (OUT / "resultado.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    # hoja para mirar: cabezas de 6 jugadores, 10 recortes cada uno (de tiempos distintos)
    filas = []
    for i in ids[:6]:
        k = np.flatnonzero(z["ident"] == i)
        k = k[np.argsort(z["t"][k])][:: max(1, len(k) // 10)][:10]
        fila = np.concatenate([cv2.resize(X[j, :32], (128, 64), interpolation=cv2.INTER_NEAREST) for j in k], 1)
        filas.append(np.pad(fila, ((2, 2), (0, 1280 - fila.shape[1]), (0, 0))))
    cv2.imwrite(str(OUT / "cabezas.jpg"), np.concatenate(filas, 0))


if __name__ == "__main__":
    import sys
    cmd_generico() if sys.argv[1:] == ["generico"] else main()
