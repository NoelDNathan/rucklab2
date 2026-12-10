"""Estimación sin GT de la calidad de las autoetiquetas de Hospitalet.

Hospitalet no tiene GT. Se compara con los dos partidos etiquetados (prueba1 y Gòtics), pasados por el mismo sistema
(receta 1 + v3 + `clean`), con indicadores que no necesitan GT y se calculan igual en los tres:

- personas por frame, alto de las cajas, fracción de cajas que tocan a otra (los cambios de id ocurren en contactos),
  cortes de pista por persona y minuto;
- **persistencia de la identidad**: si una pista está en un jugador en t, ¿sigue en el mismo en t + Δt?
  - en prueba1 y Gòtics, con el GT (todas las cajas, y solo las cajas aisladas, como las lecturas del dorsal);
  - en Hospitalet, con las lecturas limpias del dorsal de la misma pista (acuerdo entre dos lecturas). El lector se
    equivoca a veces, así que el acuerdo se normaliza por el de Δt corto.

Nada se ajusta aquí: solo se mide.

    python -m tracking_lab.hosp_estimacion real --out outputs/estimacion/real.json
    python -m tracking_lab.hosp_estimacion hosp --out outputs/estimacion/hosp.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BINS = [0.5, 2, 5, 10, 20, 40, 80, 160]
ALTO = {"prueba1": 720, "gotics": 1080}
CAMARA_A = ("1era parte", "2da parte A")


def contactos(o, max_solape=0.2):
    """Por caja: (toca a otra caja del frame, comparte más de `max_solape` de su área con otra)."""
    toca = np.zeros(len(o), bool)
    tapada = np.zeros(len(o), bool)
    orden = np.argsort(o[:, 0], kind="stable")
    f = o[orden, 0]
    cortes = np.flatnonzero(np.diff(f)) + 1
    for g in np.split(orden, cortes):
        if len(g) < 2:
            continue
        B = o[g, 2:6]
        iw = np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0])
        ih = np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        np.fill_diagonal(inter, 0)
        area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
        toca[g] = inter.max(1) > 0
        tapada[g] = inter.max(1) / np.maximum(area, 1) > max_solape
    return toca, tapada


def indicadores(o, fps, alto_img):
    """Indicadores sin GT de una salida del tracker (frame, id, x1, y1, x2, y2) a `fps`."""
    toca, tapada = contactos(o)
    _, n_por_frame = np.unique(o[:, 0], return_counts=True)
    h = o[:, 5] - o[:, 3]
    ids = o[:, 1].astype(int)
    f0, f1 = o[:, 0].min(), o[:, 0].max()
    ini = {t: o[ids == t, 0].min() for t in np.unique(ids)}
    fin = {t: o[ids == t, 0].max() for t in np.unique(ids)}
    margen = fps                                   # pistas que empiezan/acaban en el primer/último segundo no cuentan
    cortes = sum(v > f0 + margen for v in ini.values()) + sum(v < f1 - margen for v in fin.values())
    minutos_persona = len(o) / fps / 60
    return {"personas_por_frame": float(np.median(n_por_frame)), "alto_mediana_px": float(np.median(h)),
            "alto_rel": round(float(np.median(h)) / alto_img, 3), "tocan_a_otra": round(float(toca.mean()), 3),
            "tapadas_>20%": round(float(tapada.mean()), 3),
            "cortes_por_persona_min": round(cortes / 2 / max(minutos_persona, 1e-9), 2),
            "minutos_persona": round(minutos_persona, 1)}


def persistencia(t_s, pista, valor):
    """Acuerdo de `valor` entre pares de observaciones de la misma pista, por Δt (s).

    Cada pista pesa lo mismo (media por pista de su fracción de pares que coinciden): si no, unas pocas pistas largas
    con muchas observaciones deciden todo. Devuelve {bin: (acuerdo, pistas)}."""
    nb = len(BINS) - 1
    suma = np.zeros(nb)
    n = np.zeros(nb)
    for p in np.unique(pista):
        m = np.flatnonzero(pista == p)
        if len(m) < 2:
            continue
        t, v = t_s[m], valor[m]
        if len(m) > 600:                           # submuestreo para no explotar en pares
            k = np.linspace(0, len(m) - 1, 600).astype(int)
            t, v = t[k], v[k]
        dt = np.abs(t[:, None] - t[None, :])
        iu = np.triu_indices(len(t), 1)
        dt, ig = dt[iu], (v[:, None] == v[None, :])[iu]
        b = np.digitize(dt, BINS) - 1
        ok = (b >= 0) & (b < nb)
        cnt = np.bincount(b[ok], minlength=nb)
        hit = np.bincount(b[ok], weights=ig[ok], minlength=nb)
        hay = cnt > 0
        suma[hay] += hit[hay] / cnt[hay]
        n[hay] += 1
    return {f"{BINS[i]}-{BINS[i + 1]}s": (round(float(suma[i] / n[i]), 3) if n[i] else None, int(n[i]))
            for i in range(nb)}


def salida_v3(clip, out_dir):
    """Salida del sistema de la tanda 7 (receta 1 + v3 + clean) en un partido etiquetado, guardada en caché."""
    dst = out_dir / f"{clip}_v3.npy"
    if dst.exists():
        return np.load(dst)
    from .eval_detectores import CLIPS, alinear, dedup_clases, filtro_banda
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import image_cmc
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_reid_dorsal import CACHE, DETS, UMBRAL, embeber
    from .eval_render import crops_for
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    C = CLIPS[clip]
    src = Path(C["src"])
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lp = Path(C["lines"])
    lines = json.loads(lp.read_text()) if lp.exists() else {}
    d = filtro_banda(alinear(np.load(DETS.format(clip=clip)), UMBRAL), lines, C["start"])
    d = d[dedup_clases(d)]
    X = crops_for(src / "frames30", d)
    d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
    Hh = hist_embed(X)
    E = embeber("clean", X, CACHE / f"{clip}_clean.npy")
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    out = np.asarray(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), float)[:, :6]
    np.save(dst, out)
    return out


def cmd_real(a):
    from .eval.metrics import match_per_frame
    from .eval_detectores import CLIPS, quitar_ignoradas
    from .eval_real import load_real
    from .eval_real30 import to10
    out_dir = Path(a.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for clip in a.clips:
        t0 = time.time()
        C = CLIPS[clip]
        c = load_real(Path(C["real"]))
        o = salida_v3(clip, out_dir)
        r = {"indicadores": indicadores(o, 30, ALTO[clip])}
        # con GT, en los frames etiquetados
        o10 = to10(o, C["paso"])
        o10 = quitar_ignoradas(o10[o10[:, 0] < c["T"]], c, C["ignorar"])
        M = match_per_frame(c["visible"], c["present"], o10, c["T"])
        n_gt = int(c["present"].sum())
        n_ok = int((M >= 0).sum())
        r["recall@0.5"] = round(n_ok / n_gt, 3)
        r["precision@0.5"] = round(n_ok / len(o10), 3)
        r["gt_personas_por_frame"] = float(np.median(c["present"].sum(1)))
        # observaciones (t, pista, jugador) de las cajas emparejadas
        f, i = np.nonzero(M >= 0)
        pista = M[f, i]
        t_s = f * C["paso"] / 30.0
        r["persistencia_gt"] = persistencia(t_s, pista, i)
        # solo cajas aisladas (como las lecturas limpias del dorsal)
        _, tapada = contactos(o10)
        key = {(int(fr), int(p)): k for k, (fr, p) in enumerate(o10[:, :2])}
        aisl = np.array([not tapada[key[(int(ff), int(pp))]] for ff, pp in zip(f, pista)])
        r["persistencia_gt_aisladas"] = persistencia(t_s[aisl], pista[aisl], i[aisl])
        # pureza de las pistas (cajas del jugador mayoritario) y cobertura de cada jugador por su mejor pista
        pur = [np.bincount(i[pista == p]).max() for p in np.unique(pista)]
        r["pureza_pistas"] = round(float(np.sum(pur) / len(pista)), 3)
        cob = []
        for j in np.unique(i):
            n_j = int(c["present"][:, j].sum())
            cob.append(np.bincount(pista[i == j]).max() / n_j)
        r["cobertura_mejor_pista_mediana"] = round(float(np.median(cob)), 3)
        r["pistas_por_jugador_mediana"] = float(np.median([len(np.unique(pista[i == j])) for j in np.unique(i)]))
        r["duracion_clip_s"] = round(c["T"] * C["paso"] / 30.0, 1)
        res[clip] = r
        print(clip, json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


def cmd_hosp(a):
    from .hosp_dorsal_unir import PorFrame, limpias
    res = {}
    por_cam: dict = {"A": [], "B": []}
    for k, p in enumerate(sorted(Path(a.pistas).glob("*.npz"))):
        v = p.stem
        t0 = time.time()
        z = np.load(p)
        Cj = z["cajas"].astype(np.float64)
        o = Cj[:, :6]
        cam = "A" if v in CAMARA_A else "B"
        r = {"camara": cam, "indicadores": indicadores(o, 30, 1080)}
        D = np.load(Path(a.dorsales) / f"{v}.npy")
        ok = limpias(Cj, D, PorFrame(Cj))
        Dl = D[ok]
        r["lecturas_limpias"] = int(ok.sum())
        r["persistencia_dorsal"] = persistencia(Dl[:, 1] / 30.0, Dl[:, 0].astype(int), Dl[:, 2].astype(int))
        por_cam[cam].append(np.c_[Dl[:, 1] / 30.0, k * 1_000_000 + Dl[:, 0], Dl[:, 2]])
        res[v] = r
        print(v, json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for cam, L in por_cam.items():
        X = np.concatenate(L)
        res[f"camara_{cam}"] = {"lecturas_limpias": len(X),
                                "persistencia_dorsal": persistencia(X[:, 0], X[:, 1].astype(np.int64),
                                                                    X[:, 2].astype(int))}
        print(cam, json.dumps(res[f"camara_{cam}"]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("real")
    r.add_argument("--clips", nargs="+", default=["prueba1", "gotics"])
    r.add_argument("--out", default="outputs/estimacion/real.json")
    h = sub.add_parser("hosp")
    h.add_argument("--pistas", default="outputs/tanda8/pistas")
    h.add_argument("--dorsales", default="outputs/tanda8/dorsal_v2")
    h.add_argument("--out", default="outputs/estimacion/hosp.json")
    a = ap.parse_args()
    {"real": cmd_real, "hosp": cmd_hosp}[a.cmd](a)


if __name__ == "__main__":
    main()
