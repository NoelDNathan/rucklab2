"""Comparar detectores en los dos partidos reales etiquetados con el mismo sistema (v3) y elegir la receta.

    python -m tracking_lab.eval_detectores --pares pares.json --out docs/tracking/tanda7_detectores.json

**Regla (fijada antes de ver ningún resultado):** un modelo solo se mide en un partido con el que no se ha entrenado
ni ajustado nada (D3–D5 entrenan con prueba1 y se miden en Gòtics; R3–R5, al revés; D0–D2 no han visto ningún
partido real y se miden en los dos). La nota de cada receta es la media de HOTA@0,5 en los dos partidos (receta 3 =
D3 en Gòtics + R3 en prueba1, etc.). Gana la mejor; si otra está a menos de 0,01, desempata la media de IDF1 y después
la de cambios de id por jugador (menos es mejor).

`pares.json`: lista de {"receta", "modelo", "clip", "dets" (bruto .npy), "umbral" (json de `umbral_sim`) o null}.

Por clip: detecciones con confianzas llevadas a la escala del sistema (`eval_veo.align_scores`, con la función de
cuantiles de prueba1, que no usa etiquetas), filtro de banda, equipo por color, re-ID `clean`, `best_pipeline_v3`, y
medida en los frames etiquetados (prueba1 1 de cada 3, Gòtics 1 de cada 10). En Gòtics las cajas interpoladas de CVAT
son zonas que no puntúan: se quitan las del tracker que caen encima.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .eval_real import image_cmc, load_real, track_quality
from .eval_real30 import to10
from .eval_veo import align_scores
from .trackers.kalman import iou_matrix

CLIPS = {
    "prueba1": {"src": "outputs/real/prueba1-corte", "real": "outputs/real/prueba1-80s", "paso": 3,
                "lines": "outputs/real/prueba1-corte-equipos/lines.json", "start": 2400, "ignorar": None},
    "gotics": {"src": "outputs/real/gotics-corte", "real": "outputs/real/gotics", "paso": 10,
               "lines": "outputs/real/gotics-corte/banda.json", "start": 0,
               "ignorar": "outputs/real/gotics/gt/ignorar.txt"},
}
REF = "outputs/real/prueba1-corte"          # función de cuantiles bruto → escala del sistema (sin etiquetas)
REID = "outputs/real/octubre/reid/clean.pt"


def filtro_banda(d, lines, start=0, margin_h=0.5):
    if not lines:
        return d.copy()
    keys = np.array(sorted(map(int, lines)))
    s = np.zeros(len(d))
    for n, r in enumerate(d):
        k = keys[np.argmin(np.abs(keys - (start + int(r[0]))))]
        a, b, c = lines[str(k)]["line"]
        s[n] = a * (r[1] + r[3]) / 2 + b * r[4] + c
    inside = np.sign(np.median(s))
    return d[inside * s >= -margin_h * (d[:, 4] - d[:, 2])].copy()


def alinear(raw, umbral):
    """Confianzas en la escala del sistema: umbral de mejor F1 del modelo (en la validación de SU partido de
    entrenamiento o en la sintética) llevado al del RF-DETR de COCO, y la función de cuantiles de prueba1."""
    ref_raw, ref_fin = np.load(Path(REF) / "dets30_rfdetr_bruto.npy"), np.load(Path(REF) / "dets30_rfdetr.npy")
    if umbral is None:
        t_new = t_ref = 0.5
    else:
        u = json.loads(Path(umbral).read_text())
        t_new, t_ref = u["veo"]["mejor"][0], u["coco"]["mejor"][0]
    return align_scores(raw[:, :9], ref_raw, ref_fin, t_new, t_ref)


def dedup_clases(d, iou=0.9):
    """Un detector de varias clases (jugador, árbitro) da a veces la misma caja una vez por clase (en RF-DETR, la
    misma consulta con dos clases). Al juntarlas como «persona» quedan duplicados que rompen la asociación: entre
    cajas casi idénticas de clases distintas se queda la de más confianza. Con una sola clase no cambia nada."""
    keep = np.ones(len(d), bool)
    if len(d) < 2 or len(np.unique(d[:, 7])) < 2:
        return keep
    for f in np.unique(d[:, 0]):
        r = np.nonzero(d[:, 0] == f)[0]
        if len(r) < 2:
            continue
        r = r[np.argsort(-d[r, 5], kind="stable")]
        M = iou_matrix(d[r, 1:5], d[r, 1:5])
        for a in range(len(r)):
            if keep[r[a]]:
                b = np.nonzero((M[a, a + 1:] > iou) & (d[r[a + 1:], 7] != d[r[a], 7]))[0] + a + 1
                keep[r[b]] = False
    return keep


def preparar(src, d, lines, start, cache):
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_render import crops_for
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    d = filtro_banda(d, lines, start)
    X = crops_for(src / "frames30", d)
    if cache and Path(cache).exists() and len(np.load(cache)) == len(d):
        E = np.load(cache)
    else:
        from .reid_rucklab import RucklabReID
        E = RucklabReID(REID, device=os.environ.get("RUCKSIM_TORCH_DEVICE", "cpu")).embed(X)
        if cache:
            np.save(cache, E)
    k = dedup_clases(d)                     # la caché sigue alineada con todas las cajas filtradas
    d, X, E = d[k], X[k], E[k]
    d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    return d, Ec, hist_embed(X), thr


def quitar_ignoradas(o, c, ignorar_txt):
    """Quita las cajas del tracker que caen sobre una zona que no puntúa (más solape con ella que con el GT)."""
    if not ignorar_txt or not Path(ignorar_txt).exists() or Path(ignorar_txt).stat().st_size == 0:
        return o
    ig = np.loadtxt(ignorar_txt, delimiter=",", ndmin=2)
    keep = np.ones(len(o), bool)
    for f in np.unique(o[:, 0]).astype(int):
        zi = ig[ig[:, 0] == f + 1]
        if not len(zi):
            continue
        rows = np.nonzero(o[:, 0] == f)[0]
        B = o[rows, 2:6]
        Z = np.c_[zi[:, 2], zi[:, 3], zi[:, 2] + zi[:, 4], zi[:, 3] + zi[:, 5]]
        iz = iou_matrix(B, Z).max(1)
        g = c["visible"][f][c["present"][f]]
        ig_gt = iou_matrix(B, g).max(1) if len(g) else np.zeros(len(B))
        keep[rows[(iz >= 0.3) & (iz > ig_gt)]] = False
    return o[keep]


def medir(clip, raw, umbral, tag):
    from .eval_mejoras import best_pipeline_v3
    from .hota_por_iou import hota_curves
    C = CLIPS[clip]
    src = Path(C["src"])
    c = load_real(Path(C["real"]))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lp = Path(C["lines"])
    lines = json.loads(lp.read_text()) if lp.exists() else {}
    d = alinear(raw, umbral)
    d, Ec, Hh, thr = preparar(src, d, lines, C["start"], src / f"emb30_{tag}_t7.npy")
    o = to10(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), C["paso"])
    o = o[o[:, 0] < c["T"]]
    o = quitar_ignoradas(o, c, C["ignorar"])
    r = track_quality(c, o)
    h = hota_curves(c, o)
    r.update({"HOTA@0.5": h["HOTA"][9], "HOTA@0.75": h["HOTA"][14], "DetA@0.5": h["DetA"][9],
              "AssA@0.5": h["AssA"][9], "n_dets": int(len(d)), "banda": bool(lines)})
    return r


def elegir(res):
    """Regla fijada de antemano (ver el docstring)."""
    rec = {}
    for r in res:
        rec.setdefault(r["receta"], []).append(r)
    notas = {}
    for k, v in rec.items():
        if len({x["clip"] for x in v}) < 2:
            continue
        notas[k] = {m: float(np.mean([x["medida"][m] for x in v]))
                    for m in ("HOTA@0.5", "IDF1", "cambios_id_por_jugador", "HOTA")}
    mejor = max(notas, key=lambda k: notas[k]["HOTA@0.5"])
    cerca = [k for k in notas if notas[mejor]["HOTA@0.5"] - notas[k]["HOTA@0.5"] < 0.01]
    ganador = sorted(cerca, key=lambda k: (-round(notas[k]["IDF1"], 3), notas[k]["cambios_id_por_jugador"]))[0]
    return ganador, notas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pares", default=None, help="json con la lista de pares a medir")
    ap.add_argument("--juntar", default=None, help="carpeta con los *.res.json de cada par: aplicar la regla")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.juntar:
        res = [r for f in sorted(Path(a.juntar).glob("*.res.json")) for r in json.loads(f.read_text())["resultados"]]
        ganador, notas = elegir(res)
        print("notas por receta:", json.dumps(notas, indent=1))
        print("GANADOR", ganador)
        Path(a.out).write_text(json.dumps({"resultados": res, "notas": notas, "ganador": ganador}, indent=1))
        return
    pares = json.loads(Path(a.pares).read_text())
    res = []
    for p in pares:
        raw = np.load(p["dets"])
        m = medir(p["clip"], raw, p.get("umbral"), f"{p['modelo']}_{p['clip']}")
        res.append({**p, "medida": m})
        print(f"{p['receta']:4s} {p['modelo']:4s} {p['clip']:8s} HOTA {m['HOTA']:.3f} @0,5 {m['HOTA@0.5']:.3f} "
              f"IDF1 {m['IDF1']:.3f} cambios/j {m['cambios_id_por_jugador']:.2f} DetA {m['DetA']:.3f} "
              f"AssA {m['AssA']:.3f}", flush=True)
        Path(a.out).write_text(json.dumps({"resultados": res}, indent=1))
    if len({r["clip"] for r in res}) < 2:
        return
    ganador, notas = elegir(res)
    print("notas por receta:", json.dumps(notas, indent=1))
    print("GANADOR", ganador)
    Path(a.out).write_text(json.dumps({"resultados": res, "notas": notas, "ganador": ganador}, indent=1))


if __name__ == "__main__":
    main()
