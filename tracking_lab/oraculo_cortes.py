"""Techo del «cortar en los contactos y volver a unir» en el clip real (oráculo: el GT solo se usa para medir).

1. Salida del mejor sistema (`best_pipeline_v3`, 30 fps).
2. Corte de cada pista sin etiquetas: tramo nuevo cuando el jugador entra o sale de un contacto (su caja, agrandada un
   10 %, toca la de otro en el mismo frame) o cuando la pista tiene un hueco de más de 0,5 s.
3. Medidas: pureza de los tramos (fracción de sus cajas del jugador mayoritario) y HOTA/IDF1 si cada tramo se une
   perfectamente a su jugador mayoritario (techo de una unión perfecta).

    python -m tracking_lab.oraculo_cortes --dets rfdetr rfdetrveo2al
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .eval.metrics import match_per_frame
from .eval_mejoras import best_pipeline_v3, prepare_real
from .eval_real import image_cmc, load_real, track_quality
from .eval_real30 import to10
from .trackers.kalman import iou_matrix


def contactos(out, crece=0.10):
    """Por fila: True si la caja (agrandada) toca la de otra pista en el mismo frame."""
    c = np.zeros(len(out), bool)
    for f in np.unique(out[:, 0]):
        k = np.nonzero(out[:, 0] == f)[0]
        if len(k) < 2:
            continue
        B = out[k, 2:6].copy()
        w, h = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
        B[:, 0] -= crece / 2 * w
        B[:, 2] += crece / 2 * w
        B[:, 1] -= crece / 2 * h
        B[:, 3] += crece / 2 * h
        o = iou_matrix(B, B)
        np.fill_diagonal(o, 0)
        c[k] = o.max(1) > 0
    return c


def cortar(out, cont, hueco=15):
    """Ids nuevos: un tramo por cada racha de contacto / sin contacto de cada pista, y corte en huecos > `hueco`."""
    nuevo = np.zeros(len(out), int)
    tipo = {}
    nid = 0
    for t in np.unique(out[:, 1]):
        k = np.nonzero(out[:, 1] == t)[0]
        k = k[np.argsort(out[k, 0])]
        prev_f, prev_c = None, None
        for j in k:
            f, cj = out[j, 0], bool(cont[j])
            if prev_f is None or cj != prev_c or f - prev_f > hueco:
                nid += 1
                tipo[nid] = "contacto" if cj else "limpio"
            nuevo[j] = nid
            prev_f, prev_c = f, cj
    o = out.copy()
    o[:, 1] = nuevo
    return o, tipo


def pureza(c10, o10):
    """Por tramo: (cajas emparejadas, cajas del jugador mayoritario, jugador mayoritario)."""
    M = match_per_frame(c10["visible"], c10["present"], o10, c10["T"])
    por = defaultdict(Counter)
    for f in range(M.shape[0]):
        for i in np.nonzero(M[f] >= 0)[0]:
            por[int(M[f, i])][i] += 1
    return {t: (sum(cn.values()), cn.most_common(1)[0][1], cn.most_common(1)[0][0]) for t, cn in por.items()}


def unir_perfecto(o10, pur):
    o = o10.copy()
    for t, (_, _, g) in pur.items():
        o[o10[:, 1] == t, 1] = 100000 + g
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--lines", default="outputs/real/prueba1-corte-equipos/lines.json")
    ap.add_argument("--reid", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--dets", nargs="+", default=["rfdetr"])
    ap.add_argument("--out", default="docs/tracking/real_prueba1_oraculo_cortes.json")
    a = ap.parse_args()
    src = Path(a.src)
    c10 = load_real(Path(a.real))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lines = json.loads(Path(a.lines).read_text())
    res = {}
    for dn in a.dets:
        d, Ec, Hh, thr = prepare_real(src, dn, lines, a.reid)
        out = np.asarray(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), float)[:, :6]
        o10 = to10(out)
        cont = contactos(out)
        cut, tipo = cortar(out, cont)
        c10o = to10(cut)
        p_orig, p_cut = pureza(c10, o10), pureza(c10, c10o)

        def resumen(p, tipos=None):
            r = {}
            for nombre in (("todos", "limpio", "contacto") if tipos else ("todos",)):
                v = [x for t, x in p.items() if nombre == "todos" or tipos.get(t) == nombre]
                n = sum(x[0] for x in v)
                r[nombre] = {"tramos": len(v), "cajas": n, "pureza": round(sum(x[1] for x in v) / max(n, 1), 3)}
            return r

        largos = [np.ptp(cut[cut[:, 1] == t, 0]) / 30 for t in tipo]
        r = {"actual": track_quality(c10, o10),
             "pistas_actuales_unidas_perfecto": track_quality(c10, unir_perfecto(o10, p_orig)),
             "solo_cortar": track_quality(c10, c10o),
             "cortar_y_unir_perfecto": track_quality(c10, unir_perfecto(c10o, p_cut)),
             "pureza_pistas_actuales": resumen(p_orig)["todos"],
             "pureza_tramos": resumen(p_cut, tipo),
             "duracion_tramo_s_mediana": round(float(np.median(largos)), 2),
             "filas_en_contacto": round(float(cont.mean()), 3)}
        res[dn] = r
        print(dn, flush=True)
        for k, v in r.items():
            if isinstance(v, dict) and "HOTA" in v:
                print(f"  {k:34s} HOTA {v['HOTA']:.3f} AssA {v['AssA']:.3f} IDF1 {v['IDF1']:.3f} "
                      f"cambios/j {v['cambios_id_por_jugador']:.1f}", flush=True)
            else:
                print(f"  {k:34s} {v}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
