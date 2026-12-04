"""RF-DETR afinado con la simulación estilo Veo (tanda 3) frente al de COCO, en el clip real (etiquetado solo para medir).

    python -m tracking_lab.eval_veo

Mismo sistema para los dos (`eval_mejoras.best_pipeline_v3`): filtro de banda, re-ID en el tracker con umbral por
EER sin etiquetas, equipo de cajas aisladas y unión de pistas. Las confianzas del detector nuevo se igualan por
cuantiles a las de COCO-YOLO, como las del de COCO, para usar los mismos umbrales sin mirar el GT.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .eval_mejoras import best_pipeline_v3, prepare_real
from .eval_real import det_quality, image_cmc, load_real, track_quality
from .eval_real30 import to10


def main(src="outputs/real/prueba1-corte", real="outputs/real/prueba1-80s",
         lines_p="outputs/real/prueba1-corte-equipos/lines.json", reid="outputs/real/octubre/reid/clean.pt",
         dets=("rfdetr", "rfdetrveo"), out="docs/tracking/real_prueba1_veo.json"):
    from .eval_real_octubre import band_filter
    src = Path(src)
    c10 = load_real(Path(real))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lines = json.loads(Path(lines_p).read_text())
    res = {}
    for dn in dets:
        raw = np.load(src / f"dets30_{dn}.npy")[:, :9]
        for name, dd in (("sin filtro", raw), ("banda", band_filter(raw, lines))):
            d10 = dd[dd[:, 0] % 3 == 0].copy()
            d10[:, 0] //= 3
            q = det_quality(c10, d10)
            res[f"{dn} | detección | {name}"] = q
            print(f"{dn:10s} detección {name:10s} recall {q['recall']:.3f} (solos {q['recall_solos']:.3f}, "
                  f"agrupados {q['recall_agrupados']:.3f}) precisión≈ {q['precision_aprox']:.3f} "
                  f"dets/frame {q['dets_por_frame']:.1f}", flush=True)
        d, Ec, Hh, thr = prepare_real(src, dn, lines, reid)
        r = track_quality(c10, to10(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs)))
        res[f"{dn} | tracking v3"] = r
        print(f"{dn:10s} tracking v3  HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} "
              f"IDF1 {r['IDF1']:.3f} ids/j {r['ids_por_jugador']:.2f}", flush=True)
    Path(out).write_text(json.dumps(res, indent=1))



def align_scores(raw, ref_raw, ref_final, t_new, t_ref):
    """Confianzas del detector nuevo en la escala del de referencia, sin etiquetas reales: lineal a trozos que lleva su
    umbral de mejor F1 en la validación sintética (t_new) al de la referencia (t_ref), y después la misma función de
    cuantiles que llevó las confianzas brutas de la referencia (ref_raw) a las finales (ref_final)."""
    s = raw[:, 5]
    m = np.where(s <= t_new, s * t_ref / t_new, t_ref + (s - t_new) * (1 - t_ref) / (1 - t_new))
    qr, qf = np.sort(ref_raw[:, 5]), np.sort(ref_final[:, 5])
    o = raw.copy()
    o[:, 5] = np.interp(m, qr, qf)
    return o


def main_alineado(src="outputs/real/prueba1-corte", umbral="outputs/tanda3/umbral_sim.json", dn="rfdetrveo",
                  out="docs/tracking/real_prueba1_veo_alineado.json"):
    src = Path(src)
    u = json.loads(Path(umbral).read_text())
    d = align_scores(np.load(src / f"dets30_{dn}_bruto.npy"), np.load(src / "dets30_rfdetr_bruto.npy"),
                     np.load(src / "dets30_rfdetr.npy"), u["veo"]["mejor"][0], u["coco"]["mejor"][0])
    np.save(src / f"dets30_{dn}al.npy", d)
    main(dets=(f"{dn}al",), out=out)


if __name__ == "__main__":
    import sys
    if "--alineado" in sys.argv:          # --alineado [dets umbral.json salida.json]
        args = sys.argv[sys.argv.index("--alineado") + 1:]
        main_alineado(**dict(zip(("dn", "umbral", "out"), args))) if args else main_alineado()
    else:
        main()
