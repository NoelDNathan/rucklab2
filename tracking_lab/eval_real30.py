"""Tracking del clip real con el vídeo original a 30 fps, medido en los frames etiquetados (1 de cada 3).

    python -m tracking_lab.eval_real30 --out docs/tracking/real_prueba1_30fps.json

El etiquetado (`prueba1-80s`) está a 10 fps: frame k = frame 3k del tramo 2400–3299 de `prueba1-corte.mp4`
(alineación comprobada píxel a píxel). Trackear con todos los frames reduce el movimiento entre frames a
un tercio. No se usa ninguna etiqueta para trackear: solo para medir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .eval_real import drop_non_players, image_cmc, load_real, run_bytetrack, team_quality, track_quality


def to10(out, step=3):
    o = out[np.isclose(out[:, 0] % step, 0)].copy()
    o[:, 0] //= step
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--out", default="docs/tracking/real_prueba1_30fps.json")
    a = ap.parse_args()
    c10 = load_real(Path(a.real))
    frames30 = sorted((Path(a.src) / "frames30").glob("*.jpg"))
    c30 = {"T": len(frames30), "frames": frames30, "fps": 30, "team_gt": None,
           "present": np.zeros((len(frames30), 1), bool), "visible": np.full((len(frames30), 1, 4), np.nan),
           "cls": np.ones(1, int)}
    Hs = image_cmc(frames30)
    res = {}
    for dn in ("coco", "mpfb"):
        p = Path(a.src) / f"dets30_{dn}.npy"
        if not p.exists():
            continue
        d30 = np.load(p)
        # equipo: el clasificador de color se ajusta con las detecciones de los 30 fps (sin etiquetas)
        from .team_classifier import fit_assign, region_features
        d30 = d30.copy()
        d30[:, 6], _ = fit_assign(d30, region_features(Path(a.src) / "frames30", d30))
        for name, kw in (("ByteTrack + CMC", {}), ("+ puerta por equipo", dict(team_gate=True))):
            for buf in (3.0,):                     # fijado a priori (el mismo que a 10 fps)
                out = run_bytetrack(c30, d30, Hs, None, buffer_s=buf, **kw)
                for post, o in (("", out), (" + sin pistas sin equipo", drop_non_players(out, d30))):
                    r = track_quality(c10, to10(o))
                    key = f"{dn} | {name}{post} | memoria {buf:.0f} s"
                    res[key] = r
                    print(f"{key:62s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} "
                          f"IDF1 {r['IDF1']:.3f} ids/j {r['ids_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
