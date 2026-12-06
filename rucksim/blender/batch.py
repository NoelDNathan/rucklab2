"""Lote de renders diversos para entrenar detectores (reanudable).

    python -m rucksim.blender.batch --out outputs/det_v1 --n 12 --seconds 60 --fps-out 2

Cada elemento: escenario aleatorio, semilla, altura de cámara, equipaciones/luz aleatorias.
Se renderiza 1 de cada (30 / fps_out) frames para maximizar la diversidad por hora de CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..pipeline import generate_sequence, load_scenario
from .render_seq import render_sequence

SCN = ["partido", "rucks", "mele", "touche_maul", "patadas"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps-out", type=float, default=2)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--personas", default="maniqui", choices=["maniqui", "mpfb", "ia", "bedlam"])
    ap.add_argument("--estilo", default=None, choices=[None, "veo", "veo2"],
                    help="veo: cámara del vídeo real (medio campo, 3,5–6 m de alto, 2,5–6 m tras la banda, plano "
                         "abierto), 720p muy comprimido, césped artificial, campos pequeños")
    ap.add_argument("--worker", default="0/1", help="i/n: este proceso hace los elementos k con k %% n == i")
    ap.add_argument("--camaras", type=int, default=1, choices=[1, 2],
                    help="2: además, una cámara en la otra banda (mismo partido; su render va en <nombre>_B)")
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(a.seed0)
    rng_b = np.random.default_rng(a.seed0 + 99991)     # cámara B: generador aparte (no cambia el plan de la A)
    plan = []
    for k in range(a.n):
        if a.estilo in ("veo", "veo2"):
            plan.append({"scn": SCN[k % len(SCN)], "seed": a.seed0 + k, "height": float(rng.uniform(3.5, 6)),
                         "setback": float(rng.uniform(2.5, 6))})
            if a.camaras == 2:
                plan[-1].update({"height_b": float(rng_b.uniform(3.5, 6)), "setback_b": float(rng_b.uniform(2.5, 6))})
        else:
            plan.append({"scn": SCN[k % len(SCN)], "seed": a.seed0 + k, "height": float(rng.uniform(3, 12)),
                         "setback": float(rng.uniform(3, 15))})
            if a.camaras == 2:
                plan[-1].update({"height_b": float(rng_b.uniform(3, 12)), "setback_b": float(rng_b.uniform(3, 15))})
    wi, wn = (int(v) for v in a.worker.split("/"))
    (out).mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    for k, p in enumerate(plan):
        if k % wn != wi:
            continue
        name = f"{p['scn']}_s{p['seed']}"
        sd = out / "seqs" / name
        rd = out / "renders" / name
        dos = "height_b" in p
        if (rd / "render_meta.json").exists() and (not dos or (out / "renders" / f"{name}_B" / "render_meta.json").exists()):
            continue
        if not (sd / "camera.npz").exists() or (dos and not (sd / "camera_b.npz").exists()):
            scn = load_scenario(f"configs/scenarios/{p['scn']}.yaml")
            scn["tactical"]["duration_s"] = a.seconds
            scn["camera"] = {**scn.get("camera", {}), "height_m": [p["height"], p["height"] + 0.01],
                             "setback": [p["setback"], p["setback"] + 0.01]}
            scn["detectors"] = {}
            if a.estilo in ("veo", "veo2"):
                scn["camera"].update({"side": "lateral", "cam_x": [-3.0, 3.0], "hfov_deg": [35.0, 80.0],
                                      "zoom_style": [1.15, 1.5], "jitter_deg": [0.0, 0.03],
                                      "width": a.width, "height": a.height})
                scn["tactical"]["pitch_small"] = True
                if a.estilo == "veo2":      # cámara del clip real calibrada (sin etiquetas): ~72° y ~10° hacia abajo
                    scn["camera"].update({"hfov_deg": [50.0, 85.0], "zoom_style": [1.3, 1.8],
                                          "tilt_bias_deg": [3.0, 8.0]})
            if dos:                     # la otra banda, a la altura del medio campo como la A
                scn["camera_b"] = {**scn["camera"], "side": "lateral_opuesta",
                                   "height_m": [p["height_b"], p["height_b"] + 0.01],
                                   "setback": [p["setback_b"], p["setback_b"] + 0.01]}
            generate_sequence(scn, p["seed"], sd, export=False)
        step = max(1, int(round(30 / a.fps_out)))
        render_sequence(sd, rd, start=0, end=None, step=step, width=a.width, height=a.height,
                        samples=a.samples, seed=p["seed"], personas=a.personas, estilo=a.estilo, dos_camaras=dos)
        print(f"listo {name}", flush=True)


if __name__ == "__main__":
    main()
