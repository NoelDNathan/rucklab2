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
    ap.add_argument("--personas", default="maniqui", choices=["maniqui", "mpfb"])
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(a.seed0)
    plan = []
    for k in range(a.n):
        plan.append({"scn": SCN[k % len(SCN)], "seed": a.seed0 + k, "height": float(rng.uniform(3, 12)),
                     "setback": float(rng.uniform(3, 15))})
    (out).mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    for p in plan:
        name = f"{p['scn']}_s{p['seed']}"
        sd = out / "seqs" / name
        rd = out / "renders" / name
        if (rd / "render_meta.json").exists():
            continue
        if not (sd / "camera.npz").exists():
            scn = load_scenario(f"configs/scenarios/{p['scn']}.yaml")
            scn["tactical"]["duration_s"] = a.seconds
            scn["camera"] = {**scn.get("camera", {}), "height_m": [p["height"], p["height"] + 0.01],
                             "setback": [p["setback"], p["setback"] + 0.01]}
            scn["detectors"] = {}
            generate_sequence(scn, p["seed"], sd, export=False)
        step = max(1, int(round(30 / a.fps_out)))
        render_sequence(sd, rd, start=0, end=None, step=step, width=a.width, height=a.height,
                        samples=a.samples, seed=p["seed"], personas=a.personas)
        print(f"listo {name}", flush=True)


if __name__ == "__main__":
    main()
