"""¿Con qué frecuencia se puede leer el dorsal con una o dos cámaras? (laboratorio sin render)

Un dorsal es legible en un frame si la cámara ve la espalda del jugador (ángulo < ~70°), el jugador
está visible al menos al 60 % y su caja mide al menos `min_h` píxeles de alto (1080p; con 4K basta
la mitad). Para el tracker importa sobre todo cada cuánto se puede "confirmar" la identidad, así que
también se mide la fracción de ventanas de 5 s, por jugador, con al menos una lectura posible.

    python -m tracking_lab.dorsal_dos_camaras outputs/lab_v1/seqs/partido_s0 ... --out docs/lab_v1/dorsal_dos_camaras.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rucksim.pipeline import load_sequence

from .multicam import second_camera

POS = ["B_opuesta_mastil", "B_lateral_opuesta", "B_fondo", "B_misma_banda_22m", "B_opuesta_tripode"]


def readable(sim, cam, gt, min_h, min_vis=0.6, cos_min=0.3):
    T, N = gt.vis.shape
    C = np.stack([cam.C(f)[:2] for f in range(T)])
    to_p = sim.pos[:, :N, :2] - C[:, None, :]
    to_p /= np.linalg.norm(to_p, axis=2, keepdims=True) + 1e-9
    h = sim.heading[:, :N]
    back = (np.cos(h) * to_p[..., 0] + np.sin(h) * to_p[..., 1]) > cos_min
    bh = gt.visible[..., 3] - gt.visible[..., 1]
    ok = np.isfinite(bh) & (np.nan_to_num(bh) >= min_h) & (gt.vis >= min_vis)
    return back & ok


def windows(R, present, fps, win_s=5.0):
    """Fracción de ventanas (jugador × 5 s, con el jugador presente) con al menos una lectura posible."""
    w = int(win_s * fps)
    T = R.shape[0]
    hit = tot = 0
    for s in range(0, T - w + 1, w):
        pres = present[s:s + w].any(0)
        rd = R[s:s + w].any(0)
        tot += int(pres.sum())
        hit += int((rd & pres).sum())
    return hit / max(tot, 1)


def analyze(seq_dir, positions, heights=(70.0, 35.0)):
    seq_dir = Path(seq_dir)
    sim, camA, gtA, _ = load_sequence(seq_dir)
    players = np.array([a["kind"] == 0 for a in sim.agents])
    N = len(players)
    presA = gtA.present(0.1, 40.0) & players[None]
    out = {}
    for min_h in heights:
        tag = f"min_h={min_h:g}px@1080p"
        RA = readable(sim, camA, gtA, min_h) & players[None]
        res = {"A": {"frames": float(RA[presA].mean()), "ventanas_5s": windows(RA, presA, sim.fps)}}
        for p in positions:
            camB, gtB, _ = second_camera(seq_dir, sim, p, 0)
            presB = gtB.present(0.1, 40.0) & players[None]
            RB = readable(sim, camB, gtB, min_h) & players[None]
            pres = presA | presB
            RAB = RA | RB
            res[p] = {"frames": float(RAB[pres].mean()), "ventanas_5s": windows(RAB, pres, sim.fps),
                      "solo_A_mismas_ventanas": windows(RA, pres, sim.fps)}
        out[tag] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dirs", nargs="+")
    ap.add_argument("--positions", nargs="*", default=POS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allres = {d: analyze(d, a.positions) for d in a.seq_dirs}
    Path(a.out).write_text(json.dumps(allres, indent=1))
    for tag in next(iter(allres.values())):
        print(tag)
        keys = ["A"] + a.positions
        for k in keys:
            fr = np.mean([allres[d][tag][k]["frames"] for d in allres])
            wv = np.mean([allres[d][tag][k]["ventanas_5s"] for d in allres])
            extra = "" if k == "A" else f" (A sola en esas ventanas {np.mean([allres[d][tag][k]['solo_A_mismas_ventanas'] for d in allres]):.2f})"
            print(f"  {k:22s} frames legibles {fr:.2f} | ventanas de 5 s con lectura {wv:.2f}{extra}")


if __name__ == "__main__":
    main()
