"""Tanda 7: ruido de la medida. Las detecciones de un mismo modelo en dos máquinas difieren en nada (IoU mediana
0,999, confianzas ±0,0006) y el HOTA de v3 cambia ~0,02: el tracker amplifica perturbaciones mínimas. Para saber
qué diferencias entre detectores son reales, se repite la medida con perturbaciones de ese tamaño (confianza
± N(0, σc), coordenadas ± N(0, σp) px) y varias semillas. Mismas cajas, así que se reutilizan los embeddings.

    python scripts/gpu/tanda7_ruido.py --modelo D1 --clip prueba1 --umbral outputs/vast/tanda4/tanda4_umbral_sim.json \
        --semillas 0 1 2 --out outputs/tanda7/ruido

No forma parte de la regla de elección: solo dice si la decisión es robusta.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tracking_lab.eval_detectores import CLIPS, medir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--umbral", default="none")
    ap.add_argument("--dets", default="outputs/tanda7/dets")
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sigma-conf", type=float, default=0.002)
    ap.add_argument("--sigma-px", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw = np.load(Path(a.dets) / f"{a.modelo}_{a.clip}.npy")
    src = Path(CLIPS[a.clip]["src"])
    cache = src / f"emb30_{a.modelo}_{a.clip}_t7.npy"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    umbral = None if a.umbral == "none" else a.umbral
    for s in a.semillas:
        rng = np.random.default_rng(s)
        d = raw.copy()
        d[:, 1:5] += rng.normal(0, a.sigma_px, (len(d), 4))
        d[:, 5] = np.clip(d[:, 5] + rng.normal(0, a.sigma_conf, len(d)), 0, 1)
        tag = f"{a.modelo}r{s}_{a.clip}"
        shutil.copy(cache, src / f"emb30_{tag}_t7.npy")          # mismas cajas: mismos embeddings
        m = medir(a.clip, d, umbral, tag)
        r = {"modelo": a.modelo, "clip": a.clip, "semilla": s, "medida": m}
        (out / f"{tag}.json").write_text(json.dumps(r, indent=1))
        print(f"{tag} HOTA {m['HOTA']:.3f} @0,5 {m['HOTA@0.5']:.3f} IDF1 {m['IDF1']:.3f} "
              f"cambios/j {m['cambios_id_por_jugador']:.2f}", flush=True)


if __name__ == "__main__":
    main()
