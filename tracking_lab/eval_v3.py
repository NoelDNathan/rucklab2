"""Tracker de campo v3 (covarianza anisótropa) frente a v2 en todas las secuencias del laboratorio.

    python -m tracking_lab.eval_v3 --lab outputs/lab_v1 --out docs/lab_v1/v3.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .experiments import SCENARIOS, aggregate, cached_eval

MAIN = ["pitch-v2", "pitch-v3", "pitch-v3+union", "pitch-v2@cam-gt", "pitch-v3@cam-gt",
        "pitch-v2@det-gt,cam-gt", "pitch-v3@det-gt,cam-gt"]
HEIGHT = ["pitch-v2", "pitch-v3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default="outputs/lab_v1")
    ap.add_argument("--out", default="docs/lab_v1/v3.json")
    a = ap.parse_args()
    seqs = Path(a.lab) / "seqs"
    t0 = time.time()
    res = {"escenarios": {}, "altura": {}}
    for scn in SCENARIOS:
        rows = {}
        for sd in sorted(seqs.glob(f"{scn}_s*")):
            seed = int(sd.name.rsplit("_s", 1)[1])
            rows[str(sd)] = cached_eval(sd, "metrics_v3", variants=MAIN, seed=seed)
            print(f"[{time.time() - t0:5.0f}s] {sd.name}", flush=True)
        res["escenarios"][scn] = aggregate(rows)
    allrows = {}
    for scn in SCENARIOS:
        for sd in sorted(seqs.glob(f"{scn}_s*")):
            allrows[str(sd)] = json.loads((sd / "metrics_v3.json").read_text())
    res["media"] = aggregate(allrows)
    for h in ("3", "5", "8", "12"):
        rows = {}
        for sd in sorted(seqs.glob(f"altura{h}_s*")):
            seed = int(sd.name.rsplit("_s", 1)[1])
            rows[str(sd)] = cached_eval(sd, "metrics_v3_altura", variants=HEIGHT, seed=seed)
        res["altura"][h] = aggregate(rows)
        print(f"[{time.time() - t0:5.0f}s] altura {h}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    m = res["media"]
    for v in MAIN:
        r = m[v]
        print(f"{v:28s} HOTA {r['HOTA']:.3f} IDF1 {r['IDF1']:.3f} IDs/j {r['ids_por_jugador']:.1f} "
              f"ruck {r.get('ev_ruck', float('nan')):.2f} fuera2-4s {r.get('gap_out_of_frame_2-4s', float('nan')):.2f}")


if __name__ == "__main__":
    main()
