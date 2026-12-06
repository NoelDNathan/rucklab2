"""Asociación en los clips sintéticos de la tanda 4 (8 clips de 20 s a 30 fps, dos cámaras), con el mismo detector y
el mismo sistema que en el clip real, para elegir cortes y unión sin mirar el GT real.

    # en la GPU: detecciones, banda, recortes y embeddings
    python -m tracking_lab.sim_asociacion preparar --clip outputs/tanda6/sim/partido_s4600
    python -m tracking_lab.sim_asociacion embeber --crops X.npy --modelo clean.pt --out E.npy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def cargar_modelo(path, device):
    import torch
    ck = torch.load(path, map_location="cpu")
    if isinstance(ck, dict) and "arch" in ck:
        from .train_reid_tramos import ReIDTramos
        return ReIDTramos(path, device)
    from .reid_rucklab import RucklabReID
    return RucklabReID(path, device)


def cmd_preparar(a):
    """dets brutos → banda automática (como en vídeo nuevo) → confianzas en la escala del tracker → recortes."""
    from .banda import detect_lines, filter_dets
    from .eval_real import image_cmc
    from .eval_render import crops_for
    from .tramos_reales import mapa_conf
    rd = Path(a.clip)
    fr = sorted((rd / "frames30").glob("*.jpg"))
    d = np.load(rd / "dets30_rfdetr_bruto.npy")
    Hs = image_cmc(fr)
    lines, grass = detect_lines(fr, d, Hs, 30)
    keep = filter_dets(d, lines, grass)
    d = d[keep].copy()
    d[:, 5] = mapa_conf(d[:, 5])
    np.save(rd / "dets30_final.npy", d)
    np.save(rd / "Hs.npy", np.stack([np.eye(3) if h is None else h for h in Hs]))
    np.save(rd / "crops.npy", crops_for(rd / "frames30", d))
    print(json.dumps({"clip": rd.name, "brutas": int(len(keep)), "tras_banda": int(keep.sum()),
                      "frames_con_banda": len(lines)}), flush=True)


def cmd_crops_real(a):
    """Los mismos recortes que `eval_mejoras.prepare_real` (filtro de banda de octubre), para embeber en la GPU."""
    from .eval_real_octubre import band_filter
    from .eval_render import crops_for
    src = Path(a.src)
    d = band_filter(np.load(src / f"dets30_{a.dets}.npy")[:, :9], json.loads(Path(a.lines).read_text()))
    np.save(a.out, crops_for(src / "frames30", d))
    print(a.out, len(d), flush=True)


def cmd_embeber(a):
    X = np.load(a.crops)
    m = cargar_modelo(a.modelo, a.device)
    E = m.embed(X, bs=256)
    np.save(a.out, E.astype(np.float16))
    print(a.out, E.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preparar")
    p.add_argument("--clip", required=True)
    p = sub.add_parser("embeber")
    p.add_argument("--crops", required=True)
    p.add_argument("--modelo", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("crops_real")
    p.add_argument("--src", required=True)
    p.add_argument("--dets", default="rfdetr")
    p.add_argument("--lines", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"preparar": cmd_preparar, "embeber": cmd_embeber, "crops_real": cmd_crops_real}[a.cmd](a)


if __name__ == "__main__":
    main()
