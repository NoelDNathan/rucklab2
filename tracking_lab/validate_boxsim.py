"""Valida el simulador de cajas (siluetas aproximadas) frente al render de Blender (silueta exacta).

    python -m tracking_lab.validate_boxsim outputs/render/partido_s0_f840 outputs/lab_v1/seqs/partido_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rucksim.boxsim.render import BoxGT

from .trackers.kalman import iou_matrix


def compare(render_dir, seq_dir):
    render_dir, seq_dir = Path(render_dir), Path(seq_dir)
    meta = json.loads((render_dir / "render_meta.json").read_text())
    frames = meta["frames"]
    r = BoxGT.load(render_dir / "boxes.npz")
    b = BoxGT.load(seq_dir / "boxes.npz")
    s = r.width / b.width
    pr = r.present(0.1, 40 * s * s)[:, :30]
    pb = b.present(0.1, 40)[frames][:, :30]
    vr, vb = r.vis[:, :30], b.vis[frames][:, :30]
    both = pr & pb
    ious, hr = [], []
    for k, f in enumerate(frames):
        for i in np.nonzero(both[k])[0]:
            ious.append(iou_matrix(r.visible[k, i][None], (b.visible[f, i] * s)[None])[0, 0])
            hr.append((r.amodal[k, i, 3] - r.amodal[k, i, 1]) / max((b.amodal[f, i, 3] - b.amodal[f, i, 1]) * s, 1e-3))
    out = {
        "frames": len(frames),
        "acuerdo_presencia": float((pr == pb).mean()),
        "solo_en_render": int((pr & ~pb).sum()), "solo_en_boxsim": int((~pr & pb).sum()),
        "vis_media_render": float(vr[pr].mean()), "vis_media_boxsim": float(vb[pb].mean()),
        "frac_vis<0.5_render": float((vr[pr] < 0.5).mean()), "frac_vis<0.5_boxsim": float((vb[pb] < 0.5).mean()),
        "corr_vis": float(np.corrcoef(vr[both], vb[both])[0, 1]),
        "iou_caja_visible_mediana": float(np.median(ious)),
        "ratio_altura_completa_mediana": float(np.median(hr)),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("seq_dir")
    a = ap.parse_args()
    res = compare(a.render_dir, a.seq_dir)
    print(json.dumps(res, indent=1))
    (Path(a.render_dir) / "validacion_boxsim.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
