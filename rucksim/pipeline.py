"""Pipeline de generación de una secuencia (capa A + cámara + cajas + detecciones + exportación).

Uso:
    python -m rucksim.pipeline configs/scenarios/partido.yaml --seed 0 --out outputs/partido_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .boxsim.noise import DetectorNoise, noise_from_dict, simulate_detections
from .boxsim.render import BoxGT, render_boxes
from .camera.model import CameraTrack
from .camera.operator import operator_config_from_dict, simulate_operator
from .export.schema import schema_from_dict
from .export.writers import write_cvat_video, write_mot_det, write_mot_gt, write_seqinfo
from .tactical.sim import SimResult, config_from_dict, run_tactical


def load_scenario(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}


def generate_sequence(scn: dict, seed: int, out_dir: str | Path, preview: bool = False, export: bool = True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tcfg = config_from_dict({**scn.get("tactical", {}), "seed": seed})
    sim = run_tactical(tcfg)
    sim.save(out)
    ocfg = operator_config_from_dict({**scn.get("camera", {}), "seed": seed})
    cam = simulate_operator(sim, ocfg)
    cam.save(out / "camera.npz")
    if scn.get("camera_b"):
        # segunda cámara (p. ej. en la otra banda) con su propio operador: el mismo partido visto desde otro sitio.
        # Semilla aparte: no cambia la cámara A
        ocfg_b = operator_config_from_dict({**scn["camera_b"], "seed": seed + 5003})
        simulate_operator(sim, ocfg_b).save(out / "camera_b.npz")
    gt = render_boxes(sim, cam, scale=scn.get("raster_scale", 0.5))
    gt.save(out / "boxes.npz")
    schema = schema_from_dict(scn.get("labels", {}))
    if export:
        write_mot_gt(out / "gt.txt", sim, gt, schema)
        write_seqinfo(out / "seqinfo.ini", out.name, sim, gt)
        write_cvat_video(out / "cvat_video.xml", sim, gt, schema, task_name=out.name)
    dets = {}
    for name, nd in scn.get("detectors", {"default": {"level": 1.0}}).items():
        d = simulate_detections(sim, cam, gt, noise_from_dict({**nd, "seed": seed + 1000}),
                                min_vis=schema.min_vis, min_area=schema.min_area)
        np.save(out / f"dets_{name}.npy", d)
        if export:
            write_mot_det(out / f"det_{name}.txt", d)
        dets[name] = d
    if preview:
        from .boxsim.preview import render_preview
        render_preview(sim, cam, gt, out / "preview.mp4", dets=dets.get("default"), every=1)
    (out / "scenario.json").write_text(json.dumps({"scenario": scn, "seed": seed}, indent=1, default=str))
    return sim, cam, gt, dets


def load_sequence(out_dir: str | Path):
    out = Path(out_dir)
    sim = SimResult.load(out)
    cam = CameraTrack.load(out / "camera.npz")
    gt = BoxGT.load(out / "boxes.npz")
    dets = {p.stem[5:]: np.load(p) for p in out.glob("dets_*.npy")}
    return sim, cam, gt, dets


def main():
    ap = argparse.ArgumentParser(description="Genera una secuencia sintética (sin render)")
    ap.add_argument("scenario")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    generate_sequence(load_scenario(a.scenario), a.seed, a.out, preview=a.preview)


if __name__ == "__main__":
    main()
