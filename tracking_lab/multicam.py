"""Laboratorio de dos cámaras (sin render): ¿cuánto ayuda una segunda cámara y dónde ponerla?

Para cada secuencia del laboratorio (cámara A = la del móvil en la grada, en el medio campo) se
simula una cámara B en otra posición con su propio operador, sus cajas y su detector ruidoso.
El tracker de campo recibe las detecciones de ambas cámaras y mantiene un único conjunto de
jugadores en metros.

Métricas:
  - en la imagen de la cámara A (comparables con el resto del laboratorio),
  - en el campo (vista cenital): HOTA / IDF1 / IDs por jugador sobre los jugadores visibles en
    alguna cámara. Es lo que importa para el análisis: la identidad del jugador en el partido.

    python -m tracking_lab.multicam outputs/lab_v1/seqs/partido_s0 ... --out outputs/multicam/resultados.json
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rucksim.boxsim.noise import noise_from_dict, simulate_detections
from rucksim.boxsim.render import BoxGT, render_boxes
from rucksim.camera.model import CameraTrack
from rucksim.camera.operator import OperatorConfig, simulate_operator
from rucksim.pipeline import load_sequence

from .eval.metrics import trackeval_bev, trackeval_metrics
from .run import perturb_camera
from .trackers.pitch_tracker import PitchTracker

POSITIONS = {
    # nombre: cambios sobre OperatorConfig
    "B_lateral_opuesta": dict(side="lateral_opuesta", height_m=(3.0, 8.0)),
    "B_fondo": dict(side="fondo", height_m=(5.0, 10.0), setback=(3.0, 10.0), hfov_deg=(8.0, 60.0)),
    "B_misma_banda_22m": dict(side="lateral", cam_x=(18.0, 26.0), height_m=(3.0, 8.0)),
    # sin punto elevado al otro lado / detrás de los palos: trípode o mástil telescópico
    "B_opuesta_tripode": dict(side="lateral_opuesta", height_m=(1.8, 2.5), setback=(2.0, 5.0)),
    "B_opuesta_mastil": dict(side="lateral_opuesta", height_m=(5.0, 7.0), setback=(2.0, 5.0)),
    "B_fondo_tripode": dict(side="fondo", height_m=(1.8, 2.5), setback=(3.0, 8.0), hfov_deg=(8.0, 60.0)),
    "B_fondo_mastil": dict(side="fondo", height_m=(5.0, 7.0), setback=(3.0, 8.0), hfov_deg=(8.0, 60.0)),
}
BASE_POSITIONS = ["B_lateral_opuesta", "B_fondo", "B_misma_banda_22m"]


def second_camera(seq_dir: Path, sim, name: str, seed: int):
    """Simula (o carga) la cámara B, sus cajas y sus detecciones."""
    d = seq_dir / f"cam_{name}"
    if (d / "dets_default.npy").exists():
        return CameraTrack.load(d / "camera.npz"), BoxGT.load(d / "boxes.npz"), np.load(d / "dets_default.npy")
    d.mkdir(exist_ok=True)
    scn = json.loads((seq_dir / "scenario.json").read_text())["scenario"]
    base = {**scn.get("camera", {})}
    base.pop("cam_x", None)
    cfg = OperatorConfig(**{**{k: tuple(v) if isinstance(v, list) else v for k, v in base.items()
                               if k in OperatorConfig.__dataclass_fields__}, **POSITIONS[name], "seed": seed + 500})
    cam = simulate_operator(sim, cfg)
    gt = render_boxes(sim, cam, scale=scn.get("raster_scale", 0.5))
    nd = scn.get("detectors", {"default": {"level": 1.0}}).get("default", {"level": 1.0})
    dets = simulate_detections(sim, cam, gt, noise_from_dict({**nd, "seed": seed + 2000}))
    cam.save(d / "camera.npz")
    gt.save(d / "boxes.npz")
    np.save(d / "dets_default.npy", dets)
    return cam, gt, dets


def _ctx(cam: CameraTrack, f: int):
    return {"size": (cam.width, cam.height), "H_ground": cam.ground_homography(f), "P": cam.P(f),
            "cam_xy": cam.C(f)[:2], "cam_h": float(cam.C(f)[2]), "H_prev2cur": cam.image_to_image(f - 1, f) if f > 0 else None}


def run_multi(tracker, views, T):
    """views: [(dets, cam_est)]; devuelve el tracker ya ejecutado."""
    by = []
    for dets, _ in views:
        b = {}
        for n, d in enumerate(dets):
            b.setdefault(int(d[0]), []).append(n)
        by.append(b)
    for f in range(T):
        vv = []
        for (dets, cam), b in zip(views, by):
            rows = b.get(f, [])
            D = np.asarray(dets, np.float64)[rows].reshape(-1, 9) if rows else np.zeros((0, 9))
            vv.append((D, _ctx(cam, f)))
        tracker.update_multi(f, vv)
    return tracker


def make_tracker(fps, union, multi, calib_sigma_deg=0.25):
    """v3 (covarianza anisótropa) en una o varias cámaras; calib_sigma_deg=None da el v2."""
    return PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0, stitch=union, stitch_max_gap_s=15.0,
                        expected_box_after_s=1.0 if multi else None, calib_sigma_deg=calib_sigma_deg)


def evaluate(seq_dir, positions, seed=0):
    seq_dir = Path(seq_dir)
    sim, camA, gtA, detsA = load_sequence(seq_dir)
    T = sim.n_frames
    players = np.array([a["kind"] == 0 for a in sim.agents])
    presA = gtA.present(0.1, 40.0) & players[None]
    estA = perturb_camera(camA, seed=seed + 7)
    res = {}
    v2 = run_multi(make_tracker(sim.fps, False, False, None), [(detsA["default"], estA)], T)
    res["solo_A_v2|online"] = {"imagen_A": _short(trackeval_metrics(gtA.visible, presA, v2.results(0), T)),
                               "campo_visibles_A": trackeval_bev(sim.pos, presA, v2.ground_tracks(), T)}
    solo = {}
    for union in (False, True):
        tag = "union" if union else "online"
        trk = solo[union] = run_multi(make_tracker(sim.fps, union, False), [(detsA["default"], estA)], T)
        mA = trackeval_metrics(gtA.visible, presA, trk.results(0), T)
        res[f"solo_A|{tag}"] = {"imagen_A": _short(mA), "campo_visibles_A": trackeval_bev(sim.pos, presA, trk.ground_tracks(), T)}
    for name in positions:
        camB, gtB, detsB = second_camera(seq_dir, sim, name, seed)
        presB = gtB.present(0.1, 40.0) & players[None]
        estB = perturb_camera(camB, seed=seed + 11)
        pres_any = presA | presB
        res[f"{name}|cobertura"] = {"visibles_A": float(presA.sum(1).mean()), "visibles_B": float(presB.sum(1).mean()),
                                    "visibles_alguna": float(pres_any.sum(1).mean()),
                                    "vis_media_B": float(gtB.vis[presB].mean())}
        for union in (False, True):
            tag = "union" if union else "online"
            t0 = time.time()
            trk = run_multi(make_tracker(sim.fps, union, True), [(detsA["default"], estA), (detsB, estB)], T)
            mA = trackeval_metrics(gtA.visible, presA, trk.results(0), T)
            res[f"A+{name}|{tag}"] = {"imagen_A": _short(mA),
                                      "campo_visibles_A": trackeval_bev(sim.pos, presA, trk.ground_tracks(), T),
                                      "campo_visibles_alguna": trackeval_bev(sim.pos, pres_any, trk.ground_tracks(), T),
                                      "segundos": round(time.time() - t0, 1)}
            res[f"solo_A|{tag}"][f"campo_visibles_alguna_{name}"] = trackeval_bev(
                sim.pos, pres_any, solo[union].ground_tracks(), T)
    return res


def _short(m):
    return {k: m[k] for k in ("HOTA", "AssA", "DetA", "IDF1", "IDSW")} | {"ids_por_jugador": m["n_tr_ids"] / max(1, m["n_gt_ids"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dirs", nargs="+")
    ap.add_argument("--positions", nargs="*", default=BASE_POSITIONS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(out.read_text()) if out.exists() else {}
    for d in a.seq_dirs:
        if d in allres:
            continue
        t0 = time.time()
        allres[d] = evaluate(d, a.positions)
        out.write_text(json.dumps(allres, indent=1))
        print(f"{d}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
