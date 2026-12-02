"""Laboratorio de tracking: ejecuta variantes de trackers (incluidas las de oráculo) y mide.

Variantes:
  detector:  "default" (ruidoso) | "perfect" (oráculo)
  cámara:    "est" (homografía/movimiento estimados con error) | "gt" (oráculo)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rucksim.camera.model import CameraTrack
from rucksim.tactical.enums import Kind

from .eval.metrics import event_survival, gap_survival, match_per_frame, trackeval_metrics
from .trackers.bytetrack import ByteTrack, Sort
from .trackers.pitch_tracker import PitchTracker


def smooth_noise(rng, T, sigma, corr_frames=30):
    x = rng.normal(0, 1, T + 4 * corr_frames)
    k = np.exp(-0.5 * (np.arange(-2 * corr_frames, 2 * corr_frames + 1) / corr_frames) ** 2)
    y = np.convolve(x, k / np.sqrt((k ** 2).sum()), mode="valid")[:T]
    return y * sigma


def perturb_camera(cam: CameraTrack, sigma_deg=0.25, sigma_zoom=0.015, sigma_pos=0.5, seed=0) -> CameraTrack:
    """Cámara 'estimada': errores suaves de calibración (orientación, zoom y posición)."""
    rng = np.random.default_rng(seed)
    T = cam.n_frames
    s = np.radians(sigma_deg)
    C = np.asarray(cam.center, float) + rng.normal(0, sigma_pos, 3) * [1, 1, 0.3]
    return CameraTrack(center=C, yaw=cam.yaw + smooth_noise(rng, T, s), tilt=cam.tilt + smooth_noise(rng, T, s),
                       roll=cam.roll + smooth_noise(rng, T, s * 0.5),
                       hfov=cam.hfov * (1 + smooth_noise(rng, T, sigma_zoom)), width=cam.width, height=cam.height)


def perturb_camera_lineas(cam: CameraTrack, seed=0, rate_s=1 / 12, dur_s=(0.7, 2.5), jump_deg=1.0, fps=30.0):
    """Cámara como la calibrada por las líneas del campo: deriva suave (como `perturb_camera`) más
    episodios en los que la calibración se va (relocalización fallida): un desvío fijo de orientación y
    zoom durante 0,7–2,5 s, que en el suelo son varios metros. Medido en el clip de validación a 1080p:
    error mediano 0,56 m, con tramos de 4–5 m al perderse."""
    base = perturb_camera(cam, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    T = cam.n_frames
    off = np.zeros((T, 3))
    f = int(rng.exponential(1 / rate_s) * fps)
    while f < T:
        d = int(rng.uniform(*dur_s) * fps)
        off[f:f + d] = rng.normal(0, 1, 3) * [np.radians(jump_deg), np.radians(jump_deg), 0.04]
        f += d + int(rng.exponential(1 / rate_s) * fps)
    return CameraTrack(center=base.center, yaw=base.yaw + off[:, 0], tilt=base.tilt + off[:, 1], roll=base.roll,
                       hfov=base.hfov * (1 + off[:, 2]), width=cam.width, height=cam.height)


VARIANTS = {
    # nombre: (constructor, detector, cámara)
    "sort": (lambda fps: Sort(fps=fps), "default", None),
    "bytetrack": (lambda fps: ByteTrack(fps=fps), "default", None),
    "bytetrack+cmc": (lambda fps: ByteTrack(fps=fps, use_cmc=True), "default", "est"),
    "pitch": (lambda fps: PitchTracker(fps=fps), "default", "est"),
    "pitch-sin-equipo-ni-dorsal": (lambda fps: PitchTracker(fps=fps, use_team=False, use_numbers=False), "default", "est"),
    "pitch-sin-dorsal": (lambda fps: PitchTracker(fps=fps, use_numbers=False), "default", "est"),
    "pitch@cam-gt": (lambda fps: PitchTracker(fps=fps), "default", "gt"),
    "pitch-v2": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0), "default", "est"),
    "pitch-v2@det-gt,cam-gt": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0), "perfect", "gt"),
    "pitch-v2+union": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0, stitch=True,
                                                stitch_max_gap_s=15.0), "default", "est"),
    # v3 = v2 + covarianza anisótropa de la medida (error de calibración/oclusión a lo largo del rayo)
    "pitch-v3": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0, calib_sigma_deg=0.25),
                 "default", "est"),
    "pitch-v3+union": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0, calib_sigma_deg=0.25,
                                                stitch=True, stitch_max_gap_s=15.0), "default", "est"),
    "pitch-v3@cam-gt": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0, calib_sigma_deg=0.25),
                        "default", "gt"),
    "pitch-v2@cam-gt": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0), "default", "gt"),
    "pitch-v3@det-gt,cam-gt": (lambda fps: PitchTracker(fps=fps, nll_cost=True, lost_std_cap=4.0,
                                                        calib_sigma_deg=0.25), "perfect", "gt"),
    "bytetrack@det-gt": (lambda fps: ByteTrack(fps=fps), "perfect", None),
    "bytetrack+cmc@det-gt": (lambda fps: ByteTrack(fps=fps, use_cmc=True), "perfect", "gt"),
    "pitch@det-gt,cam-gt": (lambda fps: PitchTracker(fps=fps), "perfect", "gt"),
}


def run_tracker(tracker, dets, cam_used: CameraTrack | None, T: int, emb: np.ndarray | None = None):
    """`emb` (opcional): embedding de apariencia por fila de `dets` (mismo orden)."""
    by_f = {}
    for n, d in enumerate(dets):
        by_f.setdefault(int(d[0]), []).append(n)
    for f in range(T):
        rows = by_f.get(f, [])
        D = np.asarray(dets, np.float64)[rows].reshape(-1, 9) if rows else np.zeros((0, 9))
        ctx = {"size": (cam_used.width, cam_used.height) if cam_used else None}
        if emb is not None and rows:
            ctx["emb"] = emb[rows]
        if cam_used is not None:
            ctx["H_ground"] = cam_used.ground_homography(f)
            ctx["P"] = cam_used.P(f)
            ctx["cam_xy"] = cam_used.C(f)[:2]
            ctx["cam_h"] = float(cam_used.C(f)[2])
            ctx["H_prev2cur"] = cam_used.image_to_image(f - 1, f) if f > 0 else None
        tracker.update(f, D, ctx)
    return tracker.results()


def evaluate_sequence(seq_dir, variants=None, min_vis=0.1, min_area=40.0, seed=0):
    from rucksim.pipeline import load_sequence
    sim, cam, gt, dets = load_sequence(seq_dir)
    T = sim.n_frames
    players = [a["id"] for a in sim.agents if a["kind"] == Kind.PLAYER]
    present = gt.present(min_vis, min_area)
    present[:, [a["id"] for a in sim.agents if a["kind"] != Kind.PLAYER]] = False
    cam_est = perturb_camera(cam, seed=seed + 7)
    rows = {}
    for name in (variants or VARIANTS):
        make, det_name, cam_mode = VARIANTS[name]
        if det_name not in dets:
            continue
        cam_used = {"est": cam_est, "gt": cam, None: None}[cam_mode]
        t0 = time.time()
        tracks = run_tracker(make(sim.fps), dets[det_name], cam_used, T)
        m = trackeval_metrics(gt.visible, present, tracks, T)
        M = match_per_frame(gt.visible, present, tracks, T)
        m["eventos"] = event_survival(M, sim.events, sim.fps, set(players))
        m["huecos"] = gap_survival(M, present, gt.in_frame, sim.fps, players)
        m["ids_por_jugador"] = m["n_tr_ids"] / max(1, m["n_gt_ids"])
        m["segundos"] = round(time.time() - t0, 1)
        rows[name] = m
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="*")
    a = ap.parse_args()
    res = {str(d): evaluate_sequence(d, a.variants) for d in a.seq_dirs}
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
