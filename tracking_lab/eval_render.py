"""Tracking sobre un clip renderizado con detecciones reales (YOLO) y distintas ayudas.

    python -m tracking_lab.eval_render outputs/render/partido_s0_f840 \
        --dets dets_yolo11s_frames_movil.npy dets_afinado_frames_movil.npy --out docs/lab_v1/tracking_render_v2.json

Para cada fichero de detecciones combina:
  equipo:     "kmeans" (antiguo, guardado en el .npy) | "limpio" (team_classifier, con rechazo)
  apariencia: sin | hist (histogramas HSV) | cnn (re-ID afinado, si se pasa --reid-weights)
  unión offline: sí/no
Además, la referencia "perfectas" (cajas de verdad con equipo verdadero) acota lo que aporta el detector.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rucksim.boxsim.render import BoxGT
from rucksim.camera.model import CameraTrack
from rucksim.tactical.sim import SimResult

from .eval.metrics import event_survival, match_per_frame, trackeval_metrics
from .run import perturb_camera, run_tracker
from .trackers.pitch_tracker import PitchTracker


def crops_for(frames_dir: Path, dets: np.ndarray):
    from .reid import H, W
    files = (sorted(Path(frames_dir).glob("*.png")) or sorted(Path(frames_dir).glob("*.jpg"))
             or sorted(Path(str(frames_dir) + "_jpg").glob("*.jpg")))
    out = np.zeros((len(dets), H, W, 3), np.uint8)
    cur, img = -1, None
    for n, r in enumerate(dets):
        f = int(r[0])
        if f != cur:
            img, cur = cv2.imread(str(files[f])), f
        out[n] = crops_img(img, r[None, 1:5])[0]
    return out


def crops_img(img, boxes):
    """Recortes (H×W de `reid`) de las cajas (x1, y1, x2, y2) de una imagen BGR ya decodificada."""
    from .reid import H, W
    out = np.zeros((len(boxes), H, W, 3), np.uint8)
    for n, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        c = img[max(y1, 0):max(y2, y1 + 2), max(x1, 0):max(x2, x1 + 2)]
        if c.size:
            out[n] = cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA)
    return out


def perfect_dets(gt: BoxGT, present, agents):
    rows = []
    for f in range(present.shape[0]):
        for i in np.nonzero(present[f])[0]:
            rows.append([f, *gt.visible[f, i], 1.0, agents[i]["team"], -1, i])
    return np.array(rows, np.float32).reshape(-1, 9)


def summarize(gt, present, tracks, T, sim):
    m = trackeval_metrics(gt.visible, present, tracks, T)
    M = match_per_frame(gt.visible, present, tracks, T)
    players = {a["id"] for a in sim.agents if a["kind"] == 0}
    ev = event_survival(M, sim.events, sim.fps, players)
    out = {k: m[k] for k in ("HOTA", "AssA", "DetA", "IDF1", "IDSW")}
    out["ids_por_jugador"] = m["n_tr_ids"] / max(1, m["n_gt_ids"])
    out.update({f"superv_{k}": v for k, v in ev.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("--dets", nargs="+", default=["dets_yolo11s_frames_movil.npy"])
    ap.add_argument("--frames", default="frames_movil")
    ap.add_argument("--reid-weights", default=None, help="pesos .pt de reid.CNNEmbedder afinado")
    ap.add_argument("--dorsal-model", default=None, help="pesos .pt del lector de dorsales (tracking_lab.dorsal)")
    ap.add_argument("--dorsal-thr", type=float, default=0.9)
    ap.add_argument("--dorsal-reads", default=None,
                    help="lecturas ya hechas (npy de `tracking_lab.dorsal read`) en vez de leer de nuevo")
    ap.add_argument("--calib", type=float, default=None, help="σ de calibración en grados (tracker v3); sin él, v2")
    ap.add_argument("--solo-mejor", action="store_true",
                    help="solo equipo limpio + mejor apariencia + unión (más rápido)")
    ap.add_argument("--cam", default="simulada", choices=["simulada", "lineas", "real"],
                    help="cámara del tracker: la real con ruido simulado (σ 0,25°), la estimada por las líneas "
                         "del campo (camera_lineas.npz, de tracking_lab.calib_lineas) o la real exacta")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rd = Path(a.render_dir)
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    cam = CameraTrack.load(rd / "camera.npz")
    cam_est = {"simulada": lambda: perturb_camera(cam, seed=7), "real": lambda: cam,
               "lineas": lambda: CameraTrack.load(rd / "camera_lineas.npz")}[a.cam]()
    T = gt.vis.shape[0]
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
    present[:, [x["id"] for x in sim.agents if x["kind"] != 0]] = False
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    emb_cnn = None
    if a.reid_weights:
        from .reid import CNNEmbedder
        emb_cnn = CNNEmbedder.load(a.reid_weights)

    def trk(app, union):
        return PitchTracker(fps=sim.fps, nll_cost=True, lost_std_cap=4.0, app_weight=4.0 if app else 0.0,
                            stitch=union, stitch_max_gap_s=15, stitch_app_min=0.5 if app else 0.0,
                            calib_sigma_deg=a.calib)

    res = {}
    sources = {"perfectas": perfect_dets(gt, present, sim.agents)}
    for name in a.dets:
        sources[Path(name).stem.replace("dets_", "").replace(f"_{a.frames}", "")] = np.load(rd / name)
    for src, dets in sources.items():
        variants = {}
        if src == "perfectas":
            variants["equipo verdadero"] = dets
        else:
            variants["kmeans"] = dets
            d2 = dets.copy()
            d2[:, 6], _ = fit_assign(dets, region_features(rd / a.frames, dets))
            variants["limpio"] = d2
        X = crops_for(rd / a.frames, dets)
        embs = {"sin": None, "hist": hist_embed(X)}
        if emb_cnn is not None:
            embs["cnn"] = emb_cnn.embed(X, use_proj=True)
        if a.dorsal_model and src != "perfectas":
            from .dorsal import read_dets
            P = np.load(rd / a.dorsal_reads) if a.dorsal_reads else \
                read_dets(rd, next(n for n in a.dets if src in n), a.dorsal_model, a.frames)
            ok = (P[:, 1] >= 0.5) & (P[:, 2] >= a.dorsal_thr)
            d3 = variants["limpio"].copy()
            d3[:, 7] = np.where(ok, P[:, 0], -1)
            variants["limpio+dorsal"] = d3
            res[f"{src}|lecturas_dorsal"] = {"fraccion": float(ok.mean())}
        if a.solo_mejor and src != "perfectas":
            variants = {k: v for k, v in variants.items() if k.startswith("limpio")}
            best = "cnn" if "cnn" in embs else "hist"
            embs = {best: embs[best]}
        for tname, D in variants.items():
            for ename, E in embs.items():
                for union in ((True,) if a.solo_mejor else (False, True)):
                    key = f"{src}|equipo {tname}|apariencia {ename}|{'union' if union else 'online'}"
                    tracks = run_tracker(trk(E is not None, union), D, cam_est, T, emb=E)
                    res[key] = summarize(gt, present, tracks, T, sim)
                    keys = [key]
                    if tname.endswith("dorsal"):
                        from .identidad_dorsal import relabel_by_numbers
                        for modo, kw in (("partir", dict(merge=False)), ("unir", dict(split=False)), ("global", {})):
                            k2 = f"{key}|identidad {modo}"
                            res[k2] = summarize(gt, present, relabel_by_numbers(tracks, D, **kw), T, sim)
                            keys.append(k2)
                    for k2 in keys:
                        r = res[k2]
                        print(f"{k2:90s} HOTA {r['HOTA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} "
                              f"IDSW {r['IDSW']:.0f} IDs/jug {r['ids_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
