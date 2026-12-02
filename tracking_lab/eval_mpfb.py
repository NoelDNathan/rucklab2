"""Tracking en los 6 clips a 30 fps con personas MPFB (tanda 2): ¿cuánto aporta el re-ID nuevo?

    python -m tracking_lab.eval_mpfb --clips outputs/tanda2/clips --res outputs/vast/tanda2/resultados_gpu \
        --out docs/tracking/mpfb_clips.json

Por clip: detecciones del detector MPFB (YOLO11m a 1280 px), equipo «limpio», dorsal leído con el lector
MPFB y apariencia (histogramas o re-ID MPFB). Cámara simulada (deriva de calibración σ 0,25°).
Métricas: HOTA, AssA, identidades por jugador y % de cruces bien resueltos (banco de cruces).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from rucksim.boxsim.render import BoxGT
from rucksim.camera.model import CameraTrack
from rucksim.tactical.sim import SimResult

from .banco import BASE_TRK, run
from .cruces import crossing_episodes, judge
from .eval.metrics import match_per_frame, trackeval_metrics
from .eval_render import crops_for, perfect_dets
from .identidad_dorsal import relabel_by_numbers
from .run import perturb_camera
from .trackers.pitch_tracker import PitchTracker

NEW = dict(unmatched_cost=16.0)


def prep_clip(rd: Path, res: Path, reid=None, dorsal_model=None, cache=True):
    """Detecciones con equipo y dorsal + embeddings (hist y re-ID). Se guardan en el clip."""
    fp = rd / "prep_mpfb.npz"
    if cache and fp.exists():
        z = np.load(fp)
        return {k: z[k] for k in z.files}
    from .reid import CNNEmbedder, hist_embed
    from .team_classifier import fit_assign, region_features
    fr = rd / "frames_movil_jpg"
    dets = np.load(res / f"dets_mpfb_{rd.name}.npy").astype(np.float32)
    dets[:, 6], _ = fit_assign(dets, region_features(fr, dets))
    dets[:, 7] = -1
    out = {"dets": dets}
    if dorsal_model:
        from .dorsal import read_dets
        np.save(rd / "dets_mpfb.npy", dets)
        P = read_dets(rd, "dets_mpfb.npy", dorsal_model, "frames_movil")
        ok = (P[:, 1] >= 0.5) & (P[:, 2] >= 0.9)
        out["dets_dorsal"] = dets.copy()
        out["dets_dorsal"][:, 7] = np.where(ok, P[:, 0], -1)
    X = crops_for(fr, dets)
    out["hist"] = hist_embed(X)
    if reid:
        out["reid"] = CNNEmbedder.load(reid).embed(X, use_proj=True)
        # centrado: el re-ID deja los embeddings apiñados (mismo jugador 0,97, compañero 0,79); restar la
        # media del clip (sin etiquetas) y renormalizar abre el reparto de similitudes para el tracker
        Ec = out["reid"] - out["reid"].mean(0)
        out["reid_c"] = Ec / (np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9)
    # referencia: cajas de verdad con equipo verdadero (asociación pura)
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    present = gt.present(0.1, 40.0)
    present[:, [a["id"] for a in sim.agents if a["kind"] != 0]] = False
    out["perfectas"] = perfect_dets(gt, present, sim.agents)
    np.savez_compressed(fp, **out)
    return out


def evaluate_clip(rd: Path, prep: dict, configs: dict):
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    cam = CameraTrack.load(rd / "camera.npz")
    cam_est = perturb_camera(cam, seed=7)
    T = gt.vis.shape[0]
    present = gt.present(0.1, 40.0)
    present[:, [a["id"] for a in sim.agents if a["kind"] != 0]] = False
    eps = crossing_episodes(gt, present, sim, T)
    rows = {}
    cache: dict = {}
    for name, (dkey, ekey, kw) in configs.items():
        if dkey not in prep or (ekey and ekey not in prep):
            continue
        d = prep[dkey]
        E = prep[ekey] if ekey else None
        if E is not None and dkey == "perfectas":
            continue
        kw = dict(kw)
        dif = kw.pop("_diferido", None)
        tkey = json.dumps([dkey, ekey, kw], sort_keys=True)
        if tkey not in cache:
            tr = PitchTracker(fps=sim.fps, **dict(BASE_TRK, **NEW, **kw))
            cache[tkey] = run(tr, d, cam_est, T, E, cmc_cam=cam)[0]
        out = cache[tkey]
        if dif is not None:
            from .cruce_diferido import deferred_fix
            dif = dict(dif)
            out = deferred_fix(out, d, prep[dif.pop("emb", "reid_c")], sim.fps, **dif)
        out = relabel_by_numbers(out, d)
        m = trackeval_metrics(gt.visible, present, out, T)
        M = match_per_frame(gt.visible, present, out, T)
        res = Counter(judge(eps, M))
        n = sum(v for k, v in res.items() if k != "sin datos")
        rows[name] = {"HOTA": float(m["HOTA"]), "AssA": float(m["AssA"]), "DetA": float(m["DetA"]),
                      "IDSW": float(m["IDSW"]), "ids_por_jugador": m["n_tr_ids"] / max(1, m["n_gt_ids"]),
                      "cruces_bien": res["bien"] / max(1, n), "cruces_intercambio": res["intercambio"] / max(1, n),
                      "cruces_n": n}
        r = rows[name]
        print(f"{rd.name:18s} {name:34s} HOTA {r['HOTA']:.3f} AssA {r['AssA']:.3f} ids/j {r['ids_por_jugador']:.2f} "
              f"cruces bien {100 * r['cruces_bien']:.0f}% (n {n})", flush=True)
    return rows


CONFIGS = {
    "base nueva": ("dets", None, {}),
    "+ dorsal MPFB": ("dets_dorsal", None, {}),
    "+ histogramas (peso 8)": ("dets_dorsal", "hist", dict(app_weight=8.0, stitch_app_min=0.5)),
    "+ re-ID MPFB (peso 4)": ("dets_dorsal", "reid", dict(app_weight=4.0, stitch_app_min=0.3)),
    "+ re-ID MPFB (peso 8)": ("dets_dorsal", "reid", dict(app_weight=8.0, stitch_app_min=0.3)),
    "+ re-ID MPFB (peso 12)": ("dets_dorsal", "reid", dict(app_weight=12.0, stitch_app_min=0.3)),
    "+ re-ID MPFB (peso 20)": ("dets_dorsal", "reid", dict(app_weight=20.0, stitch_app_min=0.3)),
    "+ re-ID MPFB centrado (peso 4)": ("dets_dorsal", "reid_c", dict(app_weight=4.0, stitch_app_min=0.3)),
    "+ re-ID MPFB centrado (peso 8)": ("dets_dorsal", "reid_c", dict(app_weight=8.0, stitch_app_min=0.3)),
    "+ re-ID MPFB centrado (peso 12)": ("dets_dorsal", "reid_c", dict(app_weight=12.0, stitch_app_min=0.3)),
    "+ re-ID centrado 12 + diferido (margen 0,3)": ("dets_dorsal", "reid_c", dict(
        app_weight=12.0, stitch_app_min=0.3, _diferido=dict(margen=0.3))),
    "+ re-ID centrado 20": ("dets_dorsal", "reid_c", dict(app_weight=20.0, stitch_app_min=0.3)),
    "sin apariencia + diferido (margen 0,15)": ("dets_dorsal", None, dict(_diferido=dict(margen=0.15))),
    "cajas perfectas (referencia)": ("perfectas", None, {}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="outputs/tanda2/clips")
    ap.add_argument("--res", default="outputs/vast/tanda2/resultados_gpu")
    ap.add_argument("--out", default="docs/tracking/mpfb_clips.json")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--solo", default=None, help="subcadena: evaluar solo las configuraciones que la contengan")
    a = ap.parse_args()
    res = Path(a.res)
    reid = res / "reid_mpfb_soft.pt"
    dm = res / "dorsal_mpfb" / "dorsal.pt"
    if not dm.exists():                       # lector MPFB sin entrenar: el de maniquíes
        dm = Path("outputs/dorsal_model_s128/dorsal.pt")
    allr = {}
    for rd in sorted(Path(a.clips).iterdir()):
        prep = prep_clip(rd, res, reid if reid.exists() else None, str(dm) if dm.exists() else None,
                         cache=not a.no_cache)
        cf = {k: v for k, v in CONFIGS.items() if not a.solo or a.solo in k or k == "base nueva"}
        allr[rd.name] = evaluate_clip(rd, prep, cf)
    # medias
    mean = {}
    for name in CONFIGS:
        rs = [r[name] for r in allr.values() if name in r]
        if rs:
            mean[name] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
    allr["media"] = mean
    print("\n== media de los 6 clips")
    for name, r in mean.items():
        print(f"{name:34s} HOTA {r['HOTA']:.3f} AssA {r['AssA']:.3f} ids/j {r['ids_por_jugador']:.2f} "
              f"cruces bien {100 * r['cruces_bien']:.0f}% intercambio {100 * r['cruces_intercambio']:.0f}%")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
