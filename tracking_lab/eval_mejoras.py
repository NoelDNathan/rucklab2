"""Mejoras sin trampas sobre el mejor sistema del clip real, medidas con el etiquetado (solo para medir).

    python -m tracking_lab.eval_mejoras --sim        # comprobar en la simulación (6 clips MPFB a 30 fps)
    python -m tracking_lab.eval_mejoras --real       # clip real

Sistema de partida (real): RF-DETR 30 fps, filtro de banda, equipo por color, ByteTrack + CMC con re-ID en la
asociación (umbral por EER sin etiquetas), unión de pistas en la imagen estabilizada y sin pistas sin equipo.
Mejoras: (1) rellenar huecos ≤ 1 s dentro de una pista; (2) detecciones por trozos 2×2; (5) cajas completadas con la
pose (ver `pose_cajas.py`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .eval_real import drop_non_players, image_cmc, load_real, run_bytetrack, track_quality
from .eval_real30 import to10
from .rellenar import fill_gaps
from .stitch_img import stitch


def sim30(rd: Path):
    """Clip MPFB a 30 fps con el formato de `eval_real`."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    present = gt.present(0.1, 40.0)
    kind = np.array([a["kind"] for a in sim.agents])
    present[:, kind != 0] = False
    vis = np.where(present[..., None], gt.visible, np.nan)
    d = np.load(rd / "prep_mpfb.npz")["dets"]
    return {"T": vis.shape[0], "visible": vis.astype(np.float32), "cls": np.where(kind == 0, 1, 0),
            "frames": sorted((rd / "frames_movil_jpg").glob("*.jpg")), "fps": 30, "dets": d,
            "team_gt": np.array([a["team"] for a in sim.agents]), "present": present}


def run_sim(clips, out):
    res = {}
    for rd in clips:
        c = sim30(rd)
        Hs = image_cmc(c["frames"])
        o = run_bytetrack(c, c["dets"], Hs, None, team_gate=True)
        for name, oo in (("base", o), ("+ rellenar 1 s", fill_gaps(o, Hs, 30, 1.0))):
            r = track_quality(c, oo)
            res.setdefault(name, []).append(r)
            print(f"{rd.name:20s} {name:16s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} "
                  f"IDF1 {r['IDF1']:.3f}", flush=True)
    mean = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in res.items()}
    for k, r in mean.items():
        print(f"MEDIA {k:16s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f}")
    Path(out).write_text(json.dumps({"clips": [p.name for p in clips], "media": mean}, indent=1))


def prepare_real(src, dn, lines, reid_path):
    from .eval_real_octubre import band_filter
    from .eval_render import crops_for
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    d = band_filter(np.load(src / f"dets30_{dn}.npy")[:, :9], lines)
    d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
    X = crops_for(src / "frames30", d)
    cache = src / f"emb30_{dn}_banda_rucklab.npy"
    if cache.exists() and len(np.load(cache)) == len(d):
        E = np.load(cache)
    else:
        from .reid_rucklab import RucklabReID
        E = RucklabReID(reid_path).embed(X)
        np.save(cache, E)
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    return d, Ec, hist_embed(X), thr


def best_pipeline(c30, d, Ec, Hh, thr, Hs, fill=False):
    out = run_bytetrack(c30, d, Hs, Ec, team_gate=True, emb_thr=thr)
    o = drop_non_players(stitch(out, d, Hh, Hs, 30), d)
    return fill_gaps(o, Hs, 30, 1.0) if fill else o


def run_real(a):
    c10 = load_real(Path(a.real))
    src = Path(a.src)
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    lines = json.loads(Path(a.lines).read_text())
    res = {}
    for dn in a.dets:
        if not (src / f"dets30_{dn}.npy").exists():
            print("falta", dn)
            continue
        d, Ec, Hh, thr = prepare_real(src, dn, lines, a.reid)
        for fill in (False, True):
            o = best_pipeline(c30, d, Ec, Hh, thr, Hs, fill)
            r = track_quality(c10, to10(o))
            key = f"{dn} | re-ID en tracker + unión" + (" + rellenar 1 s" if fill else "")
            res[key] = r
            print(f"{key:52s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} "
                  f"ids/j {r['ids_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--real", nargs="?", const="outputs/real/prueba1-80s", default=None)
    ap.add_argument("--src", default="outputs/real/prueba1-corte")
    ap.add_argument("--lines", default="outputs/real/prueba1-corte-equipos/lines.json")
    ap.add_argument("--reid", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--dets", nargs="*", default=["rfdetr"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--pose", action="store_true", help="(5) cajas completadas con la pose")
    a = ap.parse_args()
    if a.pose:
        run_pose_eval()
    if a.sim:
        clips = [p for p in sorted(Path("outputs/tanda2/clips").iterdir()) if (p / "prep_mpfb.npz").exists()]
        run_sim(clips, a.out or "docs/tracking/sim_rellenar.json")
    if a.real:
        a.out = a.out or "docs/tracking/real_prueba1_mejoras.json"
        run_real(a)



def run_pose_eval(src="outputs/real/prueba1-corte", real="outputs/real/prueba1-80s",
                  lines_p="outputs/real/prueba1-corte-equipos/lines.json", reid="outputs/real/octubre/reid/clean.pt",
                  out="docs/tracking/real_prueba1_pose.json"):
    """(5) Cajas de los jugadores en grupo alargadas hasta los pies estimados con la pose; en la imagen y en metros."""
    from .eval_real_metric import run_metric
    from .pose_cajas import complete_boxes_crops
    src = Path(src)
    c10 = load_real(Path(real))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    d, Ec, Hh, thr = prepare_real(src, "rfdetr", json.loads(Path(lines_p).read_text()), reid)
    P = np.load(src / "pose30_recortes_rfdetr.npy")
    dp, changed = complete_boxes_crops(d, P)
    print(f"poses {len(P)}, cajas alargadas {changed.sum()} ({changed.mean():.1%})", flush=True)
    cal = np.load(src / "calib.npz")
    res = {}
    for name, dd in (("cajas del detector", d), ("cajas completadas con pose", dp)):
        o = best_pipeline(c30, dd, Ec, Hh, thr, Hs)
        r = track_quality(c10, to10(o))
        res[f"imagen | {name}"] = r
        print(f"imagen | {name:28s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} "
              f"IDF1 {r['IDF1']:.3f} ids/j {r['ids_por_jugador']:.2f}", flush=True)
        dm = dd.copy()
        dm[:, 7] = -1
        om = run_metric(dm, cal["H_ground"], Hs, cal["C"], (1280, 720), Ec, app_weight=4.0, stitch_app_min=0.5)
        r = track_quality(c10, to10(drop_non_players(om, dm)))
        res[f"metros | {name}"] = r
        print(f"metros | {name:28s} HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} "
              f"IDF1 {r['IDF1']:.3f} ids/j {r['ids_por_jugador']:.2f}", flush=True)
    Path(out).write_text(json.dumps(res, indent=1))



def best_pipeline_v3(c30, d, Ec, Hh, thr, Hs):
    """Sistema actual (2026-12-03): equipo solo de cajas aisladas y solo en la unión de pistas; sin puerta por equipo en
    el tracker ni descarte de pistas sin equipo (con el filtro de banda ya no hacen falta, y con cajas perfectas el
    clasificador de color tiraba jugadores reales: HOTA 0,562 → 0,766 sin ellos)."""
    from .equipo_pista import clean_team
    dc, _ = clean_team(d)
    out = run_bytetrack(c30, dc, Hs, Ec, team_gate=False, emb_thr=thr)
    return stitch(out, dc, Hh, Hs, 30)


def best_pipeline_v2(c30, d, Ec, Hh, thr, Hs):
    """Como `best_pipeline`, con el equipo decidido solo con cajas aisladas (`equipo_pista`)."""
    from .equipo_pista import clean_team, drop_non_players_clean
    dc, iso = clean_team(d)
    out = run_bytetrack(c30, dc, Hs, Ec, team_gate=True, emb_thr=thr)
    # la unión de pistas usa el equipo de las cajas originales solo si es de una caja aislada (dc)
    return drop_non_players_clean(stitch(out, dc, Hh, Hs, 30), d, iso)


if __name__ == "__main__":
    main()
