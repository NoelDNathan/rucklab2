"""Banco de pruebas de técnicas de tracking: cuánto aporta cada una, sola y combinada.

    python -m tracking_lab.banco correr --out outputs/banco          # todo (caché por caso y variante)
    python -m tracking_lab.banco entrenar --out outputs/banco        # coste aprendido de la unión global
    python -m tracking_lab.banco tabla --out outputs/banco

Casos:
- **laboratorio**: 15 secuencias (5 escenarios × 3 semillas, 2 min cada una) con detecciones que imitan
  a YOLO11m a 1080p (`dets_m1080.npy`), con dos cámaras: «simulada» (deriva suave de calibración) y
  «líneas» (además, episodios de 1–2 s con la calibración perdida, como la calibración por líneas real);
- **render**: el clip 1080p (20 s) con YOLO11m real, equipo «limpio», lecturas de dorsal y apariencia
  por histograma, con la cámara simulada y la calibrada por líneas.

Todas las variantes se comparan con la **base** = tracker v3 + unión por parejas + identidad por dorsal.
Además se clasifica cada cambio de identidad por su causa (fuera de imagen, agrupamiento, oclusión,
cruce u otro) y su tipo (intercambio entre dos jugadores o identidad nueva).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rucksim.camera.model import CameraTrack

from .eval.metrics import iou_matrix, match_per_frame, trackeval_metrics
from .run import perturb_camera, perturb_camera_lineas
from .trackers.pitch_tracker import PitchTracker

LAB = [f"{s}_s{k}" for s in ["partido", "rucks", "mele", "touche_maul", "patadas"] for k in range(3)]
TRAIN = [f"{s}_s{k}" for s in ["altura3", "altura5", "altura8", "altura12", "ruckdur2.0", "ruckdur4.0",
                                "ruckdur7.0", "ruckdur10.0"] for k in range(2)]
SEQS = Path("outputs/lab_v1/seqs")
RENDER = Path("outputs/render_1080/partido_s0_f840")
CAMS = ["simulada", "lineas"]

BASE_TRK = dict(nll_cost=True, lost_std_cap=4.0, calib_sigma_deg=0.25, stitch=True, stitch_max_gap_s=15.0)

PUROS = {"cut_gap": 15, "cut_overlap": 0.3}   # cortes: tras 0,5 s sin medida y en solapes de cajas

# nombre: (cambios al tracker, opciones)
#   opciones: cam ("suave"), cmc ("real"), dorsal_id (bool), glob (dict de union_global) o None
VARIANTS = {
    "base": ({}, {}),
    # quitar lo que ya hay (¿cuánto aporta?)
    "-cabeza": ({"use_head_hypothesis": False}, {}),
    "-dos pasadas": ({"low_thresh": 0.5}, {}),
    "-IoU": ({"iou_weight": 0.0}, {}),
    "-equipo": ({"use_team": False}, {}),
    "-unión": ({"stitch": False}, {}),
    "-identidad dorsal": ({}, {"dorsal_id": False}),
    "-dorsal (todo)": ({"use_numbers": False}, {"dorsal_id": False, "sin_dorsal": True}),
    # técnicas online nuevas
    "+opción de no emparejar": ({"unmatched_cost": 16.0}, {}),
    "+cascada": ({"cascade": True}, {}),
    "+OC (corrección tras hueco)": ({"oc_reupdate": True}, {}),
    "+cámara suavizada": ({}, {"cam": "suave"}),
    "+CMC por imagen": ({}, {"cmc": "real"}),
    # combinaciones de lo que ayuda por separado
    "combinada: no emparejar + CMC": ({"unmatched_cost": 16.0}, {"cmc": "real"}),
    "combinada: no emparejar + CMC + cámara suavizada": ({"unmatched_cost": 16.0}, {"cmc": "real", "cam": "suave"}),
    "combinada: no emparejar + CMC + cámara suavizada - unión": ({"unmatched_cost": 16.0, "stitch": False},
                                                                 {"cmc": "real", "cam": "suave"}),
    # unión global (sustituye a la unión por parejas; la identidad por dorsal se aplica después)
    "unión global": ({"stitch": False}, {"glob": {"beta": 8.0}}),
    "unión global + tramos puros": ({"stitch": False}, {"glob": dict(PUROS, beta=8.0)}),
    "unión global + tramos puros + coste aprendido": ({"stitch": False},
                                                      {"glob": dict(PUROS, learned=True, beta=1.0)}),
}


# ----------------------------------------------------------------------------- casos


def load_case(case):
    """Devuelve dict con sim, gt, present, dets, emb, cam_true, cams{nombre: CameraTrack}, T."""
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    kind, name = case.split(":")
    if kind == "lab":
        from rucksim.pipeline import load_sequence
        sd = SEQS / name
        sim, cam, gt, _ = load_sequence(sd)
        dets = np.load(sd / "dets_m1080.npy")
        seed = int(name.rsplit("_s", 1)[1])
        present = gt.present(0.1, 40.0)
        emb = None
        cams = {"simulada": perturb_camera(cam, seed=seed + 7), "lineas": perturb_camera_lineas(cam, seed=seed + 7)}
    else:
        rd = RENDER
        gt = BoxGT.load(rd / "boxes.npz")
        sim = SimResult.load(rd)
        cam = CameraTrack.load(rd / "camera.npz")
        present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
        prep = render_prep()
        dets, emb = prep["dets"], prep["emb"]
        cams = {"simulada": perturb_camera(cam, seed=7), "lineas": CameraTrack.load(rd / "camera_lineas.npz")}
    present[:, [a["id"] for a in sim.agents if a["kind"] != 0]] = False
    return dict(sim=sim, gt=gt, present=present, dets=dets, emb=emb, cam_true=cam, cams=cams,
                T=gt.vis.shape[0], fps=sim.fps)


def render_prep(out=Path("outputs/banco/render_prep.npz")):
    """Detecciones YOLO11m del clip con equipo «limpio», dorsal leído y apariencia (se calcula una vez)."""
    if out.exists():
        z = np.load(out)
        return {"dets": z["dets"], "emb": z["emb"]}
    from .eval_render import crops_for
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    rd, fr = RENDER, "frames_movil"
    dets = np.load(rd / "dets_m_gpu_1280.npy").copy()
    dets[:, 6], _ = fit_assign(dets, region_features(rd / fr, dets))
    P = np.load(rd / "dorsal_m_1280.npy")
    ok = (P[:, 1] >= 0.5) & (P[:, 2] >= 0.9)
    dets[:, 7] = np.where(ok, P[:, 0], -1)
    emb = hist_embed(crops_for(rd / fr, dets))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, dets=dets, emb=emb)
    return {"dets": dets, "emb": emb}


def smooth_camera(cam: CameraTrack, sigma=5.0):
    from scipy.ndimage import gaussian_filter1d
    g = lambda x: gaussian_filter1d(np.asarray(x, float), sigma, mode="nearest")
    return CameraTrack(center=cam.center, yaw=g(np.unwrap(cam.yaw)), tilt=g(cam.tilt), roll=g(cam.roll),
                       hfov=g(cam.hfov), width=cam.width, height=cam.height)


# ----------------------------------------------------------------------------- ejecución


def run(tracker, dets, cam, T, emb=None, cmc_cam=None):
    """Como run.run_tracker, pero el CMC (homografía entre frames) puede salir de otra cámara."""
    by_f: dict = {}
    for n, d in enumerate(dets):
        by_f.setdefault(int(d[0]), []).append(n)
    D_all = np.asarray(dets, np.float64)
    cc = cmc_cam or cam
    for f in range(T):
        rows = by_f.get(f, [])
        D = D_all[rows].reshape(-1, 9) if rows else np.zeros((0, 9))
        ctx = {"size": (cam.width, cam.height), "H_ground": cam.ground_homography(f), "P": cam.P(f),
               "cam_xy": cam.C(f)[:2], "cam_h": float(cam.C(f)[2]),
               "H_prev2cur": cc.image_to_image(f - 1, f) if f > 0 else None}
        if emb is not None and rows:
            ctx["emb"] = emb[rows]
        tracker.update(f, D, ctx)
    return tracker.results(), tracker.ground_tracks()


def id_switch_causes(M, sim, gt, fps, T):
    """Cambios de identidad por causa y tipo, a partir de M (T, N) = id del tracker por jugador y frame."""
    N = M.shape[1]
    pos = sim.pos[:T, :, :2]
    players = [a["id"] for a in sim.agents if a["kind"] == 0]
    first_owner: dict = {}
    for f in range(T):
        for i in players:
            q = M[f, i]
            if q >= 0 and q not in first_owner:
                first_owner[q] = i
    ev = [(e["start_frame"] - fps // 2, e["end_frame"] + fps // 2, set(e.get("participants", [])))
          for e in sim.events if e.get("participants")]
    out = Counter()
    for i in players:
        fr = np.nonzero(M[:, i] >= 0)[0]
        for a, b in zip(fr[:-1], fr[1:]):
            p, q = M[a, i], M[b, i]
            if p == q:
                continue
            kind = "intercambio" if first_owner.get(q, i) != i else "id nuevo"
            if b - a > 1 and gt.in_frame[a + 1:b, i].min() < 0.5:
                cause = "fuera de imagen"
            elif any(s <= b and a <= e and i in P for s, e, P in ev):
                cause = "agrupamiento"
            elif b - a > 1:
                cause = "oclusión"
            else:
                # cruce: otro jugador cerca en el campo o solapado en la imagen (a distinta profundidad)
                others = [j for j in players if j != i]
                d = np.linalg.norm(pos[b, others] - pos[b, i], axis=1).min()
                B = gt.amodal[b, others]
                ok = np.isfinite(B).all(1)
                io = iou_matrix(gt.amodal[b, [i]], B[ok]).max() if ok.any() and np.isfinite(gt.amodal[b, i]).all() else 0
                cause = "cruce" if (d < 1.5 or io > 0.05) else "otro"
            out[f"{cause}|{kind}"] += 1
    return dict(out)


def evaluate(case_data, out_tracks):
    c = case_data
    m = trackeval_metrics(c["gt"].visible, c["present"], out_tracks, c["T"])
    M = match_per_frame(c["gt"].visible, c["present"], out_tracks, c["T"])
    r = {k: float(m[k]) for k in ("HOTA", "AssA", "DetA", "IDF1", "IDSW")}
    r["ids_por_jugador"] = m["n_tr_ids"] / max(1, m["n_gt_ids"])
    r["causas"] = id_switch_causes(M, c["sim"], c["gt"], int(c["fps"]), c["T"])
    return r


def run_variant(c, cam_name, name, cache, learned=None):
    from .identidad_dorsal import relabel_by_numbers
    from . import union_global as ug
    trk_kw, opt = VARIANTS[name]
    kw = dict(BASE_TRK, **trk_kw)
    if c["emb"] is not None:
        kw.update(app_weight=4.0, stitch_app_min=0.5)
    dets = c["dets"]
    if opt.get("sin_dorsal"):
        dets = dets.copy()
        dets[:, 7] = -1
    cam = c["cams"][cam_name]
    if opt.get("cam") == "suave":
        cam = smooth_camera(cam)
    cmc = c["cam_true"] if opt.get("cmc") == "real" else None
    key = (json.dumps(kw, sort_keys=True), opt.get("cam"), opt.get("cmc"), bool(opt.get("sin_dorsal")))
    if key not in cache:
        cache[key] = run(PitchTracker(fps=c["fps"], **kw), dets, cam, c["T"], c["emb"], cmc)
    out, ground = cache[key]
    t0 = time.time()
    info = {}
    if "glob" in opt:
        g = dict(opt["glob"])
        cuts = {k: g.pop(k) for k in ("cut_gap", "cut_close", "cut_overlap") if k in g}
        if g.pop("learned", False):
            if learned is None:
                return None
            g["learned"] = learned
        tr = ug.build_tramos(out, ground, dets, cam, c["fps"], **cuts)
        lab = ug.solve(tr, c["fps"], max_gap_s=15.0, **g)
        out = ug.apply(out, tr, lab)
        info = {"tramos": len(tr), "jugadores": len(set(lab.values()))}
    if opt.get("dorsal_id", True):
        out = relabel_by_numbers(out, dets)
    r = evaluate(c, out)
    r.update(info)
    r["s_post"] = round(time.time() - t0, 1)
    return r


def case_task(args):
    case, cam_name, names, outdir = args
    outdir = Path(outdir)
    fp = outdir / "res" / f"{case.replace(':', '_')}__{cam_name}.json"
    done = json.loads(fp.read_text()) if fp.exists() else {}
    todo = [n for n in names if n not in done]
    if not todo:
        return case, cam_name, done
    c = load_case(case)
    learned = None
    lp = outdir / "coste_aprendido.npz"
    if lp.exists():
        from .union_global import LearnedCost
        learned = LearnedCost.load(lp)
    cache: dict = {}
    for n in todo:
        t0 = time.time()
        try:
            r = run_variant(c, cam_name, n, cache, learned)
        except Exception as e:                     # una variante rota no tira el resto
            import traceback
            traceback.print_exc()
            r = {"error": repr(e)}
        if r is None:
            continue
        r["segundos"] = round(time.time() - t0, 1)
        done[n] = r
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(done, indent=1))
        print(f"{case:22s} {cam_name:8s} {n:34s} HOTA {r.get('HOTA', float('nan')):.3f} "
              f"AssA {r.get('AssA', float('nan')):.3f} IDSW {r.get('IDSW', -1):.0f} ({r['segundos']} s)", flush=True)
    return case, cam_name, done


# ----------------------------------------------------------------------------- coste aprendido


def train_task(args):
    name, cam_name = args
    from . import union_global as ug
    c = load_case(f"lab:{name}")
    cam = c["cams"][cam_name]
    out, ground = run(PitchTracker(fps=c["fps"], **dict(BASE_TRK, stitch=False)), c["dets"], cam, c["T"])
    M = match_per_frame(c["gt"].visible, c["present"], out, c["T"])
    tr = ug.build_tramos(out, ground, c["dets"], cam, c["fps"], gt_match=M, **PUROS)
    X, y = [], []
    by_gt: dict = {}
    for t in tr:
        by_gt.setdefault(t.gt, []).append(t)
    nxt = {}
    for g, lst in by_gt.items():
        if g < 0:
            continue
        lst.sort(key=lambda t: t.f0)
        for a, b in zip(lst[:-1], lst[1:]):
            nxt[a.id] = b.id
    order = sorted(tr, key=lambda t: t.f0)
    for a in tr:
        for b in order:
            if b.f0 <= a.f1:
                continue
            if b.f0 > a.f1 + 15 * c["fps"]:
                break
            if not ug.compatible(a, b, c["fps"], 15.0):
                continue
            X.append(ug.pair_features(a, b, c["fps"]))
            y.append(1.0 if nxt.get(a.id) == b.id else 0.0)
    return np.array(X), np.array(y)


def entrenar(outdir: Path, procs=3):
    from .union_global import FEATS, LearnedCost
    jobs = [(n, cam) for n in TRAIN for cam in CAMS]
    with Pool(procs) as p:
        res = p.map(train_task, jobs)
    X = np.concatenate([r[0] for r in res])
    y = np.concatenate([r[1] for r in res])
    lc = LearnedCost().fit(X, y)
    lc.save(outdir / "coste_aprendido.npz")
    print(f"pares {len(y)}, positivos {int(y.sum())}")
    for f, w in zip(FEATS + ["sesgo"], lc.w):
        print(f"  {f:10s} {w:+.3f}")


# ----------------------------------------------------------------------------- tabla


def tabla(outdir: Path, names=None):
    rows = {}
    for fp in sorted((outdir / "res").glob("*.json")):
        case, cam = fp.stem.split("__")
        grp = ("render" if case.startswith("render") else "lab") + "/" + cam
        for n, r in json.loads(fp.read_text()).items():
            if "HOTA" in r:
                rows.setdefault(grp, {}).setdefault(n, []).append(r)
    summary = {}
    for grp, d in rows.items():
        nb = len(d.get("base", []))
        for n, lst in d.items():
            if len(lst) != nb:
                continue
            s = {k: float(np.mean([r[k] for r in lst])) for k in ("HOTA", "AssA", "DetA", "IDF1", "IDSW",
                                                                     "ids_por_jugador")}
            cz = Counter()
            for r in lst:
                cz.update(r.get("causas", {}))
            s["causas"] = {k: v / len(lst) for k, v in cz.items()}
            s["n"] = len(lst)
            summary.setdefault(grp, {})[n] = s
    (outdir / "resumen.json").write_text(json.dumps(summary, indent=1))
    for grp, d in summary.items():
        b = d.get("base")
        print(f"\n== {grp} (n={b['n'] if b else '?'})")
        print(f"{'variante':34s}  HOTA    ΔHOTA   AssA    ΔAssA   IDSW   ΔIDSW  ids/jug")
        for n in (names or VARIANTS):
            if n not in d:
                continue
            s = d[n]
            print(f"{n:34s} {s['HOTA']:.3f} {s['HOTA'] - b['HOTA']:+.3f}  {s['AssA']:.3f} "
                  f"{s['AssA'] - b['AssA']:+.3f}  {s['IDSW']:6.1f} {s['IDSW'] - b['IDSW']:+6.1f}  "
                  f"{s['ids_por_jugador']:.2f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["correr", "entrenar", "tabla"])
    ap.add_argument("--out", default="outputs/banco")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--variantes", nargs="*", default=None)
    ap.add_argument("--casos", nargs="*", default=None, help="lab:<secuencia> o render:clip")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.orden == "entrenar":
        entrenar(out, a.procs)
        return
    if a.orden == "tabla":
        tabla(out, a.variantes)
        return
    names = a.variantes or list(VARIANTS)
    cases = a.casos or (["render:clip"] + [f"lab:{n}" for n in LAB])
    render_prep()
    jobs = [(c, cam, names, str(out)) for c in cases for cam in CAMS]
    with Pool(a.procs) as p:
        for _ in p.imap_unordered(case_task, jobs):
            pass
    tabla(out, names)


if __name__ == "__main__":
    main()
