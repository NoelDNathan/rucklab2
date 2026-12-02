"""Banco de cruces: ¿sale cada jugador de un cruce con la identidad con la que entró? Y oráculos.

    python -m tracking_lab.cruces correr --out outputs/cruces
    python -m tracking_lab.cruces tabla --out outputs/cruces

**Cruce:** episodio en que las cajas completas (amodales) de dos jugadores se solapan en la imagen
(IoU > 0,15), estando los dos dentro de la imagen. Se mira la identidad que el tracker da a cada uno
antes (último frame en que los dos se ven y están separados, como mucho 2 s antes) y después
(primer frame en que vuelven a estar separados, como mucho 2 s después).

**Resultado de cada cruce:**
- «bien»: los dos conservan su identidad;
- «intercambio»: uno sale con la identidad que tenía el otro;
- «id nueva»: alguno sale con una identidad nueva (fragmentación);
- «sin datos»: alguno no tiene identidad en el segundo previo o en el siguiente (no cuenta).

**Tipos de cruce:** mismo equipo o distinto; «contacto» (a menos de 1,5 m en el campo en el momento de
máximo solape) o «profundidad» (solapados en la imagen, pero lejos en el campo); tapado fuerte (IoU
máximo ≥ 0,5) o leve.

**Oráculos** (laboratorio): se da al tracker información perfecta, o perfecta con ruido, para saber
qué información arreglaría los cruces antes de construir el modelo que la da:
- apariencia: un embedding por jugador (la identidad verdadera más ruido);
- dorsal leído en todas las cajas;
- equipo siempre bien;
- caja completa (amodal): los pies del tapado donde están, aunque no se vean;
- cámara exacta.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .eval.metrics import iou_matrix, match_per_frame, trackeval_metrics
from .banco import BASE_TRK, LAB, load_case, run

WIN = 60          # frames (2 s) para buscar el antes y el después
IOU_IN, IOU_OUT = 0.15, 0.05


def crossing_episodes(gt, present, sim, T):
    """Lista de episodios: dict(i, j, s, e, before, after, tags)."""
    A = gt.amodal[:T]
    players = [a["id"] for a in sim.agents if a["kind"] == 0]
    team = {a["id"]: a["team"] for a in sim.agents}
    ok = np.isfinite(A).all(2) & (gt.in_frame[:T] > 0.5)
    P = np.array(players)
    eps = []
    # IoU por frame entre todos los pares (vectorizado por frame)
    iou_t = np.zeros((T, len(P), len(P)), np.float32)
    for f in range(T):
        m = ok[f, P]
        if m.sum() < 2:
            continue
        idx = np.nonzero(m)[0]
        io = iou_matrix(A[f, P[idx]], A[f, P[idx]])
        iou_t[f][np.ix_(idx, idx)] = io
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            s_ = iou_t[:, a, b]
            on = s_ > IOU_IN
            if not on.any():
                continue
            fr = np.nonzero(on)[0]
            # episodios: frames seguidos (huecos ≤ 3)
            starts = [fr[0]]
            ends = []
            for x, y in zip(fr[:-1], fr[1:]):
                if y - x > 3:
                    ends.append(x)
                    starts.append(y)
            ends.append(fr[-1])
            i, j = int(P[a]), int(P[b])
            for s, e in zip(starts, ends):
                sep = lambda f: present[f, i] and present[f, j] and s_[f] < IOU_OUT
                before = next((f for f in range(s - 1, max(-1, s - WIN), -1) if sep(f)), None)
                after = next((f for f in range(e + 1, min(T, e + WIN)) if sep(f)), None)
                if before is None or after is None:
                    continue
                pk = s + int(np.argmax(s_[s:e + 1]))
                d = float(np.linalg.norm(sim.pos[pk, i, :2] - sim.pos[pk, j, :2]))
                tags = {"equipo": "mismo" if team[i] == team[j] else "distinto",
                        "sep": "contacto" if d < 1.5 else "profundidad",
                        "tapado": "fuerte" if s_[pk] >= 0.5 else "leve",
                        "dur": "corto" if e - s < 15 else "largo"}
                eps.append(dict(i=i, j=j, s=int(s), e=int(e), before=before, after=after, tags=tags))
    return eps


def _id_near(M, i, f, step, n=30):
    for g in range(f, min(M.shape[0], max(-1, f + step * n)), step):
        if 0 <= g < M.shape[0] and M[g, i] >= 0:
            return M[g, i]
    return -1


def judge(eps, M):
    """Identidad de cada uno antes (última vista en el segundo previo) y después (primera en el siguiente)."""
    out = []
    for ep in eps:
        i, j, b, a = ep["i"], ep["j"], ep["before"], ep["after"]
        ib, jb = _id_near(M, i, b, -1), _id_near(M, j, b, -1)
        ia, ja = _id_near(M, i, a, 1), _id_near(M, j, a, 1)
        if ib < 0 or jb < 0 or ia < 0 or ja < 0:
            r = "sin datos"
        elif ia == ib and ja == jb:
            r = "bien"
        elif ia == jb or ja == ib:
            r = "intercambio"
        else:
            r = "id nueva"
        out.append(r)
    return out


# ----------------------------------------------------------------------------- oráculos

def oracle_dets(c, kind, rng):
    d = c["dets"].copy()
    gid = d[:, 8].astype(int)
    pl = gid >= 0
    agents = c["sim"].agents
    if kind.startswith("dorsal"):
        p = float(kind.split(":")[1]) if ":" in kind else 1.0
        sel = pl & (rng.random(len(d)) < p)
        d[sel, 7] = [agents[g]["number"] for g in gid[sel]]
    if kind == "equipo":
        d[pl, 6] = [agents[g]["team"] for g in gid[pl]]
    if kind == "amodal":
        f = d[:, 0].astype(int)
        A = c["gt"].amodal[f[pl], gid[pl]]
        good = np.isfinite(A).all(1)
        rows = np.nonzero(pl)[0][good]
        d[rows, 1:5] = A[good]
    return d


def oracle_emb(c, sigma, rng, dim=64):
    gid = c["dets"][:, 8].astype(int)
    E = np.zeros((len(gid), dim))
    base = rng.normal(size=(len(c["sim"].agents), dim))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    for n, g in enumerate(gid):
        E[n] = base[g] if g >= 0 else rng.normal(size=dim) / np.sqrt(dim)
    E += rng.normal(0, sigma / np.sqrt(dim), E.shape)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


# nombre: (cambios al tracker, oráculo de detecciones, ruido de apariencia o None, cámara exacta)
NEW = dict(unmatched_cost=16.0)
VARIANTS = {
    "base nueva (no emparejar + CMC)": (NEW, None, None, False),
    "oráculo apariencia perfecta": (dict(NEW, app_weight=4.0, stitch_app_min=0.5), None, 0.0, False),
    "oráculo apariencia buena (σ 0,5)": (dict(NEW, app_weight=4.0, stitch_app_min=0.5), None, 0.5, False),
    "oráculo apariencia regular (σ 1)": (dict(NEW, app_weight=4.0, stitch_app_min=0.5), None, 1.0, False),
    "oráculo apariencia perfecta + reenganche": (dict(NEW, app_weight=4.0, stitch_app_min=0.5, app_reid_thr=0.5,
                                                     max_lost_in_s=10.0), None, 0.0, False),
    "oráculo apariencia regular + reenganche": (dict(NEW, app_weight=4.0, stitch_app_min=0.5, app_reid_thr=0.5,
                                                    max_lost_in_s=10.0), None, 1.0, False),
    "oráculo apariencia perfecta, peso 12": (dict(NEW, app_weight=12.0, stitch_app_min=0.5), None, 0.0, False),
    "oráculo apariencia perfecta, peso 30": (dict(NEW, app_weight=30.0, stitch_app_min=0.5), None, 0.0, False),
    "oráculo apariencia regular, peso 12": (dict(NEW, app_weight=12.0, stitch_app_min=0.5), None, 1.0, False),
    "oráculo apariencia σ 2 (rank-1 95 %), peso 12": (dict(NEW, app_weight=12.0, stitch_app_min=0.5), None, 2.0, False),
    "oráculo apariencia σ 3 (rank-1 70 %), peso 12": (dict(NEW, app_weight=12.0, stitch_app_min=0.3), None, 3.0, False),
    "oráculo apariencia σ 4,5 (rank-1 ~33 %, como hoy), peso 12": (dict(NEW, app_weight=12.0, stitch_app_min=0.2), None, 4.5, False),
    "oráculo apariencia σ 4,5, peso 4": (dict(NEW, app_weight=4.0, stitch_app_min=0.2), None, 4.5, False),
    "oráculo dorsal siempre": (NEW, "dorsal", None, False),
    "oráculo dorsal 50 %": (NEW, "dorsal:0.5", None, False),
    "oráculo equipo perfecto": (NEW, "equipo", None, False),
    "oráculo caja completa": (NEW, "amodal", None, False),
    "oráculo cámara exacta": (NEW, None, None, True),
    "oráculo caja completa + cámara exacta": (NEW, "amodal", None, True),
}


def task(args):
    seq, cam_name, names, outdir = args
    from .identidad_dorsal import relabel_by_numbers
    fp = Path(outdir) / "res" / f"{seq}__{cam_name}.json"
    done = json.loads(fp.read_text()) if fp.exists() else {}
    todo = [n for n in names if n not in done]
    if not todo:
        return
    c = load_case(f"lab:{seq}")
    T = c["T"]
    eps = crossing_episodes(c["gt"], c["present"], c["sim"], T)
    for n in todo:
        kw, odet, sig, camx = VARIANTS[n]
        rng = np.random.default_rng(0)
        d = oracle_dets(c, odet, rng) if odet else c["dets"]
        E = oracle_emb(c, sig, rng) if sig is not None else None
        from .trackers.pitch_tracker import PitchTracker
        cam = c["cam_true"] if camx else c["cams"][cam_name]
        out, _ = run(PitchTracker(fps=c["fps"], **dict(BASE_TRK, **kw)), d, cam, T, E, cmc_cam=c["cam_true"])
        out = relabel_by_numbers(out, d)
        m = trackeval_metrics(c["gt"].visible, c["present"], out, T)
        M = match_per_frame(c["gt"].visible, c["present"], out, T)
        res = judge(eps, M)
        tags = [e["tags"] for e in eps]
        done[n] = {"HOTA": float(m["HOTA"]), "AssA": float(m["AssA"]), "IDSW": float(m["IDSW"]),
                   "ids_por_jugador": m["n_tr_ids"] / max(1, m["n_gt_ids"]), "cruces": res, "tags": tags}
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(done))
        ok = Counter(res)
        tot = sum(v for k, v in ok.items() if k != "sin datos")
        print(f"{seq:16s} {cam_name:8s} {n:40s} HOTA {m['HOTA']:.3f} cruces bien {ok['bien']}/{tot}", flush=True)


def tabla(outdir: Path):
    rows: dict = {}
    for fp in sorted((outdir / "res").glob("*.json")):
        cam = fp.stem.split("__")[1]
        for n, r in json.loads(fp.read_text()).items():
            g = rows.setdefault(cam, {}).setdefault(n, {"HOTA": [], "ids": [], "res": [], "tags": []})
            g["HOTA"].append(r["HOTA"])
            g["ids"].append(r["ids_por_jugador"])
            g["res"] += r["cruces"]
            g["tags"] += r["tags"]
    summary = {}
    for cam, d in rows.items():
        print(f"\n== cámara {cam}")
        groups = [("todos", lambda t: True), ("mismo equipo", lambda t: t["equipo"] == "mismo"),
                  ("distinto equipo", lambda t: t["equipo"] == "distinto"),
                  ("contacto", lambda t: t["sep"] == "contacto"), ("profundidad", lambda t: t["sep"] == "profundidad"),
                  ("tapado fuerte", lambda t: t["tapado"] == "fuerte"), ("largo ≥0,5 s", lambda t: t["dur"] == "largo")]
        print("celdas: % bien / % intercambio, n cruces")
        print(f"{'variante':42s} HOTA  ids/j  " + "  ".join(f"{g[:13]:>13s}" for g, _ in groups))
        for n, g in d.items():
            cells = []
            s = {"HOTA": float(np.mean(g["HOTA"])), "ids_por_jugador": float(np.mean(g["ids"]))}
            for gname, fn in groups:
                rr = [r for r, t in zip(g["res"], g["tags"]) if fn(t) and r != "sin datos"]
                pct = 100 * sum(r == "bien" for r in rr) / max(1, len(rr))
                sw = 100 * sum(r == "intercambio" for r in rr) / max(1, len(rr))
                s[gname] = {"bien_%": pct, "intercambio_%": sw, "n": len(rr)}
                cells.append(f"{pct:4.0f}/{sw:2.0f}% n{len(rr):<4d}")
            summary.setdefault(cam, {})[n] = s
            print(f"{n:42s} {s['HOTA']:.3f} {s['ids_por_jugador']:5.2f}  " + "  ".join(f"{c:>13s}" for c in cells))
    (outdir / "resumen.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["correr", "tabla"])
    ap.add_argument("--out", default="outputs/cruces")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--cams", nargs="+", default=["simulada"])
    ap.add_argument("--variantes", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if a.orden == "correr":
        names = a.variantes or list(VARIANTS)
        jobs = [(s, cam, names, str(out)) for s in LAB for cam in a.cams]
        with Pool(a.procs) as p:
            list(p.imap_unordered(task, jobs))
    tabla(out)


if __name__ == "__main__":
    main()
