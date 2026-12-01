"""Batería de experimentos del laboratorio (sin render) y generación del informe.

    python -m tracking_lab.experiments --out outputs/lab_v1 --seeds 0 1 2

Genera secuencias para cada escenario, ejecuta todas las variantes de tracker (incluidas las de
oráculo), barre el nivel de ruido del detector y la duración de los rucks, y escribe un informe
en Markdown con tablas y gráficas.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rucksim.boxsim.noise import DetectorNoise, simulate_detections
from rucksim.boxsim.render import BoxGT
from rucksim.pipeline import generate_sequence, load_scenario, load_sequence

from .eval.metrics import GAP_LABELS
from .run import VARIANTS, evaluate_sequence

SCENARIOS = ["partido", "rucks", "mele", "touche_maul", "patadas"]
V2 = ["pitch-v2", "pitch-v2@det-gt,cam-gt"]
V1 = [v for v in VARIANTS if v not in V2]
MAIN_METRICS = ["HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "ids_por_jugador"]


def cached_eval(sd: Path, name: str, **kw):
    """Evalúa una secuencia o reutiliza el resultado guardado (permite reanudar)."""
    fp = sd / f"{name}.json"
    if fp.exists():
        return json.loads(fp.read_text())
    r = evaluate_sequence(sd, **kw)
    fp.write_text(json.dumps(r, default=float))
    return json.loads(fp.read_text())


def _mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def aggregate(results: dict) -> dict:
    """results[seq][variant] -> media por variante."""
    agg = {}
    for seq, rows in results.items():
        for var, m in rows.items():
            a = agg.setdefault(var, {"_n": 0})
            a["_n"] += 1
            for k in MAIN_METRICS:
                a.setdefault(k, []).append(m[k])
            for ev, (s, n) in m["eventos"].items():
                a.setdefault(f"ev_{ev}", []).append(s if n else None)
            for cause, d in m["huecos"].items():
                for lab, (s, n) in d.items():
                    a.setdefault(f"gap_{cause}_{lab}", []).append(s if n else None)
    return {var: {k: (_mean(v) if isinstance(v, list) else v) for k, v in a.items()} for var, a in agg.items()}


def fmt(x, k=""):
    if x is None or not np.isfinite(x):
        return "–"
    if k in ("IDSW",):
        return f"{x:.0f}"
    if k == "ids_por_jugador":
        return f"{x:.1f}"
    return f"{x:.2f}"


def table(agg, variants, cols, headers=None):
    headers = headers or cols
    s = "| variante | " + " | ".join(headers) + " |\n|---|" + "---|" * len(cols) + "\n"
    for v in variants:
        if v in agg:
            s += f"| `{v}` | " + " | ".join(fmt(agg[v].get(c), c) for c in cols) + " |\n"
    return s


def height_sweep(out: Path, seeds, t0=None):
    """Altura de la cámara (m) frente a calidad del tracking, mismo partido y misma semilla."""
    t0 = t0 or time.time()
    base = load_scenario("configs/scenarios/partido.yaml")
    res = {}
    for h in (3.0, 5.0, 8.0, 12.0):
        rows, vis = {}, []
        for seed in seeds:
            scn = json.loads(json.dumps(base))
            scn["camera"] = {**scn.get("camera", {}), "height_m": [h, h + 0.01], "setback": [8.0, 8.01]}
            scn["tactical"]["duration_s"] = 90
            sd = out / "seqs" / f"altura{h:g}_s{seed}"
            if not (sd / "dets_perfect.npy").exists():
                generate_sequence(scn, seed, sd, export=False)
            rows[str(sd)] = cached_eval(sd, "metrics_altura", variants=["bytetrack+cmc", "pitch-v2",
                                                                        "pitch-v2@det-gt,cam-gt"], seed=seed)
            b = BoxGT.load(sd / "boxes.npz")
            pres = b.present()[:, :30]
            vis.append(float(b.vis[:, :30][pres].mean()))
        agg = aggregate(rows)
        agg["_vis_media"] = float(np.mean(vis))
        res[h] = agg
        print(f"[{time.time() - t0:6.0f}s] altura {h} m ok", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--skip-sweeps", action="store_true")
    ap.add_argument("--only-height", action="store_true", help="solo el barrido de altura (+ informe)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    allres = {}
    if a.only_height:
        prev = json.loads((out / "barridos.json").read_text()) if (out / "barridos.json").exists() else {}
        allres = json.loads((out / "resultados.json").read_text())
        for scn, res in allres.items():
            for sd in res:
                res[sd].update(cached_eval(Path(sd), "metrics_v2", variants=V2))
        prev["altura"] = height_sweep(out, a.seeds[:2], t0)
        (out / "barridos.json").write_text(json.dumps(prev, indent=1, default=float))
        (out / "resultados.json").write_text(json.dumps(allres, indent=1, default=float))
        write_report(out, allres, prev)
        return
    for scn_name in a.scenarios:
        scn = load_scenario(f"configs/scenarios/{scn_name}.yaml")
        res = {}
        for seed in a.seeds:
            sd = out / "seqs" / f"{scn_name}_s{seed}"
            if not (sd / "boxes.npz").exists():
                generate_sequence(scn, seed, sd, export=False)
            res[str(sd)] = cached_eval(sd, "metrics", variants=V1, seed=seed)
            res[str(sd)].update(cached_eval(sd, "metrics_v2", variants=V2, seed=seed))
            print(f"[{time.time() - t0:6.0f}s] {scn_name} s{seed} ok", flush=True)
        allres[scn_name] = res
        (out / "resultados.json").write_text(json.dumps(allres, indent=1, default=float))

    sweeps = {}
    if not a.skip_sweeps:
        # 1) nivel de ruido del detector (sobre las secuencias de 'partido')
        noise = {}
        for lvl in (0.0, 0.5, 1.0, 1.5, 2.0):
            rows = {}
            for seed in a.seeds:
                sd = out / "seqs" / f"partido_s{seed}"
                sim, cam, gt, _ = load_sequence(sd)
                if not (sd / f"dets_lvl{lvl}.npy").exists():
                    d = simulate_detections(sim, cam, gt, DetectorNoise(level=lvl, seed=seed + 99))
                    np.save(sd / f"dets_lvl{lvl}.npy", d)
                for var, det_name in (("bytetrack+cmc", f"lvl{lvl}"), ("pitch", f"lvl{lvl}")):
                    VARIANTS[f"{var}#{det_name}"] = (VARIANTS[var][0], det_name, VARIANTS[var][2])
                r = cached_eval(sd, f"metrics_lvl{lvl}", variants=[f"bytetrack+cmc#lvl{lvl}", f"pitch#lvl{lvl}"],
                                seed=seed)
                rows[str(sd)] = r
            noise[lvl] = aggregate(rows)
            print(f"[{time.time() - t0:6.0f}s] ruido {lvl} ok", flush=True)
        sweeps["ruido"] = noise
        # 2) duración del ruck
        ruck = {}
        base = load_scenario("configs/scenarios/rucks.yaml")
        for dur in (2.0, 4.0, 7.0, 10.0):
            rows = {}
            for seed in a.seeds[:2]:
                scn = json.loads(json.dumps(base))
                scn["tactical"]["ruck_duration"] = [dur, dur + 0.01]
                scn["tactical"]["duration_s"] = 90
                sd = out / "seqs" / f"ruckdur{dur}_s{seed}"
                if not (sd / "boxes.npz").exists():
                    generate_sequence(scn, seed, sd, export=False)
                rows[str(sd)] = cached_eval(sd, "metrics_ruck", variants=["bytetrack+cmc", "pitch",
                                                                          "pitch@det-gt,cam-gt"], seed=seed)
            ruck[dur] = aggregate(rows)
            print(f"[{time.time() - t0:6.0f}s] ruck {dur}s ok", flush=True)
        sweeps["ruck"] = ruck
    if not a.skip_sweeps or a.only_height:
        sweeps["altura"] = height_sweep(out, a.seeds[:2], t0)
    (out / "barridos.json").write_text(json.dumps(sweeps, indent=1, default=float))
    write_report(out, allres, sweeps)
    print(f"terminado en {time.time() - t0:.0f}s")


def write_report(out: Path, allres: dict, sweeps: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = out / "img"
    img.mkdir(exist_ok=True)
    order = list(VARIANTS)
    order = [v for v in order if "#" not in v]
    lines = ["# Laboratorio de tracking v1 — resultados sin render (capa A')\n",
             "Secuencias sintéticas de 120 s a 30 fps vistas por un móvil en la grada (3–8 m de altura, "
             "paneo + zoom). Cajas de verdad = **parte visible** (política de etiquetado acordada); un jugador "
             "cuenta como etiquetado si su visibilidad ≥ 10 % y su parte visible ≥ 40 px.\n",
             "Variantes con `@det-gt` usan detecciones perfectas y con `@cam-gt` la cámara exacta "
             "(experimentos oráculo). Sin `@cam-gt`, la cámara/homografía lleva un error de calibración "
             "suave (~0.25° y ~1.5 % de zoom).\n"]
    overall = {}
    for scn, res in allres.items():
        agg = aggregate(res)
        overall[scn] = agg
        lines.append(f"\n## Escenario `{scn}` ({len(res)} semillas)\n")
        lines.append(table(agg, order, MAIN_METRICS,
                           ["HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "IDs/jugador"]))
        evs = sorted({k for v in agg.values() for k in v if k.startswith("ev_")})
        if evs:
            lines.append("\nSupervivencia de ID al salir de cada evento (fracción de participantes que conserva su ID):\n\n")
            lines.append(table(agg, order, evs, [e[3:] for e in evs]))
    # curva de huecos (todas las secuencias juntas)
    allrows = {k: v for res in allres.values() for k, v in res.items()}
    agg_all = aggregate(allrows)
    lines.append("\n## Supervivencia de ID tras desaparecer (todas las secuencias)\n")
    for cause, title in (("occlusion", "por oclusión"), ("out_of_frame", "por salir de plano")):
        cols = [f"gap_{cause}_{l}" for l in GAP_LABELS]
        lines.append(f"\n**Desaparición {title}** (fracción que recupera el mismo ID):\n\n")
        lines.append(table(agg_all, order, cols, GAP_LABELS))
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for v in ("bytetrack", "bytetrack+cmc", "pitch", "pitch@det-gt,cam-gt"):
            if v in agg_all:
                ax.plot(GAP_LABELS, [agg_all[v].get(c, np.nan) for c in cols], marker="o", label=v)
        ax.set_ylim(0, 1)
        ax.set_ylabel("ID conservado")
        ax.set_xlabel("duración de la desaparición")
        ax.set_title(f"Desaparición {title}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(img / f"huecos_{cause}.png", dpi=130)
        plt.close(fig)
        lines.append(f"\n![huecos {cause}](img/huecos_{cause}.png)\n")
    if sweeps.get("ruido"):
        lines.append("\n## Barrido: calidad del detector\n\n`level` 0 = perfecto, 1 = por defecto, 2 = muy ruidoso.\n\n")
        lines.append("| nivel | HOTA bytetrack+cmc | HOTA pitch | IDF1 bytetrack+cmc | IDF1 pitch |\n|---|---|---|---|---|\n")
        xs, yb, yp = [], [], []
        for lvl, agg in sweeps["ruido"].items():
            b = agg.get(f"bytetrack+cmc#lvl{lvl}", {})
            p = agg.get(f"pitch#lvl{lvl}", {})
            lines.append(f"| {lvl} | {fmt(b.get('HOTA'))} | {fmt(p.get('HOTA'))} | {fmt(b.get('IDF1'))} | {fmt(p.get('IDF1'))} |\n")
            xs.append(float(lvl))
            yb.append(b.get("IDF1", np.nan))
            yp.append(p.get("IDF1", np.nan))
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(xs, yb, marker="o", label="bytetrack+cmc")
        ax.plot(xs, yp, marker="o", label="pitch")
        ax.set_xlabel("nivel de ruido del detector")
        ax.set_ylabel("IDF1")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(img / "ruido.png", dpi=130)
        plt.close(fig)
        lines.append("\n![ruido](img/ruido.png)\n")
    if sweeps.get("ruck"):
        lines.append("\n## Barrido: duración de los rucks\n\nSupervivencia de ID de los participantes al salir del ruck.\n\n")
        lines.append("| duración (s) | bytetrack+cmc | pitch | pitch (det+cam perfectas) |\n|---|---|---|---|\n")
        for dur, agg in sweeps["ruck"].items():
            vals = [agg.get(v, {}).get("ev_ruck") for v in ("bytetrack+cmc", "pitch", "pitch@det-gt,cam-gt")]
            lines.append(f"| {dur} | " + " | ".join(fmt(x) for x in vals) + " |\n")
    if sweeps.get("altura"):
        lines.append("\n## Barrido: altura de la cámara\n\nMismo partido y mismas semillas; cámara a 8 m de la banda, "
                     "a la altura del medio campo.\n\n")
        lines.append("| altura (m) | visibilidad media | HOTA bytetrack+cmc | HOTA pitch-v2 | IDF1 pitch-v2 | "
                     "HOTA pitch-v2 (det+cam perfectas) | supervivencia ruck pitch-v2 |\n|---|---|---|---|---|---|---|\n")
        for h, agg in sweeps["altura"].items():
            b = agg.get("bytetrack+cmc", {})
            p = agg.get("pitch-v2", {})
            o = agg.get("pitch-v2@det-gt,cam-gt", {})
            lines.append(f"| {float(h):g} | {fmt(agg.get('_vis_media'))} | {fmt(b.get('HOTA'))} | {fmt(p.get('HOTA'))} | "
                         f"{fmt(p.get('IDF1'))} | {fmt(o.get('HOTA'))} | {fmt(p.get('ev_ruck'))} |\n")
    (out / "informe.md").write_text("".join(lines))


if __name__ == "__main__":
    main()
