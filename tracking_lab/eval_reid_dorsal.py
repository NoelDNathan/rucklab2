"""Medir re-ID nuevos frente a `clean` sin tocar nada más (solo medir).

- `sim`: embeddings de los recortes de los 8 clips sintéticos (`outputs/tanda6/sim/<clip>/crops_local.npy`) para
  `grupos salida --emb <nombre>` (acierto a la salida de los grupos). Aquí se puede elegir.
- `real`: los dos partidos etiquetados (prueba1, Gòtics) con el detector de la receta 1 (tanda 7) y el mismo sistema
  que `eval_detectores.medir`; solo cambia el re-ID. Por modelo: v3, v3 + grupos (configuración elegida en la
  simulación, `docs/tracking/sim_grupos.json`) y el acierto a la salida de los grupos con el GT. Nada se ajusta aquí.

    python -m tracking_lab.eval_reid_dorsal sim --modelo outputs/reid_dorsal/dorsal.pt --nombre dorsal
    python -m tracking_lab.eval_reid_dorsal real --modelos clean outputs/reid_dorsal/dorsal.pt \
        --out docs/tracking/real_reid_dorsal.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .asociacion import COMPROBAR, ELEGIR, T6
from .eval_detectores import (
    CLIPS,
    REID,
    alinear,
    dedup_clases,
    filtro_banda,
    quitar_ignoradas,
)

DETS = "outputs/tanda7/dets/D1_{clip}.npy"
UMBRAL = "outputs/vast/tanda4/tanda4_umbral_sim.json"
CACHE = Path("outputs/reid_dorsal/emb")


def nombre_de(m):
    return "clean" if m == "clean" else Path(m).stem


def embebedor(m):
    dev = os.environ.get("RUCKSIM_TORCH_DEVICE", "cpu")
    if m == "clean":
        from .reid_rucklab import RucklabReID
        return RucklabReID(REID, device=dev).embed
    from .train_reid_tramos import ReIDTramos
    return ReIDTramos(m, device=dev).embed


def embeber(m, X, cache):
    if cache.exists():
        E = np.load(cache)
        if len(E) == len(X):
            return E
    t = time.time()
    f = embebedor(m)        # por lotes: `RucklabReID.embed` prepara todo de golpe (68 k recortes ≈ 20 GB en float)
    E = np.concatenate([f(X[i:i + 2048]) for i in range(0, len(X), 2048)])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, E)
    print(f"  {cache.name}: {len(X)} recortes en {time.time() - t:.0f} s", flush=True)
    return E


def cmd_sim(a):
    for n in ELEGIR + COMPROBAR:
        dst = T6 / "emb" / f"sim_{n}_{a.nombre}.npy"
        if dst.exists():
            continue
        X = np.load(T6 / "sim" / n / "crops_local.npy", mmap_mode="r")
        t = time.time()
        f = embebedor(a.modelo)
        E = np.concatenate([f(np.asarray(X[i:i + 2048])) for i in range(0, len(X), 2048)])
        np.save(dst, E.astype(np.float32))
        print(f"{n}: {len(X)} recortes en {time.time() - t:.0f} s", flush=True)


def medidas(c, o, paso, ignorar):
    from .eval_real import track_quality
    from .eval_real30 import to10
    from .grupos import resumen
    o10 = to10(o, paso)
    o10 = o10[o10[:, 0] < c["T"]]
    o10 = quitar_ignoradas(o10, c, ignorar)
    q = track_quality(c, o10)
    r = resumen(q)              # HOTA_050_075 (principal), HOTA@0.5, HOTA@0.75, IDF1, cambios… (y HOTA de referencia)
    r["HOTA_alfa"] = [round(x, 4) for x in q["HOTA_alfa"]]
    return r


def cmd_real(a):
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import image_cmc, load_real
    from .eval_real30 import to10
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_render import crops_for
    from .grupos import (
        acierto_salida,
        cortar_grupos,
        eventos,
        geometria_eventos,
        info_tramos,
        unir_grupos,
    )
    from .oraculo_cortes import pureza
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    cfg = json.loads(Path(a.config).read_text())["elegida"]
    res = {"config": cfg, "detector": DETS, "clips": {}}
    for clip in a.clips:
        C = CLIPS[clip]
        src = Path(C["src"])
        c = load_real(Path(C["real"]))
        fr = sorted((src / "frames30").glob("*.jpg"))
        c30 = {"T": len(fr), "frames": fr, "fps": 30}
        t = time.time()
        Hs = image_cmc(fr)
        lp = Path(C["lines"])
        lines = json.loads(lp.read_text()) if lp.exists() else {}
        d = filtro_banda(alinear(np.load(DETS.format(clip=clip)), UMBRAL), lines, C["start"])
        k = dedup_clases(d)
        d = d[k]
        X = crops_for(src / "frames30", d)
        d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
        Hh = hist_embed(X)
        print(f"{clip}: {len(d)} cajas, preparado en {time.time() - t:.0f} s", flush=True)
        res["clips"][clip] = {}
        for m in a.modelos:
            nm = nombre_de(m)
            E = embeber(m, X, CACHE / f"{clip}_{nm}.npy")
            Ec = E - E.mean(0)
            Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
            thr, _ = eer_threshold(*self_pairs(d, Ec))
            out = np.asarray(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), float)[:, :6]
            lab = eventos(out, **cfg["grupo"])
            geo = geometria_eventos(out, lab)
            o, tramos = cortar_grupos(out, lab, geo)
            info_tramos(o, tramos, geo, d, Ec)
            o10 = to10(o, C["paso"])
            pur = pureza(c, o10[o10[:, 0] < c["T"]])
            maj = {tr["id"]: pur.get(tr["id"], (0, 0, -1))[2] for tr in tramos}
            ok, n, az = acierto_salida(o, tramos, maj)
            r = {"salida": {"aciertos": ok, "casos": n, "acierto": round(ok / max(n, 1), 3),
                            "azar": round(az / max(n, 1), 3)},
                 "v3": medidas(c, out, C["paso"], C["ignorar"]),
                 "grupos": medidas(c, unir_grupos(o, tramos, **cfg["union"]), C["paso"], C["ignorar"])}
            res["clips"][clip][nm] = r
            print(f"{clip:8s} {nm:14s} salida {ok}/{n} = {ok / max(n, 1):.3f} (azar {az / max(n, 1):.3f})", flush=True)
            for s in ("v3", "grupos"):
                q = r[s]
                print(f"{'':23s} {s:6s} HOTA@0,5 {q['HOTA@0.5']:.3f} HOTA {q['HOTA']:.3f} AssA {q['AssA']:.3f} "
                      f"IDF1 {q['IDF1']:.3f} cambios/j {q['cambios_id_por_jugador']:.2f}", flush=True)
            Path(a.out).write_text(json.dumps(res, indent=1))
    # medias de los dos partidos
    res["media"] = {}
    nms = [nombre_de(m) for m in a.modelos]
    for nm in nms:
        v = [res["clips"][cl][nm] for cl in a.clips]
        res["media"][nm] = {
            "salida": round(sum(x["salida"]["aciertos"] for x in v) / max(sum(x["salida"]["casos"] for x in v), 1), 3),
            **{f"{s}_{q}": round(float(np.mean([x[s][q] for x in v])), 4)
               for s in ("v3", "grupos") for q in ("HOTA@0.5", "HOTA", "IDF1", "cambios_id_por_jugador")}}
        print("MEDIA", nm, res["media"][nm], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--modelo", required=True)
    p.add_argument("--nombre", required=True)
    p = sub.add_parser("real")
    p.add_argument("--modelos", nargs="+", required=True, help="«clean» o rutas .pt de train_reid_*")
    p.add_argument("--clips", nargs="+", default=["prueba1", "gotics"])
    p.add_argument("--config", default="docs/tracking/sim_grupos.json")
    p.add_argument("--out", default="docs/tracking/real_reid_dorsal.json")
    a = ap.parse_args()
    {"sim": cmd_sim, "real": cmd_real}[a.cmd](a)


if __name__ == "__main__":
    main()
