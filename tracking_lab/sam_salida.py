"""¿Se puede combinar mejor SAM con v3? Dos medidas en la simulación (GT solo para medir, nada se ajusta):

1. **Dónde están los errores de v3:** qué parte de los cambios de id ocurre en los grupos donde actúa SAM (eventos de
   `grupos.eventos` con `GRUPO_ELEGIDO`, ±15 frames). Lo que pase fuera, SAM no lo puede arreglar.
2. **Acierto a la salida** (la medida fijada para validar cualquier pista de identidad, `grupos.acierto_salida`): para
   cada tramo que sale de un grupo, ¿a quién de los que entraron lo asigna? Re-ID `clean` (0,68 hasta ahora; hace falta
   ≥ 0,9) frente a SAM 3 y SAM 3.1: la máscara de SAM que cubre al que sale viene de una semilla, y esa semilla es la
   pista de v3 que entró.

3. **SAM solo para la decisión de salida** (`union`): la unión de `grupos.py` (configuración elegida en la
   simulación) con una rebaja `w` en el coste del enlace «tramo que entró → tramo que sale» que propone SAM. Si SAM
   no tiene al que sale, o lo da a alguien que no entró, decide la apariencia como siempre. `w` se elige en ELEGIR
   (HOTA 0,50–0,75 + IDF1, como la rejilla de `sam_contactos`) y se comprueba en COMPROBAR.

    python -m tracking_lab.sam_salida            # medidas 1 y 2
    python -m tracking_lab.sam_salida union      # medida 3
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys

from .asociacion import COMPROBAR, ELEGIR, SIM, cargar_sim
from .grupos import (GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, info_tramos, preparar, resumen,
                     unir_grupos, v3_cache)
from .oraculo_cortes import match_per_frame, pureza
from .sam_contactos import OUT, _iou

UNION = dict(w_app=2.0, w_pos=0.0, w_orig=1.0, beta=1.0)   # la elegida para grupos (docs/tracking/real_prueba1_grupos.json)
W_SAM = (0.25, 0.5, 1.0, 2.0, 4.0)


def cambios_en_grupo(c, out, lab, margen=15):
    """(cambios de id, de ellos cerca de un grupo): un cambio cuenta como «de grupo» si la pista vieja o la nueva
    tiene alguna fila en un grupo a ≤ `margen` frames."""
    M = match_per_frame(c["visible"], c["present"], out, c["T"])
    en_g = {}
    for t in np.unique(out[:, 1]).astype(int):
        k = np.nonzero((out[:, 1] == t) & (lab >= 0))[0]
        en_g[t] = np.sort(out[k, 0].astype(int))

    def cerca(t, f):
        a = en_g.get(int(t))
        if a is None or not len(a):
            return False
        j = np.searchsorted(a, f)
        return any(0 <= jj < len(a) and abs(a[jj] - f) <= margen for jj in (j - 1, j))
    n = g = 0
    for i in range(M.shape[1]):
        fs = np.nonzero(M[:, i] >= 0)[0]
        for f_prev, f in zip(fs, fs[1:]):
            a, b = M[f_prev, i], M[f, i]
            if a != b:
                n += 1
                g += int(cerca(a, f) or cerca(b, f))
    return n, g


def decision_sam(F, e, o, b, cand, adelante=5):
    """Pista de v3 sembrada cuya máscara de SAM cubre al tramo `b` al salir (primer frame con pareja en los
    `adelante` siguientes), o None si SAM no lo tiene."""
    G = F[(F[:, 0] == e) & (F[:, 7] > 0)]
    for f in range(b["f0"], b["f0"] + adelante):
        j = b["filas"][np.searchsorted(o[b["filas"], 0], f)] if f <= b["f1"] else None
        if j is None or int(o[j, 0]) != f:
            continue
        g = G[G[:, 1] == f]
        if not len(g):
            continue
        M = _iou(o[j:j + 1, 2:6], g[:, 3:7])[0]
        if M.max() >= 0.3:
            oid = int(g[M.argmax(), 2])
            x = [t for t in cand if t["pista"] == oid]
            return x[0] if x else "fuera"
    return None


def main(out_json=Path("outputs/sam/salida_sam.json")):
    res = {"clips": {}}
    tot = {}
    for n in ELEGIR + COMPROBAR:
        c, d, Ec, Hh, thr, Hs = cargar_sim(SIM / n, "clean")
        out = v3_cache(n, c, d, Ec, Hh, thr, Hs)
        lab = eventos(out, **GRUPO_ELEGIDO)
        geo = geometria_eventos(out, lab)
        cn, cg = cambios_en_grupo(c, out, lab)
        o, tr = cortar_grupos(out, lab, geo)
        info_tramos(o, tr, geo, d, Ec)
        pur = pureza(c, o)
        maj = {t["id"]: pur.get(t["id"], (0, 0, -1))[2] for t in tr}
        cach = {m: np.load(OUT / n / f"{m}.npz")["filas"] for m in ("sam3", "sam31") if (OUT / n / f"{m}.npz").exists()}
        r = {"cambios_id": cn, "cambios_en_grupo": cg, "casos": 0, "reid": 0, "azar": 0.0}
        for m in cach:
            r.update({f"{m}_decide": 0, f"{m}_acierta": 0, f"{m}_fuera": 0, f"{m}_reid_mismos": 0,
                      f"{m}_mas_reid": 0, f"{m}_o_reid": 0, f"{m}_coincide": 0, f"{m}_coincide_ok": 0,
                      f"{m}_discrepa": 0, f"{m}_discrepa_sam_ok": 0, f"{m}_discrepa_reid_ok": 0})
        for b in tr:
            e = b["ev_ini"]
            if e is None or b["lab"] >= 0 or maj[b["id"]] < 0 or b["app"] is None:
                continue
            cand = [x for x in tr if x["ev_fin"] == e and x["f1"] < b["f0"] and x["lab"] < 0 and x["app"] is not None
                    and maj[x["id"]] >= 0 and not (x["team"] >= 0 and b["team"] >= 0 and x["team"] != b["team"])]
            jug = {maj[x["id"]] for x in cand}
            if len(jug) < 2 or maj[b["id"]] not in jug:
                continue
            s = [float(x["app"] @ b["app"]) for x in cand]
            x_reid = cand[int(np.argmax(s))]
            ok_reid = maj[x_reid["id"]] == maj[b["id"]]
            r["casos"] += 1
            r["reid"] += int(ok_reid)
            r["azar"] += 1 / len(cand)
            for m, F in cach.items():
                x = decision_sam(F, e, o, b, cand)
                if x is None:                          # SAM no lo tiene: decide el re-ID
                    r[f"{m}_mas_reid"] += int(ok_reid)
                    r[f"{m}_o_reid"] += int(ok_reid)
                    continue
                r[f"{m}_decide"] += 1
                r[f"{m}_reid_mismos"] += int(ok_reid)  # re-ID en los mismos casos (también los «fuera»)
                if x == "fuera":                       # SAM lo da a alguien que no está entre los candidatos
                    r[f"{m}_fuera"] += 1
                    r[f"{m}_o_reid"] += int(ok_reid)   # variante: si SAM se sale de los candidatos, re-ID
                    continue
                ok = maj[x["id"]] == maj[b["id"]]
                r[f"{m}_acierta"] += int(ok)
                r[f"{m}_mas_reid"] += int(ok)
                r[f"{m}_o_reid"] += int(ok)
                if x is x_reid:
                    r[f"{m}_coincide"] += 1
                    r[f"{m}_coincide_ok"] += int(ok)
                else:
                    r[f"{m}_discrepa"] += 1
                    r[f"{m}_discrepa_sam_ok"] += int(ok)
                    r[f"{m}_discrepa_reid_ok"] += int(ok_reid)
        res["clips"][n] = r
        for k, v in r.items():
            tot[k] = tot.get(k, 0) + v
        print(n, r, flush=True)
    t = tot
    res["total"] = t
    res["resumen"] = {
        "cambios_en_grupo": round(t["cambios_en_grupo"] / t["cambios_id"], 3),
        "reid_acierto": round(t["reid"] / t["casos"], 3), "azar": round(t["azar"] / t["casos"], 3),
        **{f"{m}_{q}": round(v, 3) for m in ("sam3", "sam31") if f"{m}_decide" in t for q, v in (
            ("cobertura", t[f"{m}_decide"] / t["casos"]),
            ("acierto_donde_decide", t[f"{m}_acierta"] / max(1, t[f"{m}_decide"])),
            ("reid_en_esos_casos", t[f"{m}_reid_mismos"] / max(1, t[f"{m}_decide"])),
            ("fuera", t[f"{m}_fuera"] / max(1, t[f"{m}_decide"])),
            ("sam_y_si_no_reid", t[f"{m}_mas_reid"] / t["casos"]),
            ("sam_y_si_no_o_fuera_reid", t[f"{m}_o_reid"] / t["casos"]),
            ("coinciden", t[f"{m}_coincide"] / t["casos"]),
            ("acierto_si_coinciden", t[f"{m}_coincide_ok"] / max(1, t[f"{m}_coincide"])),
            ("discrepan", t[f"{m}_discrepa"] / t["casos"]),
            ("si_discrepan_acierta_sam", t[f"{m}_discrepa_sam_ok"] / max(1, t[f"{m}_discrepa"])),
            ("si_discrepan_acierta_reid", t[f"{m}_discrepa_reid_ok"] / max(1, t[f"{m}_discrepa"])))}}
    print(json.dumps(res["resumen"], indent=1))
    out_json.write_text(json.dumps(res, indent=1))


def decisiones(F, o, tr):
    """[(tramo, tramo que sale)] que propone SAM, sin GT: candidatos = todos los tramos de fuera que acabaron al
    entrar en ese grupo antes de que empiece el que sale. La unión encadena «antes → dentro → después» por la pista
    de v3, así que la rebaja va al último tramo de DENTRO del grupo de la pista sembrada (si no tiene, al de antes):
    premiar el salto directo «antes → después» deja huérfano el tramo de dentro."""
    idx = {t["id"]: i for i, t in enumerate(tr)}
    dec = []
    for b in tr:
        e = b["ev_ini"]
        if e is None or b["lab"] >= 0:
            continue
        cand = [x for x in tr if x["ev_fin"] == e and x["f1"] < b["f0"] and x["lab"] < 0]
        if not cand:
            continue
        x = decision_sam(F, e, o, b, cand)
        if x is None or x == "fuera":
            continue
        dentro = [t for t in tr if t["pista"] == x["pista"] and t["lab"] == e and t["f1"] < b["f0"]]
        a = max(dentro, key=lambda t: t["f1"]) if dentro else x
        dec.append((idx[a["id"]], idx[b["id"]]))
    return dec


def cmd_union(out_json=Path("outputs/sam/union_sam.json")):
    from .eval_real import track_quality
    claves = ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "IDF1", "cambios_id_por_jugador")
    res = {"union": UNION, "w_sam": W_SAM, "clips": {}}
    for n in ELEGIR + COMPROBAR:
        clip = cargar_sim(SIM / n, "clean")
        c = clip[0]
        out, lab, o, tr = preparar(n, clip, GRUPO_ELEGIDO)
        r = {"v3": resumen(track_quality(c, out)), "grupos": resumen(track_quality(c, unir_grupos(o, tr, **UNION)))}
        for m in ("sam3", "sam31"):
            F = np.load(OUT / n / f"{m}.npz")["filas"]
            dec = decisiones(F, o, tr)
            r[f"{m}_decisiones"] = len(dec)
            for w in W_SAM:
                X = np.zeros((len(tr), len(tr)))
                for a_, b_ in dec:
                    X[a_, b_] -= w
                r[f"{m}_w{w}"] = resumen(track_quality(c, unir_grupos(o, tr, extra=X, **UNION)))
        res["clips"][n] = r
        print(n, {k: (v["HOTA_050_075"] if isinstance(v, dict) else v) for k, v in r.items()}, flush=True)
    variantes = [k for k, v in res["clips"][ELEGIR[0]].items() if isinstance(v, dict)]
    for parte, ns in (("ELEGIR", ELEGIR), ("COMPROBAR", COMPROBAR)):
        res[parte] = {k: {q: round(float(np.mean([res["clips"][n][k][q] for n in ns])), 4) for q in claves}
                      for k in variantes}
    res["elegida"] = {}
    for m in ("sam3", "sam31"):
        k = max((f"{m}_w{w}" for w in W_SAM), key=lambda k: res["ELEGIR"][k]["HOTA_050_075"] + res["ELEGIR"][k]["IDF1"])
        res["elegida"][m] = k
    for parte in ("ELEGIR", "COMPROBAR"):
        for k in ["v3", "grupos"] + list(res["elegida"].values()):
            print(parte, f"{k:12s}", res[parte][k], flush=True)
    out_json.write_text(json.dumps(res, indent=1))


def cmd_union_real(cfg_json=Path("outputs/sam/union_sam.json"), out_json=Path("outputs/sam/union_sam_real.json")):
    """Medida ÚNICA en real con el modelo y el peso elegidos en ELEGIR (nada se ajusta aquí). Mismas detecciones,
    re-ID y v3 que `sam_contactos preparar` / `eval_reid_dorsal real`."""
    from .eval_detectores import CLIPS, alinear, dedup_clases, filtro_banda
    from .eval_real import load_real
    from .eval_render import crops_for
    from .eval_reid_dorsal import CACHE, DETS, UMBRAL, embeber, medidas
    from .team_classifier import fit_assign, region_features
    cfg = json.loads(cfg_json.read_text())
    res = {"union": UNION, "elegida": cfg["elegida"], "clips": {}}
    for clip in ("prueba1", "gotics"):
        C = CLIPS[clip]
        modelos = {m: k for m, k in cfg["elegida"].items() if (OUT / clip / f"{m}.npz").exists()}
        if not modelos:
            print(clip, "sin cachés de SAM", flush=True)
            continue
        src = Path(C["src"])
        c = load_real(Path(C["real"]))
        lp = Path(C["lines"])
        lines = json.loads(lp.read_text()) if lp.exists() else {}
        d = filtro_banda(alinear(np.load(DETS.format(clip=clip)), UMBRAL), lines, C["start"])
        d = d[dedup_clases(d)]
        X = crops_for(src / "frames30", d)
        d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
        E = embeber("clean", X, CACHE / f"{clip}_clean.npy")
        Ec = E - E.mean(0)
        Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        out = np.load(OUT / clip / "v3.npy")
        lab = eventos(out, **GRUPO_ELEGIDO)
        geo = geometria_eventos(out, lab)
        o, tr = cortar_grupos(out, lab, geo)
        info_tramos(o, tr, geo, d, Ec)
        r = {"v3": medidas(c, out, C["paso"], C["ignorar"]),
             "grupos": medidas(c, unir_grupos(o, tr, **UNION), C["paso"], C["ignorar"])}
        for m, k in modelos.items():
            w = float(k.split("_w")[1])
            dec = decisiones(np.load(OUT / clip / f"{m}.npz")["filas"], o, tr)
            X_ = np.zeros((len(tr), len(tr)))
            for a_, b_ in dec:
                X_[a_, b_] -= w
            r[k] = medidas(c, unir_grupos(o, tr, extra=X_, **UNION), C["paso"], C["ignorar"])
            r[f"{m}_decisiones"] = len(dec)
        res["clips"][clip] = r
        for k, v in r.items():
            if isinstance(v, dict):
                print(clip, f"{k:12s}", {q: v[q] for q in ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "IDF1",
                                                           "cambios_id_por_jugador")}, flush=True)
    out_json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"union": cmd_union, "real": cmd_union_real}.get(sys.argv[1] if sys.argv[1:] else "", main)()
