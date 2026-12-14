"""¿Hace SAM mejores cajas que v3 dentro de los montones? Diagnóstico en la simulación (GT solo para medir).

En cada frame con filas de v3 dentro de un grupo (`GRUPO_ELEGIDO`): cajas de v3 del grupo, cajas de las máscaras de
SAM (caché de `sam_contactos propagar`) y cajas visibles del GT de los jugadores que tocan el grupo (IoU ≥ 0,1 con
alguna caja de v3 del grupo). Emparejamiento húngaro por IoU con el GT (≥ 0,5 cuenta como encontrado):
- IoU con el GT de la caja de v3 y de la de SAM, para los jugadores que encuentran los dos;
- jugadores que v3 no encuentra y SAM sí (lo que SAM podría añadir), y cajas de v3 sin jugador (sobrantes) que SAM
  también tiene.

Y en el tracker (`probar`): (a) cambiar la caja de cada fila de v3 del grupo por la de SAM, o por la media de las dos,
cuando se emparejan con IoU ≥ τ; (b) añadir las cajas de SAM que no tocan ninguna de v3 (IoU < 0,3), con el id de la
pista sembrada si esa pista no tiene caja en ese frame. Sobre v3 y sobre lo mejor hasta ahora (grupos con la salida de
SAM 3, `sam_salida`). τ y el modo se eligen en ELEGIR (HOTA 0,50–0,75 + IDF1), se comprueban en COMPROBAR y se mide una
vez en prueba1 (`real`).

    python -m tracking_lab.sam_cajas            # diagnóstico
    python -m tracking_lab.sam_cajas probar     # en el tracker (simulación)
    python -m tracking_lab.sam_cajas real       # medida única en prueba1
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .asociacion import COMPROBAR, ELEGIR, SIM, cargar_sim
from .grupos import GRUPO_ELEGIDO, eventos, v3_cache
from .sam_contactos import OUT, _iou


def _empareja(G, B, umbral=0.5):
    """{índice GT: (índice B, IoU)} con húngaro por IoU, solo parejas ≥ umbral."""
    if not len(G) or not len(B):
        return {}
    M = _iou(G, B)
    r, c = linear_sum_assignment(-M)
    return {int(i): (int(j), float(M[i, j])) for i, j in zip(r, c) if M[i, j] >= umbral}


def diagnostico(n, modelos=("sam3", "sam31")):
    c, *_ = clip = cargar_sim(SIM / n, "clean")
    out = v3_cache(n, *clip)
    lab = eventos(out, **GRUPO_ELEGIDO)
    gr = out[lab >= 0]
    res = {}
    for m in modelos:
        p = OUT / n / f"{m}.npz"
        if not p.exists():
            continue
        F = np.load(p)["filas"]
        F = F[F[:, 7] > 0]
        iou_v, iou_s, solo_s, faltan, sobran, sobran_s = [], [], 0, 0, 0, 0
        for f in np.unique(gr[:, 0]).astype(int):
            if f >= c["T"]:
                continue
            V = gr[gr[:, 0] == f, 2:6]
            S = F[F[:, 1] == f, 3:7]
            pres = np.nonzero(c["present"][f])[0]
            G = c["visible"][f, pres]
            toca = _iou(G, V).max(1) >= 0.1 if len(G) else np.zeros(0, bool)
            G = G[toca]
            mv, ms = _empareja(G, V), _empareja(G, S)
            for i in range(len(G)):
                if i in mv and i in ms:
                    iou_v.append(mv[i][1])
                    iou_s.append(ms[i][1])
                elif i in ms:
                    solo_s += 1
                if i not in mv:
                    faltan += 1
            usadas = {j for j, _ in mv.values()}
            for j in range(len(V)):
                if j not in usadas:
                    sobran += 1
                    if len(S) and _iou(V[j:j + 1], S).max() >= 0.5:
                        sobran_s += 1
        iv, is_ = np.array(iou_v), np.array(iou_s)
        res[m] = {"pares": len(iv), "iou_v3": round(float(iv.mean()), 4), "iou_sam": round(float(is_.mean()), 4),
                  "v3_ge075": round(float((iv >= 0.75).mean()), 4), "sam_ge075": round(float((is_ >= 0.75).mean()), 4),
                  "sam_mejor": round(float((is_ > iv + 0.02).mean()), 4),
                  "v3_mejor": round(float((iv > is_ + 0.02).mean()), 4),
                  "mejor_de_los_dos": round(float(np.maximum(iv, is_).mean()), 4),
                  "media_de_las_dos": None,
                  "faltan_v3": faltan, "sam_las_tiene": solo_s, "sobran_v3": sobran, "sobran_que_sam_sigue": sobran_s}
    return res


def main(out_json=Path("outputs/sam/cajas_sam.json")):
    res = {}
    tot = {}
    for n in ELEGIR + COMPROBAR:
        res[n] = diagnostico(n)
        print(n, json.dumps(res[n]), flush=True)
        for m, r in res[n].items():
            t = tot.setdefault(m, {"pares": 0, "s_iv": 0.0, "s_is": 0.0, "s_v75": 0.0, "s_s75": 0.0, "faltan_v3": 0,
                                   "sam_las_tiene": 0, "sobran_v3": 0, "sobran_que_sam_sigue": 0})
            k = r["pares"]
            t["pares"] += k
            t["s_iv"] += r["iou_v3"] * k
            t["s_is"] += r["iou_sam"] * k
            t["s_v75"] += r["v3_ge075"] * k
            t["s_s75"] += r["sam_ge075"] * k
            for q in ("faltan_v3", "sam_las_tiene", "sobran_v3", "sobran_que_sam_sigue"):
                t[q] += r[q]
    resumen = {m: {"pares": t["pares"], "iou_v3": round(t["s_iv"] / t["pares"], 4),
                   "iou_sam": round(t["s_is"] / t["pares"], 4), "v3_ge075": round(t["s_v75"] / t["pares"], 4),
                   "sam_ge075": round(t["s_s75"] / t["pares"], 4),
                   "faltan_v3": t["faltan_v3"], "sam_las_tiene": t["sam_las_tiene"],
                   "sobran_v3": t["sobran_v3"], "sobran_que_sam_sigue": t["sobran_que_sam_sigue"]}
               for m, t in tot.items()}
    print(json.dumps(resumen, indent=1))
    out_json.write_text(json.dumps({"clips": res, "resumen": resumen}, indent=1))


def cambiar_cajas(out, lab, F, tau, modo):
    """Filas de v3 dentro de un grupo con la caja de SAM (o la media de las dos) si se emparejan con IoU ≥ τ."""
    o = out.copy()
    F = F[F[:, 7] > 0]
    ig = np.nonzero(lab >= 0)[0]
    fr = out[ig, 0].astype(int)
    for f in np.unique(fr):
        S = F[F[:, 1] == f, 3:7]
        if not len(S):
            continue
        k = ig[fr == f]
        for i, (j, _) in _empareja(out[k, 2:6], S, tau).items():
            o[k[i], 2:6] = S[j] if modo == "sam" else (out[k[i], 2:6] + S[j]) / 2
    return o


def anadir(out, lab, F, max_iou=0.3):
    """Cajas de SAM que no tocan ninguna caja de v3 en su frame, con el id sembrado (la pista de v3 que entró) si esa
    pista no tiene ya caja en ese frame. Devuelve (salida, etiquetas de grupo) con las filas nuevas al final."""
    F = F[F[:, 7] > 0]
    nuevas, labs = [], []
    por_f = {}
    for i, f in enumerate(out[:, 0].astype(int)):
        por_f.setdefault(f, []).append(i)
    for e, f, oid, *b in F[:, :7]:
        f, oid = int(f), int(oid)
        k = por_f.get(f, [])
        if any(int(out[i, 1]) == oid for i in k):
            continue
        if k and _iou(np.array([b]), out[k, 2:6]).max() >= max_iou:
            continue
        nuevas.append([f, oid, *b])
        labs.append(int(e))
    if not nuevas:
        return out, lab
    o = np.vstack([out, np.array(nuevas, float)])
    return o, np.concatenate([lab, np.array(labs)])


MODOS = [("sam", t) for t in (0.3, 0.5, 0.7)] + [("media", t) for t in (0.3, 0.5, 0.7)]


def _variantes(c_or_none, out, lab, F, final_de, medir):
    """{nombre: métricas}. `final_de(out, lab)` = grupos con la salida de SAM 3 sobre esa salida de v3."""
    r = {"v3": medir(out), "final": medir(final_de(out, lab))}
    for modo, t in MODOS:
        o = cambiar_cajas(out, lab, F, t, modo)
        r[f"v3_cajas_{modo}_{t}"] = medir(o)
        r[f"final_cajas_{modo}_{t}"] = medir(cambiar_cajas(final_de(out, lab), lab, F, t, modo))
    oa, la = anadir(out, lab, F)
    r["v3_anadir"] = medir(oa)
    r["final_anadir"] = medir(final_de(oa, la))
    return r


def _final_sim(n, d, Ec, F31=None):
    """Grupos con la salida de SAM 3 (peso elegido en `sam_salida union`) para una salida de v3 cualquiera."""
    from .grupos import cortar_grupos, geometria_eventos, info_tramos, unir_grupos
    from .sam_salida import UNION, decisiones
    w = float(json.loads(Path("outputs/sam/union_sam.json").read_text())["elegida"]["sam3"].split("_w")[1])
    F3 = np.load(OUT / n / "sam3.npz")["filas"]

    def f(out, lab):
        geo = geometria_eventos(out, lab)
        o, tr = cortar_grupos(out, lab, geo)
        info_tramos(o, tr, geo, d, Ec)
        X = np.zeros((len(tr), len(tr)))
        for a_, b_ in decisiones(F3, o, tr):
            X[a_, b_] -= w
        return unir_grupos(o, tr, extra=X, **UNION)
    return f


def _sufijo(modelo):
    return "" if modelo == "sam3" else f"_{modelo}"


def cmd_probar(modelo="sam3"):
    """Las cajas salen de `modelo`; la salida de los grupos («final») sigue siendo la de SAM 3."""
    from .eval_real import track_quality
    from .grupos import resumen
    out_json = Path(f"outputs/sam/cajas_sam{_sufijo(modelo)}_probar.json")
    claves = ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "DetA", "AssA", "IDF1", "cambios_id_por_jugador")
    res = {"modelo_cajas": modelo, "clips": {}}
    for n in ELEGIR + COMPROBAR:
        clip = cargar_sim(SIM / n, "clean")
        c, d, Ec = clip[0], clip[1], clip[2]
        out = v3_cache(n, *clip)
        lab = eventos(out, **GRUPO_ELEGIDO)
        F = np.load(OUT / n / f"{modelo}.npz")["filas"]
        # filas añadidas por `anadir` llevan d/Ec de nadie: info_tramos solo usa las filas que casan con detecciones
        r = _variantes(c, out, lab, F, _final_sim(n, d, Ec), lambda o: resumen(track_quality(c, o)))
        res["clips"][n] = r
        print(n, {k: v["HOTA_050_075"] for k, v in r.items()}, flush=True)
    var = list(res["clips"][ELEGIR[0]])
    for parte, ns in (("ELEGIR", ELEGIR), ("COMPROBAR", COMPROBAR)):
        res[parte] = {k: {q: round(float(np.mean([res["clips"][n][k][q] for n in ns])), 4) for q in claves}
                      for k in var}
    res["elegida"] = {}
    for base in ("v3", "final"):
        cand = [k for k in var if k.startswith(base + "_")]
        res["elegida"][base] = max(cand, key=lambda k: res["ELEGIR"][k]["HOTA_050_075"] + res["ELEGIR"][k]["IDF1"])
    for parte in ("ELEGIR", "COMPROBAR"):
        for k in var:
            print(parte, f"{k:22s}", res[parte][k], flush=True)
    print("elegida", res["elegida"])
    out_json.write_text(json.dumps(res, indent=1))


def cmd_real(modelo="sam3"):
    """Medida ÚNICA en real con lo elegido en ELEGIR, en los clips que tienen caché de `modelo`. «final» (grupos con
    la salida de SAM 3) solo donde hay caché de SAM 3 (prueba1)."""
    from .eval_detectores import CLIPS, alinear, dedup_clases, filtro_banda
    from .eval_real import load_real
    from .eval_render import crops_for
    from .eval_reid_dorsal import CACHE, DETS, UMBRAL, embeber, medidas
    from .team_classifier import fit_assign, region_features
    s = _sufijo(modelo)
    eleg = json.loads(Path(f"outputs/sam/cajas_sam{s}_probar.json").read_text())["elegida"]
    res = {"modelo_cajas": modelo, "elegida": eleg}
    for clip in ("prueba1", "gotics"):
        if not (OUT / clip / f"{modelo}.npz").exists():
            print(clip, "sin caché de", modelo, flush=True)
            continue
        C = CLIPS[clip]
        src = Path(C["src"])
        c = load_real(Path(C["real"]))
        lp = Path(C["lines"])
        d = filtro_banda(alinear(np.load(DETS.format(clip=clip)), UMBRAL), json.loads(lp.read_text())
                         if lp.exists() else {}, C["start"])
        d = d[dedup_clases(d)]
        X = crops_for(src / "frames30", d)
        d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
        E = embeber("clean", X, CACHE / f"{clip}_clean.npy")
        Ec = E - E.mean(0)
        Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        out = np.load(OUT / clip / "v3.npy")
        lab = eventos(out, **GRUPO_ELEGIDO)
        F = np.load(OUT / clip / f"{modelo}.npz")["filas"]
        medir = lambda o: medidas(c, o, C["paso"], C["ignorar"])       # noqa: E731,B023
        hay_final = (OUT / clip / "sam3.npz").exists()
        final_de = _final_sim(clip, d, Ec) if hay_final else None
        r = {"v3": medir(out)}
        if hay_final:
            r["final"] = medir(final_de(out, lab))
        for base, k in eleg.items():
            if base == "final" and not hay_final:
                continue
            modo, t = k.split("_")[-2], float(k.split("_")[-1])
            o = out if base == "v3" else final_de(out, lab)
            r[k] = medir(cambiar_cajas(o, lab, F, t, modo))
        res[clip] = r
        for k, v in r.items():
            print(clip, f"{k:22s}", {q: v[q] for q in ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "DetA", "AssA",
                                                       "IDF1", "cambios_id_por_jugador")}, flush=True)
    Path(f"outputs/sam/cajas_sam{s}_real.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if sys.argv[1:] else ""
    mod = sys.argv[2] if sys.argv[2:] else "sam3"
    {"probar": lambda: cmd_probar(mod), "real": lambda: cmd_real(mod)}.get(cmd, main)()
