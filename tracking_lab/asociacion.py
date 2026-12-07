"""Fase 1 de la asociación: cortar las pistas en los contactos y unir los tramos, todo elegido en la simulación.

Techo medido en el clip real (`oraculo_cortes`): cortar en los contactos y unir perfecto daría HOTA 0,649 frente a
0,532. Aquí se hace de verdad:

1. **Cortes** (`cortar_v2`): al entrar y salir de un contacto (como el oráculo), en huecos, y además dentro de los
   contactos cuando cambia con quién se toca la caja o cuando la caja salta de sitio o de tamaño.
2. **Unión global** (`unir`): el final de cada tramo con el principio de otro posterior, con un coste de
   movimiento (posición prevista en la imagen estabilizada), apariencia (prototipo de re-ID del tramo) y hueco, y la
   opción de «no unir» con precio β (sin ella el húngaro fuerza uniones malas). Emparejar finales con principios
   uno a uno es el recubrimiento por caminos de coste mínimo: la solución global, no voraz.

Todos los umbrales y pesos se eligen con los clips sintéticos de la tanda 4 (mitad para elegir, mitad para
comprobar). El clip real etiquetado solo se mide una vez al final.

    python -m tracking_lab.asociacion sim --emb clean        # diagnóstico y rejilla en la simulación
    python -m tracking_lab.asociacion real --config docs/tracking/asociacion_elegida.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .stitch_img import _to_ref, cumulative
from .trackers.kalman import iou_matrix

SIM = Path("outputs/tanda4/clips/renders")       # GT, frames30 y escena de cada clip
T6 = Path("outputs/tanda6")
ELEGIR = ["partido_s4600", "partido_s4600_B", "rucks_s4601", "rucks_s4601_B"]
COMPROBAR = ["mele_s4602", "mele_s4602_B", "touche_maul_s4603", "touche_maul_s4603_B"]


# ------------------------------------------------------------------------------------------------ datos
def cargar_sim(rd: Path, emb: str):
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult

    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    present = gt.present(0.1, 40.0)
    kind = np.array([a["kind"] for a in sim.agents])
    present[:, kind != 0] = False
    vis = np.where(present[..., None], gt.visible, np.nan).astype(np.float32)
    fr = sorted((rd / "frames30").glob("*.jpg"))
    c = {"T": vis.shape[0], "visible": vis, "present": present, "frames": fr, "fps": 30,
         "cls": np.where(kind == 0, 1, 0), "team_gt": np.array([a["team"] for a in sim.agents])}
    t6 = T6 / "sim" / rd.name                    # detecciones y homografías de la GPU (tanda 6)
    d = np.load(t6 / "dets30_final.npy")
    d[:, 6], _ = fit_assign(d, region_features(rd / "frames30", d))
    Hs = [None] + list(np.load(t6 / "Hs.npy"))[1:]
    E = np.load(T6 / "emb" / f"sim_{rd.name}_{emb}.npy").astype(np.float32)
    assert len(E) == len(d), (rd.name, len(E), len(d))
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    cache = t6 / "crops_local.npy"
    if not cache.exists():
        from .eval_render import crops_for
        np.save(cache, crops_for(rd / "frames30", d))
    Hh = hist_embed(np.load(cache))
    return c, d, Ec, Hh, thr, Hs


# ------------------------------------------------------------------------------------------------ cortes
def _caja_grande(B, crece):
    B = B.copy()
    w, h = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
    B[:, 0] -= crece / 2 * w
    B[:, 2] += crece / 2 * w
    B[:, 1] -= crece / 2 * h
    B[:, 3] += crece / 2 * h
    return B


def contactos_pareja(out, crece=0.10):
    """Por fila: si toca a otra caja y con qué pistas (frozenset de ids)."""
    cont = np.zeros(len(out), bool)
    pareja = [frozenset()] * len(out)
    for f in np.unique(out[:, 0]):
        k = np.nonzero(out[:, 0] == f)[0]
        if len(k) < 2:
            continue
        o = iou_matrix(*(2 * [_caja_grande(out[k, 2:6], crece)]))
        np.fill_diagonal(o, 0)
        for a, j in enumerate(k):
            otros = np.nonzero(o[a] > 0)[0]
            if len(otros):
                cont[j] = True
                pareja[j] = frozenset(int(out[k[b], 1]) for b in otros)
    return cont, pareja


def cortar_v2(out, crece=0.10, hueco=15, por_pareja=False, salto=None, cambio_alto=None):
    """Tramos: nuevo id al entrar o salir de un contacto, tras un hueco > `hueco` frames y, si se pide, dentro de un
    contacto cuando cambia la pareja (`por_pareja`), cuando el centro salta más de `salto` alturas o cuando el alto
    cambia más de `cambio_alto` (relativo) de un frame al siguiente. Devuelve (out con ids nuevos, tipo por id)."""
    cont, pareja = contactos_pareja(out, crece)
    nuevo = np.zeros(len(out), int)
    tipo, nid = {}, 0
    origen = {}                      # id nuevo → (id original del tracker, orden del trozo dentro de esa pista)
    for t in np.unique(out[:, 1]):
        k = np.nonzero(out[:, 1] == t)[0]
        k = k[np.argsort(out[k, 0])]
        prev = None
        for j in k:
            corte = prev is None or cont[j] != cont[prev] or out[j, 0] - out[prev, 0] > hueco
            if not corte and cont[j]:
                if por_pareja and pareja[j] != pareja[prev]:
                    corte = True
                hp, hj = out[prev, 5] - out[prev, 3], out[j, 5] - out[j, 3]
                if salto is not None:
                    cp = np.array([(out[prev, 2] + out[prev, 4]) / 2, out[prev, 5]])
                    cj = np.array([(out[j, 2] + out[j, 4]) / 2, out[j, 5]])
                    if np.linalg.norm(cj - cp) / max(hp, 1) > salto * (out[j, 0] - out[prev, 0]):
                        corte = True
                if cambio_alto is not None and abs(hj - hp) / max(hp, 1) > cambio_alto:
                    corte = True
            if corte:
                nid += 1
                tipo[nid] = "contacto" if cont[j] else "limpio"
                origen[nid] = (int(t), 0 if prev is None else origen[nuevo[prev]][1] + 1)
            nuevo[j] = nid
            prev = j
    o = out.copy()
    o[:, 1] = nuevo
    tipo["_origen"] = origen
    return o, tipo


# ------------------------------------------------------------------------------------------------ unión
def tramos_info(o, tipo, d, Ec, Hs, fps, n_ext=15):
    """Por tramo: frames, posición/velocidad en la imagen estabilizada al empezar y acabar, alturas, equipo (solo de
    cajas aisladas) y prototipo de apariencia (media de los embeddings de sus cajas)."""
    from .equipo_pista import clean_team
    from .stitch_img import row_features
    dc, _ = clean_team(d)
    team, F, has = row_features(o, dc, Ec)
    G = cumulative(Hs)
    info = {}
    for t in np.unique(o[:, 1]).astype(int):
        m = np.nonzero(o[:, 1] == t)[0]
        m = m[np.argsort(o[m, 0])]
        fr = o[m, 0].astype(int)
        foot = np.c_[(o[m, 2] + o[m, 4]) / 2, o[m, 5]]
        ref = np.array([_to_ref(G, f, p[None])[0] for f, p in zip(fr, foot)])
        h = o[m, 5] - o[m, 3]
        k = min(n_ext, len(m))
        v1 = (ref[-1] - ref[-k]) / max(fr[-1] - fr[-k], 1) if k > 1 else np.zeros(2)
        v0 = (ref[k - 1] - ref[0]) / max(fr[k - 1] - fr[0], 1) if k > 1 else np.zeros(2)
        tv = team[m][team[m] >= 0]
        tm = int(np.bincount(tv).argmax()) if len(tv) >= 3 and np.bincount(tv).max() / len(tv) >= 0.7 else -1
        a = F[m][has[m]]
        ap = a.mean(0) if len(a) else None
        if ap is not None:
            ap = ap / (np.linalg.norm(ap) + 1e-9)
        orig = tipo.get("_origen", {}).get(t, (-t, 0))
        info[t] = dict(f0=fr[0], f1=fr[-1], p0=ref[0], p1=ref[-1], v0=v0, v1=v1, h0=float(np.median(h[:k])),
                       h1=float(np.median(h[-k:])), team=tm, app=ap, n=len(m), tipo=tipo.get(t, "limpio"),
                       orig=orig[0], orden=orig[1])
    return info


def unir(o, info, fps, w_app=1.0, w_mov=1.0, w_gap=0.2, beta=1.5, max_gap_s=5.0, vmax_h=3.0, w_app_contacto=None,
         w_orig=0.0, coste_extra=None, permitir=None, vetar=None, coste_permitido=0.5):
    """Húngaro finales × principios con la opción de no unir (coste β por lado). Devuelve `o` con los ids unidos.
    `w_orig`: rebaja del coste de seguir con el trozo siguiente de la misma pista del tracker (lo que el tracker ya
    había enlazado solo se deshace si la apariencia o el movimiento lo contradicen).
    Pistas externas (matrices n × n en el orden de `sorted(info)`, fila = tramo que acaba): `coste_extra` se suma a
    los enlaces posibles, `permitir` abre enlaces que los límites de hueco y distancia cerraban (con coste
    `coste_permitido` más el extra) y `vetar` los cierra. Las usa el dorsal (`dorsal_sim`)."""
    ids = sorted(info)
    n = len(ids)
    BIG = 1e6
    wc = w_app if w_app_contacto is None else w_app_contacto
    I = [info[t] for t in ids]
    f0 = np.array([x["f0"] for x in I], float)
    f1 = np.array([x["f1"] for x in I], float)
    p0 = np.array([x["p0"] for x in I])
    p1 = np.array([x["p1"] for x in I])
    v1 = np.array([x["v1"] for x in I])
    h0 = np.array([x["h0"] for x in I])
    h1 = np.array([x["h1"] for x in I])
    tm = np.array([x["team"] for x in I])
    ct = np.array([x["tipo"] == "contacto" for x in I])
    dim = next((len(x["app"]) for x in I if x["app"] is not None), 1)
    ap = np.array([x["app"] if x["app"] is not None else np.zeros(dim) for x in I])
    gap = f0[None, :] - f1[:, None]                                   # (fin de a, principio de b)
    ok = (gap > 0) & (gap <= max_gap_s * fps)
    ok &= ~((tm[:, None] >= 0) & (tm[None, :] >= 0) & (tm[:, None] != tm[None, :]))
    pred = p1[:, None, :] + v1[:, None, :] * gap[..., None]
    dist = np.linalg.norm(pred - p0[None], axis=2) / np.maximum((h1[:, None] + h0[None, :]) / 2, 1)
    g = gap / fps
    lim = 1.0 + vmax_h * g
    ok &= dist <= lim
    sim = ap @ ap.T
    wa = np.where(ct[:, None] | ct[None, :], wc, w_app)
    og = np.array([x["orig"] for x in I])
    od = np.array([x["orden"] for x in I])
    sigue = (og[:, None] == og[None, :]) & (od[None, :] == od[:, None] + 1)
    C = np.where(ok, w_mov * dist / lim + wa * (1 - sim) + w_gap * g - w_orig * sigue, BIG)
    if permitir is not None:
        C = np.where(~ok & permitir & (gap > 0), coste_permitido, C)
    if coste_extra is not None:
        C = np.where(C < BIG, C + coste_extra, C)
    if vetar is not None:
        C = np.where(vetar, BIG, C)
    # matriz aumentada: [C | β en la diagonal] / [β en la diagonal | 0]
    M = np.full((2 * n, 2 * n), BIG)
    M[:n, :n] = C
    M[:n, n:][np.diag_indices(n)] = beta
    M[n:, :n][np.diag_indices(n)] = beta
    M[n:, n:] = 0
    r, c = linear_sum_assignment(M)
    nxt = {ids[i]: ids[j] for i, j in zip(r, c) if i < n and j < n and C[i, j] < BIG}
    prev = {v: k for k, v in nxt.items()}
    newid = {}
    for t in ids:
        if t in prev:
            continue
        cur = t
        while cur is not None:
            newid[cur] = t
            cur = nxt.get(cur)
    out = o.copy()
    out[:, 1] = [newid.get(int(t), int(t)) for t in o[:, 1]]
    return out


# ------------------------------------------------------------------------------------------------ diagnóstico
def cambios_en_contacto(c, out, cont):
    """Cambios de id por jugador del GT y cuántos ocurren con alguna de las dos filas en contacto."""
    from .eval.metrics import match_per_frame
    M = match_per_frame(c["visible"], c["present"], out, c["T"])
    fila = {(int(f), int(t)): n for n, (f, t) in enumerate(out[:, :2])}
    tot = en_c = 0
    for p in range(M.shape[1]):
        fs = np.nonzero(M[:, p] >= 0)[0]
        for f0, f1 in zip(fs[:-1], fs[1:]):
            if M[f0, p] != M[f1, p]:
                tot += 1
                a, b = fila.get((f0, M[f0, p])), fila.get((f1, M[f1, p]))
                en_c += int((a is not None and cont[a]) or (b is not None and cont[b]))
    return tot, en_c


def pureza(c, o):
    from .oraculo_cortes import pureza as pz
    return pz(c, o)


def resumen_pureza(p, tipo):
    r = {}
    for nombre in ("todos", "limpio", "contacto"):
        v = [x for t, x in p.items() if nombre == "todos" or tipo.get(t) == nombre]
        n = sum(x[0] for x in v)
        r[nombre] = {"tramos": len(v), "cajas": int(n), "pureza": round(sum(x[1] for x in v) / max(n, 1), 4)}
    return r


def rank1_sim(c, d, Ec, fps=30, paso_s=1.0, sep_s=1.0):
    """Rank-1 entre compañeros con el GT de la simulación: caja del jugador i en t frente a los prototipos (cajas a
    ≥ 1 s) de todos los compañeros visibles en t. Solo cajas emparejadas con el GT (IoU ≥ 0,5)."""
    T = c["T"]
    gid = np.full(len(d), -1)
    for f in range(T):
        k = np.nonzero(d[:, 0] == f)[0]
        p = np.nonzero(c["present"][f])[0]
        if not len(k) or not len(p):
            continue
        iou = iou_matrix(d[k, 1:5], c["visible"][f, p])
        r, cc = linear_sum_assignment(-iou)
        ok = iou[r, cc] >= 0.5
        gid[k[r[ok]]] = p[cc[ok]]
    team = c["team_gt"]
    ok_n = n = 0
    for t in range(0, T, int(paso_s * fps)):
        en_t = d[:, 0] == t
        q = {int(g): Ec[j] for j, g in zip(np.nonzero(en_t)[0], gid[en_t]) if g >= 0}
        G = {}
        for g in q:
            lejos = (gid == g) & (np.abs(d[:, 0] - t) >= sep_s * fps)
            if lejos.any():
                pr = Ec[lejos].mean(0)
                G[g] = pr / (np.linalg.norm(pr) + 1e-9)
        for g in G:
            comp = [h for h in G if team[h] == team[g]]
            if len(comp) < 3:
                continue
            s = np.array([G[h] @ q[g] for h in comp])
            n += 1
            ok_n += int(comp[int(np.argmax(s))] == g)
    return ok_n / max(n, 1), n


# ------------------------------------------------------------------------------------------------ órdenes
def sistema(c30, d, Ec, Hh, thr, Hs, cfg, fps=30):
    """v3 + (cortes + unión) según `cfg` (None = solo v3)."""
    from .eval_mejoras import best_pipeline_v3
    out = np.asarray(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), float)[:, :6]
    if cfg is None:
        return out
    o, tipo = cortar_v2(out, **cfg["corte"])
    info = tramos_info(o, tipo, d, Ec, Hs, fps)
    return unir(o, info, fps, **cfg["union"])


REJILLA_CORTE = [dict(hueco=15), dict(hueco=15, por_pareja=True), dict(hueco=15, salto=0.5),
                 dict(hueco=15, salto=0.5, cambio_alto=0.25), dict(hueco=15, por_pareja=True, salto=0.5,
                                                                    cambio_alto=0.25)]
REJILLA_UNION = [dict(w_app=wa, beta=b, max_gap_s=g, w_orig=wo)
                 for wa, b, g, wo in itertools.product((1.0, 2.0, 4.0), (0.75, 1.5, 3.0), (3.0, 8.0),
                                                       (0.0, 1.0, 2.0, 4.0))]


def cmd_sim(a):
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import track_quality
    from .oraculo_cortes import unir_perfecto
    clips = {n: cargar_sim(SIM / n, a.emb) for n in ELEGIR + COMPROBAR if (SIM / n).exists()}
    res = {"emb": a.emb, "diagnostico": {}, "cortes": {}, "rejilla": [], "elegida": None}
    base = {}
    for n, (c, d, Ec, Hh, thr, Hs) in clips.items():
        out = np.asarray(best_pipeline_v3(c, d, Ec, Hh, thr, Hs), float)[:, :6]
        base[n] = out
        cont, _ = contactos_pareja(out)
        tot, en_c = cambios_en_contacto(c, out, cont)
        o, tipo = cortar_v2(out)
        p = pureza(c, o)
        res["diagnostico"][n] = {"v3": track_quality(c, out), "cambios": tot, "cambios_en_contacto": en_c,
                                 "filas_en_contacto": round(float(cont.mean()), 3),
                                 "pureza_tramos": resumen_pureza(p, tipo),
                                 "cortar_y_unir_perfecto": track_quality(c, unir_perfecto(o, p)),
                                 "rank1_companeros": rank1_sim(c, d, Ec)}
        r = res["diagnostico"][n]
        print(f"{n:22s} v3 HOTA {r['v3']['HOTA']:.3f} IDF1 {r['v3']['IDF1']:.3f} cambios {tot} (contacto {en_c}) "
              f"pureza limpio {r['pureza_tramos']['limpio']['pureza']:.3f} contacto "
              f"{r['pureza_tramos']['contacto']['pureza']:.3f} techo {r['cortar_y_unir_perfecto']['HOTA']:.3f} "
              f"rank1 {r['rank1_companeros'][0]:.3f}", flush=True)
    # cortes: pureza y techo con unión perfecta (en la mitad de elegir)
    for k, cc in enumerate(REJILLA_CORTE):
        v = []
        for n in ELEGIR:
            c = clips[n][0]
            o, tipo = cortar_v2(base[n], **cc)
            p = pureza(c, o)
            q = resumen_pureza(p, tipo)
            v.append({"pureza_contacto": q["contacto"]["pureza"], "tramos": q["todos"]["tramos"],
                      "techo": track_quality(c, unir_perfecto(o, p))["HOTA"]})
        res["cortes"][k] = {"cfg": cc, **{m: float(np.mean([x[m] for x in v])) for m in v[0]}}
        print("corte", k, res["cortes"][k], flush=True)
    # rejilla conjunta corte × unión en la mitad de elegir
    prep = {}
    for k, cc in enumerate(REJILLA_CORTE):
        for n in ELEGIR:
            c, d, Ec, Hh, thr, Hs = clips[n]
            o, tipo = cortar_v2(base[n], **cc)
            prep[k, n] = (o, tramos_info(o, tipo, d, Ec, Hs, 30))
    for k, cc in enumerate(REJILLA_CORTE):
        for cu in REJILLA_UNION:
            q = [track_quality(clips[n][0], unir(*prep[k, n], 30, **cu)) for n in ELEGIR]
            m = {x: float(np.mean([r[x] for r in q])) for x in ("HOTA", "AssA", "IDF1", "cambios_id_por_jugador")}
            res["rejilla"].append({"corte": cc, "union": cu, **m})
    res["rejilla"].sort(key=lambda r: -(r["HOTA"] + r["IDF1"]))
    best = res["rejilla"][0]
    print("mejor en ELEGIR:", best, flush=True)
    cfg = {"corte": best["corte"], "union": best["union"]}
    # comprobación en la otra mitad
    comp = {}
    for n in COMPROBAR:
        c, d, Ec, Hh, thr, Hs = clips[n]
        comp[n] = {"v3": track_quality(c, base[n]), "nuevo": track_quality(c, sistema(c, d, Ec, Hh, thr, Hs, cfg))}
    res["comprobacion"] = comp
    for clave in ("v3", "nuevo"):
        m = {x: float(np.mean([comp[n][clave][x] for n in comp])) for x in ("HOTA", "AssA", "IDF1",
                                                                            "cambios_id_por_jugador")}
        res[f"comprobacion_media_{clave}"] = m
        print("COMPROBAR", clave, m, flush=True)
    res["elegida"] = cfg
    Path(a.out).write_text(json.dumps(res, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def cmd_real(a):
    """Medida ÚNICA en el clip real con lo elegido en la simulación (nada se ajusta aquí)."""
    from .eval_real import image_cmc, load_real, track_quality
    from .eval_real30 import to10
    from .eval_real_octubre import band_filter
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_render import crops_for
    from .hota_por_iou import hota_curves
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    src = Path("outputs/real/prueba1-corte")
    c10 = load_real(Path("outputs/real/prueba1-80s"))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    d = band_filter(np.load(src / "dets30_rfdetr.npy")[:, :9],
                    json.loads(Path("outputs/real/prueba1-corte-equipos/lines.json").read_text()))
    d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
    Hh = hist_embed(crops_for(src / "frames30", d))
    res = {}
    for nombre, cfg_path, emb in a.casos:
        E = np.load(T6 / "emb" / f"real_{emb}.npy").astype(np.float32)
        assert len(E) == len(d)
        Ec = E - E.mean(0)
        Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        thr, _ = eer_threshold(*self_pairs(d, Ec))
        cfg = None if cfg_path == "v3" else json.loads(Path(cfg_path).read_text())["elegida"]
        o10 = to10(sistema(c30, d, Ec, Hh, thr, Hs, cfg))
        r = track_quality(c10, o10)
        h = hota_curves(c10, o10)
        r["HOTA@0.5"] = float(h["HOTA"][9]) if isinstance(h, dict) else None
        res[nombre] = r
        print(f"{nombre:30s} HOTA {r['HOTA']:.3f} HOTA@0,5 {r['HOTA@0.5']:.3f} AssA {r['AssA']:.3f} "
              f"IDF1 {r['IDF1']:.3f} cambios/j {r['cambios_id_por_jugador']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sim")
    p.add_argument("--emb", default="clean")
    p.add_argument("--out", default="docs/tracking/sim_asociacion_clean.json")
    p = sub.add_parser("real")
    p.add_argument("--caso", dest="casos", nargs=3, action="append", metavar=("NOMBRE", "CFG|v3", "EMB"),
                   required=True)
    p.add_argument("--out", default="docs/tracking/real_prueba1_asociacion.json")
    a = ap.parse_args()
    {"sim": cmd_sim, "real": cmd_real}[a.cmd](a)


if __name__ == "__main__":
    main()
