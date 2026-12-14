"""¿Ayuda la otra cámara a decidir quién sale de cada grupo? (simulación: los 4 partidos de la tanda 4 se ven con dos
cámaras, A y B, en bandas opuestas; mismos jugadores y frames; GT solo para medir).

Casos: las salidas de grupo de `sam_salida` (misma definición que `grupos.acierto_salida`), en las dos cámaras. Para
cada salida `b` de la cámara X:
- **votos de X:** SAM 3 (la máscara sembrada que cubre al que sale) y la apariencia (re-ID `clean`);
- **voto de la otra cámara Y:** se busca en Y al mismo jugador justo al salir (posición en el campo de sus pies) y se le
  sigue hacia atrás en Y: por su propia pista si en Y no pasa por un grupo, o con la decisión de salida de Y (SAM 3 y,
  si no, re-ID) si en Y también estaba en un grupo. Su posición en Y antes de entrar dice cuál de los candidatos de X
  es (el más cercano en el campo en los mismos frames).

Correspondencia X ↔ Y: **oráculo** (por el GT: qué tramo de Y es el mismo jugador, pero con los errores de seguimiento
de Y) o **realista** (pies proyectados al campo con la calibración de cada cámara más un error de la de Y de σ metros,
constante en el clip y en una dirección al azar, 5 semillas; umbral 2,5·√(σ² + 1) m como `ident_ab_real`).

Reglas (fijadas antes de medir): `A` = SAM de X y, si no lo tiene o se sale, re-ID (lo de `sam_salida`, 77 %);
`desempate` = si SAM y re-ID de X coinciden, eso; si no, el voto de Y; si no hay, `A`; `voto` = mayoría de los tres
(empates: SAM de X > Y > re-ID de X).

    python -m tracking_lab.sam_dos_camaras
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rucksim.camera.model import CameraTrack

from .asociacion import SIM, cargar_sim
from .grupos import GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, info_tramos, v3_cache
from .oraculo_cortes import pureza
from .sam_contactos import OUT
from .sam_salida import decision_sam

PARES = [("partido_s4600", "partido_s4600_B", "ELEGIR"), ("rucks_s4601", "rucks_s4601_B", "ELEGIR"),
         ("mele_s4602", "mele_s4602_B", "COMPROBAR"), ("touche_maul_s4603", "touche_maul_s4603_B", "COMPROBAR")]
VENTANA = 45        # frames entre la salida en una cámara y el tramo de la otra
N_SUELO = 30        # frames de cada tramo para comparar posiciones en el campo
SIGMAS = (0.0, 1.0, 2.0, 4.0)
SEMILLAS = 5


def preparar(n):
    clip = cargar_sim(SIM / n, "clean")
    c, d, Ec = clip[0], clip[1], clip[2]
    out = v3_cache(n, *clip)
    lab = eventos(out, **GRUPO_ELEGIDO)
    geo = geometria_eventos(out, lab)
    o, tr = cortar_grupos(out, lab, geo)
    info_tramos(o, tr, geo, d, Ec)
    pur = pureza(c, o)
    maj = {t["id"]: pur.get(t["id"], (0, 0, -1))[2] for t in tr}
    F = np.load(OUT / n / "sam3.npz")["filas"]
    cam = CameraTrack.load(SIM / n / "camera.npz")
    pies = np.c_[(o[:, 2] + o[:, 4]) / 2, o[:, 5]]
    g = np.full((len(o), 2), np.nan)
    for f in np.unique(o[:, 0]).astype(int):
        k = o[:, 0] == f
        g[k] = cam.image_to_ground(f, pies[k])
    for t in tr:
        t["fr"] = o[t["filas"], 0].astype(int)
        t["g"] = g[t["filas"]]
    dec = {}
    for b in tr:
        e = b["ev_ini"]
        if e is None or b["lab"] >= 0 or b["app"] is None:
            continue
        # candidatos como `grupos.acierto_salida` (incluido el filtro por GT de tramos sin jugador)
        cand = [x for x in tr if x["ev_fin"] == e and x["f1"] < b["f0"] and x["lab"] < 0 and x["app"] is not None
                and maj[x["id"]] >= 0 and not (x["team"] >= 0 and b["team"] >= 0 and x["team"] != b["team"])]
        if not cand:
            continue
        s = [float(x["app"] @ b["app"]) for x in cand]
        x_s = decision_sam(F, e, o, b, cand)
        dec[b["id"]] = dict(cand=cand, reid=cand[int(np.argmax(s))],
                            sam=x_s if isinstance(x_s, dict) else None, sam_fuera=x_s == "fuera")
    return dict(n=n, c=c, tr=tr, maj=maj, dec=dec, id={t["id"]: t for t in tr},
                pista={p: sorted([t for t in tr if t["pista"] == p], key=lambda t: t["orden"])
                       for p in {t["pista"] for t in tr}}, g_err=_error_suelo(c, o, g, n))


def _error_suelo(c, o, g, n):
    """Mediana del error de los pies proyectados frente a la posición real (fuera de los grupos no se separa: todas)."""
    from .diag_cajas import emparejar
    pos = np.load(SIM / n / "tactical.npz")["pos"][..., :2]
    gid, _ = emparejar(np.c_[o[:, 0], o[:, 2:6]], c)
    ok = gid >= 0
    f = o[ok, 0].astype(int)
    return float(np.nanmedian(np.linalg.norm(g[ok] - pos[f, gid[ok]], axis=1)))


def _dist(ta_fr, ta_g, tb_fr, tb_g, off):
    """Distancia media en el campo en los frames comunes (None si hay menos de 5)."""
    comun, ia, ib = np.intersect1d(ta_fr, tb_fr, return_indices=True)
    if len(comun) < 5:
        return None
    dd = np.linalg.norm(ta_g[ia] - (tb_g[ib] + off), axis=1)
    dd = dd[np.isfinite(dd)]
    return float(dd.mean()) if len(dd) >= 5 else None


def _ini(t, n=N_SUELO):
    return t["fr"][:n], t["g"][:n]


def _fin(t, n=N_SUELO):
    return t["fr"][-n:], t["g"][-n:]


def _decision_comb(Y, t):
    """Tramo de Y que entró y que, según Y, es el que sale en `t` (SAM de Y; si no, re-ID de Y)."""
    dy = Y["dec"].get(t["id"])
    if dy is None:
        return None
    return dy["sam"] or dy["reid"]


def cadena_y(Y, t0, t_lim):
    """Desde el tramo de Y `t0` hacia atrás hasta antes de `t_lim`: por la misma pista mientras no salga de un grupo; al
    salir de un grupo, salta al que entró según Y. Devuelve los tramos de fuera de grupo de la cadena."""
    cad, t, saltos = [], t0, 0
    while t is not None and saltos < 6:
        if t["lab"] < 0:
            cad.append(t)
            if t["f0"] <= t_lim:
                break
            if t["ev_ini"] is not None:                       # sale de un grupo de Y
                t = _decision_comb(Y, t)
                saltos += 1
                continue
        lista = Y["pista"][t["pista"]]
        i = lista.index(t)
        t = lista[i - 1] if i > 0 else None
    return cad


RAZONES = {}


def _no(r):
    RAZONES[r] = RAZONES.get(r, 0) + 1


def voto_y(X, Y, b, cand, modo, off, umbral):
    """Candidato de X que propone la otra cámara Y para la salida `b`, o None (el motivo va a `RAZONES`)."""
    # 1) el tramo de Y del mismo jugador al salir
    cy = [t for t in Y["tr"] if t["lab"] < 0 and abs(t["f0"] - b["f0"]) <= VENTANA * 3 and t["f0"] <= b["f0"] + VENTANA
          and t["f1"] >= b["f0"]]
    if modo == "oraculo":
        cy = [t for t in cy if Y["maj"][t["id"]] == X["maj"][b["id"]]]
        if not cy:
            _no("Y no tiene al jugador fuera de grupo al salir")
            return None
        t0 = min(cy, key=lambda t: abs(t["f0"] - b["f0"]))
    else:
        bf, bg = _ini(b)
        dd = [(_dist(bf, bg, t["fr"], t["g"], off), t) for t in cy if not (t["team"] >= 0 and b["team"] >= 0 and
                                                                          t["team"] != b["team"])]
        dd = [(x, t) for x, t in dd if x is not None and x < umbral]
        if not dd:
            _no("Y no tiene al jugador fuera de grupo al salir")
            return None
        t0 = min(dd, key=lambda z: z[0])[1]
    # 2) hacia atrás en Y hasta antes de que el primer candidato de X entrara en el grupo
    t_lim = min(x["f1"] for x in cand) - 1
    cad = cadena_y(Y, t0, t_lim)
    if not cad:
        _no("la cadena de Y no llega a antes del grupo")
        return None
    # 3) qué candidato de X coincide con la cadena de Y en sus últimos frames antes de entrar
    if modo == "oraculo":
        best = None
        for x in cand:
            xf, _ = _fin(x)
            for t in cad:
                solape = len(np.intersect1d(xf, t["fr"]))
                if solape >= 5 and Y["maj"][t["id"]] == X["maj"][x["id"]] and (best is None or solape > best[0]):
                    best = (solape, x)
        if best is None:
            _no("lo que Y sigue no es ningún candidato de X")
        else:
            _no("vota")
        return best[1] if best else None
    fr = np.concatenate([t["fr"] for t in cad])
    gg = np.concatenate([t["g"] for t in cad])
    o_ = np.argsort(fr)
    dd = [(_dist(*_fin(x), fr[o_], gg[o_], off), x) for x in cand]
    dd = [(z, x) for z, x in dd if z is not None and z < umbral]
    _no("vota" if dd else "lo que Y sigue no es ningún candidato de X")
    return min(dd, key=lambda z: z[0])[1] if dd else None


def medir(cams, modo, sigma=0.0, semilla=0):
    rng = np.random.default_rng(semilla)
    umbral = 2.5 * np.sqrt(sigma ** 2 + 1)
    r = {k: 0 for k in ("casos", "A", "desempate", "voto", "y_vota", "y_acierta", "seguros", "seguros_ok",
                        "discrepan", "discrepan_y_vota", "discrepan_y_ok", "discrepan_a_ok")}
    for X, Y in ((cams[0], cams[1]), (cams[1], cams[0])):
        ang = rng.uniform(0, 2 * np.pi)
        off = sigma * np.array([np.cos(ang), np.sin(ang)])     # error de calibración de Y, en metros
        for bid, dx in X["dec"].items():
            b, cand = X["id"][bid], dx["cand"]
            jug = {X["maj"][x["id"]] for x in cand}
            if len(jug) < 2 or X["maj"][bid] not in jug or X["maj"][bid] < 0:
                continue
            ok = lambda x: x is not None and X["maj"][x["id"]] == X["maj"][bid]    # noqa: E731
            s, re = dx["sam"], dx["reid"]
            a = s if s is not None else re
            y = voto_y(X, Y, b, cand, modo, off, umbral)
            if s is not None and s is re:
                dsp = s
            elif y is not None:
                dsp = y
            else:
                dsp = a
            votos = [v for v in (s, y, re) if v is not None]
            cuenta = {}
            for v in votos:
                cuenta[v["id"]] = cuenta.get(v["id"], 0) + 1
            mx = max(cuenta.values())
            vt = next(v for v in votos if cuenta[v["id"]] == mx)
            r["casos"] += 1
            r["A"] += ok(a)
            r["desempate"] += ok(dsp)
            r["voto"] += ok(vt)
            if y is not None:
                r["y_vota"] += 1
                r["y_acierta"] += ok(y)
            if s is not None and y is not None and s is re and y is s:
                r["seguros"] += 1
                r["seguros_ok"] += ok(s)
            if not (s is not None and s is re):
                r["discrepan"] += 1
                r["discrepan_a_ok"] += ok(a)
                if y is not None:
                    r["discrepan_y_vota"] += 1
                    r["discrepan_y_ok"] += ok(y)
    return r


def _resumen(r):
    c = max(r["casos"], 1)
    return {"casos": r["casos"], "A": round(r["A"] / c, 3), "desempate": round(r["desempate"] / c, 3),
            "voto": round(r["voto"] / c, 3), "y_cobertura": round(r["y_vota"] / c, 3),
            "y_acierto": round(r["y_acierta"] / max(r["y_vota"], 1), 3),
            "seguros": round(r["seguros"] / c, 3), "seguros_acierto": round(r["seguros_ok"] / max(r["seguros"], 1), 3),
            "discrepan": r["discrepan"], "discrepan_y_cobertura": round(r["discrepan_y_vota"] / max(r["discrepan"], 1), 3),
            "discrepan_y_acierto": round(r["discrepan_y_ok"] / max(r["discrepan_y_vota"], 1), 3),
            "discrepan_A_acierto": round(r["discrepan_a_ok"] / max(r["discrepan"], 1), 3)}


def estado_y(cams, cuenta):
    """Dónde está, en la otra cámara, el jugador que sale de un grupo de X en el frame de la salida."""
    for X, Y in ((cams[0], cams[1]), (cams[1], cams[0])):
        for bid, dx in X["dec"].items():
            b, cand, p = X["id"][bid], dx["cand"], X["maj"][bid]
            if len({X["maj"][x["id"]] for x in cand}) < 2 or p < 0 or p not in {X["maj"][x["id"]] for x in cand}:
                continue
            t = next((t for t in Y["tr"] if Y["maj"][t["id"]] == p and t["f0"] <= b["f0"] <= t["f1"]), None)
            k = "no lo sigue" if t is None else ("dentro de un grupo" if t["lab"] >= 0 else "fuera de grupo")
            cuenta[k] = cuenta.get(k, 0) + 1


def main(out_json=Path("outputs/sam/dos_camaras.json")):
    res = {"pares": {}, "error_suelo_m": {}, "estado_en_la_otra": {}}
    escen = [("oraculo", 0.0)] + [("realista", s) for s in SIGMAS]
    tot = {(p, e): {} for p in ("ELEGIR", "COMPROBAR", "todo") for e in escen}
    for na, nb, parte in PARES:
        cams = (preparar(na), preparar(nb))
        estado_y(cams, res["estado_en_la_otra"])
        res["error_suelo_m"][na], res["error_suelo_m"][nb] = cams[0]["g_err"], cams[1]["g_err"]
        res["pares"][na] = {}
        for modo, sg in escen:
            sem = range(SEMILLAS) if modo == "realista" and sg > 0 else [0]
            acc = {}
            for s in sem:
                for k, v in medir(cams, modo, sg, s).items():
                    acc[k] = acc.get(k, 0) + v / len(sem)
            res["pares"][na][f"{modo}_{sg}"] = _resumen(acc)
            res.setdefault("razones", {})[f"{modo}_{sg}"] = {
                k: res.get("razones", {}).get(f"{modo}_{sg}", {}).get(k, 0) + v / len(sem) for k, v in RAZONES.items()}
            RAZONES.clear()
            for p in (parte, "todo"):
                t = tot[p, (modo, sg)]
                for k, v in acc.items():
                    t[k] = t.get(k, 0) + v
        print(na, nb, "error de los pies en el campo (m):", round(cams[0]["g_err"], 2), round(cams[1]["g_err"], 2),
              flush=True)
        for k, v in res["pares"][na].items():
            print(f"   {k:14s}", v, flush=True)
    res["total"] = {f"{p}|{m}_{s}": _resumen(t) for (p, (m, s)), t in tot.items()}
    for k, v in res["total"].items():
        print("TOTAL", f"{k:24s}", v, flush=True)
    out_json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
