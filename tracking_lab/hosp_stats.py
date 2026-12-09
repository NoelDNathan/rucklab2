"""Estadísticas de las autoetiquetas de Hospitalet sin GT: jugadores por frame, duración de las pistas y coherencia de
los dorsales (dentro de cada pista y entre pistas a la vez).

    python -m tracking_lab.hosp_stats --t8 outputs/tanda8 --dorsales outputs/tanda8/dorsal_v2 --out outputs/tanda8/stats.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .hosp_cvat import EXCLUIR, cerca_camara


def lecturas_seguras(D, pl=0.9, conf=0.9, h_min=100):
    ok = (D[:, 3] >= pl) & (D[:, 4] >= conf) & (D[:, 5] >= h_min)
    return D[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--dorsales", default="outputs/tanda8/dorsal_v2")
    ap.add_argument("--out", default="outputs/tanda8/stats.json")
    a = ap.parse_args()
    res = {}
    for p in sorted((Path(a.t8) / "pistas").glob("*.npz")):
        v = p.stem
        z = np.load(p)
        ix = np.load(Path(a.t8) / "indices" / p.name)
        t = (ix["pts"] - ix["pts"][0]) * float(ix["tb"])
        fps = (len(t) - 1) / max(t[-1], 1e-9)
        C = z["cajas"]
        g = C[:, 1].astype(int)
        f = C[:, 0].astype(int)
        nf, eq, t5 = z["pista_n_frames"], z["pista_equipo"], z["pista_t5"]
        tot = t5.sum(1)
        arb = (tot >= 2) & (t5[:, 1] >= 0.6 * np.maximum(tot, 1e-9))
        pos = (nf >= 30) & ((eq >= 0) | arb) & ~cerca_camara(z)
        # frames con cobertura: entre la primera y la última caja, sin el tramo reservado
        frames = np.arange(f.min(), f.max() + 1)
        for x0, x1 in EXCLUIR.get(v, []):
            frames = frames[(t[frames] < x0) | (t[frames] > x1)]
        n_todas = np.bincount(f, minlength=len(t))[frames]
        n_pos = np.bincount(f[pos[g]], minlength=len(t))[frames]
        n_eq = [np.bincount(f[pos[g] & (eq[g] == k)], minlength=len(t))[frames] for k in (0, 1)]
        # duración de las pistas (en s) y qué parte del tiempo-jugador va en pistas largas
        dur = nf / fps
        pp = np.flatnonzero(pos)
        caja_t = nf[pp]
        frac = {f"en_pistas_>={s}s": float(caja_t[dur[pp] >= s].sum() / max(caja_t.sum(), 1)) for s in (5, 10, 30, 60)}
        minutos = len(frames) / fps / 60
        # dorsales: coherencia dentro de cada pista y conflictos entre pistas a la vez
        D = lecturas_seguras(np.load(Path(a.dorsales) / f"{v}.npy"))
        D = D[pos[D[:, 0].astype(int)]]
        mezcla, con_num, num_de = 0, 0, {}
        for k in np.unique(D[:, 0]).astype(int):
            x = D[D[:, 0] == k, 2].astype(int)
            if len(x) < 3:
                continue
            c = np.bincount(x)
            top = np.sort(c)[::-1]
            if top[0] >= 0.7 * len(x):
                con_num += 1
                num_de[k] = int(c.argmax())
            if len(top) > 1 and top[1] >= 3 and top[1] >= 0.25 * len(x):
                mezcla += 1                # dos números con varias lecturas cada uno: probable cambio de jugador
        # dos pistas del mismo equipo con el mismo número a la vez = imposible: error de lectura o de equipo
        lo = {k: int(f[g == k].min()) for k in num_de}
        hi = {k: int(f[g == k].max()) for k in num_de}
        conflictos, pares = 0, 0
        ks = list(num_de)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a_, b_ = ks[i], ks[j]
                if num_de[a_] != num_de[b_] or eq[a_] != eq[b_]:
                    continue
                pares += 1
                if min(hi[a_], hi[b_]) - max(lo[a_], lo[b_]) > 15:      # se solapan más de medio segundo
                    conflictos += 1
        # cuántas pistas por (equipo, número): una persona partida en varias pistas que el dorsal podría unir
        grupos = {}
        for k, n in num_de.items():
            grupos.setdefault((int(eq[k]), n), []).append(k)
        res[v] = {
            "minutos": round(minutos, 2), "fps": round(fps, 2),
            "personas_por_frame_todas": np.percentile(n_todas, [10, 50, 90]).tolist(),
            "jugadores_por_frame_positivos": np.percentile(n_pos, [10, 50, 90]).tolist(),
            "por_equipo_mediana": [float(np.median(x)) for x in n_eq],
            "pistas_positivas": len(pp),
            "pistas_positivas_por_minuto": round(len(pp) / max(minutos, 1e-9), 1),
            "duracion_pista_s": np.percentile(dur[pp], [25, 50, 75, 90]).round(1).tolist() if len(pp) else [],
            **{k: round(x, 3) for k, x in frac.items()},
            "dorsal_pistas_con_numero": con_num, "dorsal_pistas_mezcla": mezcla,
            "dorsal_pares_mismo_num_equipo": pares, "dorsal_conflictos_a_la_vez": conflictos,
            "dorsal_grupos_mismo_jugador": int(sum(len(x) > 1 for x in grupos.values())),
            "dorsal_pistas_unibles": int(sum(len(x) for x in grupos.values() if len(x) > 1)),
        }
        print(v, json.dumps(res[v], ensure_ascii=False), flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
