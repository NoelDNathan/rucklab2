"""Tanda 8: revisar las autoetiquetas de Hospitalet en la sesión (sin GPU). No mide nada contra etiquetas: el examen
será el tramo reservado, etiquetado a mano al final.

    python -m tracking_lab.hosp_revisar resumen --t8 outputs/tanda8          # números por vídeo
    python -m tracking_lab.hosp_revisar laminas --t8 outputs/tanda8 --n 12   # fotos con cajas, pista y equipo
    python -m tracking_lab.hosp_revisar dorsales --t8 outputs/tanda8         # voto del dorsal por pista

`outputs/tanda8/` tiene lo que baja de la GPU: `pistas/<vídeo>.npz` (de `hosp_track.py`), `indices/`, `ligeros/`
(la pasada sin embeddings), `torsos/` y `fotos/`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COL = {0: (0, 140, 255), 1: (40, 40, 40), -1: (200, 200, 200), 2: (0, 230, 255)}   # BGR: equipo 0, 1, ?, árbitro


def cargar(t8, stem):
    z = np.load(Path(t8) / "pistas" / f"{stem}.npz")
    P = {k[6:]: z[k] for k in z.files if k.startswith("pista_")}
    return z["cajas"], P


def arbitros(P, min_votos=2.0, frac=0.6):
    """Pistas que T5 ve sobre todo como árbitro (clase 1)."""
    t5 = P["t5"]
    tot = t5.sum(1)
    return (tot >= min_votos) & (t5[:, 1] >= frac * np.maximum(tot, 1e-9))


def voto_dorsal(P, min_leg=0.7, min_h=110):
    """Dorsal por pista: suma de confianza por número entre las lecturas legibles. Devuelve {pista: (número, peso,
    fracción del peso total, n lecturas)}."""
    D = P["dorsal"]                       # pista, frame, número, p_legible, confianza, altura
    m = (D[:, 3] >= min_leg) & (D[:, 5] >= min_h)
    out = {}
    for g in np.unique(D[m, 0]).astype(int):
        r = D[m & (D[:, 0] == g)]
        w = np.bincount(r[:, 2].astype(int), weights=r[:, 4] * r[:, 3], minlength=100)
        k = int(w.argmax())
        out[g] = (k, float(w[k]), float(w[k] / max(w.sum(), 1e-9)), len(r))
    return out


def resumen(t8):
    res = {}
    for f in sorted((Path(t8) / "pistas").glob("*.npz")):
        c, P = cargar(t8, f.stem)
        nf = P["n_frames"]
        fr = np.unique(c[:, 0])
        arb = arbitros(P)
        vd = voto_dorsal(P)
        res[f.stem] = {
            "frames": int(len(fr)), "cajas_por_frame": float(len(c) / max(len(fr), 1)),
            "pistas": int(len(nf)), "pistas_1s": int((nf >= 30).sum()), "pistas_10s": int((nf >= 300).sum()),
            "frames_por_pista_mediana": float(np.median(nf)) if len(nf) else 0,
            "equipo": {str(k): int((P["equipo"] == k).sum()) for k in (-1, 0, 1)},
            "arbitro": int(arb.sum()),
            "con_dorsal": int(sum(v[2] >= 0.6 and v[3] >= 3 for v in vd.values())),
        }
        print(f.stem, json.dumps(res[f.stem]), flush=True)
    return res


def laminas(t8, n=12, out=None):
    """Fotos guardadas por la pasada (cada 300 frames) con las cajas del tracker encima."""
    t8 = Path(t8)
    out = Path(out or t8 / "laminas")
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((t8 / "pistas").glob("*.npz")):
        c, P = cargar(t8, f.stem)
        arb = arbitros(P)
        vd = voto_dorsal(P)
        fotos = sorted((t8 / "fotos").glob(f"{f.stem}_*.jpg"))
        if not fotos:
            continue
        sel = [fotos[i] for i in np.linspace(0, len(fotos) - 1, min(n, len(fotos))).astype(int)]
        for p in sel:
            k = int(p.stem.rsplit("_", 1)[1])
            img = cv2.imread(str(p))
            for r in c[c[:, 0] == k]:
                g = int(r[1])
                eq = 2 if arb[g] else int(P["equipo"][g])
                x1, y1, x2, y2 = r[2:6].astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), COL[eq], 2)
                txt = f"{g}" + (f" #{vd[g][0]}" if g in vd and vd[g][2] >= 0.6 and vd[g][3] >= 3 else "")
                cv2.putText(img, txt, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[eq], 2)
            cv2.imwrite(str(out / p.name), cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["resumen", "laminas", "dorsales"])
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    if a.modo == "resumen":
        r = resumen(a.t8)
        (Path(a.t8) / "resumen.json").write_text(json.dumps(r, indent=1))
    elif a.modo == "laminas":
        print(laminas(a.t8, a.n))
    else:
        for f in sorted((Path(a.t8) / "pistas").glob("*.npz")):
            _, P = cargar(a.t8, f.stem)
            vd = voto_dorsal(P)
            buenos = {g: v for g, v in vd.items() if v[2] >= 0.6 and v[3] >= 3}
            print(f.stem, len(vd), "pistas con lecturas,", len(buenos), "con voto claro:",
                  sorted(v[0] for v in buenos.values()))


if __name__ == "__main__":
    main()
