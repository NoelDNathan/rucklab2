"""Pistas de Hospitalet con el nombre de la capa de identidad (`hosp_identidad`), en el formato de
`hosp_dorsal_unir` (para `hosp_reid_datos` y `hosp_cvat`): cada caja con P ≥ `--p` de un jugador pasa a la pista de
ese nombre (equipo, dorsal), una por nombre en el vídeo; el resto se queda en su pista del tracker, sin número.

    python -m tracking_lab.hosp_identidad_unidas --out outputs/ident/hosp_unidas
    RUCK_UNIDAS=outputs/ident/hosp_unidas python -m tracking_lab.hosp_reid_datos --out outputs/reid_capa/datos.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import identidad_prob as ip
from .hosp_dorsal_unir import quitar_arbitro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--dorsales", default="outputs/tanda8/dorsal_vlm")
    ap.add_argument("--arbitro", default="outputs/arbitro/v11")
    ap.add_argument("--capa", default="outputs/ident/hosp")
    ap.add_argument("--p", type=float, default=0.95)
    ap.add_argument("--out", default="outputs/ident/hosp_unidas")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted((Path(a.t8) / "pistas").glob("*.npz")):
        v = p.stem
        cp = Path(a.capa) / f"{v}.npz"
        if not cp.exists():
            continue
        z = np.load(p)
        D = np.load(Path(a.dorsales) / f"{v}.npy")
        ap_ = Path(a.arbitro) / f"{v}.npz"
        if ap_.exists():
            z, D, _ = quitar_arbitro(z, D, np.load(ap_))
        else:
            z = {k: z[k] for k in z.files}
        c = np.load(cp)
        C = z["cajas"].copy()
        lab, pr = c["etiqueta"].astype(int), c["prob"]
        nom = (pr >= a.p) & (lab < 2 * ip.NUM)
        ng0 = len(z["pista_n_frames"])
        nuevas = {int(k): ng0 + i for i, k in enumerate(np.unique(lab[nom]))}
        C[nom, 1] = [nuevas[int(k)] for k in lab[nom]]
        n = ng0 + len(nuevas)
        num = np.full(n, -1)
        eq = np.full(n, -1)
        eq[:ng0] = z["pista_equipo"]
        for k, g in nuevas.items():
            num[g] = k % ip.NUM + 1
            eq[g] = k // ip.NUM
        t5 = np.zeros((n, 3))
        t5[:ng0] = z["pista_t5"]
        emb = np.zeros((n, z["pista_emb"].shape[1]), z["pista_emb"].dtype)
        emb[:ng0] = z["pista_emb"]
        nf = np.bincount(C[:, 1].astype(int), minlength=n)[:n]
        np.savez_compressed(out / f"{v}.npz", cajas=C, trozos=z["trozos"], pista_n_frames=nf, pista_equipo=eq,
                            pista_t5=t5, pista_emb=emb, pista_dorsal=D.astype(np.float32), pista_numero=num,
                            pista_conflicto=np.zeros(n, bool))
        print(v, len(nuevas), "nombres,", int(nom.sum()), "cajas con nombre", flush=True)


if __name__ == "__main__":
    main()
