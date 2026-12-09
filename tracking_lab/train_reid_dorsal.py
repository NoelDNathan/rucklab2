"""Afinar el re-ID `clean` con identidades de Hospitalet por dorsal (`hosp_reid_datos`).

Lo mismo que `train_reid_tramos` (DINOv2-small desde `clean.pt`, SupCon + triplete blando, mismos aumentos, incluido
el tapado por otro jugador), con otro muestreador:

- P identidades por lote: el ancla, primero sus compañeros (misma camiseta: el caso difícil) y luego del otro equipo.
- K recortes por identidad repartidos entre vídeos e instantes distintos (orden por vídeo y tiempo, K partes, uno por
  parte): los positivos son la misma persona en otro momento, cámara y sitio, nunca dos frames seguidos.

Sin validación en Hospitalet: se guardan los pesos cada `--cada` pasos y se elige con la simulación (acierto a la
salida de los grupos), nunca con prueba1 ni Gòtics, que solo se miden.

    python -m tracking_lab.train_reid_dorsal --datos outputs/reid_dorsal/datos.npz \
        --init outputs/real/octubre/reid/clean.pt --out outputs/reid_dorsal/dorsal.pt --device cpu
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from .train_reid_tramos import (
    aumentar,
    build,
    load_clean,
    prep,
    supcon,
    triplete_blando,
)


class Muestreador:
    def __init__(self, z, P=16, K=4, seed=0):
        self.P, self.K = P, K
        self.rng = random.Random(seed)
        ident, eq = z["ident"], z["equipo"]
        orden = np.lexsort((z["t"], z["video"]))
        self.filas = {int(i): orden[ident[orden] == i] for i in np.unique(ident)}
        self.eq = {i: int(eq[f[0]]) for i, f in self.filas.items()}
        self.ids = list(self.filas)
        # el ancla se sortea en proporción a la raíz de los recortes (que las identidades grandes no lo llenen todo)
        w = np.sqrt([len(self.filas[i]) for i in self.ids])
        self.w = w / w.sum()

    def lote(self):
        rng = self.rng
        a = self.ids[int(np.random.choice(len(self.ids), p=self.w))]
        comp = [i for i in self.ids if i != a and self.eq[i] == self.eq[a]]
        otros = [i for i in self.ids if i != a and self.eq[i] != self.eq[a]]
        rng.shuffle(comp)
        rng.shuffle(otros)
        elegidos = ([a] + comp + otros)[: self.P]
        idx, lab = [], []
        for j, i in enumerate(elegidos):
            f = self.filas[i]
            partes = np.array_split(f, min(self.K, len(f)))
            pick = [int(rng.choice(list(p))) for p in partes]
            while len(pick) < self.K:
                pick.append(int(rng.choice(list(f))))
            idx += pick
            lab += [j] * self.K
        return idx, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="outputs/reid_dorsal/datos.npz")
    ap.add_argument("--init", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--descongelar", type=int, default=6)
    ap.add_argument("--pasos", type=int, default=1500)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cada", type=int, default=500, help="guardar pesos cada N pasos")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hilos", type=int, default=0)
    ap.add_argument("--out", default="outputs/reid_dorsal/dorsal.pt")
    a = ap.parse_args()
    import torch
    if a.hilos:
        torch.set_num_threads(a.hilos)
    torch.manual_seed(0)
    np.random.seed(0)
    rng = random.Random(1)
    z = np.load(a.datos)
    X = z["crops"]
    ms = Muestreador(z, a.P, a.K)
    log = {"args": vars(a), "recortes": len(X), "identidades": len(ms.ids), "curva": []}
    print(json.dumps(log), flush=True)
    model = build("small")
    load_clean(model, a.init)
    for p in model.backbone.parameters():
        p.requires_grad = False
    for blk in list(model.backbone.encoder.layer)[-a.descongelar:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.backbone.layernorm.parameters():
        p.requires_grad = True
    model.to(a.device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.pasos, pct_start=0.1)
    stem = str(Path(a.out).with_suffix(""))

    def guardar(nombre):
        torch.save({"arch": "small", "sd": {k: v.cpu() for k, v in model.state_dict().items()}}, nombre)

    t0 = time.time()
    acum = []
    for paso in range(1, a.pasos + 1):
        idx, lab = ms.lote()
        otros = [X[rng.randrange(len(X))] for _ in idx]
        b = np.stack([prep(aumentar(X[i], o, rng)) for i, o in zip(idx, otros)])
        x = torch.from_numpy(b).to(a.device)
        y = torch.tensor(lab, device=a.device)
        zz = model(x)
        loss = supcon(zz, y) + triplete_blando(zz, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        acum.append(float(loss))
        if paso % 25 == 0:
            r = {"paso": paso, "perdida": round(float(np.mean(acum)), 4), "s": round(time.time() - t0)}
            log["curva"].append(r)
            acum = []
            print(r, flush=True)
        if paso % a.cada == 0 and paso < a.pasos:
            guardar(f"{stem}_p{paso}.pt")
    guardar(a.out)
    Path(stem + ".json").write_text(json.dumps(log, indent=1))
    print("fin", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
