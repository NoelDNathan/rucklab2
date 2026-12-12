"""Pureza de identidad dentro de los eventos: SAM 3 / SAM 3.1 / v3 frente al GT de la simulación (diagnóstico, no elige nada).

Uso: python -m tracking_lab.sam_pureza"""
import json
import numpy as np
from tracking_lab.asociacion import ELEGIR, COMPROBAR, SIM
from tracking_lab.sam_contactos import v3_de, _iou, OUT
from rucksim.boxsim.render import BoxGT
from rucksim.tactical.sim import SimResult

def gt_ids(boxes, f, vis):
    g = vis[f]; ok = ~np.isnan(g[:, 0])
    if not ok.any() or not len(boxes): return [-1] * len(boxes)
    M = _iou(np.asarray(boxes, float), g[ok]); idx = np.nonzero(ok)[0]
    return [int(idx[j]) if M[i, j] >= 0.5 else -1 for i, j in enumerate(M.argmax(1))]

def medir(seq):
    s = [x for x in seq if x >= 0]
    if len(s) < 5: return None
    v, n = np.unique(s, return_counts=True)
    return n.max() / len(s), sum(a != b for a, b in zip(s, s[1:]))

tot = {}
for clip in ELEGIR + COMPROBAR:
    rd = SIM / clip
    gt = BoxGT.load(rd / "boxes.npz"); sim = SimResult.load(rd)
    pres = gt.present(0.1, 40.0); kind = np.array([a["kind"] for a in sim.agents]); pres[:, kind != 0] = False
    vis = np.where(pres[..., None], gt.visible, np.nan)
    out = v3_de(clip)
    for m in ("sam3", "sam31"):
        F = np.load(OUT / clip / f"{m}.npz")["filas"]
        F = F[F[:, 7] > 0]
        for (e, o) in {(int(a), int(b)) for a, b in F[:, [0, 2]]}:
            G = F[(F[:, 0] == e) & (F[:, 2] == o)]; G = G[np.argsort(G[:, 1])]
            seq = [gt_ids([r[3:7]], int(r[1]), vis)[0] for r in G]
            r = medir(seq)
            if r is None: continue
            tot.setdefault(m, []).append(r)
            # v3 en los mismos frames, mismo id
            seqv = []
            for f in G[:, 1].astype(int):
                k = out[(out[:, 0] == f) & (out[:, 1] == o)]
                seqv.append(gt_ids(k[:1, 2:6], f, vis)[0] if len(k) else -1)
            rv = medir(seqv)
            if rv: tot.setdefault("v3_en_" + m, []).append(rv)
for k, v in tot.items():
    a = np.array(v, float)
    print(f"{k:12s} pistas {len(a):4d}  pureza media {a[:, 0].mean():.3f}  pistas puras {np.mean(a[:, 0] == 1):.2f}  cambios de jugador por pista {a[:, 1].mean():.2f}")
