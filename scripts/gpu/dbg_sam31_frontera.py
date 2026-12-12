"""Depurar el encadenado de trozos de SAM 3.1: dos trozos que se solapan sobre el primer evento de un clip."""
import sys

import numpy as np
from PIL import Image

from tracking_lab import sam_contactos as S

clip = sys.argv[1] if len(sys.argv) > 1 else "mele_s4602"
fr, out = S.frames_de(clip), S.v3_de(clip)
vs = S.ventanas(out, S.eventos_de(out))
e, ini, fin, sem = max(vs, key=lambda v: v[2] - v[1])
vid = [np.array(Image.open(fr[f]).convert("RGB")) for f in range(ini, min(fin, ini + 140) + 1)]
Hf, Wf = vid[0].shape[:2]
rx1, ry1, rx2, ry2 = S.recorte(sem, out, ini, fin, Wf, Hf)
vid = [v[ry1:ry2, rx1:rx2] for v in vid]
print("evento", e, "recorte", (rx1, ry1, rx2, ry2), "frames", len(vid), flush=True)
pred = S._sam31_predictor()
imgs = [Image.fromarray(v) for v in vid]
A = S._sesion_31(pred, imgs[0:60], "/root/tmp_dbg")
B = S._sesion_31(pred, imgs[50:110], "/root/tmp_dbg", [S._caja(m) for m in A[50].values()])
for nom, R in (("A", A), ("B", B)):
    print(nom, "frames con salida", sorted(R)[:3], "...", sorted(R)[-3:], "n", len(R))
    print("  objetos por frame", [len(R.get(f, {})) for f in range(0, 60, 5)])
for f in (50, 55, 59):
    a, b = A.get(f, {}), B.get(f - 50, {})
    print(f"frame {f}: A {len(a)} ids {sorted(a)[:12]}  B {len(b)} ids {sorted(b)[:12]}")
    for ga, ma in list(a.items())[:10]:
        best = max(((S._iou_mascaras(ma, mb), lb) for lb, mb in b.items()), default=(0, None))
        print(f"   A{ga} área {ma.sum()} caja {S._caja(ma)} -> mejor B{best[1]} IoU {best[0]:.2f}")
