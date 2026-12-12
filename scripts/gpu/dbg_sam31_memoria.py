import sys, time, torch, numpy as np
from PIL import Image
from tracking_lab import sam_contactos as S
clip = "mele_s4602"
fr, out = S.frames_de(clip), S.v3_de(clip)
vs = S.ventanas(out, S.eventos_de(out))
e, ini, fin, sem = max(vs, key=lambda v: v[2] - v[1])
pred = S._sam31_predictor()
for n in map(int, sys.argv[1:]):
    vid = [np.array(Image.open(fr[f]).convert("RGB")) for f in range(ini, min(fin, ini + n - 1) + 1)]
    Hf, Wf = vid[0].shape[:2]
    rx1, ry1, rx2, ry2 = S.recorte(sem, out, ini, fin, Wf, Hf)
    imgs = [Image.fromarray(v[ry1:ry2, rx1:rx2]) for v in vid]
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    try:
        R = S._sesion_31(pred, imgs, "/root/tmp_dbg")
        print(f"MEM n={n} recorte={(rx2-rx1, ry2-ry1)} pico {torch.cuda.max_memory_allocated()/1e9:.1f} GB  {time.time()-t:.0f} s  objetos f0/fin {len(R[0])}/{len(R[len(imgs)-1])}", flush=True)
    except torch.OutOfMemoryError:
        print(f"MEM n={n} SIN MEMORIA", flush=True); break
    torch.cuda.empty_cache()
