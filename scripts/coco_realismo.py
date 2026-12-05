"""Proxy de realismo: confianza de detectores COCO (fotos reales) sobre los jugadores renderizados (solo GT sintético).

    python scripts/coco_realismo.py docs/realismo/coco_mpfb_vs_ia.json   # compara outputs/prueba_veo2, prueba_ia y prueba_bedlam
"""
import glob, json, sys
from pathlib import Path
import cv2, numpy as np
from rucksim.boxsim.render import BoxGT

def iou(a, B):
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1]); x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (B[:, 2]-B[:, 0])*(B[:, 3]-B[:, 1]) - i)

import rfdetr
from ultralytics import YOLO
rf = rfdetr.RFDETRMedium(resolution=960)
yo = YOLO("yolo11n.pt")
res = {}
for tag in ("prueba_veo2", "prueba_ia", "prueba_bedlam"):
    conf = {"rfdetr": [], "yolo11n": []}
    for f in sorted(glob.glob(f"outputs/{tag}/renders/*/frames/*.png")):
        rd = Path(f).parents[1]; k = int(Path(f).stem)
        g = BoxGT.load(rd / "boxes.npz"); B = g.visible[k]
        ok = np.isfinite(B[:, 0]) & (g.vis[k] > 0.5) & ((B[:, 3] - B[:, 1]) >= 20)
        G = B[ok]
        img = cv2.imread(f)
        p = rf.predict(img[:, :, ::-1].copy(), threshold=0.01)
        D = {"rfdetr": np.c_[p.xyxy, p.confidence][p.class_id == 1]}
        r = yo.predict(img, conf=0.01, classes=[0], imgsz=1280, verbose=False)[0]
        D["yolo11n"] = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]
        for name, d in D.items():
            for gb in G:
                m = iou(gb, d[:, :4]) >= 0.5 if len(d) else np.zeros(0, bool)
                conf[name].append(float(d[m, 4].max()) if m.any() else 0.0)
    res[tag] = {n: {"n": len(c), "conf_media": round(float(np.mean(c)), 3),
                    "recall@0.3": round(float(np.mean(np.array(c) >= 0.3)), 3),
                    "recall@0.5": round(float(np.mean(np.array(c) >= 0.5)), 3)} for n, c in conf.items()}
    print(tag, res[tag], flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
