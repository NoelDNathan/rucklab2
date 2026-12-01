"""Maniquíes frente a personas MPFB en el mismo tramo: imagen comparativa y detectores.

    python scripts/comparar_personas.py outputs/render/partido_s0_f840 outputs/realismo/partido_s0_f840_mpfb \
        --n 30 --out docs/realismo

Mide, en los mismos frames y con la misma cámara y jugadas:
- **YOLO11n de COCO** (nunca ha visto el simulador): cuanto más «persona real» parezca el render, más
  jugadores encuentra. Es una medida indirecta del realismo;
- **el detector afinado con maniquíes** (YOLO11s): si cae con las personas MPFB, lo aprendido con
  maniquíes no se traslada a cuerpos reales, y hay que reentrenar con el render nuevo.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rucksim.boxsim.render import BoxGT
from rucksim.tactical.sim import SimResult
from tracking_lab.real_detector import detection_quality

MODELOS = {"coco_yolo11n": "yolo11n.pt", "afinado_yolo11s": "outputs/det_train/s_movil/weights/best.pt"}


def detect(files, model_path, imgsz=960):
    from ultralytics import YOLO
    m = YOLO(model_path)
    rows = []
    for k, fp in enumerate(files):
        r = m.predict(str(fp), classes=[0], conf=0.1, imgsz=imgsz, verbose=False, device="cpu")[0]
        for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            rows.append([k, *b, float(s), -1, -1, -1])
    return np.array(rows, np.float32).reshape(-1, 9)


def quality(rd: Path, frames: str, n: int, model: str):
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    files = sorted((rd / frames).glob("*.png"))[:n]
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))[:n]
    present[:, [x["id"] for x in sim.agents if x["kind"] != 0]] = False
    dets = detect(files, model)
    q = detection_quality(dets, gt.visible[:n], present, gt.vis[:n])
    v = [(r, c) for r, c in q["recall_por_visibilidad"].values() if r is not None]
    q["recall_total"] = sum(r * c for r, c in v) / max(sum(c for _, c in v), 1)
    return q


def crops(rd: Path, k: int, ids, size=160):
    gt = BoxGT.load(rd / "boxes.npz")
    img = cv2.imread(str(sorted((rd / "frames").glob("*.png"))[k]))
    out = []
    for i in ids:
        x1, y1, x2, y2 = gt.visible[k, i]
        h = max(y2 - y1, 10)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        s = 0.65 * h
        a, b = int(max(cy - s, 0)), int(min(cy + s, img.shape[0]))
        c, d = int(max(cx - s, 0)), int(min(cx + s, img.shape[1]))
        out.append(cv2.resize(img[a:b, c:d], (size, size), interpolation=cv2.INTER_CUBIC))
    return np.hstack(out)


def video(A: Path, Bd: Path, out: Path, fps=30):
    """Vídeo lado a lado (frames limpios) de los dos renders."""
    import subprocess
    fa, fb = sorted((A / "frames").glob("*.png")), sorted((Bd / "frames").glob("*.png"))
    n = min(len(fa), len(fb))
    h, w = cv2.imread(str(fa[0])).shape[:2]
    W, H = 2 * w, h + 30
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "22", str(out)],
                         stdin=subprocess.PIPE)
    for k in range(n):
        bar = np.zeros((30, W, 3), np.uint8)
        for x, t in ((8, "maniquies (v1)"), (w + 8, "personas MPFB + movimiento capturado CMU (v2)")):
            cv2.putText(bar, t, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        p.stdin.write(np.vstack([bar, np.hstack([cv2.imread(str(fa[k])), cv2.imread(str(fb[k]))])]).tobytes())
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("maniqui")
    ap.add_argument("mpfb")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--frame", type=int, default=15)
    ap.add_argument("--out", default="docs/realismo")
    ap.add_argument("--video", default=None, help="solo hacer el vídeo lado a lado (ruta .mp4)")
    a = ap.parse_args()
    A, Bd, out = Path(a.maniqui), Path(a.mpfb), Path(a.out)
    if a.video:
        video(A, Bd, Path(a.video))
        return
    out.mkdir(parents=True, exist_ok=True)
    # imagen: el mismo frame con los dos tipos de persona + recortes de los jugadores más grandes
    k = a.frame
    ia = cv2.imread(str(sorted((A / "frames").glob("*.png"))[k]))
    ib = cv2.imread(str(sorted((Bd / "frames").glob("*.png"))[k]))
    gt = BoxGT.load(Bd / "boxes.npz")
    big = [int(i) for i in np.argsort(-np.nan_to_num(gt.area[k])) if gt.vis[k, i] > 0.8][:6]
    lab = np.zeros((28, ia.shape[1], 3), np.uint8)
    rows = []
    for name, img, rd in (("maniquies (v1)", ia, A), ("personas MPFB + movimiento capturado CMU (v2)", ib, Bd)):
        bar = lab.copy()
        cv2.putText(bar, name, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cr = crops(rd, k, big)
        cr = cv2.resize(cr, (img.shape[1], int(cr.shape[0] * img.shape[1] / cr.shape[1])))
        rows += [bar, img, cr]
    cv2.imwrite(str(out / "maniqui_vs_mpfb.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # detectores
    res = {}
    for frames in ("frames", "frames_movil"):
        for mn, mp in MODELOS.items():
            for tag, rd in (("maniqui", A), ("mpfb", Bd)):
                q = quality(rd, frames, a.n, mp)
                res[f"{tag}/{frames}/{mn}"] = q
                print(f"{tag:8s} {frames:13s} {mn:16s} recall {q['recall_total']:.3f} precisión {q['precision']:.3f} "
                      + " ".join(f"{b}:{r:.2f}" for b, (r, c) in q["recall_por_visibilidad"].items() if r is not None),
                      flush=True)
    meta = {t: json.loads((rd / "render_meta.json").read_text()).get("sec_per_frame") for t, rd in
            (("maniqui", A), ("mpfb", Bd))}
    res["s_por_frame"] = meta
    (out / "detectores_maniqui_vs_mpfb.json").write_text(json.dumps(res, indent=1))
    print("s/frame", meta)


if __name__ == "__main__":
    main()
