"""Tanda 7: detecciones brutas (umbral 0,1) de un modelo en los frames a 30 fps de los clips reales, cargando el
modelo una sola vez, y (con `--embeber`) los embeddings de re-ID de las cajas que usará `eval_detectores`, en la GPU.
Así las medidas (en procesos aparte, solo CPU) no cargan nada en la GPU mientras se entrena el modelo siguiente.

    python scripts/gpu/tanda7_detectar.py --modelo D1 --pesos outputs/vast/tanda4/tanda4_rfdetr_veo2_best.pth \
        --umbral outputs/vast/tanda4/tanda4_umbral_sim.json --clips prueba1 gotics --out outputs/tanda7/dets --embeber

Con `--pesos none`, el RF-DETR-M de COCO (solo la clase persona). Guarda `OUT/{modelo}_{clip}.npy` y la caché
`<src>/emb30_{modelo}_{clip}_t7.npy` que lee `eval_detectores.medir`. Con `--solo-embeber`, usa las detecciones ya
guardadas (p. ej. cuando faltaba la banda de Gòtics al detectar).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tracking_lab.det_rfdetr import detect_lote  # noqa: E402
from tracking_lab.eval_detectores import CLIPS, alinear, preparar  # noqa: E402


def embeber(modelo, clip, raw, umbral):
    C = CLIPS[clip]
    src, lp = Path(C["src"]), Path(C["lines"])
    lines = json.loads(lp.read_text()) if lp.exists() else {}
    t0 = time.time()
    d, *_ = preparar(src, alinear(raw, umbral), lines, C["start"], src / f"emb30_{modelo}_{clip}_t7.npy")
    print(f"{modelo} {clip}: {len(d)} cajas embebidas en {time.time() - t0:.0f} s (banda: {bool(lines)})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--umbral", default="none", help="json de umbral_sim, o none (COCO)")
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--embeber", action="store_true")
    ap.add_argument("--solo-embeber", action="store_true")
    a = ap.parse_args()
    umbral = None if a.umbral == "none" else a.umbral
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.solo_embeber:
        for clip in a.clips:
            embeber(a.modelo, clip, np.load(out / f"{a.modelo}_{clip}.npy"), umbral)
        return
    import rfdetr
    pesos = None if a.pesos == "none" else a.pesos
    model = rfdetr.RFDETRMedium(resolution=960, **({"pretrain_weights": pesos} if pesos else {}))
    tiempos = {}
    for clip in a.clips:
        fr = sorted((Path(CLIPS[clip]["src"]) / "frames30").glob("*.jpg"))
        t0 = time.time()
        d = detect_lote(fr, weights=pesos, lote=a.lote, model=model)
        tiempos[clip] = {"frames": len(fr), "s": time.time() - t0}
        np.save(out / f"{a.modelo}_{clip}.npy", d)
        print(f"{a.modelo} {clip}: {len(fr)} frames, {len(d)} cajas, {len(fr) / tiempos[clip]['s']:.1f} fps",
              flush=True)
        if a.embeber:
            embeber(a.modelo, clip, d, umbral)
    (out / f"{a.modelo}.tiempos.json").write_text(json.dumps(tiempos, indent=1))


if __name__ == "__main__":
    main()
