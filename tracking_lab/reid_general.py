"""Re-ID con modelos generales preentrenados, sin afinar (no se entrena con datos reales ni con el render).

    python -m tracking_lab.reid_general --out docs/tracking/reid_general.json

Rasgos de un recorte de jugador con DINOv2 / CLIP (timm, pesos públicos) y comparación de rank-1 con el
protocolo de `eval_real` (recortes limpios de las cajas verdaderas, vistas del mismo jugador a ≥ 2 s), en el
clip real (solo para medir) y en el sintético MPFB.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

MODELS = {
    "DINOv2-S": "vit_small_patch14_dinov2.lvd142m",
    "DINOv2-B": "vit_base_patch14_dinov2.lvd142m",
    "CLIP ViT-B/16": "vit_base_patch16_clip_224.openai",
}


class GeneralEmbedder:
    """Rasgo = token CLS + media de los parches (normalizados), con entrada 224×112 (persona de pie)."""

    def __init__(self, name, size=(224, 112), device="cpu"):
        import timm
        import torch
        self.torch = torch
        self.model = timm.create_model(MODELS.get(name, name), pretrained=True, num_classes=0,
                                       dynamic_img_size=True).eval().to(device)
        cfg = self.model.pretrained_cfg
        self.mean = np.array(cfg.get("mean", (0.485, 0.456, 0.406)), np.float32)
        self.std = np.array(cfg.get("std", (0.229, 0.224, 0.225)), np.float32)
        self.size, self.device = size, device

    def embed(self, X, bs=64):
        torch = self.torch
        H, W = self.size
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                b = np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)[..., ::-1] for x in X[i:i + bs]])
                b = (b.astype(np.float32) / 255 - self.mean) / self.std
                t = torch.from_numpy(b).permute(0, 3, 1, 2).to(self.device)
                tok = self.model.forward_features(t)                  # (B, 1+reg+N, C)
                npre = getattr(self.model, "num_prefix_tokens", 1)
                cls = tok[:, 0]
                patch = tok[:, npre:].mean(1)
                f = torch.cat([torch.nn.functional.normalize(cls, dim=1),
                               torch.nn.functional.normalize(patch, dim=1)], 1)
                out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def torso_hist(X, bins=(8, 8, 4)):
    """Histograma HSV de la zona de la camiseta y el pantalón (sin césped)."""
    out = []
    for x in X:
        h = x.shape[0]
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)
        feats = []
        for a, b in ((0.15, 0.5), (0.5, 0.7)):
            r = hsv[int(a * h):int(b * h), int(0.2 * x.shape[1]):int(0.8 * x.shape[1])]
            m = ~((r[..., 0] > 30) & (r[..., 0] < 90) & (r[..., 1] > 50))
            hh = cv2.calcHist([r], [0, 1, 2], m.astype(np.uint8), list(bins), [0, 180, 0, 256, 0, 256]).ravel()
            feats.append(np.sqrt(hh / (hh.sum() + 1e-6)))
        out.append(np.concatenate(feats))
    F = np.array(out, np.float32)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--sim", default="outputs/tanda2/clips/partido_s0_f840")
    ap.add_argument("--modelos", nargs="*", default=list(MODELS))
    ap.add_argument("--out", default="docs/tracking/reid_general.json")
    a = ap.parse_args()
    from .eval_real import clean_crops, load_real, load_sim, rank1, team_quality
    from .eval_render import crops_for
    from .reid import hist_embed
    res = {}
    for cname, c in (("sintetico", load_sim(Path(a.sim))), ("real", load_real(Path(a.real)))):
        dets = c["dets"]["mpfb"] if "dets" in c else np.load(Path(a.real) / "dets_coco.npy")
        _, _, maj, _ = team_quality(c, dets)
        d, ids = clean_crops(c, every=2)
        X = crops_for(c["frames"][0].parent, d)
        team = c["team_gt"][ids] if c["team_gt"] is not None else np.array([maj.get(int(i), -1) for i in ids])
        feats = {"histogramas (actual)": hist_embed(X), "histograma camiseta/pantalón": torso_hist(X)}
        for m in a.modelos:
            feats[m] = GeneralEmbedder(m).embed(X)
            print(f"{cname}: {m} listo", flush=True)
        for m in a.modelos:                                            # combinación con color
            feats[f"{m} + color"] = np.concatenate([feats[m], feats["histograma camiseta/pantalón"]], 1)
        res[cname] = {}
        for k, F in feats.items():
            Fc = F - F.mean(0)
            r = rank1(Fc, ids, d[:, 0], team)
            res[cname][k] = r
            print(f"{cname:10s} {k:34s} rank-1 todos {r['rank1_todos']:.2f}  entre compañeros "
                  f"{r.get('rank1_companeros', float('nan')):.2f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
