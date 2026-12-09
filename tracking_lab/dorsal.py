"""Lector de dorsales entrenado con renders sintéticos (`rucksim.blender.dorsal_dataset`).

Entrada: recorte del torso (parte superior de la caja del jugador). Tres salidas:
  - legible / no legible (de frente, tapado, demasiado pequeño, borroso),
  - decenas (ninguna, 1, 2) y unidades (0–9): así lee números que no ha visto (24, 30…).

Para el tracker lo que importa es la PRECISIÓN: un dorsal mal leído puede fundir a dos jugadores.
Por eso se informa la precisión a distintos umbrales de confianza y el tracker solo usa lecturas
por encima del umbral elegido.

    python -m tracking_lab.dorsal train --data outputs/dorsal_v1 --out outputs/dorsal_model
    python -m tracking_lab.dorsal read outputs/render/partido_s0_f840 --dets dets_yolo11s_frames_movil.npy \
        --model outputs/dorsal_model/dorsal.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

S = 128                     # lado del recorte del torso (64 px: 28 % de acierto; 128 px: 72 %)
TORSO = (0.12, 0.62)        # franja vertical de la caja del jugador


def torso_crop(img, box, jitter=None, rng=None, size=S):
    x1, y1, x2, y2 = [float(v) for v in box]
    h, w = y2 - y1, x2 - x1
    a, b = TORSO
    cy1, cy2 = y1 + a * h, y1 + b * h
    side = max(cy2 - cy1, w * 0.9)
    cx, cy = (x1 + x2) / 2, (cy1 + cy2) / 2
    if jitter and rng is not None:
        cx += rng.normal(0, jitter) * side
        cy += rng.normal(0, jitter) * side
        side *= rng.uniform(1 - jitter * 2, 1 + jitter * 2)
    M = np.array([[size / side, 0, size / 2 - cx * size / side], [0, size / side, size / 2 - cy * size / side]],
                 np.float32)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def legible(p, min_px=18, min_h=6, max_ang=75):
    cd = p.get("caja_dorsal")
    return bool(cd and p["px_dorsal"] >= min_px and (cd[3] - cd[1]) >= min_h and p["angulo_espalda"] <= max_ang)


def load_samples(data_dir):
    data_dir = Path(data_dir)
    recs = [json.loads(l) for l in (data_dir / "anotaciones.jsonl").read_text().splitlines()]
    S_ = []
    for r in recs:
        for p in r["jugadores"]:
            x1, y1, x2, y2 = p["caja"]
            if (y2 - y1) < 24:
                continue
            im_path = data_dir / "images" / r["imagen"]
            if not im_path.exists():                       # lotes empaquetados: PNG → JPEG
                im_path = im_path.with_suffix(".jpg")
            S_.append({"img": str(im_path), "box": p["caja"], "num": p["dorsal"],
                       "leg": legible(p), "h": y2 - y1, "num_h": (p["caja_dorsal"][3] - p["caja_dorsal"][1])
                       if p.get("caja_dorsal") else 0})
    return S_


def degrade(img, rng):
    """Simula distancia, desenfoque, ruido y compresión de un vídeo de móvil."""
    h, w = img.shape[:2]
    s = rng.uniform(0.35, 1.0)
    if s < 0.98:
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:
        k = rng.uniform(0.3, 1.2)
        img = cv2.GaussianBlur(img, (0, 0), k)
    img = img.astype(np.float32)
    img = img * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
    img += rng.normal(0, rng.uniform(0, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        q = int(rng.uniform(35, 90))
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return img, s


class DorsalNet:
    def __init__(self, model_name="yolo11n-cls.pt", size=S):
        import torch
        from ultralytics import YOLO
        m = YOLO(model_name).model
        self.backbone = torch.nn.Sequential(*list(m.model)[:-1])
        for q in self.backbone.parameters():   # Ultralytics carga los pesos congelados (requires_grad=False)
            q.requires_grad_(True)
        with torch.no_grad():
            f = self.backbone(torch.zeros(1, 3, size, size))
        self.size = size
        d = f.shape[1]
        self.heads = torch.nn.ModuleDict({"leg": torch.nn.Linear(d, 2), "dec": torch.nn.Linear(d, 3),
                                          "uni": torch.nn.Linear(d, 10)})
        self.torch = torch

    def params(self):
        return list(self.backbone.parameters()) + list(self.heads.parameters())

    def forward(self, x):
        f = self.backbone(x).mean(dim=(2, 3))
        return {k: h(f) for k, h in self.heads.items()}

    def _to_t(self, X):
        return self.torch.from_numpy(np.ascontiguousarray(X[..., ::-1])).permute(0, 3, 1, 2).float() / 255.0

    def to(self, device):
        """Pasa la red a `device` (p. ej. "cuda"); `predict` lleva allí los recortes."""
        self.backbone.to(device)
        self.heads.to(device)
        self.dev = device
        return self

    def predict(self, X, bs=128):
        """Devuelve (número, confianza_legible, confianza_número) por recorte."""
        torch = self.torch
        dev = getattr(self, "dev", "cpu")
        self.backbone.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                o = self.forward(self._to_t(X[s:s + bs]).to(dev))
                pl = torch.softmax(o["leg"], 1)[:, 1]
                pd, pu = torch.softmax(o["dec"], 1), torch.softmax(o["uni"], 1)
                d, u = pd.argmax(1), pu.argmax(1)
                conf = pd.max(1).values * pu.max(1).values
                out.append(np.stack([(d * 10 + u).cpu().numpy(), pl.cpu().numpy(), conf.cpu().numpy()], 1))
        return np.concatenate(out) if out else np.zeros((0, 3))

    def save(self, path):
        self.torch.save({"backbone": self.backbone.state_dict(), "heads": self.heads.state_dict(), "size": self.size},
                        str(path))

    @classmethod
    def load(cls, path):
        import torch
        st = torch.load(str(path), map_location="cpu")
        n = cls(size=st.get("size", 64))   # los pesos antiguos no guardaban el tamaño (eran de 64)
        n.backbone.load_state_dict(st["backbone"])
        n.heads.load_state_dict(st["heads"])
        return n


def build_arrays(samples, rng, augment, cache, size=S):
    X, leg, dec, uni = [], [], [], []
    for s in samples:
        img = cache.get(s["img"])
        if img is None:
            img = cv2.imread(s["img"])
            cache.clear() if len(cache) > 64 else None
            cache[s["img"]] = img
        c = torso_crop(img, s["box"], jitter=0.06 if augment else None, rng=rng, size=size)
        lg = s["leg"]
        if augment:
            c, sc = degrade(c, rng)
            # al reducir, un dorsal pequeño deja de ser legible: altura efectiva de las cifras en píxeles
            eff = min(s["num_h"], s["num_h"] * size / max(0.5 * s["h"], 1)) * sc
            if lg and eff < 5:
                lg = False
        X.append(c)
        leg.append(int(lg))
        dec.append(s["num"] // 10)
        uni.append(s["num"] % 10)
    return np.array(X), np.array(leg), np.array(dec), np.array(uni)


def evaluate(net, X, leg, num):
    P = net.predict(X)
    res = {"n": int(len(X)), "n_legibles": int(leg.sum())}
    m = leg.astype(bool)
    res["acierto_numero_en_legibles"] = float((P[m, 0] == num[m]).mean()) if m.any() else None
    for thr in (0.5, 0.7, 0.9):
        use = (P[:, 1] >= 0.5) & (P[:, 2] >= thr)
        res[f"umbral_{thr}"] = {"lecturas_por_recorte": float(use.mean()),
                                "precision": float((P[use, 0] == num[use]).mean()) if use.any() else None,
                                "recall_en_legibles": float((use & m & (P[:, 0] == num)).sum() / max(m.sum(), 1))}
    return res


def train(data_dir, out_dir, epochs=12, steps=150, bs=64, lr=5e-4, seed=0, size=S):
    torch_net = DorsalNet(size=size)
    torch = torch_net.torch
    rng = np.random.default_rng(seed)
    samples = load_samples(data_dir)
    imgs = sorted({s["img"] for s in samples})
    val_imgs = set(imgs[int(0.85 * len(imgs)):]) if len(imgs) >= 5 else set()
    tr = [s for s in samples if s["img"] not in val_imgs]
    va = [s for s in samples if s["img"] in val_imgs] or tr[:32]
    print(f"{len(tr)} recortes de entrenamiento ({sum(s['leg'] for s in tr)} legibles), {len(va)} de validación",
          flush=True)
    cache = {}
    Xv, lv, dv, uv = build_arrays(va, rng, False, cache, size)
    opt = torch.optim.AdamW(torch_net.params(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    # pre-carga de imágenes completas en memoria (son pocas)
    full = {p: cv2.imread(p) for p in imgs if p not in val_imgs}
    log = []
    for ep in range(epochs):
        torch_net.backbone.train()
        tot = 0.0
        for _ in range(steps):
            batch = [tr[i] for i in rng.integers(0, len(tr), bs)]
            X, lg, dc, un = build_arrays(batch, rng, True, full, size)
            o = torch_net.forward(torch_net._to_t(X))
            lg_t, dc_t, un_t = (torch.from_numpy(v).long() for v in (lg, dc, un))
            w = lg_t.float()
            loss = ce(o["leg"], lg_t).mean() + ((ce(o["dec"], dc_t) + ce(o["uni"], un_t)) * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        ev = evaluate(torch_net, Xv, lv, dv * 10 + uv)
        log.append({"epoca": ep + 1, "perdida": tot / steps, **ev})
        print(f"época {ep + 1}: pérdida {tot / steps:.3f} | acierto en legibles {ev['acierto_numero_en_legibles']:.3f} "
              f"| precisión@0.9 {ev['umbral_0.9']['precision']} lecturas {ev['umbral_0.9']['lecturas_por_recorte']:.2f}",
              flush=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch_net.save(out / "dorsal.pt")
    (out / "entrenamiento.json").write_text(json.dumps(log, indent=1))
    return log


def read_dets(render_dir, dets_name, model_path, frames="frames_movil"):
    """Lee el dorsal de cada detección. Devuelve (num, p_legible, conf) por fila de dets."""
    rd = Path(render_dir)
    dets = np.load(rd / dets_name)
    from .train_detector import frame_files
    files = frame_files(rd, frames)
    net = DorsalNet.load(model_path)
    X = []
    cur, img = -1, None
    for r in dets:
        if int(r[0]) != cur:
            cur = int(r[0])
            img = cv2.imread(str(files[cur]))
        X.append(torso_crop(img, r[1:5], size=net.size))
    return net.predict(np.array(X))


def eval_reads(render_dir, dets, P):
    """Precisión de las lecturas sobre detecciones reales, emparejadas con la verdad del render."""
    from scipy.optimize import linear_sum_assignment

    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult

    from .trackers.kalman import iou_matrix
    rd = Path(render_dir)
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
    true = np.full(len(dets), -1)
    for f in np.unique(dets[:, 0]).astype(int):
        idx = np.nonzero(dets[:, 0] == f)[0]
        ids = [i for i in np.nonzero(present[f])[0] if sim.agents[i]["kind"] == 0]
        if not ids:
            continue
        iou = iou_matrix(gt.visible[f, ids], dets[idx, 1:5])
        r, c = linear_sum_assignment(-iou)
        for a_, b_ in zip(r, c):
            if iou[a_, b_] >= 0.5:
                true[idx[b_]] = sim.agents[ids[a_]]["number"]
    m = true >= 0
    res = {"detecciones_emparejadas": int(m.sum())}
    for thr in (0.5, 0.7, 0.9, 0.97):
        use = m & (P[:, 1] >= 0.5) & (P[:, 2] >= thr)
        res[f"umbral_{thr}"] = {"lecturas": int(use.sum()), "fraccion": float(use.sum() / max(m.sum(), 1)),
                                "precision": float((P[use, 0] == true[use]).mean()) if use.any() else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--size", type=int, default=S, help="lado del recorte del torso (px)")
    r = sub.add_parser("read")
    r.add_argument("render_dir")
    r.add_argument("--dets", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.data, a.out, epochs=a.epochs, size=a.size)
    else:
        P = read_dets(a.render_dir, a.dets, a.model)
        np.save(Path(a.render_dir) / (a.out or f"dorsal_{Path(a.dets).stem}.npy"), P)
        print(f"{len(P)} detecciones; legibles (p>0.5): {(P[:, 1] > 0.5).mean():.2f}")
        print(json.dumps(eval_reads(a.render_dir, np.load(Path(a.render_dir) / a.dets), P), indent=1))


if __name__ == "__main__":
    main()
