"""Re-identificación por apariencia con datos renderizados (identidades perfectas).

Pregunta: ¿puede la apariencia distinguir a compañeros con la misma equipación?
Evaluación: para cada jugador, consultas de la primera mitad del clip contra una galería con
la media de cada jugador del MISMO equipo en la segunda mitad (15 candidatos). Rank-1 y mAP.

Embeddings:
  - "hist": histogramas HSV en 4 franjas horizontales (cabeza, torso, pantalón, medias).
  - "cnn":  backbone preentrenado en ImageNet (YOLO11-cls), sin entrenar con rugby.
  - "cnn-ft": el mismo backbone afinado con pérdida triplete (compañeros = negativos difíciles).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

H, W = 128, 64


def extract_crops(render_dir, frames_sub="frames_movil", min_vis=0.6, min_h=40, every=3):
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    rd = Path(render_dir)
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    from .train_detector import frame_files
    files = frame_files(rd, frames_sub)
    X, pid, team, frm = [], [], [], []
    for k in range(0, len(files), every):
        img = None
        for i, a in enumerate(sim.agents):
            if a["kind"] != 0:
                continue
            b = gt.visible[k, i]
            if not np.isfinite(b[0]) or gt.vis[k, i] < min_vis or (b[3] - b[1]) < min_h:
                continue
            if img is None:
                img = cv2.imread(str(files[k]))
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            c = img[max(y1, 0):y2, max(x1, 0):x2]
            if c.size == 0:
                continue
            X.append(cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA))
            pid.append(i)
            team.append(a["team"])
            frm.append(k)
    return np.array(X), np.array(pid), np.array(team), np.array(frm)


def hist_embed(X, bins=(8, 4, 4)):
    out = []
    for c in X:
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        feats = []
        for a, b in ((0, 0.2), (0.2, 0.55), (0.55, 0.75), (0.75, 1.0)):
            part = hsv[int(a * H):int(b * H)]
            h = cv2.calcHist([part], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256]).ravel()
            feats.append(h / (h.sum() + 1e-6))
        v = np.sqrt(np.concatenate(feats))
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.array(out, np.float32)


class CNNEmbedder:
    """Backbone de YOLO11-cls (ImageNet) + pooling global; cabeza de proyección opcional."""

    def __init__(self, model_name="yolo11n-cls.pt", dim=128):
        import torch
        from ultralytics import YOLO
        m = YOLO(model_name).model
        layers = list(m.model)
        self.backbone = torch.nn.Sequential(*layers[:-1])   # sin la cabeza de clasificación
        for q in self.backbone.parameters():   # Ultralytics carga los pesos congelados (requires_grad=False)
            q.requires_grad_(True)
        with torch.no_grad():
            f = self.backbone(torch.zeros(1, 3, H, W))
        self.feat_dim = f.shape[1]
        self.proj = torch.nn.Linear(self.feat_dim, dim)
        self.torch = torch
        # GPU si RUCKSIM_TORCH_DEVICE lo pide y hay CUDA (en CPU, el entrenamiento tarda horas)
        import os
        want = os.environ.get("RUCKSIM_TORCH_DEVICE", "cpu")
        self.dev = torch.device(f"cuda:{want}" if want.isdigit() and torch.cuda.is_available() else "cpu")
        self.backbone.to(self.dev)
        self.proj.to(self.dev)

    def _forward(self, x):
        f = self.backbone(x)
        f = f.mean(dim=(2, 3))
        return f

    def save(self, path):
        self.torch.save({"backbone": {k: v.cpu() for k, v in self.backbone.state_dict().items()},
                         "proj": {k: v.cpu() for k, v in self.proj.state_dict().items()},
                         "dim": self.proj.out_features}, str(path))

    @classmethod
    def load(cls, path, model_name="yolo11n-cls.pt"):
        import torch
        st = torch.load(str(path), map_location="cpu")
        e = cls(model_name, dim=st["dim"])
        e.backbone.load_state_dict(st["backbone"])
        e.proj.load_state_dict(st["proj"])
        return e

    def embed(self, X, use_proj=False, bs=64):
        torch = self.torch
        self.backbone.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                x = torch.from_numpy(X[s:s + bs][..., ::-1].copy()).permute(0, 3, 1, 2).float().to(self.dev) / 255.0
                f = self._forward(x)
                if use_proj:
                    f = self.proj(f)
                outs.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, self.feat_dim), np.float32)

    def finetune(self, X, pid, team, seq, epochs=6, steps=60, P=8, K=4, lr=1e-4, margin=0.3, seed=0, id_loss=True,
                 soft=False):
        """Triplete batch-hard + clasificación por identidad (más estable que el triplete solo).
        Cada lote: P jugadores del mismo equipo y secuencia (negativos difíciles). BatchNorm congelada:
        los lotes son de un solo equipo y sesgarían sus estadísticas."""
        torch = self.torch
        rng = np.random.default_rng(seed)
        ids = {k: n for n, k in enumerate(sorted(set(zip(seq.tolist(), pid.tolist()))))}
        cls_head = torch.nn.Linear(self.proj.out_features, len(ids)).to(self.dev)
        params = list(self.backbone.parameters()) + list(self.proj.parameters()) + list(cls_head.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        groups = {}
        for n, (s, t, p) in enumerate(zip(seq, team, pid)):
            groups.setdefault((s, t), {}).setdefault(p, []).append(n)
        gkeys = [g for g, d in groups.items() if sum(len(v) >= K for v in d.values()) >= 4]
        log = []
        for ep in range(epochs):
            self.backbone.train()
            for mod in self.backbone.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()
            tot = 0.0
            for _ in range(steps):
                g = gkeys[int(rng.integers(len(gkeys)))]
                players = [p for p, v in groups[g].items() if len(v) >= K]
                sel = rng.choice(players, size=min(P, len(players)), replace=False)
                idx, lab = [], []
                for p in sel:
                    idx += list(rng.choice(groups[g][p], size=K, replace=False))
                    lab += [p] * K
                cls_lab = torch.tensor([ids[(g[0], p)] for p in lab], device=self.dev)
                xb = X[idx].copy()
                # aumentos: efectos de móvil (resolución, desenfoque, ruido, compresión, exposición) y volteo
                from .dorsal import degrade
                for n in range(len(xb)):
                    if rng.random() < 0.6:
                        xb[n] = degrade(xb[n], rng)[0]
                xb = xb.astype(np.float32)
                flip = rng.random(len(xb)) < 0.5
                xb[flip] = xb[flip][:, :, ::-1]
                x = torch.from_numpy(np.clip(xb, 0, 255)[..., ::-1].copy()).permute(0, 3, 1, 2).to(self.dev) / 255.0
                z = self.proj(self._forward(x))
                f = torch.nn.functional.normalize(z, dim=1)
                lab_t = torch.tensor(lab, device=self.dev)
                d = torch.cdist(f, f)
                same = lab_t[:, None] == lab_t[None, :]
                pos = (d * same).max(1).values
                neg = (d + same * 10).min(1).values
                # margen blando (softplus): sigue empujando aunque el margen se cumpla y evita el colapso
                # de todos los embeddings a un punto, que con el margen duro deja la pérdida clavada en `margin`
                loss = torch.nn.functional.softplus(pos - neg).mean() if soft else torch.relu(pos - neg + margin).mean()
                if id_loss:
                    loss = loss + torch.nn.functional.cross_entropy(cls_head(f * 16.0), cls_lab)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
            log.append(tot / steps)
            print(f"época {ep + 1}: pérdida {log[-1]:.3f}", flush=True)
        return log


def eval_teammates(E, pid, team, frm):
    """Rank-1 y mAP entre compañeros: consultas de la 1ª mitad vs galería (media) de la 2ª mitad."""
    mid = np.median(frm)
    q = frm < mid
    g = ~q
    res = {"rank1": [], "ap": []}
    for t in (0, 1):
        gal_ids = [p for p in np.unique(pid[g & (team == t)])]
        if len(gal_ids) < 2:
            continue
        G = np.stack([E[g & (pid == p)].mean(0) for p in gal_ids])
        G /= np.linalg.norm(G, axis=1, keepdims=True) + 1e-9
        for n in np.nonzero(q & (team == t))[0]:
            if pid[n] not in gal_ids:
                continue
            s = G @ E[n]
            order = np.argsort(-s)
            ranked = np.array(gal_ids)[order]
            res["rank1"].append(float(ranked[0] == pid[n]))
            pos = int(np.nonzero(ranked == pid[n])[0][0])
            res["ap"].append(1.0 / (pos + 1))
    return {"rank1": float(np.mean(res["rank1"])), "mAP": float(np.mean(res["ap"])), "consultas": len(res["rank1"]),
            "azar_rank1": 1.0 / 15}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="outputs/render/partido_s0_f840")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--out", default="docs/lab_v1/reid.json")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps", type=int, default=60, help="lotes por época")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--sin-id-loss", action="store_true", help="solo triplete (sin clasificación por identidad)")
    ap.add_argument("--margen-blando", action="store_true", help="triplete con softplus en vez de margen fijo")
    ap.add_argument("--weights", default="outputs/reid/cnn_ft.pt", help="dónde guardar el modelo afinado")
    a = ap.parse_args()
    Xt, pt, tt, ft = extract_crops(a.test)
    print(f"test: {len(Xt)} recortes, {len(np.unique(pt))} jugadores")
    res = {"test": a.test, "n_test": int(len(Xt))}
    res["hist"] = eval_teammates(hist_embed(Xt), pt, tt, ft)
    print("hist", res["hist"])
    emb = CNNEmbedder()
    res["cnn_imagenet"] = eval_teammates(emb.embed(Xt), pt, tt, ft)
    print("cnn", res["cnn_imagenet"])
    if a.train:
        Xs, ps, ts, ss = [], [], [], []
        for k, rd in enumerate(a.train):
            X, p, t, _ = extract_crops(rd, every=1, min_vis=0.5)
            Xs.append(X)
            ps.append(p)
            ts.append(t)
            ss.append(np.full(len(p), k))
        X, p, t, s = map(np.concatenate, (Xs, ps, ts, ss))
        print(f"entrenamiento: {len(X)} recortes de {len(a.train)} secuencias")
        res["n_train"] = int(len(X))
        res["loss"] = emb.finetune(X, p, t, s, epochs=a.epochs, steps=a.steps, lr=a.lr,
                                   id_loss=not a.sin_id_loss, soft=a.margen_blando)
        res["cnn_finetune"] = eval_teammates(emb.embed(Xt, use_proj=True), pt, tt, ft)
        print("cnn-ft", res["cnn_finetune"])
        if a.weights:
            Path(a.weights).parent.mkdir(parents=True, exist_ok=True)
            emb.save(a.weights)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
