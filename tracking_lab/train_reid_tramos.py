"""Re-ID entre compañeros entrenado con tramos sin contacto de vídeo real sin etiquetas (`tramos_reales`).

- Positivos: recortes del mismo tramo (tramo limpio = una persona; pureza 0,997 en el clip etiquetado).
- Negativos: solo tramos que existen a la vez (en el mismo instante son por fuerza personas distintas), con prioridad a
  los del mismo equipo. El muestreador de octubre cogía identidades «cercanas en el tiempo» que podían ser la misma
  persona en otro trozo de pista: negativos falsos justo en el caso difícil.
- Pérdida: SupCon (como `clean`) + triplete con margen blando (el margen duro colapsaba los embeddings).
- Aumentos: jugadores lejanos (reescalado), volteo, brillo, borrado parcial y **tapado por otro jugador** (se pega
  un trozo de otro recorte del lote), porque el re-ID hace falta justo a la salida de los contactos.
- Validación sin etiquetas en partidos apartados: en instantes al azar, el recorte de un tramo frente a los
  prototipos (recortes a ≥ 1 s) de todos los tramos simultáneos del mismo equipo; acierto rank-1.

    python -m tracking_lab.train_reid_tramos --tramos outputs/tanda6/tramos --train santboi1 santboi2 \
        --val daventry --arch small --init clean.pt --out outputs/tanda6/reid/A_small.pt
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ARCH = {"small": ("facebook/dinov2-small", 384), "base": ("facebook/dinov2-base", 768)}


def build(arch="small"):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    name, dim = ARCH[arch]

    class ReID(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(name)
            self.head = torch.nn.Sequential(torch.nn.Linear(2 * dim, 256), torch.nn.BatchNorm1d(256))

        def forward(self, x):
            o = self.backbone(pixel_values=x).last_hidden_state
            return F.normalize(self.head(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)), dim=1)

    return ReID()


def load_clean(model, path):
    """Pesos `clean.pt` de octubre (nombres de capas de otra versión de transformers)."""
    import torch
    sd = torch.load(path, map_location="cpu")
    ren = {".attention.attention.query.": ".attention.q_proj.", ".attention.attention.key.": ".attention.k_proj.",
           ".attention.attention.value.": ".attention.v_proj.", ".attention.output.dense.": ".attention.o_proj."}
    want = set(model.state_dict())
    fixed = {}
    for k, v in sd.items():
        if k not in want:
            for a, b in ren.items():
                k = k.replace(a, b)
            if k not in want:
                for a, b in ren.items():
                    k = k.replace(b, a)
        fixed[k] = v
    model.load_state_dict(fixed)


def prep(x_bgr):
    """Recorte BGR → tensor normalizado 3×224×112 (el mismo preproceso que `RucklabReID.embed`)."""
    x = cv2.resize(np.ascontiguousarray(x_bgr[:, :, ::-1]), (112, 224), interpolation=cv2.INTER_LINEAR)
    return ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


class ReIDTramos:
    """Mismo uso que `RucklabReID`: `ReIDTramos(path).embed(X)` con recortes BGR."""

    def __init__(self, path, device="cpu"):
        import torch
        ck = torch.load(path, map_location="cpu")
        self.torch, self.device = torch, device
        self.model = build(ck["arch"])
        self.model.load_state_dict(ck["sd"])
        self.model.eval().to(device)

    def embed(self, X, bs=64):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                b = np.stack([prep(x) for x in X[i:i + bs]])
                out.append(self.model(torch.from_numpy(b).to(self.device)).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 256), np.float32)


# ------------------------------------------------------------------------------------------------ datos
class Datos:
    """Recortes y tramos de varios trozos. Un tramo = (trozo, id) con sus filas ordenadas por frame."""

    def __init__(self, dirs):
        crops, self.tramo_de, frames = [], [], []
        self.tramos = []          # (indices de filas, frame inicio, frame fin, equipo, trozo)
        n0 = 0
        self.por_trozo = defaultdict(list)
        for k, d in enumerate(dirs):
            z = np.load(d / "tramos.npz")
            if not len(z["tramo"]):
                continue
            crops.append(z["crops"])
            frames.append(z["frame"])
            for t in np.unique(z["tramo"]):
                idx = np.nonzero(z["tramo"] == t)[0]
                idx = idx[np.argsort(z["frame"][idx])]
                fr = z["frame"][idx]
                eq = int(np.bincount(z["equipo"][idx] + 1).argmax()) - 1
                self.por_trozo[k].append(len(self.tramos))
                self.tramos.append((idx + n0, int(fr[0]), int(fr[-1]), eq, k))
            n0 += len(z["tramo"])
        self.X = np.concatenate(crops) if crops else np.zeros((0, 128, 64, 3), np.uint8)
        self.frame = np.concatenate(frames) if frames else np.zeros(0, int)
        self.trozos = [k for k, v in self.por_trozo.items() if len(v) >= 4]

    def resumen(self):
        return {"recortes": int(len(self.X)), "tramos": len(self.tramos), "trozos": len(self.trozos),
                "con_equipo": float(np.mean([t[3] >= 0 for t in self.tramos])) if self.tramos else 0.0}


class Muestreador:
    """Lote de P tramos que existen todos en un mismo instante t (negativos seguros), primero los del equipo del
    ancla, y K recortes repartidos a lo largo de cada tramo."""

    def __init__(self, datos: Datos, P=16, K=4, seed=0):
        self.d, self.P, self.K = datos, P, K
        self.rng = random.Random(seed)
        self.peso = np.array([sum(len(datos.tramos[t][0]) for t in datos.por_trozo[k]) for k in datos.trozos], float)
        self.peso /= self.peso.sum()

    def lote(self):
        d, rng = self.d, self.rng
        for _ in range(100):
            k = d.trozos[int(np.random.choice(len(d.trozos), p=self.peso))]
            trs = d.por_trozo[k]
            a = d.tramos[rng.choice(trs)]
            t = rng.randint(a[1], a[2])
            vivos = [i for i in trs if d.tramos[i][1] <= t <= d.tramos[i][2] and len(d.tramos[i][0]) >= 2]
            if len(vivos) >= 4:
                break
        ancla = rng.choice(vivos)
        eq = d.tramos[ancla][3]
        comp = [i for i in vivos if i != ancla and eq >= 0 and d.tramos[i][3] == eq]
        otros = [i for i in vivos if i != ancla and i not in comp]
        rng.shuffle(comp)
        rng.shuffle(otros)
        elegidos = ([ancla] + comp + otros)[: self.P]
        idx, lab = [], []
        for j, i in enumerate(elegidos):
            filas = d.tramos[i][0]
            partes = np.array_split(filas, min(self.K, len(filas)))
            pick = [rng.choice(list(p)) for p in partes]
            while len(pick) < self.K:
                pick.append(rng.choice(list(filas)))
            idx += pick
            lab += [j] * self.K
        return idx, lab


def aumentar(x, otro, rng):
    x = x.copy()
    if rng.random() < 0.35:                      # tapado por otro jugador (trozo de otro recorte)
        h, w = x.shape[:2]
        dx = int(rng.uniform(0.35, 0.8) * w) * (1 if rng.random() < 0.5 else -1)
        o = np.roll(otro, dx, axis=1)
        m = np.zeros((h, w), bool)
        if dx > 0:
            m[:, :dx] = True
        else:
            m[:, w + dx:] = True
        y0 = int(rng.uniform(0, 0.4) * h)
        m[:y0] = False
        x[m] = o[m]
    if rng.random() < 0.6:                       # jugadores lejanos (25-100 px)
        hh = rng.randint(25, 100)
        x = cv2.resize(cv2.resize(x, (max(8, hh // 2), hh), interpolation=cv2.INTER_AREA), (64, 128))
    if rng.random() < 0.5:
        x = x[:, ::-1]
    x = x.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
    if rng.random() < 0.25:                      # borrado parcial
        h, w = x.shape[:2]
        eh, ew = int(h * rng.uniform(0.15, 0.4)), int(w * rng.uniform(0.3, 0.8))
        y0, x0 = rng.randint(0, h - eh), rng.randint(0, w - ew)
        x[y0:y0 + eh, x0:x0 + ew] = np.random.uniform(0, 255, 3)
    return np.clip(x, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ pérdidas
def supcon(z, labels, t=0.07):
    import torch
    sim = z @ z.T / t
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def triplete_blando(z, labels):
    import torch
    import torch.nn.functional as F
    dist = torch.cdist(z, z)
    pos = labels[:, None] == labels[None, :]
    dp = (dist * pos).max(1).values
    dn = dist.masked_fill(pos, 1e4).min(1).values
    return F.softplus(dp - dn).mean()


# ------------------------------------------------------------------------------------------------ validación
def validar(embed, datos: Datos, fps=15, paso_s=1.0, sep_s=1.0, seed=0):
    """Rank-1 sin etiquetas: recorte del tramo i en el instante t frente a los prototipos (recortes a ≥ `sep_s`) de
    los tramos simultáneos; entre compañeros (mismo equipo) y entre todos."""
    if not len(datos.X):
        return {}
    E = embed(datos.X)
    E = E - E.mean(0)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    ok_c = ok_t = n_c = n_t = 0
    for k in datos.trozos:
        trs = datos.por_trozo[k]
        fin = max(datos.tramos[i][2] for i in trs)
        for t in range(0, fin + 1, int(paso_s * fps)):
            vivos = [i for i in trs if datos.tramos[i][1] <= t <= datos.tramos[i][2]]
            q, g = {}, {}
            for i in vivos:
                filas = datos.tramos[i][0]
                fr = datos.frame[filas]
                j = int(np.argmin(np.abs(fr - t)))
                lejos = filas[np.abs(fr - t) >= sep_s * fps]
                if abs(int(fr[j]) - t) > fps // 3 or not len(lejos):
                    continue
                q[i] = E[filas[j]]
                p = E[lejos].mean(0)
                g[i] = p / (np.linalg.norm(p) + 1e-9)
            ids = list(q)
            if len(ids) < 3:
                continue
            G = np.stack([g[i] for i in ids])
            eqs = np.array([datos.tramos[i][3] for i in ids])
            for a, i in enumerate(ids):
                s = G @ q[i]
                n_t += 1
                ok_t += int(np.argmax(s) == a)
                if eqs[a] >= 0:
                    m = eqs == eqs[a]
                    if m.sum() >= 3:
                        n_c += 1
                        ok_c += int(np.argmax(np.where(m, s, -9)) == a)
    return {"rank1_companeros": ok_c / max(n_c, 1), "n_companeros": n_c,
            "rank1_todos": ok_t / max(n_t, 1), "n_todos": n_t}


# ------------------------------------------------------------------------------------------------ entrenamiento
def trozos_de(raiz, nombres):
    out = []
    for p in sorted(Path(raiz).iterdir()):
        if (p / "tramos.npz").exists() and (p / "info.json").exists():
            if json.loads((p / "info.json").read_text())["video"] in nombres:
                out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tramos", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--arch", default="small", choices=list(ARCH))
    ap.add_argument("--init", default=None, help="clean.pt de octubre (solo arch small)")
    ap.add_argument("--descongelar", type=int, default=6, help="bloques finales del backbone que se entrenan")
    ap.add_argument("--pasos", type=int, default=4000)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cada", type=int, default=500, help="validar cada N pasos")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    rng = random.Random(1)
    tr = Datos(trozos_de(a.tramos, a.train))
    va = Datos(trozos_de(a.tramos, a.val))
    log = {"args": vars(a), "train": tr.resumen(), "val": va.resumen(), "curva": []}
    print(json.dumps(log), flush=True)
    model = build(a.arch)
    if a.init:
        load_clean(model, a.init)
    for p in model.backbone.parameters():
        p.requires_grad = False
    capas = model.backbone.encoder.layer
    for blk in list(capas)[-a.descongelar:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.backbone.layernorm.parameters():
        p.requires_grad = True
    model.to(a.device)
    dev = a.device

    def embed(X, bs=256):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            for i in range(0, len(X), bs):
                b = torch.from_numpy(np.stack([prep(x) for x in X[i:i + bs]])).to(dev)
                out.append(model(b).float().cpu().numpy())
        model.train()
        return np.concatenate(out)

    def guardar(nombre):
        torch.save({"arch": a.arch, "sd": {k: v.cpu() for k, v in model.state_dict().items()}}, nombre)

    # `--out` = pesos finales; además `_p1000`, `_p2000` y `_mejorval` (mejor en la validación sin etiquetas, que con
    # tramos limpios casi se satura: se elige con la simulación, que sí tiene identidades)
    stem = str(Path(a.out).with_suffix(""))
    v0 = validar(embed, va)
    log["curva"].append({"paso": 0, **v0})
    print("paso 0", v0, flush=True)
    mejor = v0.get("rank1_companeros", 0)
    guardar(stem + "_mejorval.pt")
    params = [{"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": a.lr * 0.2},
              {"params": model.head.parameters(), "lr": a.lr}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.2, a.lr], total_steps=a.pasos, pct_start=0.1)
    mu = Muestreador(tr, a.P, a.K)
    model.train()
    perd, t0 = [], time.time()
    for s in range(1, a.pasos + 1):
        idx, lab = mu.lote()
        otros = np.random.randint(0, len(idx), len(idx))
        xb = np.stack([prep(aumentar(tr.X[i], tr.X[idx[o]], rng)) for i, o in zip(idx, otros)])
        x = torch.from_numpy(xb).to(dev)
        y = torch.tensor(lab, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            z = model(x)
        z = z.float()
        loss = supcon(z, y) + triplete_blando(z, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        perd.append(loss.item())
        if s % 100 == 0:
            print(f"paso {s} pérdida {np.mean(perd[-100:]):.4f} {time.time() - t0:.0f} s", flush=True)
        if s % a.cada == 0 or s == a.pasos:
            v = validar(embed, va)
            v.update({"paso": s, "perdida": float(np.mean(perd[-a.cada:])), "seg": round(time.time() - t0)})
            log["curva"].append(v)
            print("VAL", json.dumps(v), flush=True)
            if v.get("rank1_companeros", 0) > mejor:
                mejor = v["rank1_companeros"]
                guardar(stem + "_mejorval.pt")
                log["mejor_paso"] = s
        if s in (1000, 2000):
            guardar(f"{stem}_p{s}.pt")
    guardar(a.out)
    log["mejor_rank1_companeros"] = mejor
    Path(a.out).with_suffix(".json").write_text(json.dumps(log, indent=1))
    print("FIN", a.out, mejor, flush=True)


if __name__ == "__main__":
    main()
