"""Lector de dorsales con un modelo de visión y lenguaje sin entrenar (Qwen3-VL), para compararlo con `DorsalNet`.

Entrada: recortes del torso (los mismos de 128×128 que ve `DorsalNet`, `dorsal.torso_crop`). Salida por recorte, en el
formato de `DorsalNet.predict` más el reparto de la primera cifra:

    [número (−1 si no lee), p_legible, confianza del número, P(primera cifra = 0..9)]

- p_legible = probabilidad de que la respuesta empiece por una cifra (frente a «X»);
- confianza = P(número completo | empieza por cifra), con las probabilidades de cada paso de la respuesta voraz.

    python -m tracking_lab.lector_vlm --modelo Qwen/Qwen3-VL-8B-Instruct --npz outputs/lectores/hosp_1200.npz \
        --out outputs/lectores/vlm8b_hosp.npy
    python -m tracking_lab.lector_vlm ... --tars outputs/tanda8/torsos --out outputs/lectores/vlm_torsos   # por tar

Necesita GPU para ir rápido (en CPU solo sirve para probar el código con `--prueba`, un modelo de pesos al azar).
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np

PROMPT = ("This is a crop of a rugby player's torso. Read the shirt number printed on it. "
          "Answer with the number only (digits). If no number is clearly readable, answer X.")
COLS = 13


class LectorVLM:
    def __init__(self, modelo, lado=320, dev=None, prueba=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(modelo)
        self.proc.tokenizer.padding_side = "left"
        if prueba:                      # pesos al azar y una sola capa: solo para probar el código en CPU
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(modelo)
            for c in (getattr(cfg, "text_config", None), cfg):
                if c is not None and hasattr(c, "num_hidden_layers"):
                    c.num_hidden_layers = 1
            vc = getattr(cfg, "vision_config", None)
            if vc is not None:
                for k in ("depth", "num_hidden_layers"):
                    if hasattr(vc, k):
                        setattr(vc, k, 1)
                if hasattr(vc, "deepstack_visual_indexes"):
                    vc.deepstack_visual_indexes = []
            self.model = AutoModelForImageTextToText.from_config(cfg).eval()
        else:
            self.model = AutoModelForImageTextToText.from_pretrained(
                modelo, dtype=torch.bfloat16, device_map=self.dev).eval()
        self.lado = lado
        tok = self.proc.tokenizer
        self.dig = np.array([tok.convert_tokens_to_ids(str(d)) for d in range(10)])
        self.fin = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id}
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.texto = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    def leer(self, X, bs=64):
        """X: (N, H, W, 3) BGR uint8. Devuelve (N, 13)."""
        import cv2
        from PIL import Image
        torch = self.torch
        out = np.zeros((len(X), COLS), np.float32)
        out[:, 0] = -1
        for s in range(0, len(X), bs):
            imgs = [Image.fromarray(cv2.cvtColor(cv2.resize(x, (self.lado, self.lado), interpolation=cv2.INTER_CUBIC),
                                                 cv2.COLOR_BGR2RGB)) for x in X[s:s + bs]]
            enc = self.proc(text=[self.texto] * len(imgs), images=imgs, padding=True, return_tensors="pt")
            enc = enc.to(self.model.device)
            with torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=4, do_sample=False, output_scores=True,
                                        return_dict_in_generate=True)
            gen = g.sequences[:, enc["input_ids"].shape[1]:]
            probs = [torch.softmax(sc.float(), -1) for sc in g.scores]
            # solo hacen falta la probabilidad del token elegido en cada paso y las cifras del primer paso
            ptok = torch.stack([probs[t].gather(1, gen[:, t:t + 1]).squeeze(1) for t in range(len(probs))], 1)
            ptok = ptok.cpu().numpy()
            p0dig = probs[0][:, torch.as_tensor(self.dig, device=probs[0].device)].cpu().numpy()
            nuevos = gen.cpu().numpy()
            for b in range(len(imgs)):
                fila = out[s + b]
                p0 = p0dig[b]
                fila[3:] = p0
                fila[1] = p0.sum()
                cifras, conf = [], 1.0
                for t, tk in enumerate(nuevos[b]):
                    if tk in self.dig and len(cifras) == 2:      # tres cifras: no es un dorsal
                        cifras = []
                        break
                    if tk in self.dig:
                        pt = ptok[b, t]
                        conf *= pt / max(fila[1], 1e-9) if t == 0 else pt
                        cifras.append(int(np.flatnonzero(self.dig == tk)[0]))
                    else:
                        if cifras and int(tk) in self.fin:
                            conf *= ptok[b, t]
                        break
                if cifras and not (len(cifras) == 2 and cifras[0] == 0):
                    fila[0] = int("".join(map(str, cifras)))
                    fila[2] = conf
        return out


def _tar_recortes(path):
    import cv2
    with tarfile.open(path) as tf:
        ms = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".jpg")]
        X = [cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), 1) for m in ms]
    return [m.name for m in ms], np.array(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--lado", type=int, default=320, help="lado al que se escala el recorte antes del modelo")
    ap.add_argument("--npz", help="npz con `crops` (N, H, W, 3)")
    ap.add_argument("--tars", nargs="+", help="tars de recortes .jpg (uno por salida)")
    ap.add_argument("--out", required=True, help="npy (con --npz) o carpeta (con --tars)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max", type=int, default=0, help="solo los primeros N (pruebas)")
    ap.add_argument("--prueba", action="store_true", help="pesos al azar, una capa (probar el código en CPU)")
    a = ap.parse_args()
    L = LectorVLM(a.modelo, a.lado, prueba=a.prueba)
    t0 = time.time()
    n = 0
    if a.npz:
        X = np.load(a.npz)["crops"]
        X = X[:a.max] if a.max else X
        R = L.leer(X, a.bs)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.save(a.out, R)
        n = len(X)
    else:
        od = Path(a.out)
        od.mkdir(parents=True, exist_ok=True)
        tars = [p for t in a.tars for p in (sorted(Path(t).glob("*.tar")) if Path(t).is_dir() else [Path(t)])]
        for t in tars:
            dst = od / f"{t.stem}.npz"
            if dst.exists():
                continue
            nombres, X = _tar_recortes(t)
            X = X[:a.max] if a.max else X
            R = L.leer(X, a.bs) if len(X) else np.zeros((0, COLS), np.float32)
            np.savez(str(dst) + ".tmp.npz", lecturas=R, nombres=np.array(nombres[:len(R)]))
            Path(str(dst) + ".tmp.npz").rename(dst)
            n += len(X)
            print(f"{t.name}: {len(X)} recortes, {n / (time.time() - t0):.1f}/s", flush=True)
    dt = time.time() - t0
    print(json.dumps({"modelo": a.modelo, "lado": a.lado, "recortes": n, "s": round(dt, 1),
                      "por_s": round(n / max(dt, 1e-9), 2)}), flush=True)


if __name__ == "__main__":
    main()
