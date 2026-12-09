"""Re-ID `clean` del proyecto rucklab (octubre): DINOv2-small + cabeza lineal, contrastivo (TeamTrack + recortes
propios de rugby sin etiquetas, sin el tramo de evaluación). Pesos en R2 `experimentos/2026-10-29/reid_train/clean.pt`.
"""
from __future__ import annotations

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class RucklabReID:
    def __init__(self, path, device="cpu"):
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel

        class ReID(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = AutoModel.from_pretrained("facebook/dinov2-small")
                self.head = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.BatchNorm1d(256))

            def forward(self, x):
                o = self.backbone(pixel_values=x).last_hidden_state
                return F.normalize(self.head(torch.cat([o[:, 0], o[:, 1:].mean(1)], 1)), dim=1)

        self.torch, self.device = torch, device
        self.model = ReID()
        sd = torch.load(path, map_location=device)
        ren = {".attention.attention.query.": ".attention.q_proj.", ".attention.attention.key.": ".attention.k_proj.",
               ".attention.attention.value.": ".attention.v_proj.", ".attention.output.dense.": ".attention.o_proj."}
        want = set(self.model.state_dict())
        fixed = {}
        for k, v in sd.items():                # nombres de capas de versiones antiguas de transformers
            if k not in want:
                for a, b in ren.items():
                    k = k.replace(a, b)
            fixed[k] = v
        self.model.load_state_dict(fixed)
        self.model.eval().to(device)

    @staticmethod
    def prep(X):
        """Recortes BGR → (N, 224, 112, 3) uint8 RGB al tamaño del entrenamiento. Va aparte para hacerlo en otro hilo
        mientras la GPU trabaja; la normalización se hace en el dispositivo (sube 4 veces menos datos)."""
        if not len(X):
            return np.zeros((0, 224, 112, 3), np.uint8)
        return np.stack([cv2.resize(x[:, :, ::-1], (112, 224), interpolation=cv2.INTER_LINEAR) for x in X])

    def embed_prep(self, b, bs=64):
        """Embeddings de recortes preparados con `prep`. Normaliza como en el entrenamiento ((x / 255 − media) / desv.,
        en float32; dividir por tensores para que la GPU redondee igual que numpy)."""
        torch = self.torch
        if not hasattr(self, "_norm"):
            self._norm = tuple(torch.tensor(v, device=self.device).view(1, -1, 1, 1) for v in (MEAN, STD)) + (
                torch.tensor(255.0, device=self.device),)
        mu, sd, k255 = self._norm
        out = []
        with torch.no_grad():
            for i in range(0, len(b), bs):
                x = torch.from_numpy(b[i:i + bs]).to(self.device).permute(0, 3, 1, 2).float()
                x = (x / k255 - mu) / sd
                out.append(self.model(x.contiguous()).cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 256), np.float32)

    def embed(self, X, bs=64):
        """X: recortes BGR."""
        return self.embed_prep(self.prep(X), bs)
