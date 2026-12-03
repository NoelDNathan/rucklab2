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

    def embed(self, X, bs=64):
        """X: recortes BGR. Mismo preproceso que en el entrenamiento (112×224, RGB, normalización ImageNet)."""
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                b = np.stack([(cv2.resize(x[:, :, ::-1], (112, 224), interpolation=cv2.INTER_LINEAR)
                               .astype(np.float32) / 255 - MEAN) / STD for x in X[i:i + bs]])
                out.append(self.model(torch.from_numpy(b.transpose(0, 3, 1, 2)).to(self.device)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
