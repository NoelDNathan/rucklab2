"""Postproceso "móvil": desenfoque por movimiento de cámara, ruido, nitidez, viñeteado y compresión.

El desenfoque usa la homografía exacta entre frames (la cámara gira y hace zoom sobre su centro):
se promedian copias de la imagen deformadas a lo largo de la fracción de obturación.
Las cajas no cambian (el desenfoque es sub-frame).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..camera.model import CameraTrack


@dataclass
class PhoneLook:
    shutter: float = 0.25          # fracción del intervalo entre frames con el obturador abierto
    noise_sigma: float = 2.0       # ruido gaussiano (niveles de 8 bits)
    sharpen: float = 0.5           # cantidad de máscara de enfoque
    vignette: float = 0.15
    saturation: float = 1.05
    bitrate: str = "6M"

    @classmethod
    def random(cls, rng: np.random.Generator, overcast: float = 0.0, width: int = 1920):
        scale = width / 1920
        return cls(shutter=float(rng.uniform(0.05, 0.25) + 0.3 * overcast),
                   noise_sigma=float(rng.uniform(0.8, 3.0) + 2 * overcast), sharpen=float(rng.uniform(0.2, 0.9)),
                   vignette=float(rng.uniform(0.0, 0.3)), saturation=float(rng.uniform(0.9, 1.25)),
                   bitrate=f"{max(1.5, rng.uniform(6, 16) * scale):.1f}M")


def _motion_blur(img, H_prev2cur, shutter, max_steps=24):
    """Promedia la imagen deformada durante la exposición, centrada en el instante del frame
    (así las cajas de verdad siguen alineadas)."""
    h, w = img.shape[:2]
    Hinv = np.linalg.inv(H_prev2cur)
    c = np.array([w / 2, h / 2, 1.0])
    p = Hinv @ c
    disp = float(np.linalg.norm(p[:2] / p[2] - c[:2])) * shutter
    if disp < 0.75:
        return img
    n = int(min(max_steps, np.ceil(disp)))
    acc = np.zeros_like(img, np.float32)
    I = np.eye(3)
    for s in np.linspace(-shutter / 2, shutter / 2, n):
        Hs = I + s * (Hinv - I)
        acc += cv2.warpPerspective(img, Hs, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc / n


def apply_phone_look(frames_dir, out_dir, cam: CameraTrack, look: PhoneLook, rng: np.random.Generator,
                     homographies=None):
    """`homographies[k]`: movimiento de cámara entre el frame original anterior y el k-ésimo
    renderizado (a la frecuencia real), para que el desenfoque no dependa del submuestreo."""
    frames_dir, out_dir = Path(frames_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(frames_dir.glob("*.png"))
    vig = None
    for k, fp in enumerate(files):
        img = cv2.imread(str(fp)).astype(np.float32)
        h, w = img.shape[:2]
        Hk = homographies[k] if homographies is not None else (cam.image_to_image(k - 1, k) if k > 0 else None)
        if Hk is not None:
            img = _motion_blur(img, Hk, look.shutter)
        if look.sharpen > 0:
            blur = cv2.GaussianBlur(img, (0, 0), 1.2)
            img = img + look.sharpen * (img - blur)
        if look.saturation != 1.0:
            gray = img.mean(axis=2, keepdims=True)
            img = gray + look.saturation * (img - gray)
        if vig is None:
            yy, xx = np.mgrid[0:h, 0:w]
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
            vig = (1 - look.vignette * r2 / 2)[..., None].astype(np.float32)
        img = img * vig
        img += rng.normal(0, look.noise_sigma, img.shape).astype(np.float32)
        cv2.imwrite(str(out_dir / fp.name), np.clip(img, 0, 255).astype(np.uint8))
    return len(files)


def encode_video(frames_dir, out_path, fps, bitrate="6M"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps}", "-i",
                    str(Path(frames_dir) / "%06d.png"), "-c:v", "libx264", "-preset", "medium",
                    "-b:v", bitrate, "-maxrate", bitrate, "-bufsize", bitrate, "-pix_fmt", "yuv420p",
                    str(out_path)], check=True)
