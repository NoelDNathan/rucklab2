"""Sincronizar las dos cámaras de Hospitalet por el audio (silbato, gritos, golpes): desfase de cada vídeo de la
cámara B respecto al de la A de la misma parte.

    python -m tracking_lab.sincro_audio --audio outputs/videos_privados/hospitalet/audio \
        --sondeo outputs/videos_privados/hospitalet_sondeo.json --out outputs/videos_privados/hospitalet/sincro.json

1. Envolvente de energía (log) en 1–6 kHz a 100 Hz, menos su media móvil de 2 s: queda lo que cambia (silbatos,
   golpes, voces), no el ruido de fondo de cada micrófono.
2. Correlación cruzada normalizada por FFT entre cada vídeo B y el A de su parte. Con el reloj de los móviles se busca
   en ±120 s alrededor de lo esperado; si no hay pico claro (o el reloj no sirve: `2nda Parte B`), en todo el rango.
3. Afinado a 1 ms con la señal entera (GCC-PHAT) en ±50 ms alrededor del pico.

Resultado: t_A = t_B + desfase (segundos desde el inicio de cada archivo). La distancia entre micrófonos (bandas
opuestas, ~70 m) mete hasta ~0,2 s según de dónde venga el sonido: la sincronía fina se ajustará con la imagen.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, stft

SR = 16000
HOP = 160           # 100 Hz


def leer(p):
    with wave.open(str(p)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return x


def envolvente(x):
    f, _, Z = stft(x, SR, nperseg=512, noverlap=512 - HOP, boundary=None, padded=False)
    band = (f >= 1000) & (f <= 6000)
    e = np.log(np.abs(Z[band]).astype(np.float32) ** 2 + 1e-8).mean(0)
    k = 200
    # media móvil con el número real de muestras en cada ventana (con ceros fuera, los bordes de los dos archivos
    # salían iguales y el pico caía en «empezar a la vez» o «acabar a la vez»)
    m = np.convolve(e, np.ones(k), mode="same") / np.convolve(np.ones_like(e), np.ones(k), mode="same")
    e = e - m
    e[:k], e[-k:] = 0, 0
    e = np.clip((e - e[k:-k].mean()) / (e[k:-k].std() + 1e-9), -5, 5)
    e[:k], e[-k:] = 0, 0
    return e


def xcorr_norm(a, b, solape_min=0.5):
    """Correlación normalizada de b (corto) dentro de a (largo) para cada desfase d (a[d:d+len(b)] ~ b), d puede ser
    negativo (b empieza antes que a)."""
    n = len(b)
    full = fftconvolve(a, b[::-1], mode="full")             # índice i ↔ desfase d = i - (n - 1)
    ones = fftconvolve(np.ones_like(a), np.ones(n), mode="full")
    sq = fftconvolve(a ** 2, np.ones(n), mode="full")
    s1 = fftconvolve(a, np.ones(n), mode="full")
    var = np.maximum(sq - s1 ** 2 / np.maximum(ones, 1), 1e-6)
    r = full / np.sqrt(var * n) * (ones >= solape_min * n - 0.5)
    return r, np.arange(len(full)) - (n - 1)


def gcc_phat(a, b, d0, ventana=0.05, seg=20.0):
    """Afinar: desfase (muestras) de b en a cerca de d0 con un tramo de `seg` s del centro de b."""
    n = int(min(len(b), seg * SR))
    i0 = max(0, len(b) // 2 - n // 2)
    bb = b[i0:i0 + n]
    w = int(ventana * SR)
    s = d0 + i0 - w
    if s < 0 or s + n + 2 * w > len(a):
        return d0
    aa = a[s:s + n + 2 * w]
    N = 1 << int(np.ceil(np.log2(len(aa) + n)))
    X = np.fft.rfft(aa, N) * np.conj(np.fft.rfft(bb, N))
    cc = np.fft.irfft(X / (np.abs(X) + 1e-12), N)[:2 * w + 1]
    return s - i0 + int(np.argmax(cc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="outputs/videos_privados/hospitalet/audio")
    ap.add_argument("--sondeo", default="outputs/videos_privados/hospitalet_sondeo.json")
    ap.add_argument("--out", default="outputs/videos_privados/hospitalet/sincro.json")
    ap.add_argument("--ventana", type=float, default=2.5,
                    help="s alrededor del reloj: los Nothing guardan la hora del final en segundos enteros (±1 s)")
    ap.add_argument("--sesgo", type=float, default=-0.7,
                    help="error medio del reloj de B en los clips con pico claro (medido con el audio)")
    a = ap.parse_args()
    A = Path(a.audio)
    son = {x["clave"].split("/")[-1]: x for x in json.loads(Path(a.sondeo).read_text())}

    def reloj_inicio(nombre):
        x = son[nombre]
        c = dt.datetime.fromisoformat(x["creacion"].replace("Z", "+00:00"))
        return c if x["equipo"] == "iPhone 13" else c - dt.timedelta(seconds=x["duracion_s"])   # Nothing: hora del final

    partes = {"1era parte.MOV": sorted(k for k in son if k.startswith("VID")), "2da parte A.MOV": ["2nda Parte B.mp4"]}
    res = {}
    for na, nbs in partes.items():
        xa = leer(A / (Path(na).stem + ".wav"))
        ea = envolvente(xa)
        for nb in nbs:
            xb = leer(A / (Path(nb).stem + ".wav"))
            eb = envolvente(xb)
            # primera parte: cada clip de B cae entero dentro de la A (solape total); segunda, quizá solo en parte
            r, lags = xcorr_norm(ea, eb, 1.0 if na.startswith("1era") else 0.3)
            esperado = (reloj_inicio(nb) - reloj_inicio(na)).total_seconds()
            cerca = (np.abs(lags / 100 - esperado - a.sesgo) <= a.ventana) & (r != 0)
            def pico(m):
                if not m.any():
                    return 0, 0.0, 0.0
                i = np.nonzero(m)[0][np.argmax(r[m])]
                fuera = m & (np.abs(lags - lags[i]) > 200)
                seg = r[fuera].max() if fuera.any() else 0.0
                return i, float(r[i]), float(r[i] / max(seg, 1e-6))
            i, val, ratio = pico(cerca)
            modo = "reloj"
            if nb.startswith("2nda"):
                i2, val2, ratio2 = pico(r != 0)
                if ratio2 > ratio:
                    i, val, ratio, modo = i2, val2, ratio2, "todo"
            d0 = int(lags[i] * HOP)
            d = gcc_phat(xa, xb, d0)
            res[nb] = {"camara_A": na, "desfase_s": round(d / SR, 4), "desfase_env_s": round(d0 / SR, 3),
                       "reloj_s": round(esperado, 2), "error_reloj_s": round(d / SR - esperado, 2),
                       "correlacion": round(val, 3), "pico_vs_segundo": round(ratio, 2), "busqueda": modo,
                       "dur_B": round(len(xb) / SR, 2), "fiable": bool(ratio >= 1.3 and val >= 0.1)}
            print(nb, res[nb], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
