# Dónde está cada cosa (2026-12-10)

La sesión en la nube es efímera: lo que solo está en `outputs/` se pierde cuando se recicla la máquina. Hay tres sitios:

| sitio | qué guarda | se pierde |
|---|---|---|
| **git** (esta rama) | código, documentos, tablas y JSON de resultados (`docs/`), datos pequeños (`cmu_ciclos.npz`) | no |
| **R2**, bucket `rucklab`, prefijo `rucklab2/` | renders, modelos, detecciones, autoetiquetas, resultados de CPU caros | no |
| **disco de la sesión** (`outputs/`) | copias de trabajo y lo que se regenera barato | sí |

Nada privado va a git: vídeos, fotogramas, recortes, etiquetas, exportaciones de CVAT, BEDLAM, SMPL-X y LaFAN1 solo en
R2 o en `outputs/`.

## R2, `rucklab2/` (~39 GB)

| prefijo | qué hay |
|---|---|
| `tanda1/` | render 1080p de validación, 6 clips de calibración a 30 fps, resultados |
| `tanda2/` | render MPFB (clips a 30 fps, secuencias, dorsales), detecciones y resultados de la GPU |
| `tanda3/`, `tanda3b/` | render estilo Veo 720p (COCO), RF-DETR afinado, muestras y metadatos |
| `tanda4/` | **lote de 130 partidos × 2 cámaras** (15.600 imágenes), 4 clips × 2 cámaras a 30 fps, RF-DETR veo2 |
| `tanda5/` | RF-DETR con margen |
| `tanda6/` | re-ID (A y C, small y base), embeddings, tramos, detecciones de la simulación |
| `tanda7/` | detectores D3–D5, R3–R5 y T5 con umbrales, **detecciones de prueba1 y Gòtics** (`t7_dets.tgz`) |
| `tanda8/` | Hospitalet: pistas, fotos, torsos y datos ligeros de la pasada del maestro |
| `tanda9/` | alumno S1 y sus detecciones |
| `tanda9_cpu/`, `tanda9_cpu_v2/` | Hospitalet en CPU: pistas unidas, árbitro (verde), **CVAT v2**, dos cámaras (final y semilla) |
| `cpu_2026-12-07/` | cachés del banco de simulación (detecciones, GT, dorsales de los 8 clips) y filtro de calidad |
| `cpu_2026-12-10/` | **banco del laboratorio** (`lab_v1.tar`) y `resultados.tar`: estimación sin GT, sincronía por audio, intervalos dañados, lecturas de dorsal v2, dorsales de los subagentes, re-ID por dorsal (embeddings), dos cámaras, derivados de prueba1 y Gòtics (detecciones, calibración, banda, embeddings). Contenido en `resultados_contenido.txt` |
| `sync/` | **copia automática** de `outputs/` (ver abajo), por carpeta de primer nivel: `sync/<carpeta>/<ruta>` |
| `modelos/` | YOLO, lectores de dorsal (s64, s128, veo2, hosp), re-ID CNN |
| `reid_dorsal/` | re-ID afinado con dorsales de Hospitalet y sus datos |
| `real/` | detecciones antiguas de prueba1 |
| `bedlam/`, `lafan1/`, `ia/`, `referencias/` | cuerpos y caídas (no redistribuibles), personas TRELLIS, vídeos de referencia |

Fuera de `rucklab2/` (de antes, **no tocar**):
- vídeos propios (`fuentes/propios/…`, Hospitalet incluido);
- CVAT (`cvat/prueba1-80s/`, `cvat/gotics/`);
- datasets;
- el re-ID `clean` (`experimentos/2026-10-29/reid_train/clean.pt`).

Bajar: `python scripts/r2.py bajar <prefijo> --destino <carpeta>`. Los `.tar` partidos se recomponen con el índice
(`INDICE.json` lleva el SHA-256).

## Solo en el disco, a propósito (se regenera)

- Fotogramas extraídos y audio: salen de los vídeos de R2 (`prep_gotics.py`, `hosp_pasada.py`, `sincro_audio.py`).
- MPFB, HDRI y demás recursos: `bash scripts/assets_realismo.sh`.
- Renders de prueba (`prueba_*`, `render/`, `realismo/`): comprobaciones visuales ya resumidas en los documentos.
- `outputs/vast/`: copias de lo bajado de la GPU, ya en R2 por tanda.

## Copia automática (hook `Stop`)

Al acabar cada turno de Claude en la nube, `.claude/settings.json` lanza `scripts/r2_sync_hook.sh` en segundo plano
(vuelve al instante). Este llama a `scripts/r2_sync.py`, que sube a `rucklab2/sync/` lo nuevo o cambiado de
`outputs/`.

- **Qué sube:** solo archivos que lleven ≥ 2 min sin cambiar. Si hay algo a medio escribir, reintenta cada minuto
  durante media hora; lo que siga cambiando sube en el turno siguiente.
- **Qué no sube:**
  - vídeos y audio, fotogramas (`frames*`), renders de prueba (`prueba_*`, `render/`, `realismo/`);
  - `vast/`, `assets/`, `referencias/`, `r2/`;
  - temporales y PID.
- **Más de 0,1 GB en una pasada no se sube solo.** Queda en `outputs/.r2_sync_pendiente.json`, y al acabar el turno
  el hook lo para para que Claude lo revise antes de subir.
  - `--revisar` enseña cada archivo con su tamaño y dice si ya está en R2: copia exacta por SHA-256 en los
    `INDICE.json` de todo el bucket, mismo nombre y tamaño, o carpeta con el mismo nombre (lo extraído de un tar).
  - Luego Claude decide: `--aprobar` sube lo revisado (las copias exactas solo se marcan), o `--marcar RUTA…`.
  - Lo que cambie entre la revisión y la aprobación no sube: vuelve a esperar revisión.
- **Lotes:** más de 300 archivos nuevos en una carpeta van juntos en un `lote_<fecha>.tar`.
- **Manifiesto:** `outputs/.r2_sync.json` (tamaño y fecha de cada archivo ya subido o conocido). Al crearlo se marcó
  todo lo que había el 2026-12-10, que ya estaba en R2 o se regenera.
- **Registro y avisos:** el registro va en `outputs/.r2_sync.log`. Los avisos (fallos al subir, sin sitio para
  empaquetar) se escriben en `outputs/.r2_sync_aviso` y salen como mensaje en el turno siguiente.
- **Lo bajado de R2:** `r2.py bajar` lo marca como conocido. Si se extrae a mano un tar bajado, marcarlo con
  `python scripts/r2_sync.py --marcar RUTA`; si no, se vuelve a subir. `--simular` muestra qué subiría.
- **Dónde funciona:** solo en la sesión en la nube (`CLAUDE_CODE_REMOTE=true`), que es donde el proxy pone el token
  de Cloudflare. En el PC no hace nada.

## Coste de R2 (medido el 2026-12-10)

- **Bucket:** `rucklab` entero, 62,7 GB en 1.052 objetos. De eso, `rucklab2/` son 40,0 GB y lo de antes 22,7 GB
  (`fuentes/` 17,5 GB).
- **Precio:** clase estándar, 0,015 $/GB-mes, con 10 GB gratis. Unos **0,80 $/mes**; `rucklab2/` pesa 0,60 de ellos.
  La página de precios anuncia 0,0185 $/GB-mes, que para las cuentas existentes empieza el 15-03-2027: entonces
  ~0,98 $/mes.
- **Operaciones:** salen gratis.
  - Cada pasada del hook hace 1 listado, 1 lectura y 2 escrituras por archivo.
  - El tramo gratis es de 1 millón de escrituras y 10 millones de lecturas al mes.
  - La salida de datos (bajar) es gratis.
- **Crecimiento:** los resultados de CPU de las últimas semanas son ~2,5 GB. A ese ritmo, cada mes la factura sube
  unos céntimos (+0,03–0,12 $/mes).
- **Qué no se acumula:** reescribir un archivo usa la misma clave, y los trozos sobrantes se borran (gratis). Lo que
  pasa de 0,1 GB lo revisa Claude antes de subir, para no duplicar lo que ya está en R2.
- **Qué sí se acumula:** lo que se borra en el disco sigue en R2 (es la copia), y cada `lote_*.tar` lleva fecha.
- **Guardar sale más barato que regenerar:** la tanda 4 cuesta 0,20 $/mes en R2 y 2,77 $ de GPU volver a hacerla.
  - Infrequent Access (0,01 $/GB-mes) ahorraría ~0,2 $/mes.
  - A cambio pierde el tramo gratis, cobra 0,01 $/GB al bajar y cobra un mínimo de 30 días: no compensa.

## Regla

La copia automática no sustituye a ordenar: al terminar un bloque de trabajo de CPU de más de ~30 min, apuntar aquí
qué es cada cosa nueva. Si importa encontrarlo por fecha, subirlo también a `rucklab2/cpu_<fecha>/`.
