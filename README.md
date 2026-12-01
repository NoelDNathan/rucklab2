# rucklab2 — RuckSim

Simulador sintético de rugby y laboratorio de tracking. El plan completo está en
[`docs/plan_simulador_blender.md`](docs/plan_simulador_blender.md).

```
Camino rápido (sin render, segundos):
  simulador táctico 2D ─▶ cámara del operador ─▶ cajas proyectadas + ruido de detector ─▶ trackers + métricas
Camino completo (Blender, CPU):
  simulador táctico 2D ─▶ cámara ─▶ escena Blender (Cycles) ─▶ frames + GT exacto ─▶ CVAT / MOT
```

## Instalación

```bash
pip install -e ".[dev,eval,blender]"
```

Para Blender sin GPU basta `bpy` (Cycles en CPU). EEVEE necesita OpenGL por software
(`apt-get install libegl1 libegl-mesa0 libgl1-mesa-dri`), pero es más lento que Cycles en CPU.

## Uso

Generar una secuencia sin render (simulación + cámara + cajas + detecciones + CVAT/MOT):

```bash
python -m rucksim.pipeline configs/scenarios/partido.yaml --seed 0 --out outputs/partido_s0 --preview
```

Renderizar en Blender un tramo de esa secuencia (frames 840–1440, 960×540, 16 muestras):

```bash
python -m rucksim.blender.render_seq outputs/partido_s0 --out outputs/render/partido_s0 --start 840 --end 1440
```

Evaluar trackers sobre una secuencia:

```bash
python -m tracking_lab.run outputs/partido_s0 --out outputs/partido_s0/metricas.json
```

Batería completa del laboratorio (5 escenarios × semillas + barridos) con informe en Markdown:

```bash
python -m tracking_lab.experiments --out outputs/lab_v1 --seeds 0 1 2
```

Lote de renders variados para entrenar el detector (cajas de la parte visible) y afinado de YOLO en CPU:

```bash
python -m rucksim.blender.batch --out outputs/det_v1 --n 12 --seconds 60 --fps-out 2
python -m tracking_lab.train_detector --renders outputs/det_v1/renders --val outputs/render/partido_s0_f840 --model yolo11n.pt
```

Detector real + clasificador de equipo + tracker sobre un clip renderizado:

```bash
python -m tracking_lab.real_detector outputs/render/partido_s0_f840 --model yolo11s.pt
python -m tracking_lab.team_classifier outputs/render/partido_s0_f840
python -m tracking_lab.eval_render outputs/render/partido_s0_f840 --dets dets_yolo11s_frames_movil.npy --calib 0.25 --out res.json
```

Re-ID y lector de dorsales entrenados con renders:

```bash
python -m tracking_lab.reid --test outputs/render/partido_s0_f840 --train outputs/det_v1/renders/*
python -m rucksim.blender.dorsal_dataset --out outputs/dorsal_v1 --n 800
python -m tracking_lab.dorsal train --data outputs/dorsal_v1 --out outputs/dorsal_model
```

Dos cámaras (laboratorio sin render) y tracker v3 en todo el laboratorio:

```bash
python -m tracking_lab.multicam outputs/lab_v1/seqs/partido_s0 --out outputs/multicam/resultados.json
python -m tracking_lab.eval_v3 --lab outputs/lab_v1 --out docs/lab_v1/v3.json
```

Tests:

```bash
python -m pytest -q
```

## Estructura

| Carpeta | Contenido |
|---|---|
| `rucksim/tactical/` | Simulador táctico 2D: agentes, fases de juego (ruck, melé, touche, maul, patadas…), eventos |
| `rucksim/camera/` | Cámara estenopeica y operador virtual (móvil en grada con paneo + zoom) |
| `rucksim/boxsim/` | Siluetas 3D aproximadas, oclusiones, cajas visibles/completas, modelo de ruido del detector |
| `rucksim/blender/` | Escena procedural en Blender (campo, entorno, maniquíes con equipación y dorsal) y render con GT |
| `rucksim/export/` | Esquema de etiquetas (`jugador` + `equipo` + `dorsal`, caja visible) y exportadores CVAT/MOT/JSON |
| `tracking_lab/` | Trackers (SORT, ByteTrack, ByteTrack+CMC, tracker en coordenadas de campo v1–v3, una o varias cámaras), métricas (en imagen y en el campo), experimentos |
| `tracking_lab/` (aprendidos) | Detector afinado, clasificador de equipo por color, re-ID por apariencia, lector de dorsales |
| `configs/scenarios/` | Escenarios YAML: `partido`, `rucks`, `mele`, `touche_maul`, `patadas` |

## Formato de etiquetas

- **CVAT for video 1.1** (`cvat_video.xml`): un track por jugador con la etiqueta `jugador` y los
  atributos `equipo` (A/B) y `dorsal`. La caja es de la **parte visible**. `occluded=1` si la
  visibilidad es menor del 50 %, y `outside=1` si es menor del 10 % o el jugador está fuera de plano.
  Se importa en una tarea de CVAT creada con el `video.mp4` del render.
- **MOTChallenge** (`gt.txt`, con columna de visibilidad) para evaluar con TrackEval.

### Ver un render sintético en CVAT

1. Crea un proyecto o tarea con la etiqueta `jugador` y los atributos `equipo` (select: A, B) y
   `dorsal` (number).
2. Crea una tarea subiendo el `video.mp4` del render.
3. En la tarea, usa *Actions → Upload annotations*, elige el formato **CVAT for video 1.1** y sube
   `cvat_video.xml`.

### Comparar tus etiquetas reales con las sintéticas

Exporta tu tarea real en **CVAT for video 1.1** y ejecuta:

```bash
python -m tracking_lab.cvat_stats mi_partido.xml outputs/render/partido_s0_f840/cvat_video.xml
```

El script compara la altura de las cajas, los jugadores por frame, la fracción de cajas `occluded`,
la longitud de los tramos visibles y el uso de los atributos. Con esas cifras se calibran el
simulador y el modelo de ruido.
- Todo se configura en la sección `labels:` del YAML del escenario (`rucksim/export/schema.py`).
