# Informe de la noche 1 — RuckSim y laboratorio de tracking

> Estado: 2026-12-01. Todo el código está en la rama `claude/adoring-davinci-p3w8ni`, con commits locales
> **pendientes de subir** porque falta el acceso de GitHub al repositorio.

## Resumen

1. **Simulador completo de extremo a extremo, solo con CPU.** Simulación táctica del partido →
   operador de cámara (móvil en la grada, 3–8 m, paneo + zoom) → render en Blender con etiquetas
   exactas por píxel → exportación **CVAT for video 1.1** (`jugador` + `equipo` + `dorsal`, caja de la
   parte visible) y MOT.
2. **Laboratorio de tracking sin render.** 5 escenarios × 3 semillas de 2 minutos, 12 variantes de
   tracker (incluidos experimentos oráculo) y barridos de ruido del detector, duración del ruck y
   altura de la cámara.
3. **Un detector real (YOLO11 preentrenado en COCO) detecta a los jugadores renderizados como
   personas** (recall ~0.85–0.93 en frames de prueba): el render ya es creíble para un detector.
4. **Conclusiones principales del laboratorio**, desarrolladas en el apartado 3:
   - El problema es la **asociación entre compañeros muy juntos y parcialmente tapados**. Aun con
     detecciones y cámara perfectas, la asociación (AssA) no pasa de ~0.2.
   - Trackear **en coordenadas del campo** es lo que más ayuda a **no perder jugadores que salen de
     plano** (33–58 % recuperados frente a ~0 % con ByteTrack) y reduce los IDs por jugador de ~14 a ~5.
   - Con detecciones ruidosas, ByteTrack+CMC y el tracker de campo quedan parecidos. El tracker de
     campo necesita **buenas detecciones y buena calibración** para marcar la diferencia.
   - La **compensación del movimiento de cámara** mejora ByteTrack de forma consistente (~+7 % HOTA).

## 1. Qué hay construido

| Pieza | Módulo | Estado |
|---|---|---|
| Simulador táctico 2D (saque, juego abierto, placaje/ruck, melé, touche, maul, patadas, ensayo) | `rucksim/tactical` | ✔ 5 min de partido en ~2 s |
| Operador de cámara (retraso, zona muerta, zoom por fase, temblor) | `rucksim/camera` | ✔ |
| Simulador de cajas con oclusiones + modelo de ruido del detector | `rucksim/boxsim` | ✔ |
| Escena Blender procedural (césped con bandas, líneas, palos, vallas, árboles, público, cielo y sol aleatorios) | `rucksim/blender/build.py` | ✔ |
| Maniquíes articulados (postura por fase: correr, ruck, melé, agachado, suelo, saltador) con equipación aleatoria y dorsal | `rucksim/blender/build.py` | ✔ versión 1 |
| Render Cycles en CPU + GT exacto (pase de índice de objeto + silueta completa rasterizada) | `rucksim/blender/render_seq.py` | ✔ ~5–9 s/frame a 960×540 |
| Postproceso de móvil (desenfoque por paneo con homografía exacta, ruido, nitidez, viñeteado, H.264) | `rucksim/blender/postfx.py` | ✔ |
| Exportación CVAT for video 1.1 / MOT / JSON por frame | `rucksim/export` | ✔ |
| Trackers: SORT, ByteTrack, ByteTrack+CMC, tracker en coordenadas de campo (v1 y v2) | `tracking_lab/trackers` | ✔ |
| Métricas: HOTA/IDF1/MOTA (TrackEval), supervivencia de ID por evento y por hueco | `tracking_lab/eval` | ✔ |
| Detector real YOLO + equipo por color (k-means) sobre renders | `tracking_lab/real_detector.py` | ✔ |
| Estadísticas de un XML de CVAT (para comparar tus etiquetas reales con las sintéticas) | `tracking_lab/cvat_stats.py` | ✔ |
| Tests | `tests/` | ✔ 7 tests |

**Decisiones tomadas por mí** (se cambian en el YAML):
- Rugby XV con equipaciones aleatorias para generalizar.
- 30 fps y 1920×1080 en la cámara virtual; 960×540 en el render de CPU.
- `occluded` si la visibilidad es menor del 50 %; jugador sin caja si es menor del 10 %.
- Los árbitros y jueces de línea aparecen como distractores pero **no se etiquetan**.

## 2. El render

<!-- RENDER -->

## 3. Laboratorio de tracking (sin render)

Todas las secuencias usan cajas de la **parte visible** (tu política de etiquetado) y una cámara a
3–8 m. El informe completo, con todas las tablas y gráficas, está en `docs/lab_v1/informe.md`.

### Media de los 5 escenarios (15 secuencias de 120 s)

| Tracker | HOTA | IDF1 | IDs por jugador | Supervivencia tras ruck | Recupera tras salir de plano 2–4 s |
|---|---|---|---|---|---|
| ByteTrack | 0.26 | 0.21 | 16.4 | 0.11 | 0.00 |
| ByteTrack + compensación de cámara | 0.28 | 0.23 | 14.4 | 0.10 | 0.00 |
| Tracker de campo v1 | 0.25 | 0.22 | 5.1 | 0.18 | 0.44 |
| Tracker de campo v2 | 0.27 | 0.23 | 5.9 | 0.17 | 0.38 |
| *Oráculo:* ByteTrack+CMC con detecciones perfectas | 0.35 | 0.27 | 12.3 | 0.19 | 0.00 |
| *Oráculo:* tracker de campo con detecciones y cámara perfectas | 0.43 | 0.35 | 4.5 | 0.48 | 0.51 |

### Lecturas

1. **El techo está en la asociación, no en la detección.** Con detecciones perfectas la
   detección (DetA) llega a 0.97, pero la asociación sigue baja (AssA ~0.19). Desde una grada baja,
   un tercio de los jugadores se solapa en imagen con otro (IoU > 0.3) y, con cajas de "parte visible",
   el punto de los pies salta metros cuando las piernas quedan tapadas (error p90 = 2.5 m, p99 = 23 m).
2. **Coordenadas de campo = memoria a largo plazo.** Es lo único que recupera a jugadores que
   salen y vuelven a entrar en el encuadre, y reduce los IDs por jugador de ~14 a ~5. Su punto débil es
   el "parpadeo" entre compañeros muy juntos.
3. **Calidad del detector:** de perfecto (nivel 0) a muy ruidoso (nivel 2), el tracker de campo pasa de
   0.39 a 0.16 HOTA y ByteTrack+CMC de 0.35 a 0.22. Mejorar el detector beneficia más al enfoque en
   coordenadas de campo.
4. **Duración del ruck:** casi no influye (supervivencia ~0.4 con entradas perfectas, de 2 a 10 s).
   Lo que rompe la identidad es la ambigüedad a la salida entre jugadores parecidos, no el tiempo oculto.
5. **Equipo y dorsal:** en esta primera versión aportan poco. El dorsal casi nunca se lee: a esta
   distancia los jugadores miden ~100 px y la espalda solo se ve la mitad del tiempo. El equipo
   ayuda en cruces entre equipos, pero los cambios de ID ocurren sobre todo entre compañeros.

### La altura de la cámara es la palanca más grande (y no cuesta nada de código)

Mismo partido y mismas semillas; solo cambia la altura del móvil (a 8 m de la banda, en el medio
campo):

| Altura | Visibilidad media | HOTA ByteTrack+CMC | HOTA campo v2 | IDF1 campo v2 | HOTA campo v2 con entradas perfectas | Supervivencia tras ruck |
|---|---|---|---|---|---|---|
| 3 m | 0.78 | 0.29 | 0.27 | 0.25 | 0.45 | 0.20 |
| 5 m | 0.82 | 0.37 | 0.36 | 0.35 | 0.48 | 0.33 |
| 8 m | 0.86 | 0.42 | 0.43 | 0.43 | 0.64 | 0.36 |
| 12 m | 0.88 | 0.43 | 0.47 | 0.50 | 0.67 | 0.39 |

**Recomendación práctica:** graba desde lo más alto posible. Con **8 m o más** el IDF1 casi se
duplica respecto a 3 m, y a partir de esa altura el tracker de campo supera a ByteTrack. Si no hay
grada alta, un mástil telescópico de 6–8 m para el móvil es probablemente la mejora más barata de
todo el proyecto. Para la segunda cámara, una posición elevada detrás de una de las zonas de marca
complementaría bien la vista lateral (falta simularlo).

## 4. Qué haría a continuación (por orden)

<!-- SIGUIENTES -->

## 5. Lo que necesito de ti

<!-- PREGUNTAS -->
