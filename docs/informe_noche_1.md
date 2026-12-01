# Informe de la noche 1 — RuckSim y laboratorio de tracking

> Estado: 2026-12-01. Todo el código está en la rama `claude/adoring-davinci-p3w8ni`. `main` apunta al
> primer commit (el plan). El repositorio de GitHub usa formato **SHA-256**: si lo clonas en local,
> necesitas git ≥ 2.29 (lo detecta solo al clonar).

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

Clip de 20 s (600 frames a 30 fps, 960×540) del partido sintético `partido_s0`. Tardó ~8 s por
frame en 4 CPUs, compitiendo con el laboratorio (~5 s/frame con la CPU libre). Equipaciones,
cielo y luz aleatorios, con postproceso de móvil: desenfoque por paneo, ruido, nitidez y H.264 a
7.2 Mbps.

![Frames renderizados con las cajas de verdad (amarillo: visibilidad ≥ 50 %, rojo: tapado)](img/render_ejemplo.jpg)

**Validación del simulador rápido de cajas frente al render exacto** (mismos 600 frames):
- Coinciden en qué jugadores llevan etiqueta en el 96 % de los casos.
- Visibilidad media 0.79 en ambos, con una correlación de 0.84.
- IoU mediana de 0.76 entre las cajas visibles de uno y otro.

El simulador rápido exagera algo las oclusiones fuertes (21 % de cajas con visibilidad < 0.5,
frente al 15 % del render): **las conclusiones del laboratorio son válidas y algo pesimistas**.

**Detector real (YOLO11s preentrenado en COCO, sin entrenar con rugby) sobre el render:**
- Precisión 0.92.
- Recall por visibilidad: 0.96 si está casi entero (≥ 0.8), 0.63 entre 0.5 y 0.8, 0.23 entre 0.3 y
  0.5, y 0.11 por debajo de 0.3.

Que el render engañe a un detector real es buena señal de realismo. La caída con oclusión es en
parte de definición: COCO aprende la caja del cuerpo completo y tu etiquetado usa la parte
visible. **Afinar el detector con cajas visibles es justo lo que estos datos sintéticos permiten.**

**Trackers sobre el clip renderizado** (20 s, así que las cifras salen más altas que en las
secuencias de 120 s):

| Detecciones | Tracker | HOTA | IDF1 | IDs por jugador | Supervivencia tras ruck |
|---|---|---|---|---|---|
| perfectas | ByteTrack | 0.61 | 0.69 | 2.3 | 0.45 |
| perfectas | ByteTrack + CMC | 0.70 | 0.77 | 1.9 | 0.45 |
| perfectas | campo v2 | **0.81** | **0.78** | 2.0 | **0.80** |
| YOLO11s real | ByteTrack | 0.36 | 0.42 | 2.9 | 0.00 |
| YOLO11s real | ByteTrack + CMC | 0.40 | **0.49** | 2.6 | 0.00 |
| YOLO11s real | campo v2 | **0.42** | 0.48 | **1.8** | **0.39** |

Con YOLO, el equipo se asigna por color del torso (k-means), que **solo acierta el 73 %**. Dos
conclusiones: el detector real pierde casi la mitad de la calidad (DetA 0.58 frente a 0.97 con
detecciones perfectas) y el tracker de campo es el único que conserva identidades tras los rucks.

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


### Fase 3: unión offline y apariencia

- **Unión offline de tracklets** (equipo + dorsal + alcance físico en metros): en las secuencias
  del laboratorio baja los IDs por jugador de ~8 a ~3 y sube algo el IDF1, pero apenas mueve HOTA.
  **El error dominante no es perder al jugador, sino intercambiarlo con un compañero pegado.**
- **Re-ID entre compañeros** en el clip renderizado (15 candidatos del mismo equipo, azar = 7 %):
  histogramas de color por franjas 48 % de acierto en el primer candidato; CNN de ImageNet sin
  afinar 24 %. Aviso: en sintético la variación entre compañeros (piel, pelo, botas, complexión) la
  he diseñado yo, así que esto valida el método, no la cifra real.
- **Apariencia dentro del tracker de campo** (histogramas), con detecciones de YOLO11s sobre el
  render:

| Variante | HOTA | IDF1 | IDs por jugador |
|---|---|---|---|
| campo v2 | 0.42 | 0.48 | 1.8 |
| + unión offline | 0.42 | 0.49 | 1.4 |
| + apariencia | 0.44 | 0.50 | 1.8 |
| + apariencia + unión offline | **0.44** | **0.51** | **1.4** |

Siguiente paso: un re-ID entrenado con las identidades perfectas del lote de renders (en curso).

## 4. Qué haría a continuación (por orden)

1. **Afinar el detector con cajas visibles.** Es la mayor pérdida medida: DetA de 0.97 a 0.58.
   - Generar unos miles de frames renderizados variados: muchas semillas, equipaciones, luces,
     alturas de cámara y 1–5 fps por secuencia para tener diversidad.
   - Afinar un YOLO pequeño con sintético + tus imágenes reales de CVAT.
   - Evaluar **solo en real**.
   - En CPU, ~5 s/frame dan ~700 frames por hora de CPU, así que conviene repartir el render entre
     esta máquina y la tuya.
2. **Clasificador de equipo y re-ID por apariencia** entrenados con las identidades perfectas del
   render (los compañeros de equipo sirven como negativos difíciles). El k-means de color se
   queda en un 73 % de acierto.
3. **Unir tracklets offline** (post-partido): equipo + posición en metros + dorsal como
   restricciones globales, para reducir el parpadeo entre compañeros.
4. **Segunda cámara** en el simulador (p. ej. elevada detrás de una zona de marca) y fusión en
   coordenadas de campo.
5. **Realismo de los maniquíes v2:** manos, pelo, caras, arrugas y barro; más poses de contacto
   (placaje con dos cuerpos, salto en touche con levantadores).
6. **Calibrar con tus datos:** `tracking_lab/cvat_stats.py` sobre tus etiquetas reales para ajustar
   el operador de cámara, el tamaño de los jugadores y el ruido del detector.

## 5. Lo que necesito de ti

1. **Una exportación de CVAT de tus etiquetas reales** (CVAT for video 1.1), aunque sea de un
   minuto. Sirve para calibrar y para tener el primer test real.
2. **¿Desde qué altura podrías grabar en la práctica?** (grada, mástil, andamio). Es la variable
   que más pesa.
3. **¿Rugby XV siempre**, o también 7s?
