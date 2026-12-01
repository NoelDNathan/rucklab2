# RuckSim: plan del simulador sintético de rugby en Blender (centrado en tracking)

> Estado: propuesta v1 · 2026-11-30
> Objetivo: un **laboratorio de tracking** y una **fábrica de datos etiquetados compatibles con CVAT**, que imite los vídeos de tus propios partidos.

---

## 0. Resumen

- **Qué:** generar vídeos sintéticos de partidos de rugby XV que se parezcan a tus grabaciones, con *ground truth* perfecto: identidad de cada jugador en cada frame, equipo, dorsal, caja visible y caja completa, porcentaje de visibilidad, posición en el campo en metros y parámetros de la cámara.
- **Para qué, por orden de prioridad:**
  1. **Laboratorio:** entender cuándo y por qué falla el tracking con experimentos controlados que son imposibles con vídeo real (por ejemplo, subir la duración de un ruck de 2 a 15 s y medir en qué punto se pierden los IDs).
  2. **Datos de entrenamiento** para lo que más falla: oclusiones en rucks y melés, cruces entre compañeros y re-identificación con camisetas idénticas.
  3. **Exportación en formato CVAT**, con el mismo esquema que tus etiquetas reales.
- **Decisión de diseño clave:** separar el sistema en capas. Primero una simulación táctica 2D del partido (Python, barata). Después, animación y render en Blender (caro). Por último, extracción del *ground truth* y exportación. La capa 2D ya permite experimentar con tracking **sin renderizar nada**, así que hay resultados en días y no en meses.
- **Criterio de éxito:** una mejora del tracking medida en **tus vídeos reales etiquetados en CVAT**. Lo sintético nunca es el test final.

---

## 1. Qué tiene que reproducir el simulador: fallos de tracking en rugby

Cada escenario del laboratorio (§9) activa uno o varios de estos fallos, con una "perilla" que controla su dificultad.

| Código | Fallo | Por qué rompe el tracking | Perilla de dificultad |
|---|---|---|---|
| F1 | Oclusión densa y prolongada (ruck, maul, melé) | Los jugadores desaparecen varios segundos y reaparecen con un ID nuevo o intercambiado | Nº de jugadores implicados, duración |
| F2 | Compañeros con la misma equipación | La apariencia no distingue entre compañeros, así que hay intercambios de ID en los cruces | Similitud dentro del equipo |
| F3 | Cruces y cambios bruscos | Placajes, pases cruzados y frenadas hacen que el filtro de Kalman prediga mal | Ángulo y velocidad del cruce |
| F4 | Movimiento de cámara | El paneo y el zoom del que graba rompen el modelo de movimiento en píxeles | Velocidad de paneo y de zoom |
| F5 | Salida y entrada del encuadre | El jugador vuelve al plano con un ID nuevo | Tiempo fuera de plano |
| F6 | Poses no erguidas | Jugadores en el suelo, agachados o empujando: el detector falla y el track se corta | % de tiempo en el suelo |
| F7 | Degradación visual | Desenfoque, jugadores lejanos de pocos píxeles, compresión, lluvia, contraluz | Distancia, bitrate, clima |
| F8 | Distractores | Árbitro, jueces de línea, aguadores, fisios, banquillo, público, líneas de fútbol en campos compartidos | Nº y tipo de distractores |
| F9 | Cambios de jugadores | Sale un jugador y entra otro con la misma equipación | Frecuencia |

---

## 2. Arquitectura

```
Camino rápido (sin render, segundos por minuto de partido):
  A. Simulador táctico 2D ─▶ A'. Cajas proyectadas + ruido del detector ─▶ G. Laboratorio de tracking

Camino completo (Blender, horas de GPU):
  A. Simulador táctico 2D ─▶ B. Personajes y animación ─▶ C. Escena ─▶ D. Cámara
     ─▶ E. Render y postproceso ─▶ F. Ground truth + exportación (CVAT, MOT, COCO, YOLO)
     ─▶ G. Laboratorio de tracking
```

**Principios:**

- **Reproducible:** cada secuencia se define con un fichero YAML y una semilla. El mismo YAML con la misma semilla produce el mismo vídeo y las mismas etiquetas.
- **Todo por código:** Python con `bpy` (Blender como módulo de Python, con la versión fijada). No hay pasos manuales en la interfaz de Blender, aunque se puede abrir el `.blend` para inspeccionarlo.
- **Pipeline propio sobre `bpy`** en lugar de BlenderProc o Kubric. Esas herramientas están pensadas para escenas estáticas u objetos rígidos, y aquí hacen falta más de 30 personajes animados en secuencias largas. Sí se aprovechan sus ideas.
- **Solo assets con licencias que permitan uso comercial** (ver §12), porque a largo plazo esto es una herramienta.

---

## 3. Capa A: simulador táctico 2D

**Propósito:** generar movimientos plausibles de 30 jugadores, los árbitros y el balón. No busca una táctica perfecta, sino los **patrones de movimiento que rompen el tracking**: agrupaciones, cruces, frenadas y oclusiones.

### 3.1 Campo
- Dimensiones del reglamento de World Rugby, aleatorizadas dentro de rangos realistas para campos de club: campo de juego de hasta 100 × 70 m y zona de marca de 6 a 22 m.
- Líneas de 22 m, de 10 m (discontinua), de 5 m y de 15 m (discontinuas), y palos en H.
- Coordenadas en metros, con el origen en el centro del campo.

### 3.2 Agentes
- **Jugadores:** 15 por equipo, cada uno con su puesto (1–15). El puesto fija sus atributos físicos: velocidad máxima, aceleración y complexión, que luego se reflejan en el cuerpo en Blender.
- **Árbitro y 2 jueces de línea.** Opcionalmente, aguadores y fisios que entran al campo.
- **Balón**, con altura `z` para pases y patadas.

### 3.3 Fases de juego (máquina de estados)
- `SaqueInicial → JuegoAbierto ⇄ Placaje → Ruck → JuegoAbierto`
- `Touche → (Maul | JuegoAbierto)`
- `Melé → JuegoAbierto`
- `Patada` (despeje, patada a seguir, box-kick)
- `Ensayo → Conversión → recolocación`
- `Parada` (lesión o agua: los jugadores caminan y se agrupan)

Las transiciones son probabilísticas y configurables: probabilidad de placaje por segundo de posesión, distribución de la duración del ruck, porcentaje de patadas, etc.

### 3.4 Comportamiento de cada agente
Se basa en *steering behaviors* combinados con roles:

- **Portador del balón:** avanza buscando huecos y hace fintas.
- **Apoyos:** se colocan con profundidad y anchura respecto al portador.
- **Defensa:** línea alineada con el fuera de juego, con espaciado lateral, y subida al placaje.
- **Ruck:** se unen de 1 a 3 jugadores de cada equipo (inclinados, encima del balón o empujando). El resto se recoloca detrás de la línea de fuera de juego.
- **Melé:** 8 contra 8 en formación 3-4-1, con el medio de melé y los tres cuartos a 5 m o más.
- **Touche:** fila de 2 a 7 delanteros por equipo, perpendicular a la banda entre las líneas de 5 y 15 m. El saltador se eleva (`z`) y el resto se queda a 10 m.
- **Colisiones:** se evitan usando un radio físico, salvo en las situaciones de contacto (placaje, ruck, maul, melé), donde se permite un contacto o solapamiento controlado.
- **Cinemática:** límites de aceleración, frenada y giro. Rangos de velocidad por defecto, a calibrar: caminar ~1–2 m/s, trote ~3–4 m/s, sprint ~7–9 m/s.

### 3.5 Salida
- **A 50 Hz, por cada agente:** posición `(x, y, z)`, orientación, velocidad y estado (`corriendo`, `placando`, `en_suelo`, `empujando_mele`, `saltando_touche`…).
- **Registro de eventos:** inicio y fin de cada ruck con sus participantes, placajes, patadas, salidas del plano, etc. Es imprescindible para las métricas por evento (§9.4).
- **Visualizador cenital** (vídeo mp4) para validar el comportamiento sin Blender.

### 3.6 Calibración con tus datos (más adelante)
Cuando tu pipeline real produzca trayectorias en metros, se ajustan las distribuciones para que la simulación se parezca a tus partidos: velocidades, tamaño y duración de los rucks, distancias entre jugadores.

Incluso se pueden usar trayectorias reales como guion de la simulación ("real2sim").

---

## 4. Capa A': atajo sin render (tracking a nivel de cajas)

**Idea:** proyectar los jugadores, modelados como cilindros o esqueletos simplificados, con la cámara virtual. Eso da cajas 2D con oclusión aproximada por orden de profundidad. Después se aplica un **modelo de ruido del detector** y se ejecutan los trackers.

Cuesta segundos por minuto de partido, así que permite **miles de experimentos antes de tener un solo frame renderizado**.

**Modelo de ruido del detector** (parametrizable y, más adelante, calibrado con los errores de tu detector sobre tus etiquetas de CVAT):

- Probabilidad de no detectar a un jugador, en función de su visibilidad y de su tamaño en píxeles.
- Vibración (*jitter*) de la caja proporcional a su tamaño.
- **Cajas fusionadas:** 2 o 3 jugadores muy solapados detectados como una sola caja grande. Es muy típico en rucks.
- Duplicados y falsos positivos (público, banquillo, sombras).
- Errores de clasificación de equipo.

**Limitación:** esta capa no sirve para la apariencia (re-ID), solo para la asociación por movimiento y geometría. Para la apariencia hace falta el render.

---

## 5. Capas B y C: personajes, animación y escena en Blender

> **Estado (2026-12-01):** hechos 5.1 (cuerpos MPFB2), la equipación por zonas de 5.2 y la locomoción
> de 5.3 con ciclos de CMU. Las posturas de contacto son estáticas, sin escenas de grupo animadas.
> Ver `docs/realismo_v2.md`.

### 5.1 Personajes
- **Base:** MPFB2 (MakeHuman para Blender; los modelos exportados son CC0). Se crean de 10 a 20 cuerpos base con variación de complexión según el puesto (primera línea pesada, alas ligeros), altura, tono de piel, pelo y barba.
- **Equipación:** camiseta ajustada, pantalón, medias y botas; opcionalmente casco de melé y cinta.
- **Sin simulación de tela:** es cara y no aporta nada a la distancia de la cámara. Las arrugas se hacen con *normal maps*.
- **Rig común**, compatible con los clips de movimiento, para poder hacer *retargeting*.

### 5.2 Shader de equipación procedural (clave para F2)
- **Un solo material** parametrizado por atributos de cada objeto: color base, patrón (liso, aros, mitades, rayas, cuartos), mangas y cuello, pantalón y medias.
- **Dorsal (1–23)** en la espalda, y opcionalmente en el pantalón, a partir de un atlas de dígitos con varias tipografías.
- **Suciedad:** máscaras de barro, hierba y humedad que aumentan a lo largo del partido.
- **Equipos:**
  - El local usa **tu equipación real**.
  - El rival es aleatorio con un contraste mínimo, aunque a veces se elige con poco contraste a propósito para estresar la clasificación de equipo.
  - El árbitro va de un color distinto a ambos equipos.
- **Regla:** dentro de un equipo **no se añade más variación de la que existe en la realidad**. La similitud entre compañeros es justo lo que se quiere estresar.

### 5.3 Animación (la parte más difícil)
- **Locomoción:** un árbol de mezcla por velocidad (parado → caminar → trotar → sprint) más los giros, guiado por la trayectoria de la capa A (*root motion*). Se acepta un pequeño deslizamiento de pies, invisible a la distancia típica de la cámara.
- **Fuentes de movimiento con licencia comercial válida:**
  - CMU Mocap: carreras, saltos y caídas.
  - Mixamo: locomoción y algunas acciones deportivas (la descarga es manual).
  - *Keyframes* propios.
- **Biblioteca de "prefabs" de contacto.** Son escenas de grupo pre-animadas y parametrizables:
  - Placaje: el portador cae y el placador queda encima o al lado.
  - Ruck: de 2 a 8 jugadores en el suelo, inclinados sobre el balón o empujando.
  - Maul: bloque de 4 a 10 jugadores avanzando despacio.
  - Melé: 16 jugadores en 3-4-1 contra 3-4-1, con las fases de agacharse, agarrarse, empujar, girar y desmontarse.
  - Touche: saltador levantado por 2 compañeros.
  - Jugador levantándose del suelo y jugador tumbado (lesión).

  Se construyen con poses clave, ruido procedural y variación aleatoria de ángulos y posiciones. Se aceptan pequeñas interpenetraciones si no se ven desde la cámara: **lo que importa es el patrón de oclusión, no la biomecánica exacta.**
- **Opcional, en el futuro:** extraer movimientos de contacto reales de tus propios vídeos con estimación de pose 3D (revisando la licencia del modelo que se use).
- **Eficiencia:** más de 33 personajes con mallas enlazadas y materiales compartidos, con atributos por instancia.

### 5.4 Escena y entorno
- **Césped:** natural, con bandas de corte, desgaste en las zonas de melé, calvas, barro y charcos, o artificial.
- **Líneas pintadas con imperfecciones.** Opcionalmente, líneas de fútbol superpuestas en otro color, porque los campos compartidos son muy frecuentes en clubes.
- **Palos con protectores acolchados** y banderines.
- **Entorno de club:** vallas, publicidad, gradas pequeñas, árboles, edificios, coches, banquillos con suplentes y público (*low-poly* o recortes 2D).
- **Iluminación:**
  - HDRI de cielo (Poly Haven, CC0) con hora y nubosidad aleatorias.
  - Sol con sombras duras proyectadas por los jugadores (confunden a los detectores).
  - Noche con focos, que producen sombras múltiples.
- **Clima:** lluvia (partículas y gotas en la lente), niebla ligera y suelo mojado con reflejos.

---

## 6. Capa D: cámara (debe imitar tu forma de grabar)

### 6.1 Presets
Se elegirá y calibrará uno de estos presets con tus vídeos:

1. **Operador en grada o banda:** móvil o cámara en trípode a la altura del medio campo, elevado de 2 a 10 m, que sigue el balón.
2. **Cámara fija panorámica elevada** (tipo cámaras automáticas de club en mástil), con o sin un recorte virtual que sigue el juego.
3. **Cámara fija de plano general:** todo el campo a la vista, con jugadores pequeños.
4. *(Opcional)* Dron.

### 6.2 Modelo de operador (preset 1)
- **Seguimiento:** apunta al balón y al centro del juego con un controlador amortiguado, con un retraso de reacción de 0,2 a 0,6 s, una zona muerta y algún sobrepaso.
- **Zoom:** se acerca cuando el juego se concentra (ruck, melé) y se abre en patadas y contraataques, con velocidad de zoom limitada.
- **Barridos rápidos** en patadas largas, con mucho desenfoque de movimiento.
- **Temblor de mano** (ruido Perlin) si no hay trípode.
- **Óptica y sensor:** focal y campo de visión del dispositivo, distorsión de lente, *rolling shutter* (Cycles lo soporta), exposición automática con fluctuaciones, enfoque y viñeteado.

### 6.3 Ground truth de la cámara
Se guardan los intrínsecos y extrínsecos de cada frame, de los que sale la **homografía imagen↔campo por frame**. También sirve para entrenar y validar la calibración automática a partir de las líneas del campo, que hace falta para trackear en metros.

---

## 7. Capa E: render y postproceso

- **Motor:**
  - EEVEE (rápido, necesita GPU) para el volumen de datos.
  - Cycles (más lento, con mejor luz, sombras, desenfoque y *rolling shutter*) para un subconjunto y para medir si el realismo extra importa.
- **Formato:** la misma resolución y los mismos fps que tus vídeos (por ejemplo, 1920×1080 a 25, 30 o 50 fps).
- **Pases de render:** RGB, índice de objeto o instancia (máscaras), profundidad y, opcionalmente, normales y flujo óptico (*vector pass*).
- **Postproceso para parecerse a un móvil real:**
  - Ruido de sensor, nitidez artificial y aberración cromática.
  - **Compresión real con ffmpeg** (H.264/H.265 al bitrate de tus vídeos), más una segunda compresión si tus vídeos pasan por WhatsApp, YouTube, etc.
- **Coste:** se medirá en el piloto. El orden de magnitud a validar es de menos de 1 a unos pocos segundos por frame con EEVEE en una GPU de gama media. Un minuto de vídeo (1.500 frames a 25 fps) costaría decenas de minutos de GPU, y con Cycles, aproximadamente un orden de magnitud más.
- **Dónde se renderiza:**
  - Desarrollo y pruebas pequeñas, en este entorno (sin GPU) con Cycles en CPU a baja resolución.
  - Renders masivos, en tu GPU o en una GPU en la nube, con el mismo comando.

---

## 8. Capa F: ground truth y exportación

### 8.1 Datos por frame y por entidad

| Campo | Descripción |
|---|---|
| `track_id` | Identidad persistente durante toda la secuencia, también fuera de plano |
| `clase` | `jugador` / `arbitro` / otros distractores |
| `equipo` | A / B |
| `dorsal` | 1–23 |
| `bbox_visible` | Caja de la parte visible, sacada de la máscara de instancia |
| `bbox_amodal` | Caja del cuerpo completo aunque esté tapado, por proyección de la malla |
| `visibilidad` | Píxeles visibles / píxeles del cuerpo completo (0–1) |
| `truncado` | Si el jugador se sale del borde del frame |
| `keypoints` | Esqueleto 2D y 3D (cabeza, hombros, caderas, pies…) |
| `pos_campo` | `(x, y, z)` en metros |
| `accion`, `fase` | `corriendo`, `en_suelo`… / fase de juego |
| `camara` | Intrínsecos, extrínsecos y homografía |

**Visibilidad sin coste extra de render:** se rasteriza por separado la malla proyectada de cada jugador en numpy/OpenCV (su silueta sin oclusores) y se compara con su máscara visible.

### 8.2 Formatos de salida
- **CVAT for video 1.1 (XML):** *tracks* con la etiqueta `jugador`, los atributos `equipo` y `dorsal`, y las banderas `occluded` y `outside` en cada frame. Se importa en una tarea de CVAT junto al mp4, así que **puedes revisar los datos sintéticos en la misma herramienta en la que etiquetas**.
- **MOTChallenge** (`gt.txt` con columna de visibilidad, estilo MOT17): para evaluar con TrackEval (HOTA, IDF1, MOTA).
- **COCO y YOLO:** para entrenar detectores.
- **Formato interno completo** (Parquet/JSON) con todo lo anterior más los eventos.

### 8.3 Coherencia con tu etiquetado real (importante)
El esquema de etiquetas (nombres y atributos) y la **política de oclusión** se configuran para que coincidan exactamente con lo que haces en CVAT:

- ¿En jugadores parcialmente tapados dibujas la caja de la parte visible o la del cuerpo estimado?
- ¿Cómo marcas a un jugador totalmente tapado en un ruck: con `outside`, con `occluded` y una caja estimada, o sin caja?
- ¿Usas un umbral mínimo de visibilidad para etiquetar?

Si lo sintético se etiqueta con un criterio distinto al real, se contaminan las métricas y el entrenamiento.

**Valores por defecto mientras no los confirmes:**
- Caja de la parte visible.
- `occluded` si la visibilidad es menor del 50 %.
- Sin caja si es menor del 10 %.

---

## 9. Capa G: laboratorio de tracking (el objetivo principal)

### 9.1 Biblioteca de escenarios
Cada escenario es un YAML con sus perillas de dificultad.

| ID | Escenario | Fallos | Perillas |
|---|---|---|---|
| S01 | Juego abierto simple (referencia) | — | — |
| S02 | Cruces entre compañeros | F2, F3 | Ángulo, velocidad, nº de cruces simultáneos |
| S03 | Ruck aislado | F1, F6 | Nº de jugadores (2–8), duración (2–15 s) |
| S04 | Rucks encadenados (multifase) | F1, F3, F6 | Nº de fases |
| S05 | Melé | F1, F6 | Duración, giros, repeticiones |
| S06 | Touche + maul | F1, F6 | Tamaño del maul, distancia recorrida |
| S07 | Patada larga con barrido de cámara | F4, F5, F7 | Velocidad del barrido |
| S08 | Zoom agresivo | F4 | Rango y velocidad del zoom |
| S09 | Salidas y entradas de plano | F5 | Tiempo fuera de plano |
| S10 | Distractores cruzando | F8 | Nº y tipo de distractores |
| S11 | Condiciones visuales | F7 | Lluvia, contraluz, noche, barro, bitrate |
| S12 | Partido continuo (5–20 min) | Todos | Consistencia de ID a largo plazo, sustituciones |

### 9.2 Experimentos oráculo: aislar qué pieza falla
Como se conoce la verdad, se sustituye cada pieza del pipeline por su valor real, una a una:

| Experimento | Pregunta que responde |
|---|---|
| Tracker con detecciones perfectas | ¿Cuánto falla solo la asociación? |
| Detecciones perfectas + ruido controlado | ¿A partir de qué nivel de errores del detector se rompe el tracking? |
| Movimiento de cámara real vs estimado | ¿Cuánto aporta compensar el movimiento de la cámara? |
| Tracking en píxeles vs en metros (homografía real vs estimada) | ¿Merece la pena calibrar la cámara? |
| Equipo real vs predicho | ¿Cuánto ayuda conocer el equipo? |
| Dorsal real vs predicho vs sin dorsal | ¿Cuánto aporta leer el dorsal a la identidad a largo plazo? |
| Re-ID de apariencia activado vs desactivado | ¿Sirve la apariencia con camisetas idénticas? |

**Resultado:** un ranking de **dónde invertir esfuerzo, basado en evidencia** y no en intuición.

### 9.3 Trackers a comparar
- **Online por movimiento:** SORT, ByteTrack y OC-SORT.
- **Con compensación de cámara:** BoT-SORT.
- **Con re-ID:** StrongSORT y Deep OC-SORT.
- **Propio (objetivo final):** tracking **offline** (no necesitas tiempo real) en **coordenadas de campo**, con:
  - clasificación de equipo;
  - reconocimiento de dorsal;
  - re-ID entrenado con identidades sintéticas perfectas, usando a los compañeros de equipo como negativos difíciles;
  - unión global de *tracklets* con restricciones del rugby: como máximo 15 por equipo en el campo y un dorsal por jugador.

### 9.4 Métricas
- **Estándar (TrackEval):** HOTA (DetA, AssA), IDF1, MOTA, cambios de ID (*ID switches*) y fragmentaciones.
- **Específicas de rugby**, calculadas con el registro de eventos del simulador:
  - **Supervivencia de ID por evento:** % de jugadores que salen de un ruck, melé o maul con el mismo ID con el que entraron.
  - **Tiempo de recuperación:** frames que pasan desde que un jugador reaparece hasta que recupera su ID.
  - **Cambios de equipo:** tracks que cambian de equipo.
  - **Curvas de robustez:** IDF1 frente a cada perilla (por ejemplo, frente a la duración del ruck o la velocidad del barrido).

### 9.5 Usos para entrenamiento
- **Detector:** *fine-tuning* con escenas de contacto sintéticas más datos reales, siempre evaluado en real.
- **Re-ID:** identidades perfectas en secuencias largas, con negativos difíciles del mismo equipo.
- **Modelo de movimiento:** aprender a predecir trayectorias en metros a partir de la capa A. No requiere render y da millones de trayectorias gratis.
- **Clasificador de equipo y lector de dorsales.**
- **Calibración de cámara:** detector de líneas y puntos del campo.

---

## 10. Validación del realismo (sim2real)

El simulador solo es útil si **predice lo que pasa en tus vídeos reales**. Se comprueba así:

1. **Estadísticas comparables** entre lo sintético y tus etiquetas de CVAT: tamaño de las cajas, nº de jugadores por frame, solapamientos, distribución de la visibilidad, velocidad de la cámara y longitud de los tracks.
2. **Gap de dominio:** un detector entrenado con datos reales se evalúa en sintético, y al revés. Si en sintético va mucho mejor o mucho peor, falta realismo o sobra dificultad.
3. **Prueba clave:** el ranking de trackers y configuraciones en sintético debe **coincidir con el ranking en tu test real**. Si coincide, el laboratorio es fiable para tomar decisiones.
4. **Inspección visual** lado a lado (sintético vs real) en CVAT.

Tus vídeos reales etiquetados son el test final. Los datos de entrenamiento y de test se separan **por partido, no por frame**, para evitar fugas de información.

---

## 11. Hoja de ruta

| Fase | Contenido | Entregable | Quién |
|---|---|---|---|
| F0. Base | Estructura del repo, entorno con `bpy` fijado, tests, configs | Paquete `rucksim` instalable y test de humo | Yo |
| F1. Simulador táctico 2D | Campo, agentes, fases (juego abierto, placaje, ruck, melé, touche, maul, patada), registro de eventos | Vídeos cenitales y trayectorias | Yo |
| F2. Laboratorio sin render | Cámara virtual, proyección, modelo de ruido, trackers, TrackEval, métricas por evento | **Primer informe:** qué trackers sobreviven a rucks, melés y cruces | Yo |
| F3. Blender MVP de extremo a extremo | Campo y líneas, maniquíes con los colores del equipo, locomoción, operador de cámara, pases de render, ground truth, exportación CVAT/MOT | Primer vídeo sintético importable en CVAT | Yo (tú: importarlo en CVAT y revisarlo) |
| F4. Realismo visual | Personajes MPFB2, equipaciones procedurales con dorsales, entorno, luz, clima, postproceso | Dataset piloto | Yo (tú: renders grandes en GPU) |
| F5. Contacto | Prefabs de placaje, ruck, maul, melé y touche | Escenarios S03–S06 completos | Yo |
| F6. Laboratorio completo | Escenarios S01–S12, experimentos oráculo, curvas de robustez | Informe de dónde invertir | Yo |
| F7. Sim2real | Calibración con tus datos reales, entrenamiento mixto, evaluación en tu test real | Mejora medida en tus vídeos | Juntos |

Las fases F1 y F2 dan resultados de tracking **antes de cualquier render realista**.

---

## 12. Licencias

Esto importa porque a largo plazo es una herramienta.

| Recurso | Licencia | Uso |
|---|---|---|
| Blender / `bpy` | GPL (los renders y datos generados son tuyos) | ✔ |
| MPFB2 / MakeHuman (modelos exportados) | CC0 | ✔ Personajes |
| CMU Mocap | Uso libre, también en productos comerciales (sin revender los datos) | ✔ |
| Mixamo | Gratuito y con uso comercial, sin redistribuir los archivos | ✔ Con cuidado; descarga manual |
| Poly Haven / ambientCG | CC0 | ✔ HDRI y texturas |
| SMPL-X / AMASS | Solo investigación no comercial | ✘ Salvo licencia comercial |
| Ultralytics YOLO, BoxMOT | AGPL-3.0 | ⚠ Válidos para investigar; un producto cerrado necesitaría licencia o alternativas |
| TrackEval | MIT | ✔ |

---

## 13. Riesgos y mitigación

| Riesgo | Mitigación |
|---|---|
| Animación de contacto poco creíble | Prefabs con poses clave; priorizar el patrón de oclusión sobre la biomecánica; validar según §10 |
| Gap de dominio visual | Evaluar siempre en real; entrenamiento mixto; calibrar con tus estadísticas; compresión realista |
| Coste de render | EEVEE; usar la capa A' para la mayoría de experimentos; renderizar solo los pases necesarios |
| Comportamiento poco representativo | Calibrar con trayectorias reales (F7) |
| Alcance excesivo | MVP de extremo a extremo antes de pulir; un entregable medible por fase |
| Etiquetas sintéticas con un criterio distinto al de CVAT | Política de oclusión configurable y acordada (§8.3) |

---

## 14. Estructura propuesta del repositorio

```
rucklab2/
├── docs/
│   └── plan_simulador_blender.md
├── rucksim/
│   ├── tactical/      # A: simulación 2D del partido
│   ├── boxsim/        # A': cámara virtual + cajas + ruido del detector
│   ├── blender/       # B–E: personajes, animación, escena, cámara, render
│   ├── gt/            # F: extracción del ground truth
│   ├── export/        # CVAT for video 1.1, MOT, COCO, YOLO
│   └── configs/       # escenarios YAML
├── tracking_lab/      # G: trackers, métricas, experimentos
├── assets/            # no versionado; se descarga con un script
└── tests/
```

---

## 15. Lo que necesito de ti

Todo es opcional: mientras tanto se usan los valores por defecto indicados.

| # | Pregunta | Valor por defecto |
|---|---|---|
| 1 | Cómo grabas: móvil o cámara, trípode o a mano, desde dónde, altura, resolución y fps (con una captura de pantalla basta) | Móvil en trípode, en la grada a la altura del medio campo, a ~4 m de altura, 1080p a 30 fps, siguiendo el balón |
| 2 | Colores de tu equipación | Dos equipaciones aleatorias con contraste |
| 3 | Esquema de etiquetas de CVAT (nombres exactos de etiquetas y atributos) | Etiqueta `jugador` con atributo `equipo` (A/B) |
| 4 | Política de oclusión al etiquetar (§8.3) | La indicada en §8.3 |
| 5 | GPU disponible para los renders grandes | Se mide el coste en el piloto y se decide |
| 6 | Modalidad | Rugby XV |
