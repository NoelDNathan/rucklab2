# Realismo v2: personas MPFB con movimiento capturado

Fecha: 2026-12-01. Sustituye a los maniquíes de primitivas por **personas realistas**. Se activa con
`--personas mpfb` en `render_seq`, `batch` y `dorsal_dataset`; por defecto siguen los maniquíes.

![maniquíes frente a personas MPFB, mismo frame](realismo/maniqui_vs_mpfb.jpg)

![posturas](realismo/galeria_posturas.jpg)

## 1. Qué hay

| Pieza | Cómo | Dónde |
|---|---|---|
| Cuerpo | MPFB2 2.0.18 (MakeHuman para Blender). Medidas por jugador: músculo y peso según la complexión (delanteros más pesados), proporciones, edad y tono de piel aleatorios, altura exacta del agente. ~13.500 vértices. | `rucksim/blender/humans.py` |
| Equipación | Pintada sobre el cuerpo por zonas, según el hueso que más pesa en cada vértice. Zonas: camiseta de manga corta (lisa, aros, rayas o mitades, en coordenadas de reposo que siguen al cuerpo), pantalón, medias, botas, piel, pelo corto (o rapado) y ojos. La ropa se separa 3–14 mm de la piel para tener volumen. | `humans.regions`, `Body` |
| Dorsal | Texto hijo del hueso `spine_03`, pegado a la espalda con *shrinkwrap*. Mismo nombre de objeto e índice de pase que antes: `dorsal_dataset` sirve igual. | `humans.add_number` |
| Movimiento | 21 ciclos de CMU (andar 1,2–2,1 m/s, trotar 2,8–4,1, correr 4,2–6,9). Cada jugador elige un estilo por clase. Se mezclan según la velocidad de la simulación y se reproducen en el sitio, con la fase de cada ciclo ligada a la distancia recorrida (los pies apenas resbalan). | `rucksim/blender/mocap.py`, `data/cmu_ciclos.npz` |
| Contacto | Posturas procedurales sobre el mismo esqueleto: ruck/maul, melé, agachado, en el suelo boca abajo y saltador de touche. Cada jugador lleva una pequeña variación. Las transiciones duran 0,3 s. | `humans.POSES`, `RealCharacter` |
| Etiquetas | Igual que antes: caja visible por el pase de índice y silueta completa rasterizando la malla ya deformada en cada frame. | `render_seq._MeshCache` |

**Retarget (propio, en numpy):**
1. De cada clip se saca un ciclo de dos pasos en el sitio. El ciclo empieza con el pie izquierdo en
   su punto más adelantado, igual en todos los clips, para poder mezclarlos.
2. El esqueleto destino (MPFB, en postura A) se alinea con la postura T del fuente.
3. Cada hueso recibe la misma rotación «delta» en el mundo que el hueso fuente.
4. La pelvis se escala por la altura de cadera y se apoya en el suelo con el pie más bajo del ciclo.

**Licencias:**
- Las mallas generadas por MPFB son **CC0**. El código de MPFB es GPL y se usa como herramienta
  instalada, sin copiarlo al repositorio.
- Los datos de CMU son de uso libre (no se pueden revender como datos). *The data used in this
  project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF
  EIA-0196217.*
- Vía Hugging Face, dataset `codepawl/cmu-mocap-glb`, ya con nombres de hueso de UE.

**Instalar en una máquina nueva:** `bash scripts/assets_realismo.sh`. Baja MPFB (46 MB), comprueba
su sha256 y lo instala en el bpy del entorno. Ya lo llama `scripts/gpu/setup.sh`.

## 2. Coste (CPU de la sesión, 4 vCPU; 960×540, 16 muestras)

Mismo tramo (`partido_s0`, frames 840–960, 4 s), mismo código y misma semilla; solo cambian las
personas:

| | Maniquíes | Personas MPFB |
|---|---|---|
| Crear los 31 personajes (una vez por secuencia) | 0,2 s | 30 s |
| Render + etiquetas, por frame (media de 120 frames) | 6,2 s | 9,0 s (**+45 %**) |

Vídeo lado a lado: `demos/maniqui_vs_mpfb.mp4` (no se sube a git).

En GPU el reparto cambia (el render pesa menos y la CPU más), así que hay que medirlo en la próxima tanda.

## 3. ¿Se parece más a personas? Detectores en los mismos 30 frames (840–870)

Recall por tramo de visibilidad (IoU ≥ 0,5; puntuación ≥ 0,3), frames limpios:

| Detector | Personas | 0,1–0,3 | 0,3–0,5 | 0,5–0,8 | 0,8–1,0 | Precisión |
|---|---|---|---|---|---|---|
| YOLO11n de COCO (nunca ha visto el simulador) | maniquíes | 0,10 | 0,16 | 0,51 | 0,89 | 0,91 |
| | **MPFB** | **0,14** | **0,22** | **0,63** | **0,93** | 0,91 |
| YOLO11s afinado con **maniquíes** | maniquíes | 0,25 | 0,44 | 0,78 | 0,95 | 0,84 |
| | MPFB | 0,55 | 0,62 | 0,90 | 0,90 | **0,65** |

Lectura:
- **El detector de COCO encuentra más a las personas MPFB en todos los tramos** (+4 a +12 puntos).
  Se parecen más a personas reales que los maniquíes.
- **El detector afinado con maniquíes no se traslada bien.** Su precisión cae de 0,84 a 0,65.
  - De sus 281 cajas sobrantes, casi todas son **trozos de jugador** (por ejemplo, una segunda caja
    solo para las piernas).
  - Aprendió la forma de los maniquíes; ante cuerpos reales, con brazos y piernas que se mueven
    como los de verdad, se confunde.
  - Es justo lo que pasaría con vídeo real.
  - Conclusión: **hay que reentrenar el detector (y el lector de dorsales) con render MPFB** antes
    de dar por buenos sus números sobre partidos reales.
- **Hay más oclusión:** con personas MPFB hay más casos de visibilidad baja (177 frente a 141
  casos < 0,5 en los mismos frames). Brazos y piernas reales tapan más que las primitivas.

Datos: `docs/realismo/detectores_maniqui_vs_mpfb.json`. Script: `scripts/comparar_personas.py`.

## 4. Límites conocidos

- Las carreras de CMU llegan a ~7 m/s. Más rápido, la zancada crece hasta un 25 % y el resto se hace
  con cadencia, así que los pies resbalan algo en los esprints.
- No hay giros ni carrera lateral ni hacia atrás: el cuerpo mira hacia su orientación y las piernas
  hacen el ciclo de frente.
- Las posturas de contacto son estáticas, sin empuje ni balanceo. No hay placajes animados (caída del
  portador). El portador no lleva el balón en las manos.
- Pelo pintado (sin volumen de mechones). Sin barba, cascos de melé ni cinta.
- Sin suciedad ni arrugas en la ropa.

## 5. Siguiente paso propuesto: tanda en GPU con personas MPFB

1. Render del lote de entrenamiento a 1080p con `--personas mpfb` (48 secuencias, como la tanda 1).
2. Reentrenar YOLO11m a 1280 px y el lector de dorsales con imágenes MPFB.
3. Repetir la comparación de detectores y tracking con el mismo clip de validación.

Estimación: ~5 h de RTX 4090 (0,3–0,45 $/h) → **~2 $**. Hace falta tu visto bueno antes de alquilar.
