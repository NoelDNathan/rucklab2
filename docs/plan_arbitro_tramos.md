# Plan: árbitro en Hospitalet y emparejar A↔B por tramo (2026-12-10)

Dos trabajos independientes. Ninguno toca el tramo de examen (17:45:00–17:47:30 en las dos cámaras).

## Parte 1. Árbitro de Hospitalet en el 100 % de los frames donde se ve

**Hoy** (`tracking_lab/hosp_arbitro.py`): árbitro = voto del detector de dos clases (T5) menos las pistas sin verde.
Lo marcamos en el 13–19 % de los frames; aparece en el 23–38 %. Se pierde ~la mitad. Causas medidas: verde apagado
(H 46–62, S 35–55), su pista se mezcla con jugadores en los rucks, el verde solo da ~50 % de falsos (postes,
espectador), y el color de cada caja solo lo tenemos en los recortes de torso (1 de cada 15 frames, cajas ≥ 110 px) y
en fotos cada 300 frames.

### 1.0 Datos que faltan: color de **todas** las cajas
Volver a decodificar los vídeos (fuera del examen) y medir en cada caja de cada frame: fracción de verde, de blanco y
de aros (alternancia verde/blanco en vertical por el torso), y R − B. Es lo que pide la regla del usuario («en cada
frame, ¿coincide el color?»). Coste: ~222.000 frames; en CPU con PyAV unas horas, o en la GPU de centro de datos
(~0,3 $) junto con el paso 1.4.

### 1.1 Modelo de color del árbitro, sin etiquetas
- Semillas: las cajas que T5 llama árbitro con ≥ 2 votos **y** verde alto (las más seguras).
- Ajustar con ellas un clasificador de color simple (histograma HSV del torso: árbitro frente a naranja, frente a
  rayas oscuras, frente a «otros»). Los dos equipos salen de sus propias pistas.
- Ajustar por vídeo (cambia la luz: tarde y anochecer).

### 1.2 Regla frame a frame (la propuesta del usuario, por orden)
En cada frame, como mucho **un** árbitro:
1. Si alguna caja está marcada como árbitro (T5): aceptarla **si el color coincide**.
2. Si no: buscar entre los jugadores una caja con **color de árbitro** y **sin dorsal**.
3. Si hay varias o ninguna clara: la que, con color de árbitro y sin dorsal, esté **cerca de la última posición
   conocida** del árbitro (en la imagen, corregida con el movimiento de la cámara; o en el campo).

Detalles para que funcione:
- **«Sin dorsal»** = la pista no tiene ninguna lectura segura de número. No haber leído nada en un frame no prueba
  nada (el dorsal solo se mira cada 15 frames y en cajas grandes); haber leído un número con seguridad sí descarta.
- **Uno solo a la vez**: si hay varios candidatos, gana el de más pruebas (color + T5 + cercanía + sin número).
- **Continuidad**: se aplica en las dos direcciones del tiempo (hacia delante y hacia atrás), y las decisiones se
  suavizan (un camino de Viterbi sobre «qué caja es el árbitro, o ninguna», con coste por saltar lejos). Así un
  frame dudoso dentro de un ruck hereda lo que se ve antes y después.
- **Cortar la pista mezclada**: si una pista es árbitro solo en parte, se corta donde cambia (como con los dorsales).

### 1.3 Mejoras extra
- **Acumular por pista** el patrón de aros (se ve bien en algunos frames) para dar prior a toda la pista.
- **Jueces de línea**, si los hay: mismas reglas con su color, en la banda (pendiente de la pregunta 2).

### 1.4 Si el detector no lo ha detectado (no hay caja)
Cuando el árbitro desaparece en mitad del campo (sin salir por un borde): volver a pasar el detector con umbral bajo
en una ventana alrededor de su última posición y aceptar la caja si el color coincide. Necesita GPU (dentro del
presupuesto del plan). Opcional: preguntar al VLM (Qwen3-VL) «¿es el árbitro?» en los recortes dudosos.

### 1.5 Cómo se mide
- Sin GT, con hojas de recortes revisadas a ojo: (a) 60 cajas marcadas árbitro al azar → precisión; (b) 60 frames al
  azar donde el sistema dice «no hay árbitro» → ¿está en la imagen? (cobertura).
- Indicadores: % de frames con árbitro (debería acercarse al ~23–38 % de las fotos, o más), pistas mezcladas,
  saltos de posición imposibles.
- **Objetivo:** precisión ≥ 0,98 y cobertura ≥ 0,95 en las hojas, en las dos cámaras.
- Después, quitar el árbitro de las pistas de jugadores y volver a cortar y unir por dorsal.

## Parte 2. Emparejar A↔B por tramo (laboratorio)

**Hoy** (`tracking_lab/ident_ab_real.py`): frame a frame, la caja de B más cercana del mismo equipo. Con calibración
perfecta solo el 58 % de las lecturas pasadas son del jugador correcto (los montones); queda la mitad del premio
(nombre correcto 0,286 → 0,342; oráculo 0,400).

### 2.1 Voto por tramo
Para cada tramo de A, puntuar cada **pista** de B del mismo equipo por el tiempo que pasa cerca de él (distancia en
el campo < puerta), con peso alto en los frames en que el jugador está **separado** (ningún compañero a < 3 m en
ninguna cámara) y peso casi nulo dentro de montones. Gana la pista de B con más votos si supera a la segunda por un
margen (p. ej. 2× y ≥ 1 s de frames separados); si no, el tramo no recibe nada de B.

### 2.2 Lecturas que se pasan
Las lecturas de esa pista de B **en el tiempo que dura el tramo de A** (no solo en los frames cercanos), juntadas en
un solo tramo más (`EvidenciaTramo.dorsal_tramo`), como el oráculo. Las pistas de B también son impuras: solo las
lecturas de la parte de la pista de B que coincide con el tramo de A.

### 2.3 Variantes y medida
- Variantes: voto con todos los frames / solo separados; margen 1,5× / 2× / 3×; σ = 0, 1, 2, 4 m.
- Bancos: los 5 de prueba del laboratorio; todo lo ajustado (puerta, margen, peso) sale de s7100 A.
- **Criterio fijado antes de medir:** ≥ +0,03 de nombre correcto sobre el emparejamiento frame a frame con σ = 1 m
  (0,342), en al menos 4 de 5 bancos. Se informa también la pureza de las lecturas pasadas y HOTA_050_075,
  HOTA@0,5, HOTA@0,75, IDF1 y cambios de id por jugador.
- Si pasa: comprobarlo en los 4 clips de render de COMPROBAR (correspondencia con la homografía del render) antes de
  llevarlo a Hospitalet, donde hace falta además calibrar las dos cámaras a ~1–2 m.

## Decisiones del usuario (2026-12-10)
- **Orden: árbitro primero**, luego los tramos.
- **Solo el árbitro central** (no jueces de línea): §1.3 sin jueces.
- **Validación doble**: primero reviso yo las hojas (§1.5); al final el usuario confirma una muestra pequeña (100–200
  frames fuera del examen).

## Resultado de la ejecución (2026-12-11, solo CPU, sin GT)

Hospitalet entero (cámara A: `1era parte`, `2da parte A`, `2nda Parte B`; cámara B: 17 clips `VID…`), vídeo real.

- **Color de todas las cajas** (`scripts/gpu/hosp_color_cajas.py`, corrió aquí en CPU, ~100 fps por proceso).
- **Hallazgo:** muchas veces el árbitro se ve pero el detector **no le pone caja** (entre dos jugadores, en melés).
  Por eso se añadió `scripts/gpu/hosp_manchas_verdes.py`: manchas verdes con forma de torso en cada frame, con
  pantalón oscuro debajo (descarta los protectores de poste) y tono desde H 33 (de noche, con los focos, el verde baja
  a H 35–40). Entran como candidatas en el Viterbi de `tracking_lab/hosp_arbitro2.py` (`--w-mancha`).
- Fracción de frames con árbitro (v4, `outputs/arbitro/v4/resumen.json`): A 0,53 / 0,56 / 0,62; B 0,17–0,70 (los clips
  de noche y con la cámara a ras de campo, donde el árbitro sale menos en plano). Antes (solo T5 + color): 0,11–0,63.
- **Revisión a ojo** (fotos cada 300 frames, `outputs/arbitro/hojas_v3b`, `hojas_v3c`, `hojas_v4A`):
  - B de día: 9 bien, 1 dudosa, ningún árbitro visible sin marcar en 12 fotos.
  - A: 5 bien, 1 mal (un jugador naranja junto al árbitro), 2–3 árbitros visibles sin marcar en 12 fotos.
  - No llega al ~100 %: en A el árbitro lejano y de verde claro a veces no pasa el umbral de manchas.

## Árbitro: evaluación del enfoque e ideas para el futuro (2026-12-11)

Estado: para Hospitalet se da por bueno (el usuario revisó ~50 fotos; el árbitro casi siempre está bien elegido,
las cajas a veces holgadas). Versión final `outputs/arbitro/v10` (seguir en el tiempo + sin teletransportes).
Cobertura con relleno: A 70–80 %, B de día 71–85 %, B de noche 32–84 %.

**Lo que no generaliza:** verde, luz de sodio, forma del torso, pantalón oscuro, velocidad máxima y tamaños están
afinados a mano mirando Hospitalet; no hay precisión ni recall medidos (solo revisión a ojo); depende del CMC
(homografías rotas), de los dorsales y de pistas que mezclan al árbitro con jugadores; no distingue jueces de línea
del mismo color.

**Ideas para cuando haya que mejorarlo (por orden):**
1. Medir: ~200 imágenes sueltas con «árbitro sí/no + caja» (subagentes + muestra del usuario), fuera del tramo del
   examen y su margen. Decidir cada cambio con precisión/recall.
2. Color sin presuponer el verde: agrupar torsos por partido (color o SigLIP/CLIP); dos grupos grandes = equipos,
   el grupo pequeño persistente que no encaja = árbitro.
3. Probar en Gòtics (árbitro etiquetado, sin ajustar nada allí): la prueba honesta de generalización.
4. Estado del arte: rol por pista aprendido (SoccerNet Game State Reconstruction, PRTreID: re-ID por partes con
   identidad, equipo y rol); afinar la clase árbitro del detector con etiquetas revisadas; SAM 2 sembrado con las
   detecciones seguras para huecos en montones y cajas ajustadas (GPU, ~0,5 $).
