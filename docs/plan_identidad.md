# Plan: identidad probabilística, dorsales por tramo y dos cámaras (2026-12-10)

**Objetivo:** la mejor identidad posible en Hospitalet, con una fiabilidad por etiqueta, para entrenar modelos solo
con identidades seguras. Base: `docs/estado_arte_identidad.md`.

**Reglas:**
- Se decide en la simulación o sin etiquetas.
- prueba1 y Gòtics solo se miden, una vez por variante elegida.
- El tramo del examen de Hospitalet no entra en nada.
- GPU: hasta 6 € sin preguntar para todo el plan (autorizado el 2026-12-10; se cuenta como 6 $). Crédito de vast.ai
  al empezar: 11,80 $.

## Técnicas que se prueban

Cada una se compara con lo que tenemos hoy. Las fases 3 y 4 solo entran si los oráculos de la fase 1 lo justifican.

**Fase 1: identidad probabilística.** Se prueba en el laboratorio (2 y 10 min) y en los 8 clips de render; prueba1 y
Gòtics solo se miden.

| # | Técnica | De dónde viene | Qué aporta |
|---|---|---|---|
| — | **Bases:** v3, v3 + grupos, reglas duras de dorsal (`identidad_dorsal`, `hosp_dorsal_unir`) | Nuestro | Lo que hay que superar |
| 1 | **GTA**: parte los tramos impuros y une los del mismo jugador por apariencia | GTA 2024 (código `gta-link`) | La referencia publicada en deportes |
| 2 | **Matriz de creencias doblemente estocástica**, normalizada con Sinkhorn, solo hacia delante | Shin, Guibas y Zhao | Identidad como probabilidad: se mezcla en contactos y se corrige con pruebas |
| 3 | La misma **con suavizado hacia delante y hacia atrás** | Suavizado tipo Kalman (RTS) | Un dorsal posterior al contacto informa también antes |
| 4 | + **exclusividad** (un jugador, un tramo a la vez) | Restricción de permutación | Evita que dos tramos se queden con el mismo jugador |
| 5 | + **plantilla** (cada número una vez por equipo, como mucho 15 en el campo) | Lu y Murphy 2013; hockey | Información gratis |
| 6 | **CRF sobre tramos con propagación de creencias** (alternativa a 2–5) | Lu y Murphy 2013 | La otra formulación clásica; se queda la que gane |
| 7 | **Etiqueta final:** la mejor asignación conjunta (optimización entera, CP-SAT o `milp`) frente a lo más probable de cada tramo | Programación entera | Etiquetas coherentes en todo el partido |
| — | **Oráculos:** dorsal perfecto, salida de montón perfecta, correspondencia A↔B perfecta | — | Cuánto vale cada prueba antes de invertir |

**Fase 2: dorsal y apariencia por tramo.** Se prueba en recortes etiquetados de Hospitalet, apartados por pista, y en
los renders.

| # | Técnica | De dónde viene |
|---|---|---|
| 32 | **Apariencia por partes:** cabeza (pelo, casco, piel) y piernas (vendas, cinta, medias, botas) recortadas con la pose, cada una con su probabilidad y agregada por tramo, frente a `clean` del cuerpo entero | Re-ID por partes (PCB, MGN) |
| 33 | **Talla y complexión:** altura y anchura por tramo con su σ, como biometría blanda (en metros con la A de 3a; sin calibrar, relativa a los vecinos a la misma distancia) | Nuestro |
| 8 | **Recorte de la espalda guiado por la pose** (hombros y caderas) frente al recorte fijo de hoy | Receta de SoccerNet 2024–25 |
| 9 | **Filtro de legibilidad** antes de leer | Ídem |
| 10 | **Lectores:** el nuestro afinado (base), **PARSeq**, **modelo de visión y lenguaje** (Qwen2.5-VL sin entrenar, ~0,3 $ de GPU) | SoccerNet 2024–25 |
| 11 | **Agregación por tramo:** voto por mayoría (SoccerNet) frente a producto de probabilidades frente a lector con **incertidumbre de Dirichlet** | Lector con incertidumbre de 2025 |
| 12 | **Modelo de contaminación:** probabilidad de leer al vecino según el solape | Nuestro (problema medido) |

**Fase 3a: posición en el campo con la cámara A** (solo si el oráculo 22 lo justifica). Se ajusta en el laboratorio
(barrido de altura de cámara 3–12 m) y en los 8 clips de render. En Hospitalet se valida sin GT; prueba1 y Gòtics solo
se miden.

| # | Técnica | De dónde viene | Qué aporta |
|---|---|---|---|
| 22 | **Oráculo de posición:** la fase 1 con la posición exacta, con la de los pies de la caja (sesgo real del render) y sin posición, a la altura de prueba1 (4,3 m) y a la de A | — | Cuánto vale antes de calibrar nada |
| 13 | **A con modelo de trípode:** centro fijo; por frame, giro, inclinación, alabeo y zoom, registrados contra una **panorámica del fondo**; suavizado RTS | BroadTrack 2025 | Si A solo gira, el fondo (árboles, edificios) vale también para el suelo |
| 23 | **Líneas acumuladas en la panorámica:** respuesta de «línea blanca» promediada en cientos de frames (los jugadores se mueven, las líneas no) | Nuestro | Hace visibles las líneas tenues del césped seco |
| 14 | **Ajuste del modelo del campo** en la panorámica: líneas + **palos** (5,6 m entre postes, larguero a 3 m) + banderines; medidas libres si no se conocen | PnLCalib; `calib_real` | Calibración absoluta, en metros |
| 24 | **Anclas a mano una vez por panorámica** (6–10 clics: bases de los palos, cruces de líneas) frente al ajuste automático | Nuestro | Plan B barato si 23 + 14 no bastan |
| 25 | **Validación sin GT:** líneas apartadas del ajuste, **altura en metros de jugadores aislados y de pie** (mediana ~1,8 m y sin tendencia con la distancia) y velocidades < 10 m/s | Nuestro | Saber si la calibración está bien sin etiquetas |
| 26 | **Punto de apoyo:** borde inferior de la caja frente a cabeza − altura esperada, tobillos de la pose y un regresor aprendido en la simulación (caja, vecinos, pose → punto del suelo y su σ) | Nuestro; `pitch_tracker` | Pies bien puestos en los montones |
| 27 | **Posición del grupo** en los contactos: el centro del grupo con σ = su radio, en vez de un punto por jugador | Nuestro (`grupos.py`) | Evita los metros de error de las cajas cortadas |
| 28 | **Covarianza propagada:** ruido del pie en píxeles por el jacobiano de la homografía + incertidumbre de la calibración + sesgo según contacto, frente a una σ fija | Filtro de Kalman | «Por esta zona, ±3 m» al fondo; ±0,3 m cerca |
| 29 | **Prueba de consistencia (NEES):** ¿el 95 % de los errores reales cae dentro de la elipse del 95 %? Gaussiana frente a t de Student y mezcla con atípicos | Filtro de Kalman | Que la incertidumbre sea honesta (el ECE de las posiciones) |
| 30 | **Posición como prueba de la fase 1:** en una reaparición, región alcanzable (≤ ~9,5 m/s + covarianzas) frente al modelo de huecos de hoy en la imagen | SportsSUSHI (idea) | Uniones a través de huecos y salidas de plano |
| 31 | **Saltos imposibles:** una identidad que se mueve más de lo alcanzable se marca. Sirve para cortar tramos e **indica cambios de id en Hospitalet sin GT** | Nuestro | Una medida de errores donde no hay GT |

**Fase 3b: dos cámaras** (solo si el oráculo A↔B da ≥ +0,03 de IDF1). Usa la A calibrada de 3a. Se ajusta en el
laboratorio, con una B que gira, hace zoom y camina; después, el tramo de 184 s de Hospitalet.

| # | Técnica | De dónde viene |
|---|---|---|
| — | **Base:** homografía libre encadenada (§8 de `hospitalet_autoetiquetas.md`) | Nuestro |
| 15 | **B con filtro de Kalman extendido**: posición que cambia despacio, giro, zoom; medidas del fondo, el suelo y los palos | Modelo propio |
| 16 | **Calibrar con las personas:** 17 puntos del cuerpo como patrón, emparejados dentro de la puerta del filtro | Takahashi 2018, CasCalib 2024 |
| 17 | **Anclas a mano donde el filtro pierde precisión** frente a anclas cada X s fijos | Nuestro |
| 18 | **Emparejamiento A↔B con probabilidades**, como prueba de la fase 1, frente a un emparejamiento duro | JPDA / PKF |

**Fases 4 a 6.**

| # | Técnica | De dónde viene | Contra qué |
|---|---|---|---|
| 19 | **Silueta con SAM2 solo en los contactos**, como pista dentro de v3 | McByte 2025, SAM-Deep-EIoU 2026 | v3 sin máscaras (8 clips de render) |
| 20 | **Aprendizaje activo:** preguntar solo lo dudoso, por ganancia de información esperada | Aprendizaje activo | Preguntar por entropía o al azar (oráculo simulado) |
| 21 | **Bucle tipo EM:** re-ID reentrenado con las identidades seguras, y volver a la fase 1 | Autoentrenamiento | `clean` |

**Lo que no se prueba ahora, y por qué** (SportsSUSHI, Self-MVA y CrossMOT se evalúan al terminar: fase 7):
- **IMKF, permutaciones con Fourier y filtros con etiquetas (GLMB):** están pensados para seguir posiciones en tiempo
  real. Nosotros ya tenemos las posiciones y trabajamos en diferido; la matriz de creencias con suavizado es su
  equivalente práctico. Fourier solo se usaría si la versión simple se queda corta en montones grandes.
- **SportsSUSHI** (una sola cámara): red de grafos que une tramos con apariencia, dorsal, equipo y **posición en el
  campo**. Se entrena con partidos etiquetados (identidades y posiciones en metros). Con la simulación se podría, pero
  necesita posiciones fiables en el campo y en Hospitalet aún no hay ninguna cámara calibrada con el campo. Se toma la
  idea: la posición en el campo entra como una prueba más de la fase 1 cuando A esté calibrada (fase 3a, técnica 30).
- **Self-MVA** (varias cámaras, autosupervisado, sin etiquetas): aprende a emparejar personas entre vistas por
  apariencia y coherencia geométrica. Con 15 camisetas iguales por equipo, la apariencia del cuerpo entero apenas separa
  a los compañeros (justo nuestro fallo; lo que sí los distingue, pelo, casco o talla, ocupa pocos píxeles: técnicas
  32–33), y solo hay ~31 min con las dos cámaras a la vez. Solo si el oráculo A↔B lo justifica, y
  entonces compite con las técnicas 15–18 (fase 3b).
- **CrossMOT** (varias cámaras, supervisado): detector y embeddings dentro de cada vista y entre vistas, entrenados con
  vídeo etiquetado de tres cámaras (DIVOTrack). Habría que generar ese conjunto con la simulación de dos cámaras y
  cambiar el detector y el re-ID que ya funcionan por una red nueva entera. Mismo filtro del oráculo.

## Bancos de prueba

| banco | qué tiene | para qué |
|---|---|---|
| **Laboratorio** (`outputs/lab_v1/seqs`, 31 secuencias de 2 min) | Posiciones reales del simulador, detecciones con ruido, cámara exacta, barrido de altura (3, 5, 8 y 12 m) y 7 posiciones de la cámara B (entre ellas «opuesta, trípode», como el Nothing) | Identidad a largo plazo, posición en el campo según la altura, dos cámaras, barridos rápidos (sin renderizar) |
| **Partidos largos nuevos** (3 × 10 min, solo cajas, CPU) | Lo mismo, más largo | Lo que importa en un partido: identidad durante minutos |
| **Render tanda 4** (8 clips de 20 s, A y B) | RF-DETR real, `clean`, lecturas de dorsal de `dorsal_veo2` | Comprobar con imágenes y detecciones reales |
| **prueba1 y Gòtics** (con GT, sin dorsales legibles) | El sistema de la tanda 7 | Solo medir: que no empeore y que ayude con equipo y re-ID |
| **Hospitalet** (sin GT) | Lecturas de dorsal, color, T5, dos cámaras en 31 min | Validación con **lecturas ocultas** (abajo) y, al final, el examen |

**Métricas fijadas antes de probar:**
- **Identidad con nombre correcta:** fracción del tiempo de jugador en que la caja lleva el (equipo, dorsal) verdadero,
  como en el GS-HOTA de SoccerNet.
- IDF1, HOTA/AssA y cambios de id por jugador.
- **Calibración de la probabilidad:** cuando dice 0,9, ¿acierta 9 de cada 10? Se mide con ECE y la curva
  precisión–cobertura.
- **Cobertura a precisión ≥ 0,95:** cuánto tiempo de jugador se puede usar para entrenar.

**Validación en Hospitalet sin GT:**
1. Se esconden las lecturas de dorsal fiables de bloques alternos de 20 s.
2. La capa predice el número de esos tramos sin ellas.
3. Se mide el acierto frente a la confianza.

Como «verdad» valen las 195 lecturas revisadas y los tramos con ≥ 3 lecturas que coinciden.

## Fase 0. Preparar los bancos (CPU, ~1 día)

1. **Pruebas simuladas en el laboratorio,** con la estadística medida en real:
   - **re-ID:** el embedding de cada caja es el prototipo del jugador más ruido, ajustado para que el acierto a la
     salida de los grupos sea 0,61–0,68 (como `clean`);
   - **dorsal:** legible solo si se ve de espaldas, visible ≥ 60 % y caja ≥ 100 px, con la matriz de confusión del
     lector de Hospitalet (precisión 0,71 con confianza ≥ 0,9) y contaminación del vecino cuando las cajas se solapan;
   - **color de equipo:** 92 % de acierto, peor en contactos.
2. **Ajustar el ruido de detección** del laboratorio al de la receta 1: recall ~0,84, precisión ~0,9, cajas sobrantes
   en los montones.
3. **Generar 3 partidos de 10 min** (solo cajas) con la cámara B en la banda opuesta.
4. **Tramos:** cortar las pistas de v3 en los contactos (`grupos.eventos`). Fuera de los contactos la pureza es 0,997.
   Se forma un grafo de tramos con eventos de grupo (quién entra, quién sale) y huecos (reapariciones).

## Fase 1. Capa de identidad probabilística (CPU, ~3 días): el núcleo

- **Estado:** por tramo, una distribución sobre la plantilla. Cada equipo tiene los números 1–23 (no sabemos cuáles
  se usan), más árbitro y «otra persona».
- **Pruebas** (la parte «corrección» del Kalman):
  - **dorsal:** cada lectura multiplica por P(lectura | número), de la matriz de confusión, ponderada por la
    legibilidad. Si la caja se solapa, es una mezcla con la identidad del vecino;
  - **color:** P(color | equipo);
  - **árbitro:** T5 y el verde;
  - **posición en el campo** (fase 3a) y **segunda cámara** (fase 3b).
- **Mezcla** (la parte «predicción»):
  - en cada grupo, matriz de afinidad salida ↔ entrada (re-ID, tiempo, posición, equipo), hecha doblemente
    estocástica con Sinkhorn: cada uno que entra sale una vez. Las creencias de los que salen son esa matriz por las
    de los que entran;
  - en una reaparición sin grupo, transición con opción de «jugador nuevo».
- **Restricciones:**
  - **exclusividad:** un jugador como mucho en un tramo a la vez; se normaliza por instante;
  - **plantilla:** como mucho 15 por equipo en el campo.
- **Inferencia:**
  - **suavizado** hacia delante y hacia atrás sobre el grafo de eventos, iterado con las restricciones (estilo
    propagación de creencias);
  - **MAP** con programación entera (CP-SAT o `milp`) para las etiquetas finales;
  - las marginales dan la fiabilidad.
- **Salida:** por caja, (equipo, dorsal) o un id anónimo, con su probabilidad. CVAT con `fiabilidad` sacada de la
  probabilidad.

**Comparación** (laboratorio + render):
- v3;
- v3 + grupos;
- reglas duras de hoy (`identidad_dorsal`, `hosp_dorsal_unir`);
- capa: solo hacia delante → con suavizado → + exclusividad → + plantilla.

**Oráculos para saber cuánto vale cada prueba:**
- dorsal perfecto donde es legible;
- salida de grupos perfecta;
- **posición en el campo** exacta y realista (técnica 22): decide la fase 3a;
- **correspondencia A↔B perfecta**: decide la fase 3b.

**Criterio para pasar:** más identidad con nombre correcta que las reglas duras, ECE < 0,05 y, en prueba1 y Gòtics (solo
color y re-ID), HOTA@0,5 e IDF1 sin bajar más de 0,01.

## Fase 2. Dorsal y apariencia por tramo con incertidumbre (CPU; GPU opcional, ~3 días)

0. **¿Cuánto separan la cabeza y la talla a los compañeros?** (½ día, antes de construir nada). Con los 1.601 recortes
   de 23 jugadores identificados por dorsal en Hospitalet:
   - AUC entre compañeros del mismo equipo con `clean`, con descriptores de la cabeza (color de pelo, casco, piel), con
     la talla relativa y con todo junto;
   - qué fracción de cabezas mide ≥ 15 px (en A la caja mediana es de ~110 px: la cabeza, ~15 px; una venda, ~3 px).
   - Esto separa dos explicaciones: que la información no esté en los píxeles o que nuestros modelos no la aprovechen.
     Si la cabeza separa, se sigue con la técnica 32.
1. **Recorte de la espalda guiado por la pose:** hombros y caderas con YOLO-pose, que ya usamos.
2. **Clasificador de legibilidad,** entrenado con las 1.200 etiquetas de Hospitalet y con los renders.
3. **Comparar lectores** en recortes de Hospitalet etiquetados y apartados por pista:
   - el nuestro afinado;
   - **PARSeq** (reconocedor de texto abierto, en CPU), afinado con renders y Hospitalet;
   - **un modelo de visión y lenguaje** (Qwen2.5-VL) sin entrenar, solo con los legibles. Sería ~0,3 $ de GPU para
     ~20.000 recortes.
4. **Salida:** probabilidades sobre 0–99 más «ilegible», que entran directamente en la fase 1.
5. **Contaminación:** probabilidad de que la lectura sea del vecino, según el solape y quién está delante.

## Fase 3a. Posición en el campo con la cámara A (CPU, ~5 días; solo si pasa el filtro 22)

- **Filtro (técnica 22),** en el laboratorio (alturas 5, 8 y 12 m) y en los 8 clips de render. Se sigue si la posición
  realista, a la altura de A, da ≥ +0,02 de IDF1, ≥ +3 puntos de tiempo con nombre correcto o −10 % de cambios de id.
  - Lo que ya sabemos del barrido de altura del laboratorio (`outputs/lab_v1/informe.md`): el tracker en metros solo
    supera al de la imagen desde 8 m (0,43 frente a 0,42; a 12 m, 0,47 frente a 0,43). Con detecciones y cámara
    perfectas pasa de 0,45 a 3 m a 0,67 a 12 m. La altura de A decide mucho.
- **3a.1 Calibrar A** (técnicas 13, 23, 14 y 24):
  1. Comprobar que A solo gira: residuo del modelo de giro puro con el fondo y paralaje entre la barandilla y los
     árboles. Si A cambió de sitio, una panorámica por cada sitio.
  2. Panorámica del fondo; cada frame se registra contra ella (giro y zoom).
  3. Líneas acumuladas en la panorámica; ajuste del modelo del campo con líneas, palos y banderines. Las medidas del
     campo quedan libres si no se conocen, como en prueba1.
  4. Si no cuadra, 6–10 clics por panorámica.
  5. Antes, en la simulación: cámara como A, líneas casi del color del césped (render del campo sin jugadores en CPU,
     ~300 frames). Medida: error en el suelo frente a la verdad.
- **3a.2 Validar sin GT** (técnica 25):
  - líneas apartadas del ajuste a < 3 px;
  - talla de jugadores aislados y de pie: mediana entre 1,75 y 1,90 m, con una pendiente frente a la distancia < 5 %
    (una inclinación o una altura mal estimadas se ven como talla que crece o decrece al fondo);
  - percentil 99 de la velocidad en tramos aislados < 10 m/s.
- **3a.3 Pies y covarianza** (técnicas 26–29), en el render (articulaciones 2D exactas) y en el laboratorio. Medida:
  error en metros por distancia y por contacto, y NEES. Pose de A en CPU (solo cajas en contacto, a 5 fps).
- **3a.4 Uso** (técnicas 30–31): la fase 1 con y sin posición.
  - prueba1 ya está calibrada (`calib_real`): se mide allí.
  - Gòtics se calibra con clics (técnica 24, sin mirar el GT) para tener un segundo partido real donde medir.
- **Límites esperados:**
  - En los contactos la posición no separa a los jugadores: todos están a ~2 m, y la posición relativa al grupo
    empeoró siempre (`grupos.py`).
  - Ayuda en huecos, salidas de plano y uniones largas equivocadas.
  - Los saltos imposibles solo detectan cambios de id lejanos, no los intercambios entre vecinos en un contacto.

## Fase 3b. Dos cámaras (CPU, ~4 días; solo si pasa el filtro de 3.0)

- **3.0 Premio:** con la correspondencia A↔B perfecta en la fase 1 (laboratorio con B opuesta en trípode, y render).
  - Se sigue si da ≥ +0,03 de IDF1 o ≥ +5 puntos de tiempo con nombre correcto.
  - La cámara A ya viene calibrada de la fase 3a.
- **3.2 Cámara B, filtro de Kalman extendido** con posición que cambia despacio, giro y zoom. Medidas:
  - giro del fondo;
  - puntos del suelo (en B sí los hay);
  - palos cuando se ven;
  - **los 17 puntos del cuerpo** de los jugadores de A proyectados, emparejados dentro de la puerta que da la
    covarianza (calibrar con las personas, como CasCalib);
  - **anclas a mano** donde la covarianza crece: el filtro dice cuándo.

  Suavizado RTS en diferido.
- **3.3 Ajuste en la simulación:** trayectoria de B «a mano» (gira siguiendo el balón, zoom ×4, camina) y ruido como
  el de Hospitalet. Medida: error en el suelo (m) frente al tiempo y fracción del tiempo con error < 1 m.
- **3.4 Hospitalet, tramo de 184 s:**
  - semillas a mano apartadas para medir el error;
  - acuerdo de equipo ≥ 0,9;
  - después, los 31 min de solape.
- **Salida:** P(tramo de A ↔ tramo de B) en cada instante, como prueba de la fase 1.

## Fase 4. Siluetas en los contactos (GPU, ~0,3 $, opcional)

- Propagar la máscara con SAM2 solo en los contactos (como McByte o SAM-Deep-EIoU), como pista de asociación dentro de
  v3, para que los tramos salgan más puros.
- Se decide en los 8 clips de render y se mide en prueba1 y Gòtics.
- Compite por el presupuesto con el modelo de visión y lenguaje de la fase 2: se elige con los oráculos.

## Fase 5. Preguntar solo lo dudoso (aprendizaje activo; técnica añadida)

- La capa sabe qué decisiones reducirían más la incertidumbre. Ejemplos:
  - «¿este que sale del ruck es el mismo que entró?» (parejas de recortes);
  - «¿qué dorsal es?» (los mejores recortes de un tramo).
- Se ordenan por **ganancia de información esperada** y se contestan las N primeras:
  - con subagentes (visión): pide tu permiso antes;
  - o tú en CVAT.
- Se mide en el laboratorio con un «oráculo que contesta»: cuánto sube la identidad por cada 100 preguntas.

## Fase 6. Bucle de mejora y entrega

1. **Re-ID con las identidades seguras** (P ≥ 0,95). Ahora hay más jugadores y positivos a través de contactos, que es
   lo que le faltó al re-ID por dorsal (23 identidades). Se vuelve a pasar la fase 1. Es un bucle tipo EM: se para
   cuando el acierto con lecturas ocultas deja de subir. Es lo único del plan que pide GPU de verdad: reentrenar y
   volver a embeber decenas de miles de recortes de Hospitalet en cada vuelta (en 4 vCPU serían horas por vuelta).
2. **Hospitalet completo:** CVAT v3 con identidad y probabilidad por caja. Conjunto de entrenamiento solo con
   identidades seguras.
3. Al final, tu etiquetado del examen da la medida independiente.

## Fase 7. Evaluar SportsSUSHI, Self-MVA y CrossMOT (al terminar el plan; GPU)

Se comparan con el resultado del plan, con las mismas medidas (HOTA@0,5, IDF1, cambios de id, identidades por
jugador). Solo se adopta un método si gana fuera del ruido: ≥ +0,02 de IDF1 o −10 % de cambios de id.

0. **Comprobar** que el código y los pesos están publicados y con qué licencia (uso interno). Si alguno no lo está,
   se reimplementa solo la idea o se descarta.
1. **SportsSUSHI** (una cámara). Se entrena con la simulación, que da gratis las identidades y las posiciones en
   metros.
   - Hacen falta secuencias más largas y densas que las de hoy: el lote de la tanda 4 va a 2 fps y solo hay 8 clips a
     30 fps. Render nuevo de unos 20–40 clips de 30–60 s a 10 fps.
   - Posición en el campo: la de la fase 3a (prueba1 ya está calibrada).
   - Se mide en prueba1 y Gòtics (solo medir), frente a la capa de la fase 1.
2. **Self-MVA** (dos cámaras, sin etiquetas). Se entrena con los ~31 min de Hospitalet en que graban A y B a la vez
   (sin el tramo del examen ni su margen) y con la simulación de dos cámaras.
   - Se mide el emparejamiento A↔B en la simulación (con GT).
   - En Hospitalet, sin GT: acuerdo de equipo y de dorsal, como en `hosp_dos_camaras.py`.
   - Se compara con lo mejor de la fase 3b.
3. **CrossMOT** (dos cámaras, supervisado). Se entrena con la simulación de dos cámaras: los 130 partidos de la
   tanda 4 y los clips nuevos del punto 1 con la cámara B.
   - Mismas medidas que Self-MVA.
   - Como sustituye al detector y al re-ID, también se mide dentro de cada vista en prueba1 y Gòtics.
4. **El examen de Hospitalet no sirve para elegir.** Si alguno gana en lo anterior, también se mide en el examen y se
   informa, sin tocar nada después.

Coste estimado (sin medir): 1–2 h de render y unas 5–8 h de entrenamiento en una 4090 de centro de datos (hay vídeo
privado de Hospitalet). Unos 3–6 $. Antes de alquilar se pide permiso con el precio por hora y las horas.

## Orden y coste

1. 0 → 1 (núcleo, con los oráculos 22 y 3.0).
2. Después, a la vez: 2 (empezando por la prueba 0 de la cabeza y la talla) y 3a si pasa el filtro 22.
3. 3b solo si 3.0 lo justifica (necesita la A calibrada de 3a).
4. 4 o el modelo de visión y lenguaje según presupuesto.
5. 5 y 6.
6. 7, con el plan terminado.

Unos 15–20 días de CPU en total. **GPU (fases 0–6):** una sola tanda de 2–3 h en una 4090 de centro de datos, a
0,45–0,6 $/h: unos 1–1,8 $.
- La tanda es para el bucle de la fase 6 (re-ID y embeddings).
- Dentro van lo opcional de las fases 2 y 4, si se elige: el modelo de visión y lenguaje o SAM2, ~0,3 $ cada uno.
- También la pose de A, si en CPU tarda demasiado.

La fase 7 va aparte (~3–6 $).

**Riesgos:**
- Que la mezcla en los grupos sea casi uniforme, porque el re-ID es flojo. Entonces la identidad solo «salta» los
  contactos con dorsal o con la otra cámara. Lo dirán los oráculos de la fase 1.
- Que el laboratorio (solo cajas) sea optimista. Por eso se comprueba en render y en prueba1/Gòtics.
- Que la calibración de B no se pueda seguir sin muchas anclas. La fase 3.3 lo dirá antes de tocar Hospitalet.
- Que A no se pueda calibrar (líneas invisibles, A no quieta). Los palos, el fondo y los clics lo cubren; 3a.1 lo dice
  en ~1 día.
- Que la posición solo ayude en huecos y no en contactos (es lo esperado). El oráculo 22 dice si eso basta.
- Que la cabeza y las vendas sean demasiado pequeñas en A (~15 px y ~3 px). La prueba 0 de la fase 2 lo dice en medio
  día.
