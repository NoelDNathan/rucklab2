# Plan: identidad probabilística, dorsales por tramo y dos cámaras (2026-12-10)

**Objetivo:** la mejor identidad posible en Hospitalet, con una fiabilidad por etiqueta, para entrenar modelos solo
con identidades seguras. Base: `docs/estado_arte_identidad.md`.

**Reglas:**
- Se decide en la simulación o sin etiquetas.
- prueba1 y Gòtics solo se miden, una vez por variante elegida.
- El tramo del examen de Hospitalet no entra en nada.
- GPU: quedan ~0,87 $. Se pregunta antes de alquilar.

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

**Fase 2: dorsal por tramo.** Se prueba en recortes etiquetados de Hospitalet, apartados por pista, y en los renders.

| # | Técnica | De dónde viene |
|---|---|---|
| 8 | **Recorte de la espalda guiado por la pose** (hombros y caderas) frente al recorte fijo de hoy | Receta de SoccerNet 2024–25 |
| 9 | **Filtro de legibilidad** antes de leer | Ídem |
| 10 | **Lectores:** el nuestro afinado (base), **PARSeq**, **modelo de visión y lenguaje** (Qwen2.5-VL sin entrenar, ~0,3 $ de GPU) | SoccerNet 2024–25 |
| 11 | **Agregación por tramo:** voto por mayoría (SoccerNet) frente a producto de probabilidades frente a lector con **incertidumbre de Dirichlet** | Lector con incertidumbre de 2025 |
| 12 | **Modelo de contaminación:** probabilidad de leer al vecino según el solape | Nuestro (problema medido) |

**Fase 3: dos cámaras** (solo si el oráculo A↔B da ≥ +0,03 de IDF1). Se ajusta en el laboratorio, con una B que gira,
hace zoom y camina; después, el tramo de 184 s de Hospitalet.

| # | Técnica | De dónde viene |
|---|---|---|
| — | **Base:** homografía libre encadenada (§8 de `hospitalet_autoetiquetas.md`) | Nuestro |
| 13 | **A con modelo de trípode** + panorámica del fondo + suavizado de Kalman | BroadTrack 2025 |
| 14 | **A con calibración absoluta por puntos y líneas** del modelo del campo en fotogramas clave | PnLCalib |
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

**Lo que no se prueba, y por qué:**
- **IMKF, permutaciones con Fourier y filtros con etiquetas (GLMB):** están pensados para seguir posiciones en tiempo
  real. Nosotros ya tenemos las posiciones y trabajamos en diferido; la matriz de creencias con suavizado es su
  equivalente práctico. Fourier solo se usaría si la versión simple se queda corta en montones grandes.
- **SportsSUSHI** (una sola cámara): red de grafos que une tramos con apariencia, dorsal, equipo y **posición en el
  campo**. Se entrena con partidos etiquetados (identidades y posiciones en metros). Con la simulación se podría, pero
  necesita posiciones fiables en el campo y en Hospitalet aún no hay ninguna cámara calibrada con el campo. Se toma la
  idea: la posición en el campo entra como una prueba más de la fase 1 cuando A esté calibrada (técnicas 13–14).
- **Self-MVA** (varias cámaras, autosupervisado, sin etiquetas): aprende a emparejar personas entre vistas por
  apariencia y coherencia geométrica. Con 15 camisetas iguales por equipo, la apariencia no separa a los compañeros
  (justo nuestro fallo), y solo hay ~31 min con las dos cámaras a la vez. Solo si el oráculo A↔B lo justifica, y
  entonces compite con las técnicas 13–18.
- **CrossMOT** (varias cámaras, supervisado): detector y embeddings dentro de cada vista y entre vistas, entrenados con
  vídeo etiquetado de tres cámaras (DIVOTrack). Habría que generar ese conjunto con la simulación de dos cámaras y
  cambiar el detector y el re-ID que ya funcionan por una red nueva entera. Mismo filtro del oráculo.

## Bancos de prueba

| banco | qué tiene | para qué |
|---|---|---|
| **Laboratorio** (`outputs/lab_v1/seqs`, 31 secuencias de 2 min) | Posiciones reales del simulador, detecciones con ruido, cámara exacta y 7 posiciones de la cámara B (entre ellas «opuesta, trípode», como el Nothing) | Identidad a largo plazo, dos cámaras, barridos rápidos (sin renderizar) |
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
  - **segunda cámara:** en la fase 3.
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
- **correspondencia A↔B perfecta**: decide la fase 3.

**Criterio para pasar:** más identidad con nombre correcta que las reglas duras, ECE < 0,05 y, en prueba1 y Gòtics (solo
color y re-ID), HOTA@0,5 e IDF1 sin bajar más de 0,01.

## Fase 2. Dorsal por tramo con incertidumbre (CPU; GPU opcional, ~2 días)

1. **Recorte de la espalda guiado por la pose:** hombros y caderas con YOLO-pose, que ya usamos.
2. **Clasificador de legibilidad,** entrenado con las 1.200 etiquetas de Hospitalet y con los renders.
3. **Comparar lectores** en recortes de Hospitalet etiquetados y apartados por pista:
   - el nuestro afinado;
   - **PARSeq** (reconocedor de texto abierto, en CPU), afinado con renders y Hospitalet;
   - **un modelo de visión y lenguaje** (Qwen2.5-VL) sin entrenar, solo con los legibles. Sería ~0,3 $ de GPU para
     ~20.000 recortes.
4. **Salida:** probabilidades sobre 0–99 más «ilegible», que entran directamente en la fase 1.
5. **Contaminación:** probabilidad de que la lectura sea del vecino, según el solape y quién está delante.

## Fase 3. Dos cámaras (CPU, ~4–5 días; solo si pasa el filtro de 3.0)

- **3.0 Premio:** con la correspondencia A↔B perfecta en la fase 1 (laboratorio con B opuesta en trípode, y render).
  - Se sigue si da ≥ +0,03 de IDF1 o ≥ +5 puntos de tiempo con nombre correcto.
- **3.1 Cámara A, modelo de trípode** (como BroadTrack):
  - posición fija; por frame, giro, inclinación, alabeo y focal;
  - panorámica del fondo con fotogramas clave;
  - 6–10 referencias fijas marcadas una vez (palos, banderines, esquinas, focos);
  - suavizado de Kalman (RTS).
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
   cuando el acierto con lecturas ocultas deja de subir.
2. **Hospitalet completo:** CVAT v3 con identidad y probabilidad por caja. Conjunto de entrenamiento solo con
   identidades seguras.
3. Al final, tu etiquetado del examen da la medida independiente.

## Orden y coste

1. 0 → 1 (núcleo).
2. Después, 2 y 3.0 a la vez.
3. 3 solo si 3.0 lo justifica.
4. 4 o el modelo de visión y lenguaje según presupuesto.
5. 5 y 6.

Unos 10–14 días de CPU en total. GPU: como mucho una de las dos opciones de ~0,3 $.

**Riesgos:**
- Que la mezcla en los grupos sea casi uniforme, porque el re-ID es flojo. Entonces la identidad solo «salta» los
  contactos con dorsal o con la otra cámara. Lo dirán los oráculos de la fase 1.
- Que el laboratorio (solo cajas) sea optimista. Por eso se comprueba en render y en prueba1/Gòtics.
- Que la calibración de B no se pueda seguir sin muchas anclas. La fase 3.3 lo dirá antes de tocar Hospitalet.
