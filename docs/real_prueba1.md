# El sistema en vídeo real: `prueba1-80s` (2026-12-02)

Clip real del usuario, etiquetado a mano en CVAT. Está en R2: `cvat/prueba1-80s/`.

- 30 s, 300 frames a 10 fps, 1280×720.
- 31 identidades (jugadores + árbitro), unas 26 personas por frame.

`python -m tracking_lab.eval_real` mide cada componente con el mismo protocolo que en un clip sintético MPFB
submuestreado a 10 fps (`partido_s0_f840`). Resultados: `docs/tracking/real_prueba1.json`.

## 1. Detector

| | real MPFB | real maniquíes | real COCO | sintético MPFB |
|---|---|---|---|---|
| recuperación de jugadores | 0,83 | 0,85 | 0,75 | 0,92 |
| — solos | 0,90 | 0,92 | 0,91 | 0,99 |
| — agrupados | 0,76 | 0,79 | 0,61 | 0,88 |
| precisión aprox.* | 0,64 | 0,54 | 0,78 | 0,96 |
| detecciones por frame (personas etiquetadas) | 33,5 (25,9) | 40,8 | 25,2 | 26,1 (27,2) |

\* En el real, las personas de fuera del campo (público, banquillo) no están etiquetadas: cuentan como falsos
positivos. Hace falta una máscara del campo (calibración) para separarlas.

**Tamaño de los jugadores: la diferencia más grande con la simulación.**

| altura de caja | < 40 px | 40–60 | 60–90 | ≥ 90 |
|---|---|---|---|---|
| real: fracción de jugadores | **20 %** | **43 %** | 36 % | 1 % |
| real: recuperación (MPFB) | 0,54 | 0,88 | 0,93 | 0,94 |
| sintético: fracción de jugadores | 2 % | 7 % | 17 % | **74 %** |

En el vídeo real los jugadores salen mucho más pequeños: la cámara está más lejos o más abierta. Los
pequeños (< 40 px) son un 20 % y el detector solo encuentra la mitad.

## 2. Equipo (color, sin entrenar)

| | real | sintético |
|---|---|---|
| detecciones «desconocido» | 25 % | 27 % |
| pureza por jugador (mismo equipo en todo el clip) | **0,94** | 0,71 |
| jugadores con pureza < 0,9 | 5 de 30 | 27 de 30 |
| reparto de jugadores | 15 / 15 | 14 / 16 |

En el real funciona **mejor** que en la simulación. Las equipaciones reales contrastan más que las del render
de este clip.

## 3. Re-ID (rank-1, recortes limpios de las cajas verdaderas)

| | real: todos | real: entre compañeros | sintético: todos | sintético: entre compañeros |
|---|---|---|---|---|
| histogramas de color | **0,62** | **0,63** | 0,78 | 0,79 |
| re-ID MPFB | 0,17 | 0,24 | **0,85** | **0,91** |
| re-ID MPFB centrado | 0,18 | 0,25 | 0,85 | 0,91 |

**El re-ID entrenado con el render no sirve en el vídeo real.** Pasa de 0,91 a 0,24, y queda por debajo
de unos simples histogramas de color. Se ha aprendido detalles del render que no existen en el vídeo real:
cuerpos MPFB, texturas y luz de Blender. Es la mayor brecha entre simulación y realidad.

## 4. Tracking en el plano de la imagen

ByteTrack con compensación de cámara por flujo óptico, el mismo tracker en ambos casos. El tracker en metros
(PitchTracker) necesita calibrar la cámara del clip real: pendiente.

| | HOTA | IDF1 | ids/jugador | cambios de id/jugador |
|---|---|---|---|---|
| real, detector MPFB | 0,358 | 0,443 | 2,87 | 9,8 |
| real, detector COCO | 0,398 | 0,453 | 2,32 | 6,2 |
| real, COCO + re-ID + equipo | **0,410** | **0,473** | 2,77 | 7,8 |
| sintético, MPFB | 0,425 | 0,435 | 2,60 | 10,7 |
| sintético, MPFB + re-ID | 0,454 | 0,469 | 2,43 | 9,9 |

- En el real gana el detector COCO: tiene menos detecciones fuera del campo.
- El re-ID no ayuda en el real, como era de esperar con un rank-1 de 0,24.
- La puerta por equipo ayuda algo en el real, al contrario que en el render: el equipo es más fiable.
- ByteTrack en imagen a 10 fps es mucho peor que el tracker en metros a 30 fps del render (HOTA 0,78). Estos
  números sirven para comparar simulación y realidad, no como resultado final.

## Conclusiones

1. **La simulación engaña en tres cosas:**
   - el **tamaño de los jugadores**: la cámara del render está demasiado cerca;
   - la **apariencia**: el re-ID no se transfiere;
   - la gente **fuera del campo**: en el render no hay público ni banquillo.
2. **Lo que sí se transfiere:** el detector, con algo menos de recuperación, sobre todo en pequeños y
   agrupados, y el clasificador de equipo por color.
3. **Siguientes pasos, por orden:**
   1. **Render con la cámara como en el vídeo real**: más lejos y más abierta, con jugadores de 30 a 80 px.
      Más **público, banquillo y staff** junto al campo, como negativos.
   2. **Re-ID que se transfiera**:
      - mucha más variedad de apariencia en el render (equipaciones, luz, desenfoque, compresión);
      - o un modelo preentrenado general (DINOv2 o similar, ya probado en octubre según el bucket);
      - o afinar con recortes reales sin etiquetas (pseudoetiquetas de tramos seguros).
   3. **Calibrar la cámara del clip real** con las líneas del campo:
      - permite usar el tracker en metros;
      - permite descartar las detecciones fuera del campo.

## Quitar a la gente de fuera del campo sin calibrar (`tracking_lab/campo.py`)

Pruebas sin entrenar, con umbrales fijados a priori. El etiquetado solo se usa para medir.

Filtros:
- **Césped:** pies sobre la mancha verde mayor.
- **Líneas límite:** rectas blancas largas con todas las demás líneas a un lado.

Tracker: ByteTrack + CMC + puerta por equipo.

| detector | filtro | recuperación | precisión aprox. | HOTA | IDF1 |
|---|---|---|---|---|---|
| COCO | ninguno | 0,75 | 0,78 | 0,405 | 0,463 |
| COCO | césped | 0,68 | 0,83 | 0,404 | 0,484 |
| COCO | césped + líneas límite | 0,36 | 0,99 | 0,239 | 0,310 |
| MPFB | ninguno | 0,83 | 0,64 | 0,349 | 0,417 |
| MPFB | césped | 0,74 | 0,72 | 0,346 | 0,453 |

**El filtro de césped** quita público y gente tras la valla, pero también a jugadores con los pies en
sombra o sobre una línea. El HOTA queda igual y el IDF1 sube 0,02.

**Las líneas límite** encuentran bien la banda. Pero las líneas lejanas apenas se ven, así que una línea del
medio del campo parece «la última» y se descarta a los jugadores del fondo.

No se ha seguido afinando a ojo sobre este clip para no sobreajustar.

**Conclusión:** para saber qué es campo hace falta **calibrar la cámara con el modelo del campo** (dimensiones
conocidas), no reglas sobre la imagen.

## Mejoras sin datos reales (noche del 2026-12-02 al 03)

Regla: **nada se entrena ni se ajusta con el clip real**. Cada decisión se toma a priori o en la
simulación; el clip real solo mide.

### Re-ID con modelos generales (`tracking_lab/reid_general.py`)

| rank-1 (todos) | sintético | real |
|---|---|---|
| histogramas de color (actual) | **0,79** | **0,62** |
| DINOv2-S | 0,59 | 0,43 |
| DINOv2-B | 0,58 | 0,40 |
| CLIP ViT-B/16 | 0,61 | 0,41 |
| DINOv2-S + color | 0,66 | 0,53 |
| re-ID MPFB (entrenado con el render) | **0,85** | 0,17 |

Los modelos generales no superan a los histogramas, ni en la simulación ni en el real. Así que el re-ID
transferible hoy son los histogramas. Con ellos, en el tracker de imagen, el umbral de apariencia se fijó en
la simulación (0,2) y aporta +0,01–0,02 de HOTA.

### Tracking

| paso (detector COCO, puerta por equipo) | HOTA | IDF1 | ids/jugador |
|---|---|---|---|
| ByteTrack a 10 fps (punto de partida) | 0,405 | 0,463 | 2,74 |
| + quitar pistas «sin equipo» (banquillo, staff; umbral a priori 60 %) | 0,416 | 0,490 | 2,23 |
| **trackear con el vídeo original a 30 fps** (medido en los frames etiquetados) | 0,445 | 0,504 | 2,97 |
| + unión de pistas en imagen estabilizada (`stitch_img.py`) | 0,443 | **0,507** | **1,87** |

La unión de pistas se validó antes en los 6 clips sintéticos:
- HOTA de 0,588 a 0,600;
- IDF1 de 0,573 a 0,602;
- ids/jugador de 3,4 a 2,1.

En el real reduce mucho los trozos (2,97 → 1,87 ids/jugador), pero no los cambios dentro de los grupos.

### ¿Merece la pena calibrar la cámara?

Comparación en la simulación a 30 fps, con las mismas detecciones:
- tracker en metros: HOTA 0,664 y 1,07 ids/jugador;
- ByteTrack en imagen: HOTA 0,588 y 3,4 ids/jugador.

**Sí:** sobre todo evita partir identidades.

Problema en el vídeo real: el campo es de césped artificial **multideporte**, con líneas de rugby blancas,
líneas azules de fútbol, porterías de fútbol detrás de los palos y unas marcas en «X». Antes de calibrar
hay que confirmar con el usuario qué líneas son de rugby y las medidas del campo.

### Detectores combinados (COCO + MPFB, NMS a IoU 0,6, a priori)

| | recuperación | agrupados | precisión aprox. | HOTA (completo) | IDF1 |
|---|---|---|---|---|---|
| COCO | 0,75 | 0,61 | 0,78 | 0,443 | 0,507 |
| combinado | **0,86** | **0,80** | 0,58 | 0,353 | 0,418 |

Encuentra muchos más jugadores, sobre todo agrupados, pero los falsos positivos (gente de fuera del campo y
duplicados) hunden el tracking.

Conclusión: **el cuello de botella en real es la precisión**, es decir, saber qué es campo. Con una máscara
del campo fiable (calibración) se podría usar el detector de más recuperación. Es otra razón para calibrar.

## Filtro con la línea de banda de octubre (2026-12-03)

Se usa la recta de banda por frame que generó la sesión de octubre (`tracking/2026-10-21/prueba1-corte-equipos/lines.json`
en R2; frame del vídeo original = 2400 + frame a 30 fps). Se quitan las detecciones cuyos pies quedan más de media altura
de caja por fuera de la banda (margen fijado a priori; el lado del campo es el de la mayoría de detecciones). Después,
el mismo sistema: 30 fps, puerta por equipo, unión de pistas y sin pistas sin equipo. El GT solo mide.

| Detector | Detecciones | HOTA | DetA | AssA | IDF1 | ids/jugador |
|---|---|---|---|---|---|---|
| COCO sin filtro (referencia) | 28.325 | 0,443 | — | — | 0,507 | 1,87 |
| **COCO + banda** | 22.521 | **0,470** | 0,557 | 0,398 | **0,553** | **1,71** |
| MPFB + banda | 40.375 | 0,365 | 0,525 | 0,256 | 0,465 | 2,35 |
| COCO+MPFB + banda | 44.705 | 0,369 | 0,545 | 0,252 | 0,442 | 2,65 |

## Lo aprovechable del proyecto rucklab (octubre, rama `feat/track-video`)

Medido con el mismo evaluador: las pistas finales de octubre dan HOTA 0,468 / IDF1 0,505 (raw 0,444 / 0,454). Sus
mejores cifras publicadas usan umbrales elegidos con este mismo etiquetado; aquí no se copian.

- **RF-DETR-M 960** (Apache 2.0), `tracking_lab/det_rfdetr.py`: 0,85 s/frame en CPU. Sus confianzas son mucho más
  bajas que las de YOLO; se igualan por cuantiles a las de COCO (sin etiquetas) para usar los mismos umbrales.
- **Re-ID `clean`** (DINOv2-small contrastivo, sin etiquetas ni el tramo de evaluación), `tracking_lab/reid_rucklab.py`:
  rank-1 0,73 (entre compañeros 0,73) frente a 0,62 / 0,64 de los histogramas.

| 30 fps + banda + equipo + unión | HOTA | DetA | AssA | IDF1 | ids/jugador |
|---|---|---|---|---|---|
| COCO, unión con histogramas | 0,470 | 0,557 | 0,398 | **0,553** | 1,71 |
| COCO, unión con re-ID rucklab | 0,470 | 0,561 | 0,395 | **0,553** | **1,61** |
| **RF-DETR, unión con histogramas** | **0,497** | 0,645 | 0,389 | 0,518 | 2,03 |
| RF-DETR, unión con re-ID rucklab | 0,489 | 0,646 | 0,376 | 0,516 | 1,74 |

RF-DETR detecta mejor (DetA +0,09) pero asocia algo peor; el mejor re-ID casi no cambia la unión (pocas uniones).
`python -m tracking_lab.eval_real_octubre`.

## Calibración por las líneas blancas y tracking en metros (2026-12-03)

- `tracking_lab/banda.py`: la banda de octubre portada (cualquier vídeo). En este clip coincide con la de octubre
  (diferencia mediana 1,9 px en los 185 frames comunes) y además la da en más frames (30 fps).
- `tracking_lab/calib_real.py`: arranque a mano en el frame 0 (qué trazo es qué línea; las medidas del campo salen del
  ajuste: ~90 × 62,6 m, cruces en la línea de 10 m; cámara en el medio campo, 4,0 m tras la banda, 4,3 m de altura).
  Por frame: segmentos blancos asociados a las líneas del modelo con la predicción del movimiento de cámara y ajuste de
  la homografía. Error mediano 1,3 px por frame; las líneas cuadran a ojo en todo el clip.
- `tracking_lab/eval_real_metric.py`, PitchTracker con la configuración de la simulación:

| 30 fps + banda, en metros | HOTA | DetA | AssA | IDF1 | ids/jugador |
|---|---|---|---|---|---|
| RF-DETR, sin apariencia | 0,384 | 0,634 | 0,237 | 0,416 | 1,42 |
| RF-DETR, histogramas | 0,398 | 0,642 | 0,252 | 0,425 | 1,32 |
| RF-DETR, re-ID rucklab | 0,402 | 0,643 | 0,255 | 0,428 | 1,52 |
| COCO, sin apariencia | 0,372 | 0,588 | 0,237 | 0,406 | 1,03 |
| COCO, histogramas | 0,399 | 0,577 | 0,278 | 0,458 | 1,00 |

Peor que en el plano de la imagen (0,497). Pureza media por identidad 0,57. Causa: cámara baja (4,3 m); al fondo 1 px
vertical = 0,55 m (cerca 0,02 m). El temblor del pie es pequeño (σ 0,2 % de la altura de caja, medido sin etiquetas);
lo que falla es el sesgo de las cajas parciales en los montones (pie demasiado alto ⇒ metros de error al fondo).

## Re-ID dentro del tracker (2026-12-03)

`tracking_lab/eval_real_reidtrack.py`. ByteTrack con apariencia al estilo BoT-SORT (re-ID `clean` de rucklab). Umbral
sin etiquetas: parejas «misma persona» = misma caja en frames seguidos sin nadie cerca; «distintas» = cajas que se tocan
en el mismo frame; se toma el punto de igual error (EER 1 %). Veto = percentil 95 de las «misma».

| 30 fps + banda + equipo + unión | HOTA | DetA | AssA | IDF1 | ids/jugador |
|---|---|---|---|---|---|
| RF-DETR, sin apariencia | 0,497 | 0,645 | 0,389 | 0,518 | 2,03 |
| **RF-DETR, apariencia (umbral EER 0,096)** | **0,524** | 0,645 | **0,431** | 0,537 | 2,19 |
| RF-DETR, apariencia + veto | 0,376 | 0,552 | 0,260 | 0,415 | 1,68 |
| COCO, sin apariencia | 0,470 | 0,557 | 0,398 | **0,553** | 1,71 |
| COCO, apariencia (umbral EER 0,110) | 0,461 | 0,548 | 0,389 | 0,540 | 1,52 |
| COCO, apariencia + veto | 0,352 | 0,482 | 0,259 | 0,409 | 1,39 |

El veto es demasiado estricto (las parejas «misma» de frames seguidos se parecen mucho más que tras un contacto) y
rompe pistas. Ojo: un solo clip; diferencias de ±1 punto son ruido.

## Mejoras 1, 2 y 5 y oráculos (2026-12-03)

Sobre el mejor sistema (RF-DETR 30 fps + banda + equipo + re-ID en el tracker + unión): HOTA 0,524 / IDF1 0,537.

| Mejora | HOTA | DetA | AssA | IDF1 |
|---|---|---|---|---|
| 1. rellenar huecos ≤ 1 s (`rellenar.py`; en simulación +0,003) | 0,522 | 0,637 | 0,434 | 0,533 |
| 2. detección por trozos 2×2 (recall 0,879 → 0,924, pequeños 0,674 → 0,815, precisión 0,645 → 0,593) | 0,495 | 0,642 | 0,385 | 0,541 |
| 5. cajas en grupo completadas con pose (YOLO11m-pose sobre recortes; 12,8 % alargadas), imagen | 0,517 | 0,648 | 0,418 | 0,543 |
| 5. ídem, tracking en metros (antes 0,402) | 0,413 | 0,634 | 0,273 | 0,450 |

Oráculos (`oraculo_real.py`; el etiquetado como entrada solo para medir techos):

| | HOTA | DetA | AssA | IDF1 |
|---|---|---|---|---|
| sistema actual | 0,524 | 0,645 | 0,431 | 0,537 |
| nuestras detecciones + equipo perfecto | 0,542 | 0,665 | 0,448 | 0,595 |
| nuestras detecciones + asociación perfecta | 0,787 | 0,771 | 0,804 | 0,958 |
| detecciones perfectas + sistema actual (equipo por color) | 0,455 | 0,602 | 0,343 | 0,423 |
| detecciones perfectas + equipo perfecto | **0,837** | 0,955 | 0,734 | 0,812 |

Lectura: con cajas perfectas el tracker asocia mucho mejor (AssA 0,73 frente a 0,45): las cajas limpias en los montones
(sin duplicadas ni falsas, enteras) son la clave. Pero el clasificador de equipos por color falla con esas cajas
(recortes de jugadores tapados) y la regla «sin pistas sin equipo» tira pistas buenas: con detecciones perfectas y el
equipo por color se queda en 0,455. El equipo tiene que decidirse por pista y no tirar pistas por recortes mezclados.

## Equipo por pista (2026-12-03)

El clasificador de color falla en los montones (recortes mezclados) y rechaza a jugadores reales. Con cajas perfectas:
tracker + unión 0,688; + quitar pistas sin equipo 0,562 (DetA 0,98 → 0,70); sin la puerta por equipo en el tracker
0,766. Con RF-DETR (equipo solo de cajas aisladas, `equipo_pista.py`):

| RF-DETR + re-ID en tracker + unión | HOTA | DetA | AssA | IDF1 | ids/jugador |
|---|---|---|---|---|---|
| antes (puerta + quitar sin equipo, equipo por caja) | 0,524 | 0,645 | 0,431 | 0,537 | 2,19 |
| puerta + quitar (cajas aisladas) | 0,515 | 0,616 | 0,436 | 0,551 | 1,61 |
| puerta, sin quitar | 0,523 | 0,660 | 0,418 | 0,552 | 1,81 |
| **sin puerta, sin quitar** (`best_pipeline_v3`) | **0,532** | 0,660 | 0,433 | **0,583** | 1,77 |
| sin puerta, quitar (cajas aisladas) | 0,523 | 0,612 | 0,452 | 0,576 | 1,61 |

Coincide con el oráculo: se adopta el sistema más simple (el equipo solo para no unir pistas de equipos distintos).

## RF-DETR afinado con la simulación estilo Veo (tanda 3, 2026-12-03)

Tanda en GPU (RTX 4090 en Alemania, 0,466 $/h, `run_tanda3.sh`): 53 secuencias de 30 s a 2 fps, 1280×720, personas
MPFB, cámara tipo Veo (medio campo, 3,5–6 m de alto), en 21 min con 7 procesos (con 8, uno se quedó sin memoria de
GPU). RF-DETR-M a 960 px, 15 épocas desde COCO sobre 2.820 imágenes (47 secuencias), unos 20 min. Validación
sintética (6 secuencias apartadas): mAP50 0,98, F1 0,96 con umbral 0,45. **Gasto: 0,54 $** (unas 1 h 10 min).
Pesos y conjunto COCO en R2 `rucklab2/tanda3/`.

Clip real, mismo sistema (`best_pipeline_v3`), `eval_veo.py`:

| Detector | recall (banda) | en montones | precisión≈ | cajas/frame | HOTA | DetA | AssA | IDF1 |
|---|---|---|---|---|---|---|---|---|
| RF-DETR COCO (actual) | 0,877 | 0,813 | **0,817** | 28 | **0,532** | 0,660 | 0,433 | **0,583** |
| afinado, confianzas por cuantiles | **0,918** | **0,894** | 0,525 | 45 | 0,365 | 0,443 | 0,306 | 0,402 |
| afinado, confianzas alineadas con la simulación | 0,895 | 0,858 | 0,757 | 30 | 0,454 | 0,554 | 0,377 | 0,523 |

«Alineadas»: el umbral de mejor F1 en la validación sintética del afinado (0,45) se lleva al del de COCO (0,20) y
luego a la escala YOLO con la misma función de cuantiles que el de COCO; nada se ajusta con el real.

El afinado encuentra más jugadores, sobre todo en los montones, pero sus falsos positivos suben (2.180 frente a 1.536
con confianza ≥ 0,3 en los frames etiquetados) y **el 74 % están encima de un jugador** (más de la mitad de la caja
dentro de una persona etiquetada): cajas parciales o partidas, no espectadores. Hipótesis: las etiquetas del render
son la parte *visible* de cada persona (en un ruck, a veces solo el torso) y el GT real se dibujó con el cuerpo
entero; el modelo aprende a dar cajas recortadas y el tracker las trata como jugadores distintos. Siguiente prueba:
entrenar con las cajas *amodales* (`boxes.npz` ya las guarda) y quitar las de visibilidad muy baja. Por ahora se queda
el RF-DETR de COCO.

**Corrección (usuario):** el GT real sí está hecho con la parte visible, pero **no etiqueta a quien no se ve claro**. El
render etiquetaba a todo jugador con ≥ 10 % visible (`LabelSchema.min_vis`): el 8 % de sus cajas tienen < 40 % visible,
casi todas en montones. Segunda tanda (2026-12-04, misma máquina, **0,44 $**: 60 secuencias en 25 min con 7 procesos,
entrenamiento 22 min) con `train_rfdetr --min-vis 0.5` fijado a priori («se ve al menos medio cuerpo»): validación
sintética mAP50 0,987, F1 0,964 con umbral 0,50. En R2 `rucklab2/tanda3b/` (con `tanda3_renders_meta.tgz` para
reetiquetar sin renderizar).

| Detector (confianzas alineadas con la simulación) | recall (banda) | en montones | precisión≈ | cajas/frame | HOTA | DetA | AssA | IDF1 | ids/j |
|---|---|---|---|---|---|---|---|---|---|
| RF-DETR COCO (actual) | **0,877** | **0,813** | 0,817 | 28 | **0,532** | **0,660** | **0,433** | **0,583** | 1,77 |
| afinado, min_vis 0,1 | 0,895 | 0,858 | 0,757 | 30 | 0,454 | 0,554 | 0,377 | 0,523 | 2,48 |
| afinado, min_vis 0,5 | 0,810 | 0,709 | **0,925** | 22 | 0,484 | 0,613 | 0,386 | 0,567 | **1,58** |

La hipótesis se confirma en la dirección esperada: la precisión pasa de 0,76 a 0,93 (la mejor de todos los
detectores) y bajan los cambios de identidad, pero se pierden jugadores en los montones (recall 0,71). Ninguno de los
dos afinados supera al de COCO. Elegir ahora un `min_vis` intermedio mirando estos números sería ajustar con el GT
real: hace falta un criterio sin etiquetas reales.

## Realismo del escenario: estilo `veo2` (2026-12-04, sin GPU)

El render estilo Veo se parecía al real en la geometría, pero no en el aspecto (`docs/img/veo_vs_real.jpg`): luz plana,
fondo de cajas y árboles de juguete, césped claro con solo líneas de rugby, equipaciones pálidas, banda vacía. Nuevo
`--estilo veo2` (`rucksim/blender/entorno.py`, `hdri.py`):

- **luz y fondo de 20 HDRI reales** de Poly Haven (CC0, 4k, ~500 MB, con MD5 en `data/hdri.json`): 8 atardeceres,
  8 de sol y 4 nublados, en parques, estadios y campos; giro aleatorio. Sustituyen al cielo procedural, al sol y a los
  edificios y árboles de primitivas;
- **césped artificial** verde oliva oscuro con grano; suelo distinto (hierba, tierra o asfalto) tras la valla y solo
  unos metros (más allá se ve el suelo del HDRI);
- **líneas de otros deportes** (fútbol 11 y a veces dos de fútbol 7 de través) en azul, naranja, amarillo…;
- **valla alta** con red casi transparente en los fondos y la banda lejana (en la de la cámara solo barandilla baja:
  una red delante taparía a todos en el índice de objetos), **torres de focos**, **porterías de fútbol**;
- **gente en la banda** (3–14 personas MPFB de pie: suplentes con la equipación, chándales y chaquetas), en la banda
  de la cámara a 12–40 m de ella, en la lejana o tras un fondo. Sin etiqueta y con `pass_index` 0 (sí tapan);
- **equipaciones de club**: 45 % de colores oscuros y más aros y rayas;
- **cámara** como la del clip calibrado (sin etiquetas: f ≈ 877 px → 72°, ~10° hacia abajo): `hfov` 50–85°, encuadre
  más abierto y 3–8° más inclinada (`OperatorConfig.tilt_bias_deg`).

Muestra (`docs/img/veo2_muestra.jpg`): dos jugadas, tres momentos cada una. Coste en CPU: 13 s/frame a 1280×720 con
16 muestras (igual que antes); la construcción de la escena tarda unos segundos más por la gente de la banda.
**Segunda pasada (césped y personas):**

- **personas** (`rucksim/blender/aspecto.py`), con el paquete oficial de MakeHuman (CC0,
  `makehuman_system_assets_cc0.zip`, en `outputs/assets/makehuman/`):
  - pelo de verdad (7 mallas: cortos, afro y algún largo), ajustado al cuerpo por MPFB y colgado del esqueleto, con
    tinte de color y transparencia; un 12 % rapados;
  - piel con textura por tono (joven y mediana edad; africana, asiática y caucásica) y poros;
  - tejido con arrugas de ruido y brillo de tela en camiseta, pantalón y medias.

  El pelo forma parte del jugador (mismo `pass_index`): entra en su caja. El cuerpo tarda ~45 s más por secuencia
  en construirse; el frame, lo mismo (14–16 s en CPU a 1280×720).
- **césped**: más oscuro y menos saturado, manchas a tres escalas, franjas suaves del rodillo (la mitad de las veces),
  zonas gastadas, poco brillo de fibra a contraluz y relieve fino.

Muestra: `docs/img/veo2_muestra2.jpg` (tres jugadas y, abajo a la derecha, el vídeo real).
Pendiente: renderizar el lote en GPU y reentrenar RF-DETR para medir en el clip real.

### Personas v5: ropa suelta, accesorios y silueta de jugador (2026-12-04, CPU)

Solo con `--estilo veo2` (`detalle`), en `rucksim/blender/aspecto.py` y `humans.py`:
- **Ropa como prenda aparte**: camiseta y pantalón son copias de la malla separadas de la piel, con más holgura cuanto
  más abajo, arrugas (desplazamiento con ruido) y grosor (*solidify*). El pantalón llega al 35 % del muslo y tiene poco
  vuelo: con más vuelo, o más largo, parecía una falda.
- **Estilo por jugador**: manga larga (15 %), medias bajadas (20 %), cinta en el muslo y casco de melé (más en
  delanteros), holgura de la ropa y barro y manchas de hierba en la equipación.
- **Cuerpos más variados** (pilieres con tripa, alas delgados) y **silueta de rugby** con objetivos de MPFB: hombros
  anchos, dorsales, deltoides, brazos y muslos musculosos, cadera estrecha y cuello grueso en los delanteros. Se cargan
  antes del pelo para que este se ajuste a la forma final.

Antes (arriba) y después (abajo): `docs/img/personas_antes_despues.jpg`. Los cuerpos ya no parecen maniquíes delgados.
Siguen pendientes las animaciones (contactos, pies que no patinan, balón en la mano).

### Color y luz medidos frente a vídeos reales (2026-12-05, CPU)

Puestos al lado, el fotograma real de la Veo y el render se distinguían sobre todo por el color y la luz de toda la
imagen, no por las personas (a esa distancia la cabeza mide unos 5 px). Para no ir a ojo, `scripts/realismo_color.py`
mide en Lab el césped (verde de la mitad de abajo, fuera de las cajas), el contraste y los jugadores, **sin etiquetas**:
en el real, las cajas son las de un detector COCO. Se compara con tres vídeos reales, no con uno (para no copiar la
luz de un solo partido): el clip de la Veo (`prueba1-80s`, atardecer), Sant Boi (móvil, mediodía, artificial) y
Daventry (hierba natural).

| | Veo | Sant Boi | Daventry | render antes | render ahora |
|---|---|---|---|---|---|
| césped L (brillo) | 24 | 51 | 55 | 40 | 26 |
| césped b (amarillo +, azul −) | +22 | +16 | +24 | **+12** | +23,5 |
| césped croma | 25 | 21 | 29 | 19 | 27 |
| césped textura (desv. de L en 9 px) | 0,8 | 6,4 | 2,1 | 0,6 | 1,9 |
| imagen L 5 / 50 / 95 % | 13 / 28 / 75 | 23 / 52 / 84 | 22 / 55 / 75 | 17 / 41 / 63 | 14 / 27 / 61 |
| líneas: L sobre el césped | 23 | 13 | 14 | 39 | 24 |

Cambios (`rucksim/blender/entorno.py`, `render_seq.py`):
- **El césped era turquesa por el reflejo del cielo**: con especular 0,3–0,6 y *sheen* 0,05–0,2, en ángulo rasante el
  campo reflejaba el cielo (b de +8 a +12). Ahora es mate (especular 0,04–0,15, rugosidad 0,8–0,95, poco *sheen*
  amarillento), verde amarillento y menos saturado hacia un gris cálido (hacia el gris neutro sube el azul y vuelve el
  turquesa). Manchas grandes más suaves (antes parecía camuflaje), grano de matas de 10–40 cm, moteado de 3–6 cm de
  intensidad variable (en el móvil el césped se ve granulado) y zonas gastadas amarillentas.
- **Sombras grandes sobre el campo**: con sol bajo (elevación < 45° y HDRI con sol directo), de 1 a 4 filas de árboles
  o edificios fuera de la instalación, colocados hacia el sol a la distancia a la que su sombra entra en el campo.
  La cámara no los ve (el fondo sigue siendo el HDRI) y no entran en las etiquetas: solo dan sombra, como en el clip
  de la Veo, donde media cancha queda a la sombra.
- **El acimut del sol estaba girado 180°** en `setup_world_hdri` (metadato `sol_dir`). Comprobado con la sombra de un
  poste vista desde arriba: ahora cae donde se calcula (dirección y longitud).
- **Contraste de la curva de tono** sorteado por escena: AgX Medium High (45 %), High (40 %) o Very High (15 %).
- **Líneas** (el usuario las veía demasiado): medidas como los píxeles del campo mucho más claros o con más color que
  la mediana de 31 px de alrededor. En los reales la línea es 13–23 puntos de L más clara que el césped; en el render,
  44, porque la pintura blanca reflejaba el 85 % de la luz y las de otros deportes eran colores puros. Ahora
  (`line_material`): blanco 0,25–0,45 cálido (crema) con 10–30 % del verde de la fibra, mate, con el grano del césped
  y tramos gastados; las de color, oscuras y mezcladas al 10–25 % con el verde (la azul del clip real casi no se
  distingue). Resultado: 24 puntos de L (antes 44). La diferencia de color frente al césped (dC) sigue en 25, frente a
  4–7 en los reales: falta la compresión del vídeo (el color se guarda a media resolución y una línea fina lo pierde),
  que los `frames_movil/` del entrenamiento no tienen (punto 2: calidad de imagen de la Veo).

  ![líneas](img/veo2_lineas.jpg)

  Arriba a la izquierda, el clip real; arriba a la derecha, el render de antes; abajo, el de ahora.

![real frente a render](img/veo2_color_real_vs_render.jpg)

Arriba, los vídeos reales; abajo, las mismas tres escenas antes y ahora (cambian también las equipaciones: el césped
gasta otros sorteos). En estas tres no hay sombras grandes: `netball_court` es un atardecer con bruma, sin sol directo,
y en las otras dos el sorteo cayó en el 25 % sin sombras. Banco de pruebas del césped y las sombras (arriba a la
izquierda, el césped de antes, turquesa; el resto, el nuevo con distintos HDRI):

![césped y sombras](img/veo2_cesped_sombras.jpg)

Queda una diferencia de **encuadre**, no de color: en el real el horizonte está al 40–45 % de la altura y se ve mucho
cielo; en el render, al 25 % (cámara más picada). Por eso el percentil 95 de L sigue bajo. Coste: igual (25–27 s por
fotograma a 1280×720 en 4 vCPU con personas BEDLAM).

## Dos cámaras, una en cada banda (2026-12-06, CPU)

Para entrenar con muchas más imágenes por partido simulado, el render admite una segunda cámara en la banda contraria
que ve **la misma escena**: mismo partido, mismos jugadores con los mismos ids, el mismo instante.

- `pipeline.py`: si el escenario trae `camera_b`, simula también un operador para ella (`side: lateral_opuesta`, otra
  semilla) y lo guarda en `camera_b.npz`.
- `render_seq.py`: las posturas se ponen una vez por frame y se renderiza desde las dos cámaras; la B va en
  `<salida>_B` con la misma estructura (cajas, articulaciones, MOT, vídeos). Su aspecto de móvil se sortea aparte.
  `render_meta.json` dice qué cámara es y cuál es la otra. `--una-camara` la ignora aunque exista.
- `entorno.py` (`dos_bandas`): con dos cámaras, ninguna red ni porterías pequeñas en las bandas (taparían el campo a
  la B, la regla de siempre: nada entre la cámara y el campo); barandilla baja en las dos y la gente de la banda
  también junto a la B, a 12–40 m de ella.
- `batch.py --camaras 2`: la altura y el retranqueo de la B salen de su propio generador (el plan de la A no cambia).
- `train_rfdetr.build_coco`: las dos cámaras de un partido van siempre al mismo lado de la división (si no, la
  validación vería los mismos momentos que el entrenamiento).
- `scripts/gpu/compactar.py`: en la máquina de GPU, los renders terminados pasan a JPEG (calidad 95, ~375 KB por
  imagen frente a 1,8 MB del PNG) y se borran los PNG limpios y los EXR.

Coste en la CPU de la sesión (4 vCPU, 1280×720, 12 muestras, MPFB): 10,4–11,6 s por imagen y cámara, montaje de la
escena 63–71 s (se monta una vez para las dos). Arriba la cámara A, abajo la B, en el mismo instante:

![dos cámaras](img/veo2_dos_camaras.jpg)

### Tanda 4 en GPU (2026-12-06)

RTX 4090 en Alemania (0,467 $/h, 32 vCPU), `scripts/gpu/run_tanda4.sh` con 7 procesos y tope de 3,6 h de render:

- **Lote:** 130 partidos de 30 s a 2 fps con las dos cámaras, 260 renders y **15.600 imágenes** 1280×720. Se
  planearon 150; los 5 que el tope cortó a medias se descartaron. Caídas de LaFAN1.
- **Clips:** 4 de 20 s a 30 fps (partido, rucks, melé, touche con maul) × 2 cámaras, 4.800 frames con vídeo, MOT y
  articulaciones.
- **Render:** 3 h 34 min.
  - Un solo proceso: 3,1–3,7 s por imagen y cámara, frente a 10,4–11,6 s en la CPU de la sesión (**×3,2**). El
    montaje de la escena, 52–54 s frente a 63–71 s.
  - Con 7 procesos, cada uno va a ~3,7 s: unas 1,6 imágenes/s en total, **unas 17 veces** la sesión de 4 vCPU.
- **Uso:** en el render, la GPU va al 17 % y la CPU al 28 %. No caben más procesos: 7 llegan a 22,8 GB de memoria de
  GPU. Al entrenar, la GPU va al 70 %.
- **RF-DETR-M** a 960 px, 10 épocas desde COCO, `--min-vis 0.5` (75 min).
  - Entrenamiento con 14.640 imágenes de 122 partidos. Validación con los otros 8 (960 imágenes; las dos cámaras de un
    partido van juntas).
  - Validación: mAP50 0,986, mAP50:95 0,777.
  - Umbral de mejor F1 en esa validación (`tracking_lab/umbral_sim.py`): 0,40 (F1 0,962). El de COCO, 0,25 (F1 0,847).
- **Gasto: 2,77 $** de un tope de 3 $ (crédito 10,009 → 7,236 $), por 6 h de máquina.
  - Unos 50 min fueron solo bajar los 13,4 GB: el host sube a 40 Mbps (4–5 MB/s, igual con varias conexiones).
  - Desde ahora `vast.py ofertas` pide ≥ 200 Mbps de subida.
- En R2, en `rucklab2/tanda4/`: lote y clips en tar troceado, pesos, logs y umbrales.

Los clips de la GPU, cámaras A y B en el mismo instante:

![tanda 4](img/tanda4_dos_camaras.jpg)

Clip real, solo para medir: mismo sistema (`best_pipeline_v3`) y confianzas alineadas con la simulación
(`eval_veo --alineado`). Resultados en `docs/tracking/real_prueba1_veo2_alineado.json`.

| Detector | recall (banda) | en montones | precisión≈ | cajas/frame | HOTA | DetA | AssA | IDF1 | ids/j | cambios/j |
|---|---|---|---|---|---|---|---|---|---|---|
| RF-DETR COCO (actual) | **0,877** | **0,813** | 0,817 | 28 | **0,532** | **0,660** | **0,433** | 0,583 | 1,77 | 10,9 |
| afinado tanda 3b (min_vis 0,5) | 0,810 | 0,709 | **0,925** | 22 | 0,484 | 0,613 | 0,386 | 0,567 | **1,58** | — |
| **afinado tanda 4 (dos cámaras, min_vis 0,5)** | 0,856 | 0,786 | 0,891 | 24 | 0,490 | 0,614 | 0,395 | **0,595** | **1,58** | **8,0** |

Frente a la tanda 3b:

- recupera jugadores en los montones (0,71 → 0,79) a cambio de algo de precisión;
- tiene el **mejor IDF1** medido en el clip y un 27 % menos de cambios de identidad que el de COCO;
- en HOTA sigue por debajo del de COCO, y la diferencia está en DetA.

**Localización (diagnóstico, no se ajusta nada con él).** Se comparan las cajas emparejadas con el GT, con confianza
≥ 0,3 y IoU ≥ 0,3:

| Detector | IoU media | ancho detector/GT | alto detector/GT |
|---|---|---|---|
| RF-DETR COCO | 0,864 | 1,00 | 1,00 |
| afinado tanda 3b | 0,817 | 0,95 | 0,97 |
| afinado tanda 4 | 0,794 | 0,95 | 0,96 |

El GT tiene exactamente el estilo de caja del de COCO, y el afinado aprende la silueta exacta del render. En jugadores
de 20–40 px, 1 px por lado es ese 5 %, y en HOTA la localización cuenta en todos los umbrales de IoU.

**HOTA por umbral de IoU** (`tracking_lab/hota_por_iou.py`, `docs/tracking/real_prueba1_hota_por_iou.json`). El HOTA
habitual es la media de 19 umbrales, del 0,05 al 0,95:

| α (IoU exigido) | 0,30 | 0,50 | 0,65 | 0,75 | 0,85 | 0,90 | 0,95 | media |
|---|---|---|---|---|---|---|---|---|
| HOTA RF-DETR COCO | 0,595 | 0,562 | **0,515** | **0,470** | **0,413** | **0,382** | **0,346** | **0,532** |
| HOTA afinado tanda 3b | 0,585 | 0,561 | 0,522 | 0,455 | 0,276 | 0,120 | 0,010 | 0,484 |
| HOTA afinado tanda 4 | **0,611** | **0,574** | 0,511 | 0,433 | 0,231 | 0,088 | 0,010 | 0,490 |
| DetA COCO / tanda 4 | 0,788 / **0,797** | 0,715 / **0,727** | 0,619 / 0,619 | 0,532 / 0,479 | 0,422 / 0,216 | 0,368 / 0,073 | 0,312 / 0,005 | |
| AssA COCO / tanda 4 | 0,449 / **0,469** | 0,441 / **0,453** | 0,428 / 0,422 | 0,415 / 0,391 | 0,404 / 0,248 | 0,398 / 0,106 | 0,383 / 0,020 | |

**Hasta un 65 % de solape, el afinado de la tanda 4 es igual o mejor que el de COCO en detección y en asociación.**
Toda la diferencia en la media está en α ≥ 0,75. Con IoU ≥ 0,95, el de COCO todavía empareja un 31 % de las cajas
(DetA 0,31). Con cajas dibujadas a mano eso no pasa: lo más probable es que el GT se hiciera corrigiendo cajas de un
detector de COCO. Si es así, el HOTA medio del clip premia parecerse a ese detector, no seguir mejor a los jugadores.
Para comparar detectores en este clip, mirar también HOTA@0,5, IDF1 y los cambios de identidad.

Según el usuario, el GT es manual, con algunas cajas propuestas por ese detector y corregidas.

**Convención de las cajas, medida solo con la simulación** (`tracking_lab/cajas_convencion.py`,
`docs/tracking/sim_cajas_convencion.json`). Se pasa el RF-DETR de COCO por frames de los 8 vídeos de clips de la
tanda 4 (con aspecto de móvil) y se empareja con las etiquetas: 3.473 jugadores sueltos con ≥ 50 % visible. Sus cajas
salen **0,9–1,1 px más grandes por cada lado** que nuestras etiquetas, casi igual para todos los tamaños:

| alto del jugador | izquierda | arriba | derecha | abajo | ancho detector/etiqueta |
|---|---|---|---|---|---|
| < 40 px | 0,7 | 1,1 | 0,9 | 1,0 | 1,09 |
| 40–80 px | 0,9 | 0,8 | 0,9 | 1,0 | 1,07 |
| ≥ 80 px | 1,1 | 1,0 | 1,1 | 1,4 | 1,04 |

Es la huella del pase de índice de objeto: no suaviza bordes, así que un píxel del borde cubierto a medias no cuenta,
y la imagen final añade desenfoque de movimiento, nitidez de móvil y compresión. Es la misma diferencia que se veía
contra el GT real (5 % más estrechas), pero medida sin él.

Prueba única en el clip real: a las cajas del afinado de la tanda 4 se les suman esos márgenes de la simulación
(0,89 / 0,90 / 0,94 / 1,09 px). Detecciones `rfdetrveo2alx`:

| | HOTA | DetA | AssA | IDF1 | ids/j | HOTA@0,5 | @0,75 | @0,85 | @0,9 |
|---|---|---|---|---|---|---|---|---|---|
| RF-DETR COCO | **0,532** | **0,660** | **0,433** | 0,583 | 1,77 | 0,562 | **0,470** | **0,413** | **0,382** |
| afinado tanda 4 | 0,490 | 0,614 | 0,395 | **0,595** | **1,58** | **0,574** | 0,433 | 0,231 | 0,088 |
| afinado tanda 4 + márgenes de la simulación | 0,509 | 0,628 | 0,419 | 0,588 | 1,61 | 0,570 | 0,458 | 0,333 | 0,226 |

La diferencia con el de COCO se reduce a la mitad (de 0,042 a 0,023). Lo que queda está en α ≥ 0,8: un margen fijo
no arregla una regresión de cajas aprendida con otra convención. El arreglo limpio es **reentrenar con las etiquetas
agrandadas con esos márgenes de la simulación** (mismas imágenes del lote de la tanda 4, en R2). Hace falta GPU.

### Tanda 5: reentrenar con las etiquetas agrandadas (2026-12-06)

RTX 4090 en España (0,433 $/h, 745 Mbps de subida), `scripts/gpu/run_tanda5.sh`:

- **Datos:** el lote de la tanda 4 bajado de R2 y subido a la máquina en piezas de 90 MB con 4 conexiones
  (`subir_trozos.py`): 12,6 GB a 22 MB/s.
- **Entrenamiento:** la misma receta y el mismo reparto que la tanda 4, más `--margen 0.89 0.9 0.94 1.09`. 62 min, GPU
  al 86 %.
- **Validación sintética** (con las cajas agrandadas): mAP50 0,986, mAP50:95 0,791. Umbral de mejor F1: 0,45.
- **Gasto: 0,55 $** (1 h 17 min de máquina; tope 1 $). En R2, en `rucklab2/tanda5/`.

Clip real (una sola medida, detecciones `rfdetrveo2mal`):

| Detector | recall | montones | precisión≈ | HOTA | DetA | AssA | IDF1 | cambios/j | HOTA@0,5 | @0,9 |
|---|---|---|---|---|---|---|---|---|---|---|
| RF-DETR COCO | **0,877** | **0,813** | 0,817 | **0,532** | **0,660** | **0,433** | 0,583 | 10,9 | 0,562 | **0,382** |
| afinado tanda 4 | 0,856 | 0,786 | 0,891 | 0,490 | 0,614 | 0,395 | **0,595** | 8,0 | **0,574** | 0,088 |
| tanda 4 + márgenes a posteriori | 0,854 | 0,786 | 0,890 | 0,509 | 0,628 | 0,419 | 0,588 | — | 0,570 | 0,226 |
| **tanda 5 (entrenado con márgenes)** | 0,844 | 0,769 | **0,897** | 0,501 | 0,632 | 0,405 | 0,574 | **7,8** | 0,561 | 0,238 |

Reentrenar con la convención corregida da lo mismo que sumar el margen a posteriori. Las diferencias entre los
afinados (±0,01–0,02) están dentro del ruido de un clip de 30 s con 31 jugadores.

**Por qué ningún otro detector alcanza al de COCO en los α altos:** se mide, para cada caja del GT, la IoU con la
mejor detección.

| Detector | IoU ≥ 0,5 | ≥ 0,9 | ≥ 0,95 | ≥ 0,98 |
|---|---|---|---|---|
| RF-DETR COCO | 0,907 | 0,533 | 0,466 | **0,320** |
| afinado tanda 4 | 0,864 | 0,134 | 0,009 | 0,000 |
| tanda 5 | 0,851 | 0,330 | 0,124 | 0,013 |

Un tercio de las cajas del GT coincide con las del RF-DETR de COCO con IoU ≥ 0,98: son sus propuestas aceptadas sin
retocar (el usuario lo confirma: GT manual con algunas detecciones de ese modelo). Ningún otro detector puede copiar
esas cajas, así que el HOTA medio de este clip lleva un sesgo a favor del de COCO.

**Conclusión:**

- **Al 50 % de solape, los cuatro detectores empatan** (HOTA 0,56–0,57).
- Los afinados hacen ~27 % menos cambios de identidad, pero pierden algo de recall en los montones.
- El detector ya no es el cuello de botella: el oráculo de asociación perfecta con nuestras detecciones da 0,79, y la
  AssA está en 0,40–0,43.
- Siguiente paso: la asociación (re-ID y cruces), y un segundo clip etiquetado a mano desde cero para medir sin este
  sesgo.

## Asociación: ¿cortar las pistas en los contactos y volver a unirlas? (2026-12-06, oráculo)

Diagnóstico de los cambios de identidad del mejor sistema (RF-DETR COCO, `best_pipeline_v3`), solo para medir:

- 337 cambios en 30 s para 31 jugadores;
- el **99 %** ocurre cuando el jugador toca a otro;
- en el 68 % la caja pasa a la pista de un **compañero**, en el 6 % a la de un rival;
- el 26 % son pistas nuevas;
- el 30 % vuelven a la identidad anterior en < 0,5 s.

Con el afinado de la tanda 4 hay 247 cambios, con el mismo reparto.

`tracking_lab/oraculo_cortes.py`:

- Se corta cada pista, sin etiquetas, cuando entra o sale de un contacto (caja agrandada un 10 % que toca otra) o tras
  un hueco de más de 0,5 s.
- Se mide la pureza de los tramos y el HOTA si cada tramo se uniera perfectamente a su jugador.
- Resultados en `docs/tracking/real_prueba1_oraculo_cortes.json`.

| RF-DETR COCO | HOTA | AssA | IDF1 | cambios/j |
|---|---|---|---|---|
| sistema actual (52 pistas, pureza 0,76) | 0,532 | 0,433 | 0,583 | 10,9 |
| pistas actuales unidas perfectamente | 0,574 | 0,509 | 0,697 | 10,3 |
| solo cortar (375 tramos, mediana 0,7 s) | 0,348 | 0,182 | 0,319 | 20,1 |
| **cortar y unir perfectamente** | **0,649** | **0,642** | **0,804** | 9,8 |
| (asociación perfecta con estas detecciones) | 0,787 | 0,804 | 0,958 | — |

Pureza de los tramos:

- tramos sin contacto: **0,997** (147 tramos);
- tramos en contacto: **0,828** (228 tramos).

Con la cámara baja, el **69 % de las cajas toca a otra** en la imagen, así que los tramos en contacto son largos y
ahí siguen los intercambios. Con el afinado de la tanda 4: 0,490 → 0,594, IDF1 0,806.

Lectura:

- Cortar y unir tiene un techo de **+0,12 de HOTA y +0,22 de IDF1**.
- Para acercarse a 0,79 hay que cortar también dentro de los contactos, cuando cambia con quién se toca o la caja da
  un salto. Así los tramos son más cortos y más puros, pero más difíciles de unir.
- Ese equilibrio, y los pesos de la unión, se eligen con la simulación (clips con GT del render), nunca con este GT.

## Noche del 6 al 7 de diciembre: cortar y unir, y re-ID con vídeo real sin etiquetas (tanda 6)

Plan en `docs/plan_noche_2026-12-06.md`. Regla: todo se elige con la simulación o con vídeo sin etiquetas. El GT de
prueba1 solo se mide una vez al final.

### La simulación reproduce el problema real

Los 8 clips de la tanda 4 (20 s a 30 fps, dos cámaras) se pasan con el mismo RF-DETR de COCO y el mismo sistema v3
(`tracking_lab/sim_asociacion.py`, `asociacion.py`). Detecciones y embeddings, en la GPU.

| | simulación (8 clips) | clip real |
|---|---|---|
| HOTA del sistema actual (v3) | 0,44–0,55 | 0,532 |
| IDF1 | 0,49–0,62 | 0,583 |
| cambios de id que ocurren en contacto | 97–100 % | 99 % |
| pureza de los tramos sin contacto | 0,99–1,00 | 0,997 |
| pureza de los tramos en contacto | 0,64–0,92 | 0,828 |
| techo cortar + unir perfecto | 0,51–0,62 | 0,649 |
| re-ID `clean`: acierto entre compañeros | 0,49–0,72 | 0,73 |

Con detecciones perfectas (GT del render como detecciones), v3 da 0,947. El problema está en las cajas de los
montones, y solo aparece con un detector de verdad.

### Fase 1: cortes dentro de los contactos y unión global (CPU)

**Cortes.** Además de cortar al entrar o salir de un contacto, se corta cuando cambia con quién se toca, cuando el
centro salta (> 0,5 alturas por frame) o cuando el alto cambia más de un 25 %.

| corte (4 clips para elegir) | pureza de los tramos en contacto | tramos | techo con unión perfecta |
|---|---|---|---|
| entrar/salir del contacto | 0,893 | 561 | 0,597 |
| + salto de la caja | 0,910 | 583 | 0,602 |
| + salto + cambio de alto | 0,942 | 692 | 0,611 |
| + cambio de pareja | 0,979 | 1.835 | 0,619 |

**Unión.**

- Húngaro de finales × principios, con la opción de «no unir» (coste β).
- Coste: movimiento en la imagen estabilizada + apariencia (prototipo de re-ID del tramo) + hueco.
- Rebaja `w_orig` si se sigue con el trozo siguiente de la misma pista del tracker. Sin ella, la unión deshacía
  enlaces buenos y quedaba por debajo de v3.
- Rejilla de 5 cortes × 72 uniones en `partido` y `rucks` (cámaras A y B); comprobación en `mele` y `touche_maul`.
- Resultados en `docs/tracking/sim_asociacion_clean.json`.

| | HOTA | IDF1 |
|---|---|---|
| v3, clips para elegir | 0,492 | 0,585 |
| mejor corte + unión, clips para elegir | 0,493 | 0,599 |
| v3, clips para comprobar | **0,498** | **0,550** |
| corte + unión elegido, clips para comprobar | 0,488 | 0,546 |

**No mejora.** En los clips para comprobar queda por debajo de v3. Al salir de un contacto, la unión no sabe quién es
quién: el re-ID acierta entre compañeros solo el 50–70 % de las veces. El techo de 0,65 exige saberlo, y la geometría
no basta.

### Fase 2: re-ID entre compañeros con vídeo real sin etiquetas (GPU)

`tracking_lab/tramos_reales.py` y `train_reid_tramos.py`:

- **Tramos:** se minan los tramos sin contacto. Son puros: 0,997 en el clip etiquetado.
- **Positivos:** dos recortes del mismo tramo.
- **Negativos:** solo tramos simultáneos, primero los del mismo equipo.
- **Pérdida:** SupCon + triplete con margen blando.
- **Aumentos:** tapado por otro jugador, jugador lejano, borrado parcial.

Datos:

- **Sant Boi** (11,5 min): 803 tramos y 10.700 recortes. Las dos «partes» que hay en R2 son la misma grabación con
  bloques a cero distintos (los fotogramas son idénticos). Se usó una sola y se quitaron 8 s dañados.
- **Daventry** (2 min 46 s, solo validación): 173 tramos.
- **Resto de prueba1** fuera de 1:15–1:55, solo en la variante C: 148 tramos y 2.900 recortes.

Modelos:

- small desde `clean` (6 bloques descongelados) y base desde DINOv2 de ImageNet (4 bloques);
- 4.000 pasos de 16 × 4, unos 4 min cada uno en una RTX 3090.

**La validación sin etiquetas se satura.** Recorte frente al prototipo del mismo tramo limpio, entre tramos
simultáneos del mismo equipo: `clean` ya da 0,97 en Daventry (140 casos) y todos los modelos quedan en 0,94–0,98. No
sirve para elegir, así que se elige con la simulación, que sí tiene identidades.

| re-ID | acierto entre compañeros (GT de la simulación, 3.419 casos) | real (solo medir): HOTA | HOTA@0,5 | AssA | IDF1 |
|---|---|---|---|---|---|
| **`clean` (octubre)** | **0,642** | **0,532** | **0,562** | **0,433** | **0,583** |
| A small (Sant Boi) | 0,573 | 0,500 | 0,530 | 0,380 | 0,538 |
| A base | 0,547 | 0,491 | 0,519 | 0,372 | 0,532 |
| C small (+ resto de prueba1) | 0,549 | 0,514 | 0,546 | 0,405 | 0,554 |
| C base | 0,599 | 0,511 | 0,541 | 0,401 | 0,568 |
| unión elegida en la simulación + `clean` | — | 0,506 | 0,538 | 0,389 | 0,568 |

- Las columnas del real son la medida única (`docs/tracking/real_prueba1_asociacion.json`); no cambian la elección.
- A small es la versión guardada en el paso 500 (la del «mejor» de la validación saturada).
- La simulación de la tabla está en `docs/tracking/sim_rank1_reid_tanda6.json`.

**Ninguno supera a `clean`**, ni en la simulación ni en el real, y la simulación ordenó bien. Se queda `clean` y v3.

Por qué creo que el re-ID empeora:

- **Atajo:** los positivos salen del mismo tramo corto (mismo fondo, misma postura, mismo sitio de la imagen) y los
  negativos son jugadores en otras zonas. La red aprende «mismo sitio = misma persona», no rasgos de la persona.
  Para evitarlo harían falta positivos separados por un contacto (el mismo jugador antes y después), que son
  justamente los que no se pueden sacar sin etiquetas.
- **Pocos datos:** 11,5 min de un solo partido.

### Gasto y tiempos

- **Máquina:** RTX 3090 en un centro de datos de Chequia, 0,437 $/h, 24 vCPU, del 6-12 23:07 al 7-12 00:29 UTC. La
  primera instancia (4090 en un centro de datos de Reino Unido) no arrancó por un fallo del host (la GPU no se podía
  asignar al contenedor) y se destruyó enseguida.
- **Gasto real:** crédito 6,654 $ → 5,958 $ (cobro final), **0,70 $** de un tope de 2 $.
- **Tiempos** (`run_tanda6.sh`):
  - entorno: 1 min;
  - frames: 1 min;
  - detección: 18 min (8 clips sintéticos a 25 fps; 26.000 frames reales a ~29 fps por lotes);
  - tramos: 8 min;
  - 4 re-ID: 16 min;
  - embeddings: 29 min. Es el paso más lento: un proceso por clip y modelo, con el preproceso en Python. Para la
    próxima, cargar cada modelo una vez y preprocesar en paralelo.
- **Uso de GPU:** 48 % de media.
- **Aceleración de RF-DETR-M a 960:** ~0,035 s/frame en la 3090 por lotes, frente a ~0,85 s/frame en la CPU de la
  sesión: **×24**.
- **En R2 `rucklab2/tanda6/`:** pesos de los 4 re-ID, tramos y recortes (de vídeos privados, solo en R2), embeddings,
  detecciones de la simulación y logs.

### Qué queda

- La asociación necesita **otra pista de identidad** al salir de los contactos. El color y el re-ID entre compañeros
  no bastan, ni con la geometría. Candidatos:
  - el **dorsal** (ya hay lector, `dorsal.py`);
  - positivos que crucen contactos: con la simulación, que tiene identidades, o con unos pocos minutos etiquetados
    de otro partido, nunca de prueba1.
- Un re-ID entrenado en la simulación con negativos simultáneos y positivos a ambos lados de los contactos se puede
  medir con el mismo banco (`asociacion.py sim`) sin tocar el real.

## 7 de diciembre: qué errores de las cajas rompen las identidades, y el dorsal (simulación, CPU)

Dos preguntas, contestadas con el banco de simulación (los 8 clips de la tanda 4, RF-DETR de COCO, sistema v3). Nada
se ajusta con el GT de prueba1: el clip real solo aparece para contar lecturas de dorsal, sin mirar sus etiquetas.

### 1. Ablación de los errores de las cajas (`tracking_lab/diag_cajas.py`)

Para cada clip, las detecciones de RF-DETR se emparejan con las cajas visibles de los jugadores (IoU ≥ 0,5) y se
corrige un tipo de error cada vez. El sistema v3 y sus parámetros no cambian.

- **L (localización):** cada detección emparejada toma la caja del GT (y la apariencia de ese recorte).
- **R (recall):** se añaden las cajas del GT de los jugadores no detectados.
- **P (precisión):** se quitan las detecciones sin pareja.

Qué falla en el detector (8 clips):

- Sin pareja: el 17–36 % de las detecciones. Por tipo: duplicado de un jugador que ya tiene su caja 38 %, árbitro
  o juez de línea 25 % (son personas, pero el GT de jugadores no los cuenta), mal colocada 14 %, caja que junta a
  dos 13 %, nada 10 %.
- Sin detectar: el 12–27 % de las cajas de jugadores. En `partido`, 7–8 de cada 10 de esos jugadores se ven más de
  la mitad; en las meles, solo 3 de cada 10.

| corrección (media de 8 clips) | HOTA | DetA | AssA | IDF1 | cambios de id por jugador |
|---|---|---|---|---|---|
| ninguna (v3) | 0,495 | 0,533 | 0,474 | 0,568 | 13,1 |
| P: quitar las sobrantes | 0,517 | 0,570 | 0,484 | **0,618** | **8,8** |
| R: añadir las que faltan | 0,556 | 0,668 | 0,473 | 0,607 | 27,2 |
| L: cajas exactas | **0,581** | 0,647 | 0,524 | 0,576 | 10,0 |
| L + P | 0,662 | 0,716 | 0,613 | 0,680 | 5,7 |
| R + P | 0,624 | 0,742 | 0,535 | 0,710 | 19,7 |
| L + R | 0,684 | 0,818 | 0,574 | 0,658 | 13,5 |
| L + R + P (cajas perfectas) | 0,815 | 0,930 | 0,717 | 0,808 | 7,5 |
| L, solo la caja | 0,583 | 0,650 | 0,525 | 0,574 | 11,1 |
| L, solo la apariencia del recorte del GT | 0,494 | 0,533 | 0,473 | 0,567 | 12,4 |
| P, solo árbitros y jueces de línea | 0,511 | 0,560 | 0,480 | 0,594 | 12,9 |
| P, todo menos árbitros y jueces | 0,506 | 0,542 | 0,486 | 0,597 | 9,2 |

Quitar un solo tipo de sobrante, en los 4 clips de elegir (v3: 0,492 / IDF1 0,585 / 8,4 cambios):

| se quitan solo | HOTA | IDF1 | cambios por jugador |
|---|---|---|---|
| duplicados | 0,495 | 0,591 | 7,2 |
| cajas que juntan a dos | 0,482 | 0,574 | 7,1 |
| mal colocadas | 0,488 | 0,582 | 8,5 |

Resultados en `docs/tracking/sim_diag_cajas.json` y `sim_diag_cajas_tipos.json`.

Lo que dice:

1. **Lo que más sube el HOTA es la localización** de las cajas emparejadas (+0,09), y es la caja, no la apariencia: el
   recorte limpio solo no aporta nada. Pero sube sobre todo DetA; el IDF1 casi no cambia (+0,006) y los cambios de id
   bajan un 15 %.
2. **Los cambios de id los provocan sobre todo las detecciones sobrantes.** Quitarlas todas los baja un 33 % y sube
   el IDF1 +0,05 (sin tocar árbitros y jueces, −29 %). Ningún tipo lo explica solo: quitar solo las cajas que juntan a
   dos, o solo las mal colocadas, empeora, porque a veces eran la única caja de alguien.
3. **Más recall sin mejor asociación empeora la identidad:** añadir los jugadores que faltan dobla los cambios de id
   (de 13 a 27 por jugador). Es lo mismo que se vio en el real al combinar detectores.
4. Los errores se refuerzan entre sí: corregir los tres da 0,815, mucho más que la suma de cada uno por separado.
5. **Ni con cajas perfectas se arreglan las meles:** 0,67–0,72 de HOTA y 11–18 cambios por jugador (partido y
   rucks: 0,85–0,89). Dentro de una mele, seguir a cada jugador no funciona. Sería mejor tratarla como un grupo y
   reidentificar a cada uno al salir.

**El mismo diagnóstico en el clip real** (`tracking_lab/diag_cajas_real.py`, solo medida). El etiquetado se usa como
oráculo: a 30 fps se interpola entre los frames etiquetados, y la medida se hace en los frames etiquetados. No se
elige ni se ajusta nada con él.

| corrección | real: HOTA | HOTA@0,5 | IDF1 | cambios por jugador | simulación (8 clips): HOTA | IDF1 | cambios |
|---|---|---|---|---|---|---|---|
| ninguna (v3) | 0,532 | 0,562 | 0,583 | 10,9 | 0,495 | 0,568 | 13,1 |
| P: quitar las sobrantes | 0,557 | 0,602 | 0,599 | **7,1** | 0,517 | 0,618 | **8,8** |
| R: añadir las que faltan | 0,539 | 0,572 | 0,559 | **14,7** | 0,556 | 0,607 | **27,2** |
| L: cajas exactas | 0,552 | 0,547 | 0,551 | 7,2 | 0,581 | 0,576 | 10,0 |
| L, solo la caja | 0,572 | 0,569 | 0,580 | 8,3 | 0,583 | 0,574 | 11,1 |
| L, solo la apariencia | 0,508 | 0,540 | 0,548 | 10,2 | 0,494 | 0,567 | 12,4 |
| L + P | **0,651** | 0,649 | 0,651 | 3,5 | **0,662** | 0,680 | 5,7 |
| R + P | 0,598 | 0,655 | 0,622 | 7,6 | 0,624 | 0,710 | 19,7 |
| L + R | 0,596 | 0,596 | 0,553 | 8,1 | 0,684 | 0,658 | 13,5 |
| L + R + P | 0,762 | 0,761 | 0,733 | 3,2 | 0,815 | 0,808 | 7,5 |

(`docs/tracking/real_prueba1_diag_cajas.json`.)

**El real confirma lo principal:**

- Quitar las sobrantes baja los cambios de id un tercio (−35 % en el real, −33 % en la simulación).
- Añadir las que faltan los sube en los dos.
- Lo que cuenta es la caja, no la apariencia de un recorte limpio.
- L + P da lo mismo en los dos (0,65–0,66).

Diferencias:

- En el real, la localización sola (L) y el recall solo (R) ayudan menos.
- En el real, L baja el IDF1. Un tercio de las cajas del etiquetado ya son del RF-DETR de COCO, y el etiquetado
  marca solo la parte visible. Por eso la caja exacta cambia el recorte y la apariencia, y no siempre a mejor.
- Lo que P quita en el real (el 31 % de las detecciones) incluye a personas que el etiquetado no marca porque no se
  ven claras.

**Prueba práctica: filtro de calidad de las cajas** (`tracking_lab/calidad_det.py`). Un *gradient boosting* con
rasgos que no usan el GT:

- confianza;
- alto frente al esperado en esa fila de la imagen;
- solapes y contención con otras cajas;
- estabilidad con el frame anterior y el siguiente.

Aprende a separar las cajas buenas (de jugador, árbitro o juez) de las malas: AUC 0,97–0,99 en ELEGIR, donde se
entrenó, y 0,78–0,93 en COMPROBAR. El umbral se elige en ELEGIR con el sistema entero (0,2): +0,011 de HOTA. **En
COMPROBAR no mejora:** 0,496 frente a 0,498 de HOTA, IDF1 0,553 frente a 0,550 y un 6 % menos de cambios. Por eso
no se mide en el real (`docs/tracking/sim_calidad_det.json`). Quitar las sobrantes solo ayuda si se aciertan casi
todas; los errores del filtro se comen la ganancia.

### 2. El dorsal como pista de identidad (`tracking_lab/dorsal_sim.py`)

**Lector de la tanda 2** (entrenado con `dorsal_dataset`, personas MPFB, recortes del torso a 128 px), sobre todas las
detecciones de los 8 clips, comparado con el número verdadero de la caja del GT emparejada (IoU ≥ 0,5):

| lector | lecturas con conf. ≥ 0,9 | precisión | lecturas con conf. ≥ 0,99 | precisión |
|---|---|---|---|---|
| tanda 2 (MPFB, `dorsal_dataset`) | 0,5 % de las cajas | 0,58 | 0,05 % | 0,77 |
| **reentrenado con el lote veo2** | **5,2 %** | **0,86** | **1,8 %** | **0,94** |

- **El fallo era del lector, no de la imagen.** De espaldas y con la caja ≥ 60 px, el número se lee bien a ojo en
  estos renders, pero el lector antiguo lo confundía (6 → 3, 5 u 8). Por debajo de 80 px no daba ni una lectura.
- **Reentreno** (`dorsal_sim.py entrenar`, 10 épocas en la CPU, 13 min, desde los pesos de la tanda 2): 82 secuencias
  del lote de la tanda 4 (dos de las siete partes de R2), con la etiqueta «legible» sacada de la geometría: de espaldas
  (≤ 60°), visible ≥ 60 % y caja ≥ 60 px. **Solo en camisetas lisas**: el número es blanco o negro según la camiseta,
  y en las de rayas, aros o mitades el segundo color a veces lo tapa (número negro sobre rayas negras); ese color no
  se guarda en `render_meta.json`, así que esas espaldas no se usan como «legibles». 6.300 recortes (3.400 legibles).
  Pesos en R2 `rucklab2/modelos/dorsal_veo2/`.
- **Umbral elegido en ELEGIR** (máximas lecturas buenas con precisión ≥ 0,95): confianza 0,99 y caja ≥ 100 px.
  Precisión 0,955 en ELEGIR y **0,945 en COMPROBAR**, pero solo el 1 % de las cajas. Con él, un jugador tiene alguna
  lectura buena en el 0–12 % de sus ventanas de 5 s (`docs/tracking/sim_dorsal_lecturas_veo2.json`).

**¿Cuánto ayudaría a la asociación?** Dos formas de usarlo:
- identidad global por dorsal (`identidad_dorsal.relabel_by_numbers`) sobre la salida de v3;
- cortar en los contactos y unir con un término de dorsal en `asociacion.unir`: rebaja si coincide, veto si no, y
  huecos de hasta 20 s entre tramos con el mismo dorsal. Elegido en ELEGIR con lecturas del oráculo «lector bueno».

Con tres niveles de lectura: el lector reentrenado; un **lector bueno** (oráculo: el número verdadero en toda caja de
espaldas ≤ 60°, ≥ 60 px y visible ≥ 60 %, lo que se lee a ojo: el 12 % de las cajas y el 10 % de los tramos); y el
dorsal **siempre** conocido (el número verdadero en toda caja emparejada: el 72 %).

| HOTA / IDF1 (media de 4 clips) | ELEGIR | COMPROBAR |
|---|---|---|
| v3 | 0,492 / 0,585 | 0,498 / 0,550 |
| v3 + identidad por dorsal, lector reentrenado | 0,495 / 0,591 | 0,498 / 0,550 |
| v3 + identidad por dorsal, **lector bueno** (oráculo) | 0,501 / 0,599 | 0,501 / 0,554 |
| v3 + identidad por dorsal, dorsal **siempre** (oráculo) | 0,538 / 0,661 | 0,516 / 0,582 |
| cortar + unir sin dorsal (lo de la tanda 6) | 0,493 / 0,599 | 0,488 / 0,546 |
| cortar + unir con dorsal, lector bueno (oráculo) | 0,500 / 0,610 | 0,487 / 0,548 |

(`docs/tracking/sim_dorsal_union.json` y `sim_dorsal_union_veo2.json`.)

**En clips de 20 s, el dorsal casi no ayuda**, ni con un lector perfecto en todo lo que se ve: +0,003 a +0,009 de
HOTA. Los cambios de id ocurren en los contactos, y ahí el número no se ve; al salir de un montón, la mayoría de los
tramos no tiene ninguna lectura antes del siguiente contacto. Ni sabiendo el dorsal del 72 % de las cajas se pasa de
+0,02–0,05. Su papel es otro: **reidentificar a lo largo de un partido entero** (jugadores que salen y vuelven a los
minutos), que este banco de 20 s no mide.

**Clip real, sin mirar el GT** (`dorsal_sim.py real`): con el umbral de la simulación, **1 lectura en 31.000 cajas**.
- Las cajas son pequeñas: mediana de 55 px, solo el 2,8 % mide ≥ 80 px y el 0,3 % ≥ 100 px.
- En las pocas grandes, el número se ve a ojo, pero con otra tipografía: un 11 perfilado que el lector toma por 13, 14
  o 15 con confianza 0,3–0,6. No llega al umbral, así que no mete lecturas falsas, pero tampoco lee.
- Para que sirva en vídeo real harían falta 1080p o 4K, más tipografías en el render (números perfilados, de dos
  colores) y un número que contraste con las rayas o aros (en los clubes, sobre un parche liso).

### Qué queda

- **Detector en los montones:** las cajas mal colocadas y los duplicados son lo que más pesa. El RF-DETR afinado con
  la simulación localiza mejor en la simulación, pero en el real no ganó al de COCO (tanda 5). Se podría probar a
  entrenarlo con más montones y medir en este mismo banco.
- **Meles (y algún maul) como grupo:** no seguir a cada jugador dentro. Ni con cajas perfectas se mantienen las
  identidades; reidentificar a la salida. *(Probado en la sección siguiente: con el re-ID actual empata.)*
- **Dorsal:** aparcado para clips cortos. Para un partido entero hace falta vídeo a 1080p o 4K y más tipografías en
  el render.

## 7 de diciembre (tarde): melés y montones como grupo (simulación, CPU; una medida en el real)

`tracking_lab/grupos.py`. La idea: dejar de pelear por cada jugador dentro de una melé, ruck o maul, y decidir a la
salida quién es quién entre los que entraron (conjunto cerrado).

**Cómo funciona.**
1. **Grupos:** en cada frame, las cajas de v3 agrandadas un 10 % que se tocan forman componentes. Cuentan las de ≥ 3
   cajas que duran ≥ 1,5 s, enlazadas entre frames si comparten pistas.
   - Se probó también el contacto «por los pies» (misma profundidad y cerca en horizontal), pensando en la cámara
     baja. Da lo mismo.
   - Elegido con la rejilla en ELEGIR.
2. **Cortes:** cada pista se parte al entrar y al salir de cada grupo. Una pista que nace o muere a menos de una altura
   del grupo cuenta como suya.
3. **Unión:** húngaro global de finales × principios con la opción «no unir».
   - Solo se enlaza un tramo que acaba en un grupo con otro que empieza en ese grupo, o con el trozo siguiente de su
     pista (con rebaja).
   - Coste: apariencia (prototipo del tramo), posición relativa al grupo y hueco. Se vetan los equipos distintos.

**Techo (uniones perfectas con el GT de la simulación, media de los 8 clips, `grupos.py oraculo`):**

| | HOTA | IDF1 |
|---|---|---|
| v3 | 0,495 | 0,568 |
| cortar al entrar y salir + unir perfecto **dentro del grupo** | 0,510 | 0,591 |
| … y además cortar cada 0,5 s dentro del grupo | 0,529 | 0,625 |
| «caja negra»: quitar las cajas de dentro de los grupos | 0,428 | 0,513 |
| unir perfecto las pistas de v3, sin cortar (solo fragmentación) | 0,532 | 0,667 |
| asociación perfecta con nuestras cajas | 0,612 | 0,800 |

- El techo del enfoque es pequeño: +0,015, o +0,034 cortando también dentro.
- En las melés: 0,436 → 0,445 / 0,479 y 0,456 → 0,458 / 0,478. Con asociación perfecta no pasan de 0,54–0,60.
- En las melés manda la caja (DetA 0,45–0,53), no la asociación.
- Quitar lo de dentro (no dar cajas en la melé) cuesta mucho más DetA de lo que gana en AssA.

**Con el re-ID actual (`clean`) empata** (`grupos.py sim`, rejilla de 24 grupos × 54 uniones en ELEGIR):

| | HOTA | AssA | IDF1 |
|---|---|---|---|
| ELEGIR v3 | 0,492 | 0,451 | 0,585 |
| ELEGIR grupos (mejor de la rejilla) | 0,494 | 0,456 | 0,593 |
| COMPROBAR v3 | 0,498 | 0,496 | 0,550 |
| COMPROBAR grupos | 0,499 | 0,500 | 0,557 |
| **Real (prueba1, medida única)** v3 | 0,532 | 0,433 | 0,583 |
| **Real (prueba1, medida única)** grupos | 0,529 | 0,431 | 0,589 |

- En el real, HOTA@0,5 baja de 0,562 a 0,557. No se adopta.
- La posición relativa al grupo empeora siempre: en una melé de la simulación, la gente no sale por donde entró.

**¿Y con un re-ID mejor?** (`grupos.py reid`, oráculo)
- Embeddings sintéticos: equipo + identidad del jugador + ruido σ por dimensión.
- Medidos HOTA y **cruces**: de los pasos de un jugador por un grupo del GT, cuántos salen con el mismo id con el que
  entraron (id mayoritario en los 10 frames de fuera antes y después).

| re-ID | rank-1 entre compañeros | v3 HOTA (ELEGIR / COMPROBAR) | v3 + grupos HOTA | cruces v3 → grupos (ELEGIR) |
|---|---|---|---|---|
| `clean` (el de verdad) | 0,67 / 0,62 | 0,492 / 0,498 | 0,493 / 0,498 | 0,72 → 0,72 |
| sintético σ 0,5 | 0,64 / 0,63 | 0,484 / 0,489 | 0,511 / 0,505 | 0,68 → 0,73 |
| sintético σ 0,35 | 0,86 / 0,87 | 0,483 / 0,491 | 0,525 / 0,512 | 0,69 → 0,79 |
| sintético σ 0,2 | 1,00 / 1,00 | 0,501 / 0,499 | 0,529 / 0,522 | 0,71 → 0,81 |

- **v3 casi no aprovecha un re-ID mejor:** con uno perfecto pasa de 0,49 a 0,50. Los grupos sí: +0,02–0,04, y los
  cruces suben del 70 % al 80 %. Si llega un re-ID mejor, se conecta por aquí.
- En COMPROBAR hay pocos cruces medibles (40), así que esa columna es ruidosa.

**Por qué el sintético con el mismo rank-1 sí ayuda y el real no** (`grupos.py salida`):
- La medida es la decisión exacta de la unión: a la salida de un grupo, ¿el prototipo más parecido entre los que
  entraron es el del mismo jugador?
- El ruido sintético es independiente en cada caja y se cancela al promediar el tramo. El error del real está
  correlacionado dentro del tramo (postura, luz, vecinos pegados) y no se cancela.

| re-ID | acierto a la salida (240 casos, azar 0,15) |
|---|---|
| `clean` | 0,68 |
| tanda 6 (vídeo real sin etiquetas): A_base / A_small / C_base / C_small | 0,59 / 0,65 / 0,62 / 0,59 |
| sintético σ 0,5 (mismo rank-1 por caja que `clean`) | 0,94 |
| sintético σ 0,3 | 0,96 |

**Conclusiones.**
- Con el re-ID actual, los grupos no ganan. Su techo es pequeño, porque en las melés el límite son las cajas.
- Si se entrena un re-ID nuevo (los positivos antes y después de un contacto, en la GPU, con permiso), el objetivo es el
  **acierto a la salida**: pasar de 0,68 a ≥ 0,9.
  - Es la validación que faltaba: la de «recorte frente al prototipo del mismo tramo» se saturaba en 0,97.
  - Se mide en la simulación, sin tocar el real.
  - Con ≥ 0,9, el enfoque de grupos daría unos +0,02–0,03 de HOTA y menos jugadores que salen de un montón con otro id.

JSON en `docs/tracking/`: `sim_grupos.json` (rejilla y comprobación), `sim_grupos_oraculo.json` (techos),
`sim_grupos_reid.json` (barrido de re-ID; grupos de ≥ 3 cajas y ≥ 0,5 s), `sim_grupos_salida.json` (acierto a la
salida) y `real_prueba1_grupos.json` (medida única).
