# Detectores con GT real: entrenar en un partido, medir en otro (tanda 7, 2026-12-09)

Pregunta: ¿qué receta de entrenamiento del detector da mejor tracking en un partido **que no ha visto**? Con la
respuesta se elige el «maestro» que sacará las etiquetas automáticas de Hospitalet (tanda 8).

## Montaje

- **Partidos etiquetados**:
  - **prueba1**: 30 s, 300 frames a 10 fps, 1280×720.
  - **Gòtics**: CVAT cada 10 frames; se mide en los frames 0–1190 (120 frames a 3 fps). Para entrenar se usan
    todos los fotogramas clave 0–1790, y las cajas interpoladas son zonas que no puntúan.
  - Validación de cada partido: su último 20 %.
- **Sistema de medida**: el actual (`eval_mejoras.best_pipeline_v3`), sobre detecciones a 30 fps:
  - confianzas llevadas a la escala del sistema con el umbral de mejor F1 en la validación de **su** partido de
    entrenamiento (o en la sintética);
  - filtro de banda;
  - re-ID `clean`;
  - unión de pistas.

  En Gòtics **la banda no se detecta** (0 de 1791 frames: otra posición de cámara), así que allí se mide sin ese
  filtro, igual para todos.
- **Regla, fijada antes de ver nada**:
  - un modelo solo se mide en el partido que no ha visto;
  - la nota de cada receta es la media de HOTA@0,5 en los dos partidos;
  - a menos de 0,01, desempata el IDF1 y después los cambios de id.

| Receta | Modelo medido en Gòtics | Modelo medido en prueba1 |
|---|---|---|
| 0 · COCO | D0 | D0 |
| 1 · afinado con la simulación (tanda 4) | D1 | D1 |
| 2 · simulación + margen (tanda 5) | D2 | D2 |
| 3 · COCO → GT real, 40 épocas | D3 (prueba1) | R3 (Gòtics ×2) |
| 4 · tanda 5 → GT real, 40 épocas | D4 | R4 |
| 5 · COCO → real sobremuestreado + 2000 renders con árbitro, 10 épocas | D5 (prueba1 ×4) | R5 (Gòtics ×6) |

Las recetas 3–5 tienen dos clases: jugador y árbitro. Los renders de la tanda 4 se volvieron a etiquetar con el
árbitro, que antes era fondo.

## Resultados

| Receta | Modelo · partido | HOTA | HOTA@0,5 | HOTA@0,75 | IDF1 | DetA | AssA | Cambios de id/jugador |
|---|---|---|---|---|---|---|---|---|
| 0 | D0 · Gòtics | 0,366 | 0,401 | 0,339 | 0,370 | 0,441 | 0,313 | 2,49 |
| 0 | D0 · prueba1 | 0,510 | 0,538 | 0,456 | 0,547 | 0,664 | 0,397 | 11,36 |
| 1 | D1 · Gòtics | 0,393 | 0,442 | 0,352 | 0,430 | 0,538 | 0,296 | 2,69 |
| 1 | D1 · prueba1 | 0,500 | 0,583 | 0,444 | 0,616 | 0,617 | 0,409 | 7,58 |
| 2 | D2 · Gòtics | 0,403 | 0,445 | 0,366 | 0,428 | 0,544 | 0,310 | 2,56 |
| 2 | D2 · prueba1 | 0,501 | 0,560 | 0,451 | 0,569 | 0,635 | 0,401 | 7,58 |
| 3 | D3 · Gòtics | 0,310 | 0,336 | 0,290 | 0,312 | 0,413 | 0,242 | 3,69 |
| 3 | R3 · prueba1 | 0,502 | 0,545 | 0,451 | 0,562 | 0,646 | 0,394 | 6,90 |
| 4 | D4 · Gòtics | 0,362 | 0,394 | 0,332 | 0,383 | 0,552 | 0,246 | 2,99 |
| 4 | R4 · prueba1 | 0,512 | 0,561 | 0,462 | 0,567 | 0,659 | 0,404 | 7,19 |
| 5 | D5 · Gòtics | 0,397 | 0,432 | 0,365 | 0,403 | 0,564 | 0,292 | 2,50 |
| 5 | R5 · prueba1 | 0,515 | 0,564 | 0,471 | 0,576 | 0,672 | 0,401 | 8,42 |

| Receta | Nota: HOTA@0,5 medio | IDF1 medio | HOTA medio |
|---|---|---|---|
| **1 · simulación (tanda 4)** | **0,513** | **0,523** | 0,446 |
| 2 · simulación + margen | 0,503 | 0,499 | 0,452 |
| 5 · COCO + real + simulación | 0,498 | 0,490 | 0,456 |
| 4 · tanda 5 → real | 0,478 | 0,475 | 0,437 |
| 0 · COCO | 0,470 | 0,458 | 0,438 |
| 3 · COCO → real | 0,441 | 0,437 | 0,406 |

**Gana la receta 1.** La 2 quedó a menos de 0,01 y desempató el IDF1. El maestro es el RF-DETR de la tanda 4.

## Ruido de la medida

El mismo D0 en prueba1 dio 0,532 en la sesión y 0,510 en la GPU. Las detecciones de las dos máquinas son casi
iguales (IoU mediana 0,999; confianzas ±0,0006; los embeddings idénticos, coseno 1,0). Con las detecciones de la GPU,
la sesión también da 0,510: la medida es determinista, pero **el tracker amplifica perturbaciones mínimas**.
`scripts/gpu/tanda7_ruido.py` repite la medida con perturbaciones de ese tamaño (confianza ±0,002, ±0,3 px):

| HOTA@0,5 (media ± desviación, 4 medidas) | prueba1 | Gòtics | Media |
|---|---|---|---|
| D0 COCO | 0,533 ± 0,005 | 0,387 ± 0,012 | 0,460 |
| D1 simulación | 0,575 ± 0,009 | 0,438 ± 0,015 | 0,506 |
| D2 simulación + margen | 0,566 ± 0,018 | 0,440 ± 0,008 | 0,503 |

La desviación de la nota media es de ~0,01, así que:

- **La simulación mejora de verdad a COCO** (+0,045, unas 4 desviaciones).
- **Las recetas 1, 2 y 5 están empatadas.** La regla eligió la 1, pero con datos de este tamaño no hay ganador claro
  entre ellas.
- Antes de decidir por diferencias de 0,01–0,02 en estos clips, repetir con perturbaciones.

## Lo que se aprende

1. **Afinar con un solo partido real empeora en el otro.** D3 (COCO → prueba1) baja en Gòtics de 0,401 a 0,336.
   Los «falsos positivos» de D3 son sobre todo gente real que no juega: suplentes y técnicos en la banda del fondo,
   alguien de otra equipación junto a la cámara (~30 px de alto, frente a 47 px de los jugadores). Con un solo
   campo, el modelo no aprende quién juega. La simulación, con gente sin etiqueta en la banda, sí:

   | Gòtics, confianza ≥ 0,5 | Precisión | Recall |
   |---|---|---|
   | COCO | 0,63 | 0,75 |
   | Simulación | 0,81 | 0,79 |
   | Solo prueba1 | 0,57 | 0,82 |

2. **Partir de la simulación y afinar con real** (receta 4) tampoco ayuda: D4 queda por debajo de D2 en Gòtics
   (0,394 frente a 0,445). La mezcla (receta 5) conserva casi todo: mejor DetA en Gòtics (0,564), pero peor AssA.
3. **Fallo de evaluación encontrado y corregido.** RF-DETR con dos clases da a veces la misma caja una vez por clase
   (en D4, partiendo de un modelo de una clase, hasta aparece una tercera clase espuria). Al juntar las clases como
   «persona» quedaban duplicados que rompían la asociación. `eval_detectores.dedup_clases` se queda con la de más
   confianza entre cajas casi idénticas (IoU > 0,9) de clases distintas.
   - D5 en Gòtics pasó de 0,410 a 0,432; R4 de 0,543 a 0,561.
   - Los modelos de una clase no cambian.
   - Se aplica también en `umbral_sim --multiclase`. En esta tanda el umbral se calculó sin la corrección, para no
     mezclar versiones; el efecto es despreciable (< 0,5 % de las cajas de alta confianza).
4. El detector afinado con real no arregla el AssA en Gòtics (0,24–0,29 frente a 0,30–0,31 de los de una clase).
   El cuello de botella sigue siendo la asociación en los agrupamientos.

## Velocidad en Hospitalet (para la tanda 8)

RF-DETR-M a 960 px en una RTX 4090:

| Origen | Velocidad | Límite |
|---|---|---|
| Frames JPEG de 720p | ~39 fps | GPU |
| Cámara A · iPhone HEVC 1080p | 29 fps | decodificar en CPU (33 fps) |
| Cámara B · Nothing H.264 1080p | 45 fps | GPU (decodifica a 52 fps) |

- Los clips de B vienen en vertical con rotación de 90° en los metadatos.
- Hay 2,06 h de vídeo (13 GB): unas 1,3–1,6 h de GPU a 30 fps con un modelo. Decodificar A en la GPU (NVDEC) o en
  paralelo.

## Extra: receta 5 con los dos partidos (T5)

No se mide (ha visto los dos partidos). Se entrenó aparte en la misma máquina porque el ganador tiene una sola
clase y no distingue al árbitro. Es un modelo con todo el GT real + simulación + árbitro. En la tanda 8 servirá
para la clase árbitro y para contrastar las etiquetas del maestro.

- Conjunto: 5.424 imágenes de entrenamiento (prueba1 ×4, Gòtics ×6, 3.600 renders), 129.964 cajas, 4.801 de árbitro.
  Validación: los `valid/` reales (96 imágenes, el último 20 % de cada clip).
- 10 épocas en 40 min (3–4 min por época); mejor mAP EMA 0,616 en la época 5.
- Mejor F1 en esa validación: 0,88 con umbral 0,40 (el de COCO, 0,80 con 0,25). No es una medida: esa validación
  es de los mismos partidos con los que entrenó; solo sirve para alinear sus confianzas.
- Pesos en R2 `rucklab2/tanda7/t7_T5.pth`.

## Coste

- RTX 4090 en un centro de datos del Reino Unido, 0,594 $/h, 80 vCPU.
- Crédito 5,958 → 4,256 $: **1,70 $** con T5 incluido (tope 2 $).
- La misma máquina sigue para la tanda 8 (Hospitalet): ya tiene el entorno y los vídeos. Su gasto se cuenta desde
  4,256 $.
