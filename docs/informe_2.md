# Informe 2 — Equipo, tracker v3, dos cámaras, detector afinado y dorsales

> Estado: 2026-12-01. Rama `claude/adoring-davinci-p3w8ni`. Todas las cifras son **sintéticas**
> (simulador + render). La validación real llegará con tus vídeos y tu exportación de CVAT.

## Resumen

| Mejora | Resultado | Dónde |
|---|---|---|
| **Tracker de campo v3** (covarianza anisótropa) | HOTA 0.27 → **0.30**, IDF1 0.24 → **0.29**, IDs por jugador 5.7 → **2.0** (media de 15 secuencias, 5 escenarios) | §2 |
| **Detector afinado** con renders (cajas de parte visible) | Recall de jugadores tapados al 50–80 %: 0.41 → **0.84**; al 30–50 %: 0.16 → **0.50**; misma precisión | §3 |
| **Clasificador de equipo** por color con rechazo | Acierto 73 % → **98 %** de las detecciones que decide (decide el 74 %) | §1 |
| Todo junto sobre el clip renderizado | HOTA 0.42 → **0.52**, IDF1 0.48 → **0.62** | §4 |
| **Segunda cámara** | Mástil de 5–7 m en la banda opuesta: identidad en el campo **casi ×2**; dorsal legible en el **82 %** de las ventanas de 5 s (61 % con una cámara) | §5 |
| Re-ID por apariencia | **No aporta** todavía (resultado negativo, ver §6) | §6 |

**Recomendaciones para grabar** (de mayor a menor impacto según el laboratorio):
1. Lo más alto posible (3 m → 8 m: HOTA 0.32 → 0.43 con v3).
2. Segunda cámara **en la banda opuesta sobre un mástil de 5–7 m**. Con trípode (2 m) ayuda la mitad.
3. 4K si el móvil lo permite (dorsal legible a más distancia).
4. Paneos suaves y zoom moderado.

![Simulación actual: melé, ruck, touche y juego abierto con cámaras a distintas alturas](img/simulacion_actual.jpg)

## 1. Equipo por color, sin saber los colores

`tracking_lab/team_classifier.py`. Agrupa por color todas las detecciones del clip (k-means, 2 equipos
+ 1 grupo de "otros"). Tres cambios sobre la versión anterior:
- aprende los colores **solo con detecciones limpias**: aisladas, con confianza alta y tamaño suficiente
  (las cajas de un ruck mezclan colores de varios jugadores);
- usa **camiseta y pantalón** (la camiseta sola falla con equipaciones parecidas);
- **rechazo**: si duda entre los dos equipos, devuelve "desconocido" y el tracker no lo cuenta como voto.

| Método | Acierto en las que decide | Cobertura | Error sobre el total |
|---|---|---|---|
| k-means del torso (anterior) | 73 % | 100 % | 27 % |
| limpias + camiseta + pantalón | 95 % | 81 % | 3.9 % |
| **+ rechazo** (por defecto) | **98 %** | 74 % | **1.5 %** |

## 2. Tracker de campo v3: modelar bien el error de posición

**Problema.** Desde una grada baja, la posición en el campo de un jugador se estima con el borde
inferior de su caja. Dos fuentes de error la desplazan **casi solo en la dirección cámara→jugador**:
- los pies tapados en un ruck (el borde inferior "sube" en la imagen y el punto se aleja);
- un error de inclinación del móvil de 0.25° se convierte en ~2.6 m de error en profundidad a 60 m
  con la cámara a 6 m, frente a ~0.3 m de lado.

**Solución.** Cada medida lleva una covarianza alargada en la dirección del rayo de la cámara
(σ·(h²+d²)/h en profundidad y σ·√(h²+d²) de lado). El filtro de Kalman, la asociación y la creación de
tracks la usan. Es solo código: no cambia nada al grabar.

Media de 3 semillas por escenario (120 s cada una), cámara estimada con error realista:

| Escenario | HOTA v2 → v3 | IDF1 v2 → v3 | IDs por jugador v2 → v3 |
|---|---|---|---|
| partido | 0.27 → **0.31** | 0.24 → **0.30** | 6.0 → **2.4** |
| rucks | 0.24 → **0.27** | 0.21 → **0.25** | 6.1 → **1.9** |
| melé | 0.29 → **0.32** | 0.26 → **0.31** | 5.3 → **2.0** |
| touche/maul | 0.31 → **0.35** | 0.29 → **0.35** | 4.9 → **1.8** |
| patadas | 0.23 → **0.25** | 0.20 → **0.23** | 6.0 → **1.9** |
| **media** | 0.27 → **0.30** | 0.24 → **0.29** | 5.7 → **2.0** |

Otras lecturas:
- **Supervivencia tras 1–2 s tapado:** 11 % → **21 %**.
- **Robusto a la calibración:** v3 con la cámara estimada (0.299) ≈ v3 con la cámara perfecta (0.301).
- **Con entradas perfectas** (detecciones y cámara): 0.42 → 0.44 y supervivencia tras ruck 0.49 → 0.58.
- **Altura:** v3 gana sobre todo con cámaras bajas (3 m: 0.27 → 0.32; 5 m: 0.36 → 0.37); a 8–12 m queda igual.
- Detalles numéricos: se usa la actualización de Joseph y un tope de covarianza por congruencia, para
  que las matrices sigan siendo definidas positivas.

## 3. Detector afinado con renders

`tracking_lab/train_detector.py`. 12 clips variados (`rucksim.blender.batch`: escenarios, semillas,
equipaciones, luz y cámaras de 3 a 12 m), 1.440 frames a 960×540 con aspecto de móvil y cajas de la
**parte visible**. YOLO11n con el backbone congelado, 6 épocas en CPU (~45 min). Validación en otro
partido, con otras equipaciones y otra luz (600 frames).

| Visibilidad del jugador | YOLO11n (COCO) | YOLO11s (COCO) | **YOLO11n afinado** |
|---|---|---|---|
| 10–30 % | 0.11 | 0.11 | **0.29** |
| 30–50 % | 0.16 | 0.23 | **0.50** |
| 50–80 % | 0.41 | 0.63 | **0.84** |
| 80–100 % | 0.92 | 0.96 | **0.97** |
| Precisión | 0.94 | 0.92 | 0.92 |

El modelo pequeño afinado supera con claridad al grande sin afinar. Gran parte de la ganancia es de
**definición de caja**: COCO aprende el cuerpo entero y tu etiquetado usa la parte visible.

**YOLO11s afinado, con efectos de móvil como *data augmentation*** (Albumentations: baja resolución,
desenfoque de movimiento y de foco, ruido de sensor, compresión JPEG, exposición, contraste). Mismos
datos y validación que el n:

| Visibilidad | YOLO11n afinado | YOLO11s afinado + efectos de móvil |
|---|---|---|
| 10–30 % | **0.29** | 0.26 |
| 30–50 % | 0.50 | **0.59** |
| 50–80 % | 0.84 | **0.86** |
| 80–100 % | 0.97 | **0.98** |
| Precisión | **0.92** | 0.90 |
| mAP50-95 (validación) | 0.68 | **0.71** |
| Entrenamiento en CPU | 45 min | 1 h 52 min |
| Detección en CPU (960 px) | **50 ms/frame** | 115 ms/frame |

El s encuentra más jugadores medio tapados, pero en el tracking queda **prácticamente igual** (§4).
En CPU no compensa: es 2,3 veces más lento detectando. Ojo: la comparación mezcla dos cambios
(tamaño del modelo y efectos de móvil).

**YOLO11m a 1280 px, entrenado en GPU** (§9): 48 clips nuevos a 1920×1080 (5.760 imágenes, 4 veces
más que antes), 60 épocas sin congelar nada y con efectos de móvil. Los tres detectores se comparan
sobre **el mismo clip de validación renderizado a 1080p** (600 frames, partido no visto):

| Visibilidad | YOLO11n afinado (960 px) | YOLO11s afinado (960 px) | **YOLO11m GPU (1280 px)** |
|---|---|---|---|
| 10–30 % | 0.20 | 0.22 | **0.30** |
| 30–50 % | 0.37 | 0.41 | **0.63** |
| 50–80 % | 0.63 | 0.74 | **0.87** |
| 80–100 % | 0.95 | 0.96 | **0.97** |
| Precisión | 0.93 | 0.90 | **0.98** |
| mAP50-95 (validación) | 0.68 | 0.71 | **0.89** |

El YOLO11m es **mejor en todo a la vez**: encuentra muchos más jugadores tapados y se equivoca menos.
La diferencia es de dato y de resolución más que de arquitectura. Coste: 1 h 50 min de RTX 4090
(~0,77 $). Detectar a 1280 px en la CPU de la sesión cuesta ~0,7 s/frame (medido con otros procesos
en marcha): para un partido entero, la detección irá en GPU.

## 4. Todo junto sobre el clip renderizado

Clip de 20 s (`partido_s0`, frames 840–1440), cámara estimada con error, tracker de campo:

| Detecciones | Tracker | Equipo | HOTA | IDF1 | IDs por jugador | Supervivencia tras ruck |
|---|---|---|---|---|---|---|
| YOLO11s (COCO) | v2 | k-means | 0.42 | 0.48 | 1.8 | 0.39 |
| YOLO11s (COCO) | v3 | limpio | 0.45 | 0.52 | 1.3 | 0.28 |
| **YOLO11n afinado** | **v3** | **limpio** | **0.52** | **0.62** | **1.2** | 0.26 |
| YOLO11s afinado + efectos de móvil | v3 | limpio | 0.51 | 0.59 | 1.2 | 0.45 |
| *perfectas* | v3 | verdadero | 0.88 | 0.87 | 1.1 | 0.70 |

La supervivencia tras ruck sale de muy pocos casos en un clip de 20 s (18–20 jugadores), así que es
poco fiable; la del laboratorio (§2) usa miles.

**El mismo clip renderizado a 1080p** (equipo limpio, histogramas de color, unión offline, cámara con
el ruido simulado de siempre):

| Detecciones | HOTA | IDF1 | Cambios de ID | IDs por jugador |
|---|---|---|---|---|
| YOLO11n afinado (960 px) | 0.55 | 0.66 | 282 | 1.1 |
| YOLO11s afinado (960 px) | 0.53 | 0.61 | 332 | 1.2 |
| **YOLO11m GPU (1280 px)** | **0.69** | **0.75** | **206** | 1.1 |
| + dorsales (§7) | **0.70** | **0.76** | 210 | 1.2 |
| *perfectas* | 0.86 | 0.86 | 148 | 1.1 |

El YOLO11m sube el HOTA **de 0.55 a 0.69**: recorre algo más de la mitad del camino hasta las
detecciones perfectas. Es el mayor salto de toda la sesión.

## 5. Segunda cámara

`tracking_lab/multicam.py`. El tracker de campo acepta varias cámaras sincronizadas: un único
conjunto de jugadores en metros, y cada cámara asocia sus detecciones contra todos. Se mide en la
imagen de la cámara A y **en el campo** (vista cenital: identidad de cada jugador independientemente
de la cámara), que es lo que importa para el análisis.

Lección importante: **sin modelar el error de calibración, la segunda cámara empeora el tracking**.
Las dos cámaras "discrepan" en 1 m o más sobre dónde está cada jugador. Con la covarianza de v3, cada
cámara aporta lo que mide bien.

Media de 5 escenarios (tracker v3, cámaras estimadas con error):

| Cámara B | HOTA en el campo (solo A → A+B) | IDF1 en el campo | Jugadores visibles extra | HOTA imagen A |
|---|---|---|---|---|
| — (solo A, grada 3–8 m) | 0.10 | 0.12 | — | 0.26 |
| **Banda opuesta, mástil 5–7 m** | 0.10 → **0.19** | 0.12 → **0.23** | +5.4 | 0.26 |
| Banda opuesta, grada 3–8 m | 0.10 → 0.17 | 0.12 → 0.21 | +5.7 | 0.26 |
| Detrás de los palos, 5–10 m | 0.10 → 0.15 | 0.12 → 0.19 | +4.2 | 0.26 |
| Misma banda, línea de 22, 3–8 m | 0.10 → 0.15 | 0.12 → 0.18 | +3.2 | **0.28** |
| Detrás de los palos, mástil 5–7 m | 0.10 → 0.14 | 0.12 → 0.18 | +4.2 | 0.25 |
| Banda opuesta, trípode 1.8–2.5 m | 0.10 → 0.13 | 0.12 → 0.15 | +4.9 | 0.24 |
| Detrás de los palos, trípode | 0.10 → 0.12 | 0.12 → 0.15 | +3.9 | 0.25 |

**Dorsal legible** (espalda hacia la cámara, jugador visible ≥ 60 %):

| Cámaras | Frames con dorsal legible | Ventanas de 5 s con alguna lectura, por jugador |
|---|---|---|
| Solo A | 28 % | 61 % |
| A + banda opuesta | **45 %** | **82 %** |
| A + detrás de los palos | 43 % | 82 % |
| A + misma banda, línea de 22 | 35 % | 75 % |

**Recomendación:** si añades una segunda cámara, **en la banda opuesta y sobre un mástil de 5–7 m**.
Ve la cara oculta de rucks y mauls, y la espalda de quien te da la cara. Falta en el simulador:
sincronizar los dos vídeos (palmada o audio) y calibrar cada cámara.

## 6. Re-ID por apariencia: todavía no aporta

Objetivo: distinguir compañeros de equipo, con la misma equipación, por su aspecto (piel, pelo,
botas, complexión). Prueba: 15 candidatos del mismo equipo, azar = 7 %.

> **Corrección.** Las primeras versiones afinadas tenían un fallo: Ultralytics carga los pesos de la
> red con `requires_grad=False` y solo se entrenaban las capas finales. Ya está arreglado y cubierto
> por un test. Las filas marcadas con † se hicieron con el fallo.

| Método | Acierto en el primer candidato | mAP |
|---|---|---|
| Histogramas de color por franjas | **48 %** | **0.65** |
| CNN de ImageNet sin afinar | 24 % | 0.44 |
| CNN afinada, triplete † | 22 % (colapsó) | — |
| CNN afinada, identidad + triplete, BatchNorm congelada † | 26 % | 0.47 |
| CNN afinada, identidad + triplete, **red entera** (8 épocas, 480 pasos) | 33 % | 0.53 |

Arreglado mejora, pero la pérdida apenas baja en 480 pasos: hace falta un entrenamiento mucho más
largo, mejor en GPU, para saber hasta dónde llega.

Dentro del tracker v3, con el detector afinado, los histogramas **no mejoran** (HOTA 0.52 sin
apariencia, 0.49 con ella, 0.52 usándola solo con detecciones aisladas). Los recortes de jugadores
medio tapados mezclan colores de varios. Conclusión: con equipaciones idénticas, la señal de identidad
que funciona es el **dorsal**. El re-ID queda aparcado hasta tener datos reales y personas más
realistas, cuyas diferencias entre compañeros sí existirán.

## 7. Dorsales

- **Generador sintético** (`rucksim/blender/dorsal_dataset.py`): grupos de jugadores de dos equipos con
  números 1–23, 29 fuentes y tamaños aleatorios, posturas y orientaciones variadas. El dorsal tiene su
  propio índice de objeto, así que se sabe **exactamente cuántos píxeles del número se ven**.
- **Lector** (`tracking_lab/dorsal.py`): a partir del recorte del torso responde si se lee o no, las
  decenas (ninguna, 1, 2) y las unidades (0–9), así que también lee números que no ha visto. Se
  entrena con efectos de móvil: resolución, desenfoque, ruido, compresión y exposición. Para el
  tracker importa la precisión: solo se usan las lecturas con confianza alta.

![Conjunto de dorsales: número exacto y si se lee o no](img/dorsales_ejemplo.jpg)

**El lector.** 1.044 imágenes de grupos de jugadores (800 renderizadas en GPU), de las que salen
5.437 recortes de entrenamiento (2.933 legibles) y 959 de prueba, de grupos no vistos.
Primero había que arreglar el mismo fallo que el re-ID (§6): la red base no se entrenaba. Ya arreglado,
el tamaño del recorte es lo que más pesa:

| Recorte del torso | Acierto del número (legibles) | Precisión / cobertura con confianza ≥ 0.9 |
|---|---|---|
| 64 px | 28 % | 83 % / 4 % |
| **128 px** | **72 %** | **95 % / 52 %** |

**Sobre el clip de validación**, con las detecciones reales:

| Clip | Detecciones con lectura (conf. ≥ 0.9) | Lecturas correctas |
|---|---|---|
| 540p, YOLO11n | 7.8 % | — |
| **1080p, YOLO11m** | **16 %** | **93 %** |

A 540p casi no se lee nada y el tracking no cambia. A 1080p, con el detector grande, sale una lectura
buena en una de cada seis cajas, que en un track de 10 s son decenas de lecturas.

**Uso en el tracker.** Dos niveles:
1. **Votos por track** (ya existía): el dorsal de un track es la mayoría de sus lecturas; sirve para
   recuperar a un jugador perdido y para la unión offline.
2. **Identidad global por dorsal** (`tracking_lab/identidad_dorsal.py`, nuevo): equipo + dorsal es
   único en el partido. Se parte un track donde sus lecturas cambian de forma consistente de un dorsal
   a otro (un intercambio que el tracker no vio), cortando en el frame en que dos cajas se cruzan, y se
   encadenan los tramos con el mismo equipo y dorsal que no coinciden en el tiempo. Una lectura falsa
   no rompe nada: si su dorsal ya lo lleva otro track a la vez, el corte se deshace.

| Clip 1080p, YOLO11m | HOTA | AssA | IDF1 |
|---|---|---|---|
| Sin dorsales | 0.694 | 0.585 | 0.750 |
| Votos por track | 0.698 | 0.592 | 0.750 |
| **+ identidad global** | **0.704** | **0.601** | **0.757** |

Ganancia real pero pequeña. El diagnóstico con la verdad explica por qué:
- Los intercambios **largos** (dos jugadores que se cambian el track durante segundos) sí se corrigen.
- La mayoría de los errores que quedan son **parpadeos de pocos frames dentro de un ruck**: un track
  salta a otro jugador y vuelve. Ningún dorsal se lee ahí.
- El **equipo** es el otro cuello de botella: con jugadores tapados el clasificador de color decide
  menos (42–52 %) y acierta menos (85–91 %), y un tramo con el equipo mal no encuentra su identidad.

En un partido entero, con dorsales leídos a lo largo de 80 minutos, este paso es el que mantendrá las
identidades. En 20 s se ve poco.

## 9. GPU alquilada (vast.ai)

Claude se conecta solo, sin SSH. Por la API de vast.ai alquila, mira y destruye la máquina. Dentro de
ella, un agente pequeño detrás de un túnel HTTPS recibe el código, ejecuta las órdenes y devuelve los
resultados. La clave de la API la guardaste tú en un formulario seguro y Claude nunca la ve. La máquina
alquilada no tiene ningún token de GitHub y se destruye sola a las 8 h. Detalles en
`docs/gpu_vastai.md`.

**Primera tanda** (RTX 4090 en Finlandia, 32 vCPU, 0,42 $/h): **3 h 55 min, 1,60 $** de un tope de 3 $.
Se hizo:
- el render a 1080p de 48 clips (6.360 frames);
- el YOLO11m (§3);
- la comparación de detectores (§4);
- las imágenes de dorsales;
- 6 clips a 30 fps para la calibración (§8).

En la CPU de la sesión habrían sido más de 100 h.

Aceleración medida con las mismas órdenes frente a la CPU de la sesión (4 vCPU):

| Trabajo | Aceleración |
|---|---|
| Render 960×540 | ×7 |
| Render 1920×1080, 5 procesos en paralelo | **×86** |
| Imágenes de dorsales | ×14 |
| Entrenar YOLO11s | **×145** |
| Detectar con YOLO11n | ×6 |

Dos lecciones:
- el *denoise* de Blender iba por defecto en la CPU (con él en GPU, ×2,5);
- un solo proceso de render no llena la GPU, y con 5 en paralelo llega al 97 %.

## 10. Decisiones de esta sesión

- **Realismo v2** (personas realistas con MPFB2, movimiento capturado, contacto entre cuerpos, entorno
  fotográfico) **después de lo inmediato**, en paralelo con la **calibración automática por las líneas
  del campo**.
- **Efectos de cámara de móvil** como *data augmentation* (Albumentations) y en el posprocesado temporal
  de los clips, no en el render. En el render solo quedaría el desenfoque de cada jugador por su propio
  movimiento y la profundidad de campo.
- **Movimiento real** en tres capas: captura de movimiento libre (CMU) para correr y andar; poses de
  contacto hechas a mano con restricciones; y, más adelante, movimientos de rugby extraídos de tus
  vídeos (mejor aún: una sesión grabada a propósito, de cerca y en 4K).
- **GPU alquilada** (§9): se usó ya en esta sesión, con tu autorización y un tope de 3 $. Gasto real
  1,60 $. Queda como herramienta habitual para render, entrenamiento y detección a 1280 px, siempre
  preguntando antes de alquilar.

## 11. Siguientes pasos

1. Cerrar este bloque: YOLO11s con efectos de móvil, lector de dorsales y su uso en el tracker, vídeo
   comparativo nuevo.
2. **Calibración automática por las líneas del campo** (imprescindible para usar el tracker de campo en
   vídeo real) + **realismo v2**.
3. Con tus datos: calibrar el simulador, primer test real, pre-anotación para CVAT.
4. Seguimiento global del partido (15 por equipo, dorsales únicos, cambios), y después el análisis:
   posiciones, mapas de calor, eventos.

## 12. Lo que necesito de ti

1. **Vídeos de tus partidos** (calidad original, no por WhatsApp), con los minutos donde haya buenos
   ejemplos de placajes, rucks o touches cerca de la cámara.
2. La **exportación de CVAT** de lo que ya tengas etiquetado (CVAT for video 1.1), aunque sea parcial.
3. **Modelo de móvil, resolución y fps** a los que grabas.
4. Si tienes una **GPU NVIDIA** en casa, o prefieres alquilar unas horas cuando llegue el momento.
