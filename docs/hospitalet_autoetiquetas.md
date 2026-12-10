# Autoetiquetas de Hospitalet (tandas 8 y 9)

Partido del 14-11-2026, dos cámaras en bandas opuestas: A = iPhone en alto (`1era parte`, `2da parte A`), B = Nothing a
ras de campo (17 clips `VID…` y `2nda Parte B`). Sin GT: todo lo de aquí son **autoetiquetas**, no validadas por una
persona. El tramo reservado para el examen final (17:45:00–17:47:30, margen incluido) no se ha decodificado ni entra en
nada (`EXCLUIR` en `hosp_pasada.py` y `hosp_cvat.py`, comprobado con el tiempo real de cada frame).

## 1. Pasada del maestro (tanda 8)

`scripts/gpu/hosp_pasada.py` + `hosp_track.py` en una RTX 4090 (centro de datos, 0,594 $/h):

- Detector: receta 1 de la tanda 7 (RF-DETR-M afinado con la simulación, `docs/detectores_reales.md`), umbral bajo
  (0,1) y confianzas alineadas; T5 (dos clases) como voto de árbitro.
- Tracker v3 por trozos de 60 s con 2 s de solape, encadenados por solape de cajas; equipo por trozo (2-means de color)
  ordenado igual en todo el vídeo.
- Por caja: embedding del re-ID `clean`, histograma, región de color; cada 15 frames, recorte del torso (cajas ≥ 110 px)
  y lectura del dorsal.
- 20 vídeos, ~222.000 frames, 4,28 millones de cajas en pistas. 40 fps en total (5 procesos).

Problemas encontrados y resueltos (detalle en `CLAUDE.md`): bloques de 4 KB a cero en los tres vídeos largos (paquetes
rotos: se saltan y sus frames quedan fuera de toda etiqueta), huecos dentro de un trozo en el tracker, y el agotamiento
de hilos de PyAV con muchos procesos.

## 2. Conjunto del alumno (tanda 9)

`scripts/gpu/hosp_alumno_datos.py`: 1 frame por segundo de cada vídeo.

| | imágenes | cajas | árbitro |
|---|---|---|---|
| entrenamiento | 5.644 | 94.974 | |
| validación (último 20 % de cada vídeo) | 1.413 | 23.532 | |
| total | 7.057 | 118.506 | 903 |

- **Positivos**: pistas de ≥ 1 s con equipo decidido o árbitro (T5 lo ve árbitro el 60 % de las veces). Huecos de ≤ 5
  frames interpolados.
- **Dudas tapadas** (difuminadas en la imagen): el resto de pistas y las detecciones del maestro (conf ≥ 0,2) que no son
  ningún positivo. Así el alumno no aprende ni que son jugadores ni que son fondo.
- **Revisión a ojo** de imágenes al azar: los jugadores están bien marcados. Fallos vistos:
  - **Espectadores pegados a la cámara** (cabezas, sudaderas «STAFF») marcados como jugador: 0,34 % de las cajas
    positivas, en pistas de caja mediana ancha (ancho/alto > 0,7, alto > 150 px; un jugador de pie da 0,3–0,4).
    Revisadas 15 a ojo: 13 espectadores, 2 jugadores (altos, quedan fuera de la regla). `hosp_cvat.cerca_camara` los
    quita del CVAT y `hosp_alumno_filtrar.py` del conjunto antes de entrenar F (S1 se entrenó con ellos).
  - **Árbitro casi siempre sin etiqueta de árbitro**: 903 cajas en 7.057 imágenes. Por la regla del 60 % de T5, el resto
    va como jugador (si el tracker le dio equipo) o tapado.

## 3. Dorsales

El lector de la tanda 8 (entrenado con renders) no servía en real: daba «13» en 107 pistas y nunca leía 6 ni 15–19.

- 40 hojas de 30 recortes de torso (por pista, los más legibles según el lector y algunos al azar), leídas por
  8 subagentes (1.200 recortes, «null» si hay duda): **195 legibles (16 %)**. Comprobé una hoja a mano: coincide.
- El lector actual coincidía con ellos en el 41 % de los que daba por legibles.
- Afinado con esas lecturas (`dorsal_consulta afinar`, validación por pistas apartadas, solo 36 legibles: ±0,08):

| confianza ≥ 0,9 | precisión | recall en legibles |
|---|---|---|
| lector de la tanda 8 | 0,54 | 0,19 |
| afinado (`outputs/modelos/dorsal_hosp`, R2 `rucklab2/modelos/dorsal_hosp/`) | 0,71 | 0,42 |

- Releídos los 149.627 recortes (`hosp_dorsal_releer.py`, 2,4 min en CPU). Número por pista solo con ≥ 3 lecturas
  seguras y ≥ 70 % de acuerdo: **456 pistas con dorsal**, repartidos del 1 al 19.

### 3.1 Cortar y unir pistas por dorsal (`tracking_lab/hosp_dorsal_unir.py`, CPU)

Un mismo dorsal en varias pistas del mismo equipo es la misma persona (cada equipo lleva números distintos). Pasos:

1. **Solo lecturas limpias**: la caja no comparte más del 20 % de su área con otra. Los conflictos (dos números en una
   pista, o dos pistas a la vez con el mismo número) eran casi todos **contaminación del recorte**: el torso de quien
   está detrás o delante deja ver la espalda del vecino. Con lecturas limpias, los conflictos de la 1.ª parte pasan de
   31 a 8.
2. **Cortar** una pista con dos números en el frame de más solape con otra caja entre la última lectura de uno y la
   primera del otro (recursivo; cada lado con ≥ 3 lecturas y ≥ 80 % de pureza).
3. **Recortar solapes**: dos trozos del mismo (equipo, número) que coinciden más de 15 frames, si solo uno tiene
   lecturas dentro del solape, el otro pierde ese tramo (y lo que sigue pasa a ser otra pista).
4. **Unir** por (equipo, número), de más a menos apoyo; si siguen chocando en el tiempo, pierden el número.

| | antes | después |
|---|---|---|
| pistas con número | 370 | 109 |
| jugadores con número (vídeo × equipo × número) | 126 | 109 |
| conflictos | 52 | 0 |

32 cortes, 23 recortes de solape, 25 conflictos quitados y 244 trozos unidos en 45 identidades. En la cámara A, la
1.ª parte queda con 21 identidades con número (naranja 1–13, 15, 18; negro 6: equipación oscura, se lee mal). Tiempo de
jugador con número: 13–16 % en A.

Revisión a ojo de las uniones: ~7 % de los trozos unidos muestran otro número. El parecido de los embeddings no sirve
para filtrarlas (AUC 0,67 entre trozos unidos y trozos de números distintos).

## 4. Equipos

El equipo del tracker sale de agrupar colores por trozo. Contraste independiente: mediana de R − B de los torsos de cada
pista con un umbral de Otsu por vídeo. **Coinciden en el 92 % de las pistas** (3.347 de 3.630).

En 16 discrepancias revisadas a ojo: unas veces acierta el color, otras el tracker; varias pistas mezclan a dos
jugadores (cambio de identidad del tracker) y aparece un «tercer equipo verde y blanco» (< 1 % de los recortes), que
resultó ser **el árbitro** (§4.1). En el CVAT, donde discrepan, `team = ?` y fiabilidad baja.

### 4.1 Árbitro (`tracking_lab/hosp_arbitro.py`)

El árbitro de Hospitalet viste camiseta de aros verdes y blancos, de un verde apagado (H 46–62, S 35–55 en HSV de
OpenCV): con S ≥ 25 y V ≥ 70 se separa bien de naranja y negro. Medido en el centro de los recortes de torso y en todas
las cajas de las fotos (cada 300 frames).

- T5 (voto del detector de dos clases) cubre al árbitro en el 13–16 % de los frames; T5 o verde, en el 19 %. En las
  fotos aparece en el 23–38 %: sus pistas son impuras (se mezcla con jugadores en los contactos).
- Añadir pistas solo por el verde: ~50 % falsas (protectores de los postes, jugadores, un espectador). No se usa.
- Regla final: árbitro = T5 (≥ 2 votos, ≥ 60 % árbitro) **menos** las pistas sin verde (≥ 2 muestras y verde < 2 %),
  que pasan a jugador con `team = ?` y fiabilidad baja: 126 pistas de árbitro en el CVAT v2.

## 5. Exportación a CVAT for video 1.1

`python -m tracking_lab.hosp_cvat` (`--colores`, `--dorsales`, `--color-pistas`; `--paso N` para tareas con salto de
frames). Un zip por vídeo con `annotations.xml`; en R2 `rucklab2/tanda9_cpu/` (privado, nunca en git).

- Esquema de Gòtics: `player` (`team`: naranja / negro / ?, `number`) y `referee`, más `fiabilidad` (alta / media /
  baja). `etiquetas_cvat.json` lleva las etiquetas para pegarlas en «Raw» al crear la tarea.
- **Frames absolutos** (como la exportación de Gòtics con `step=10`), sin los paquetes que la lista de edición descarta.
- Fotogramas clave adaptativos: la interpolación de CVAT se separa como mucho 3 px de la caja del tracker (comprobado
  reconstruyendo como CVAT). 1,85 millones de claves para 4,28 millones de cajas.
- Huecos de más de 5 frames: caja `outside`.
- 7.383 pistas (fiabilidad: 4.311 alta, 1.125 media, 1.947 baja); 158 de árbitro; 456 con dorsal.
- **Rotación de los Nothing**: los `VID…` están grabados en vertical con metadato de 90°. Las cajas van en el frame
  girado (1920×1080). Si tu CVAT muestra esos vídeos en vertical, usa la variante `cvat_v1_sin_rotar/` (cajas en el
  frame guardado, 1080×1920).
- Para revisar: empezar por fiabilidad baja y `team = ?`; las pistas se cortan en los contactos (una persona = varias
  pistas), así que unir identidades es parte de la revisión.

**v2** (`outputs/hospitalet_cvat/v2` y `v2_sin_rotar`): pistas cortadas y unidas por dorsal (§3.1, `pista_numero`) y
árbitro con la regla del verde (§4.1, `--verde-pistas`). 7.244 pistas (4.147 alta, 1.111 media, 1.986 baja), 126 de
árbitro, 109 con dorsal; 1,85 millones de claves para 4,28 millones de cajas.

## 6. Alumno S1 (medido en prueba1 y Gòtics)

S1 = RF-DETR-M desde la receta 1, afinado con el maestro en Hospitalet + 2.000 renders (8 épocas). Medido con la regla
de la tanda 7 (media de HOTA@0,5 de los dos clips; empate si < 0,01):

| clip | receta 1: HOTA@0,5 / IDF1 | S1: HOTA@0,5 / IDF1 |
|---|---|---|
| Gòtics | 0,442 / 0,430 | 0,378 / 0,374 |
| prueba1 | 0,583 / 0,616 | 0,533 / 0,532 |
| media | **0,513 / 0,523** (5,1 cambios de id) | 0,456 / 0,453 (7,2 cambios de id) |

**El alumno pierde por 0,06**: aprender de las etiquetas del maestro en otro partido empeora al detector en los
partidos que se miden. El modelo final F (lo mismo + el GT de prueba1 y Gòtics) solo se entrenaba si S1 ganaba: no se
entrenó. Los espectadores junto a la cámara son el 0,34 % de las cajas y no explican una caída así. El maestro sigue
siendo la receta 1. El conjunto del alumno se puede regenerar con
`hosp_alumno_datos.py`; resultados en R2 `rucklab2/tanda9/`.

## 7. Coste

Tandas 7–9 en la misma máquina (RTX 4090, centro de datos del Reino Unido, 0,594 $/h), tope total 5 $:
crédito 5,958 → 1,833, **4,13 $**. Instancia destruida.

## 8. Prueba de dos cámaras (`tracking_lab/hosp_dos_camaras.py`, CPU)

Objetivo: emparejar las pistas de A (en alto) y B (a ras de campo, en la banda opuesta) para pasar dorsales de B a A.
Tramo: 1.ª parte, `VID20261114173521` (184 s; A 341–525 s), fuera del margen del examen. Un frame de cada 3 (10 fps).

1. **Semilla a mano** en un instante (A 420 s ↔ B 78,9 s): el árbitro, el jugador que salta a por el balón, la línea
   blanca transversal (las dos rectas como restricción) y, con eso fijo, búsqueda de la 4.ª pareja. Las tres mejores
   hipótesis coinciden en 12 parejas de jugadores (homografía del suelo A→B).
2. **Movimiento de cada cámara** (ORB sobre el fondo + RANSAC): 2 fallos en 1.840 frames de A, ninguno en B. B gira
   mucho siguiendo el juego (~600 px/s).
3. **Seguimiento**: H(t+1) = M_B · H(t) · M_A⁻¹ y emparejamiento húngaro de los pies.

Comprobación sin GT: emparejar **sin mirar el equipo** y medir cuántas parejas coinciden en equipo (al azar ≈ 0,5; con
errores de equipo de ~8 %, el máximo real ronda 0,9–0,95).

| tramo de B | parejas por instante (mediana) | acuerdo de equipo |
|---|---|---|
| 40–80 s (semilla en 78,9 s) | 8–13 de ~13 personas en B | 0,83–0,97 |
| resto | 0–10 | 0,49–0,81 |
| total | 5 | 0,74 |

- **Con una semilla, la correspondencia aguanta unos 40 s hacia atrás, pero apenas unos segundos hacia delante**
  (de 80 a 90 s ya baja a 0,67); después deriva (se acumulan los errores del movimiento) y empareja a gente
  equivocada.
- Lo que falló:
  - Reajustar la homografía entera con los pies emparejados la estropea: B está a ras de suelo y, al fondo, 1 px de
    altura ≈ 2 m de profundidad; el ajuste queda mal condicionado. Ahora solo se corrige un desplazamiento mediano en la
    imagen de B.
  - Relocalizar buscando la corrección que más parejas da: más parejas, pero acuerdo de equipo 0,6 (al azar). Sin un
    ancla fija, los jugadores solos no bastan.
  - Un coste anisótropo en la imagen de B (poca tolerancia vertical): igual.
- El 21–30 % de las cajas no tiene equipo de pista: se usa el de la caja o «?» como comodín.
- Las pistas de B son impuras (la B54 lleva a tres personas en 40 s; la lectura «#1» es de la primera): el número hay
  que pasarlo **por instante**, no por pista entera. La comprobación por dorsales casi no tiene datos (B: 274 lecturas
  limpias en todo el clip; 1 instante con número en las dos cámaras).

**Para que funcione** hace falta un ancla que no derive: calibrar cada cámara con el campo (líneas, palos; en B solo se
ven las transversales casi verticales y los palos) o semillas cada ~30 s. Potencial: B tiene número en el 25 % del
tiempo de jugador de este clip, frente al 13 % de A.

### 8.1 Segundo intento: que aguante los 184 s, y cuánto daría

Criterio fijado antes de probar: acuerdo de equipo ≥ 0,9 en todo el tramo. **No se alcanza**:

| intento | acuerdo de equipo |
|---|---|
| semilla + movimiento entre frames (arriba) | 0,74 |
| registro contra fotogramas clave (SIFT, sin acumular deriva) | igual |
| reajuste global de H con las parejas de todo el tramo llevadas al instante de la semilla (Cauchy, 6 vueltas) | 0,76 (40–80 s: 0,88–0,97; 150–180 s: 0–0,46) |
| movimiento medido solo con puntos del suelo (exacto aunque la cámara se desplace) | 0,74: en A solo se registró 1 clave de 365 (césped seco sin textura útil); en B, 106 |
| anclas por dorsal (mismo número y equipo en las dos cámaras) | solo 2 jugadores (#7 y #12 naranja) en 184 s: no bastan |

- Visto en la imagen: en los tramos malos los pies de A proyectados caen fuera del encuadre de B. B gira ~90° (de la
  grada a la zona de marca) y hace mucho zoom (los palos, a ~60 m, ocupan ~400 px: ~4×); si además quien graba se
  mueve por la banda, el movimiento medido con el fondo (árboles, edificios) no vale para el suelo.
- **Ganancia medida** en la ventana donde la calibración sí vale (40–80 s): 9 parejas de pistas A↔B (≥ 1 s, mayoría en
  las dos), **1 pista de A recibe número de B** (#12 naranja), 0 uniones, 0 conflictos.
- **Techo con una calibración perfecta** en los 184 s: B tiene número en 11 de sus 183 pistas (17 % del tiempo de
  pista) y A en 12 de 196 (12 %). Números solo vistos en B: 2, 10, 14 y 15. Como mucho ~11 pistas de A ganarían
  número en 3 min, y casi no hay conflictos que corregir (las dos cámaras casi nunca leen al mismo jugador). En los
  ~31 min de solape serían como mucho del orden de 100 pistas, y solo si la calibración aguantase todo el tiempo.
- Lo que queda: calibrar cada cámara contra el modelo del campo (líneas + palos, posición de B libre). En este campo
  las líneas apenas se ven sobre el césped seco: mucho trabajo y sin garantía. No se ha gastado GPU en extraer los
  31 min.

## 9. Re-ID con identidades por dorsal (CPU, 2026-12-09/10)

Idea: el re-ID de la tanda 6 falló por un atajo (positivos del mismo tramo = mismo fondo). Un mismo (equipo, número)
es la misma persona en todo el partido, así que los dorsales dan positivos de otros minutos, cámaras y sitios, y
negativos entre compañeros con la misma camiseta.

1. **Conjunto** (`tracking_lab/hosp_reid_datos.py`): recortes de cuerpo entero de las pistas con número en las fotos
   de la pasada (una cada 10 s) y en el tramo de dos cámaras (uno por segundo), sin el margen del examen. La hoja de
   revisión mostró camisetas del otro equipo dentro de las identidades (pistas impuras): se exige que el equipo de la
   caja coincida con el de la identidad, y ≥ 10 recortes. Quedan **1.601 recortes de 23 jugadores** (16 naranjas y
   7 negros; 19 vistos en varios vídeos). R2 `rucklab2/reid_dorsal/`.
2. **Entrenamiento** (`tracking_lab/train_reid_dorsal.py`): `clean` afinado (DINOv2-small, 6 bloques), SupCon +
   triplete blando y los aumentos de la tanda 6; lotes de 16 identidades (primero compañeros del ancla) × 4 recortes de
   vídeos e instantes distintos. En CPU ~2 s/paso; un reinicio del contenedor lo cortó en el paso 1.175 y se usó el
   del paso 1.000 (sin elegir entre puntos de control).
3. **Medida** (`tracking_lab/eval_reid_dorsal.py`, solo medir): el sistema de la tanda 7 con la receta 1 y solo el
   re-ID cambiado (con `clean` reproduce exactamente la tabla de la tanda 7). Resultados en
   `docs/tracking/real_reid_dorsal.json`.

| | `clean` | dorsales (paso 1.000) |
|---|---|---|
| acierto a la salida de los grupos, simulación (240 casos) | **0,679** | 0,658 |
| acierto a la salida, prueba1 + Gòtics con GT (110 casos) | **0,609** | 0,536 |
| v3: HOTA@0,5 medio | **0,513** | 0,501 |
| v3: IDF1 medio | **0,523** | 0,504 |
| v3 + grupos: HOTA@0,5 / IDF1 medios | **0,512 / 0,526** | 0,498 / 0,497 |

**Empeora en todo.** Por partido: prueba1 salida 0,54 → 0,42, IDF1 0,616 → 0,587; Gòtics salida 0,66 → 0,63, IDF1
0,429 → 0,420. Lo más probable: 23 identidades, casi todas con la misma camiseta naranja y la misma luz, enseñan a
distinguir a *estos* jugadores y el modelo pierde lo general de `clean`. Más recortes (GPU, un frame por segundo) no
añaden identidades, que es lo que falta: no se ha gastado GPU. Con `clean`, el acierto a la salida en el vídeo real
es 0,61 (0,54 en prueba1), peor que en la simulación (0,68).

## 10. ¿Cómo de buenas son las etiquetas? Estimación sin GT (CPU, 2026-12-10)

Hospitalet no tiene GT. `tracking_lab/hosp_estimacion.py` compara con los dos partidos etiquetados, pasados por el
mismo sistema (receta 1 + v3 + `clean`), usando indicadores que se calculan igual en los tres. Solo se mide. Cifras
en `docs/tracking/hosp_estimacion.json`.

**Dificultad de las imágenes:**

| | prueba1 | Gòtics | Hospitalet A | Hospitalet B |
|---|---|---|---|---|
| personas con caja por frame (mediana) | 24 (GT 26) | 24 (GT 23) | 21–22 | 15–26 (20 en `2nda Parte B`) |
| alto de caja (mediana) | 55 px | 58 px | 102–121 px | 89–166 px |
| cajas que tocan a otra | 0,65 | 0,72 | 0,64–0,66 | 0,57–0,71 |
| cortes de pista por persona y minuto | 2,6 | 3,1 | 2,8–3,1 | 2,3–6,5 (la cámara sigue el juego: entran y salen) |
| con GT: recall / precisión de las cajas (IoU 0,5) | 0,84 / 0,92 | 0,80 / 0,76 | — | — |
| con GT: HOTA@0,5 / IDF1 (tanda 7) | 0,583 / 0,616 | 0,442 / 0,430 | — | — |

Los mismos agrupamientos que en los partidos medidos, con cajas el doble de grandes.

**¿Sigue la pista al mismo jugador al cabo de Δt?** En prueba1 y Gòtics se mide con el GT. En Hospitalet se mide
como acuerdo entre dos lecturas limpias del dorsal de la misma pista. Cada pista pesa lo mismo. Para comparar con las
lecturas, que solo existen con la caja aislada, en los partidos medidos se usan solo cajas aisladas en los dos
extremos.

| Δt | prueba1 (GT) | Gòtics (GT) | Hospitalet A (dorsal) | Hospitalet B (dorsal) |
|---|---|---|---|---|
| 0,5–2 s | 0,94 | 0,94 | 0,89 | 0,88 |
| 2–5 s | 0,79 | 0,64 | 0,83 | 0,84 |
| 5–10 s | 0,63 | 0,40 | 0,72 | 0,76 |
| 10–20 s | 0,50 | 0,18 | 0,63 | 0,59 |
| 20–40 s | 0,44 | 0,16 | 0,40 | 0,38 |
| 40–80 s | — | — | 0,34 | 0,20 |
| 80–160 s | — | — | 0,24 | 0,13 |

En Hospitalet hay 327 pistas en el primer intervalo (A) y 18 en el último. Los errores del lector bajan las cifras de
Hospitalet unos 0,05–0,10 (lo que falta para 1 a Δt corto). En cambio, las pistas con lecturas son de jugadores
grandes, de espaldas y a ratos aislados: un sesgo a favor.

**Revisión a ojo** de 6 fotos al azar (4 de A, 2 de B):

- En juego abierto y en las paradas, casi todos los jugadores tienen caja y el equipo bien.
- Fallos:
  - montones (rucks, maul, melé): cajas que juntan o duplican, equipo sin decidir;
  - anochecer con movimiento en A: 1–2 jugadores naranjas con el equipo cambiado por foto;
  - alguna persona de la banda o que pisa el campo (entrenador, fisio, suplente) marcada como jugador.

**Estimación:**

- **Cajas:** como en prueba1 o algo mejor (recall ~0,85, precisión ~0,9). Peor en montones y en el anochecer de A.
- **Equipo:** bien en ~92 % de las pistas (acuerdo entre el tracker y el color, §4). Los montones quedan con `?`.
- **Identidad en ventanas de 30 s:** del orden de prueba1 (HOTA@0,5 ~0,55–0,6, IDF1 ~0,55–0,65), muy por encima de
  Gòtics. Una pista sigue en el mismo jugador ~7 de cada 10 veces a los 10 s y ~4 de cada 10 a los 30 s.
- **Identidad a lo largo del partido:** sin dorsal, cada jugador queda repartido en muchas pistas (en la 1.ª parte de A,
  ~2.000 pistas para ~32 personas en 47 min). Con nombre (dorsal) solo el 13–16 % del tiempo de jugador en A, con
  ~7 % de uniones equivocadas.
