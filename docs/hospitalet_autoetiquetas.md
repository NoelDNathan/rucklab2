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

## 4. Equipos

El equipo del tracker sale de agrupar colores por trozo. Contraste independiente: mediana de R − B de los torsos de cada
pista con un umbral de Otsu por vídeo. **Coinciden en el 92 % de las pistas** (3.347 de 3.630).

En 16 discrepancias revisadas a ojo: unas veces acierta el color, otras el tracker; varias pistas mezclan a dos
jugadores (cambio de identidad del tracker) y aparece un **tercer equipo verde y blanco** (< 1 % de los recortes; quizá
suplentes o gente de otro partido). En el CVAT, donde discrepan, `team = ?` y fiabilidad baja.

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

## 6. Alumno S1 (medido en prueba1 y Gòtics)

Pendiente: se entrena en la GPU (maestro + Hospitalet + 2.000 renders, 8 épocas) y se mide con la regla de la tanda 7
frente a la receta 1.

## 7. Coste

Tandas 7–9 en la misma máquina, tope total 5 $. Hasta las 13:42: 3,38 $ (crédito 5,958 → 2,580).
