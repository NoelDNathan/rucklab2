# Identidad probabilística: resultados (plan `docs/plan_identidad.md`, 2026-12-10)

Objetivo: más identidad correcta (equipo + dorsal) en Hospitalet, para sacar mejores etiquetas. Todo lo que se ajusta
sale del partido de entrenamiento del laboratorio, de los clips ELEGIR del render o de datos sin etiquetas. prueba1 y
Gòtics solo se miden, una vez por variante elegida.

## Fase 0. Bancos

### Laboratorio: 3 partidos de 10 min con pruebas simuladas (`tracking_lab/ident_lab.py`)

- `partido_s7100/7101/7102`: 18.000 frames a 30 fps, 1280×720; 15 + 15 jugadores (dorsales 1–15), árbitro y dos
  jueces de línea. Cámara A como la de Hospitalet (4–8 m de alto, 3–10 m detrás de la banda) y B en la banda opuesta
  (1,8–2,5 m). Solo cajas (`rucksim.boxsim`), sin render.
- **Ruido de detección ajustado a la receta 1** (RF-DETR afinado de la tanda 4 sobre los 8 clips de render;
  `ident_lab ruido`, `outputs/ident/ruido_receta1.json`). Se añadió a `DetectorNoise` el parámetro `pile_extra`: cajas
  sobrantes en los montones (medio cuerpo o unión de dos), persistentes, con un generador aparte. Con el ruido por
  defecto y con `YOLO11M_1080`, la salida no cambia. Pérdida del ajuste 0,068 (0,068 con otra semilla).

  | | recall | precisión | IoU | sobrantes en montones / frame |
  |---|---|---|---|---|
  | receta 1 (render) | 0,74 | 0,86 | 0,82 | 1,01 |
  | laboratorio | 0,68 | 0,88 | 0,80 | 1,06 |

- **Pruebas simuladas** (`outputs/ident/pistas.json`):
  - **re-ID:** prototipo por jugador + ruido lento (AR(1), τ = 3 s) + ruido blanco, σ = 2,0, k_id = 0,4.
    - Primer intento: solo σ, con τ = 4 s. El acierto a la salida se quedaba en ~0,70 para cualquier σ: el ruido
      lento hace de firma a corto plazo.
    - Por eso se calibraron σ, τ y k_id juntos contra dos objetivos: acierto a la salida de los grupos (0,68, `clean`
      en el render) y AUC entre compañeros a ≥ 30 s (0,57–0,60, `clean` en Hospitalet). Con τ corto, los dos se
      mueven a la vez.
    - Resultado: **0,678 y 0,585**.
  - **Dorsal:** legible si el dueño se ve de espaldas, visible ≥ 60 % y caja ≥ 100 px. El lector se confunde como el
    de Hospitalet, y cuando las cajas se solapan lee al vecino.
    - Medido: precisión con confianza ≥ 0,9 de 0,66–0,68.
    - De esas lecturas, solo el 57–60 % es del dueño de la caja.
  - **Color de equipo:** 0,90 de acierto (objetivo 0,92).
- **Tramos** (`ident_lab tramos`, `outputs/ident/tramos_largos.json`): pistas de v3 cortadas al entrar y salir de los
  grupos (`grupos.eventos`, configuración elegida en la simulación).

  | banco | HOTA v3 | IDF1 v3 | cambios de id / jugador | tramos | acierto a la salida |
  |---|---|---|---|---|---|
  | s7100 A | 0,163 | 0,116 | 273 | 3.385 | 0,68 |
  | s7101 A | 0,165 | 0,128 | 270 | 3.732 | 0,71 |
  | s7102 A | 0,163 | 0,115 | 230 | 3.277 | 0,66 |
  | s7100 B | 0,134 | 0,102 | 310 | 4.025 | 0,71 |
  | s7101 B | 0,120 | 0,090 | 374 | 4.035 | 0,67 |
  | s7102 B | 0,128 | 0,092 | 352 | 3.437 | 0,58 |

  En 10 minutos, v3 cambia el id de cada jugador más de 200 veces. El HOTA bajo viene de ahí, no de las cajas (DetA
  ~0,59).

### Render: los 8 clips de la tanda 4

Se usan la receta 1, `clean`, v3 y el lector `dorsal_veo2`. El color sale del k-means del clasificador de equipo.
Se ajusta en ELEGIR y se mide en COMPROBAR.

## Fase 1. Capa de identidad probabilística (`tracking_lab/identidad_prob.py`)

### Qué hace

- **Unidad:** el tramo, es decir, una pista de v3 cortada al entrar y al salir de los grupos.
- **Estado:** una distribución sobre 48 etiquetas:
  - equipo 0 o 1 × dorsal 1–23;
  - árbitro (incluye a los jueces de línea);
  - «otra persona» (cajas sobrantes, duplicados).
- **Pruebas por tramo:**
  - **Dorsal:** cada lectura cuenta con η(confianza, solape) = P(la lectura es el número del dueño de la caja),
    aprendida en el partido de entrenamiento. Con confianza ≥ 0,95, η vale 0,78 sin solape y 0,41 con un solape
    ≥ 50 %. Por debajo de 0,7, η es casi el azar (1/23).
  - **Color:** la suma de logits de equipo y de árbitro, con un tope de `n_col` cajas efectivas.
- **Enlaces blandos:** son los candidatos de `grupos.candidatos` más las reapariciones. El coste es el de
  `unir_grupos`. Con exp(−C/τ), más «nuevo» y «fin» a precio β, se forma una matriz doblemente estocástica
  (Sinkhorn en log, por componente conexa).
- **Inferencia** (escalera):
  1. hacia delante;
  2. mensaje hacia atrás (suavizado);
  3. exclusividad de campo medio, Π(1 − q_j(k)), amortiguada;
  4. plantilla re-estimada (EM).

  Los mensajes se calculan por niveles del grafo de tramos con matrices dispersas: 0,4 s por pasada en 10 min de
  partido, frente a 19 s con bucles, con el mismo resultado (diferencias de 1e-15).
- **Calibración:** regresión isotónica de la confianza frente al acierto, ajustada en el partido de entrenamiento.
- **Ids para IDF1/HOTA:** un tramo con nombre y confianza calibrada ≥ umbral comparte id con los demás tramos de ese
  nombre. El resto sigue las cadenas de enlaces seguros (p > 0,5).

### Ajuste (solo partido de entrenamiento s7100 A, `outputs/ident/fase1/ajuste.json`)

- τ = 0,5 y β = 2,5, por log-verosimilitud del antecesor verdadero (NLL 1,018).
  - La primera rejilla acababa en β = 2 (en el borde); se amplió.
- λ (peso de las lecturas) = 1, `n_col` = 10, exclusividad = 1, por cobertura con precisión ≥ 0,95.
  - Con λ = 0,25 sale más «nombre correcto» (0,375 frente a 0,352), pero la cobertura cae a 0,017.
- Peso de la distancia en el campo para los oráculos 22: 1,0 con la posición exacta y 0,03 con los pies. Con los pies,
  la verosimilitud de los enlaces es peor que sin posición (1,10 frente a 1,04).
- **Umbral para dar nombre:** 0, es decir, se nombra siempre. Con la confianza calibrada, en el partido de
  entrenamiento el IDF1 baja a medida que sube el umbral: 0,360 con 0; 0,263 con 0,5; 0,119 sin nombres (igual que v3).
- **MAP entero (técnica 7), descartado.** En el partido de entrenamiento pierde frente a la etiqueta más probable en
  todas las variantes:
  - plantilla: nombre correcto 0,338 frente a 0,360; IDF1 0,351 frente a 0,385;
  - prefiere dejar tramos como «otra» antes que violar la exclusividad;
  - además, HiGHS no terminaba en los bancos de prueba, pese al límite de 120 s.
- **Ids para IDF1/HOTA (corregido tras el primer render):** el tramo sin nombre conserva su pista de v3 en vez de
  seguir las cadenas de enlaces (que troceaban más que v3: IDF1 0,519 frente a 0,550 en el render). Con umbral 1,01
  la salida es exactamente v3.

### Ajuste en el render (ELEGIR) y lo que se aprendió

- τ y β otra vez por la verosimilitud de los enlaces en ELEGIR; λ, `n_col` y un tope nuevo de lecturas por tramo
  (`n_dor`) por la log-verosimilitud de la etiqueta verdadera de los tramos de jugador; el umbral para nombrar, por el
  IDF1 medio de ELEGIR.
- **Los errores del lector están correlacionados dentro del tramo.** En el render, el 69–80 % de los pares de lecturas
  erróneas de un mismo tramo dan el mismo número equivocado (en el laboratorio, que las simula independientes, el
  24,5 %). Sumar las lecturas como independientes da confianzas desorbitadas al número equivocado.
- **El color del render separa mal:** P(equipo 1) va de 0,04 a 0,76 entre los cuantiles 5 y 95 de cualquier caja, y
  el error también se repite dentro del tramo. El 18–28 % de los tramos de jugador quedan con P(equipo verdadero)
  < 0,01, y por eso la NLL de las etiquetas se queda en ~5–7 haga lo que haga el ajuste.
- Lo elegido: `n_col` 1, λ 0,25, `n_dor` 10 (NLL 5,04 frente a 7,1 con la configuración del laboratorio).
- **La calibración de ELEGIR no se transfiere a COMPROBAR** (ECE 0,12–0,40 según la configuración): la evidencia por
  tramo está mal modelada. Es justo lo que tiene que resolver la fase 2 (evidencia de dorsal y color por tramo, con
  la incertidumbre calibrada).

### Métricas

Desde el 2026-12-10, la métrica principal de tracking es el **HOTA medio de α 0,50–0,75** (`HOTA_050_075`), siempre
con HOTA@0,5, HOTA@0,75, IDF1 y cambios de id por jugador. Las de identidad:
- **nombre correcto:** fracción del tiempo de jugador con equipo y dorsal bien puestos;
- **precisión de nombres:** aciertos entre lo nombrado;
- **cobertura al 95 %:** fracción del tiempo que se puede nombrar con precisión ≥ 0,95;
- **ECE:** error de calibración de la confianza; el criterio es < 0,05.

Gráficos en `docs/identidad/` (los mismos en `outputs/ident/fase1/graficos/`), hechos con `tracking_lab/graficos.py`.
En las barras de tracking se dibuja la diferencia con v3; la franja gris es el ruido del tracker (±0,01, tanda 7).

| | identidad | tracking | curva por α |
|---|---|---|---|
| laboratorio | ![](identidad/fase1_lab_identidad.png) | ![](identidad/fase1_lab_tracking.png) | ![](identidad/fase1_lab_curva.png) |
| render | ![](identidad/fase1_render_identidad.png) | ![](identidad/fase1_render_tracking.png) | ![](identidad/fase1_render_curva.png) |
| real | — | ![](identidad/fase1_real_tracking.png) | ![](identidad/fase1_real_curva_prueba1.png) ![](identidad/fase1_real_curva_gotics.png) |

Evolución del ajuste en el render: ![](identidad/fase1_render_evolucion.png)

### Resultados en el laboratorio (5 bancos de prueba de 10 min; `outputs/ident/fase1/lab_resumen.json`)

Lector simulado con errores independientes (la versión de la fase 0).

| método | nombre correcto | precisión | cobertura 95 % | ECE | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios/jug. |
|---|---|---|---|---|---|---|---|---|---|
| v3 | 0,061 | 0,748 | 0,009 | — | 0,162 | 0,174 | 0,128 | 0,105 | 307 |
| v3 + grupos | 0,047 | 0,723 | 0,010 | — | 0,165 | 0,177 | 0,130 | 0,109 | 306 |
| reglas (dorsal) | 0,104 | 0,726 | 0,003 | — | 0,193 | 0,208 | 0,152 | 0,154 | 310 |
| reglas (Hospitalet) | 0,086 | 0,741 | 0,009 | — | 0,179 | 0,193 | 0,142 | 0,133 | 307 |
| capa: hacia delante | 0,302 | 0,377 | 0,008 | 0,044 | 0,308 | 0,334 | 0,239 | 0,372 | 266 |
| capa: + suavizado | 0,308 | 0,381 | 0,025 | 0,036 | 0,319 | 0,345 | 0,248 | 0,387 | 247 |
| capa: + exclusividad | 0,322 | 0,418 | 0,015 | 0,041 | 0,311 | 0,336 | 0,241 | 0,362 | 294 |
| capa: + plantilla | **0,321** | 0,416 | 0,014 | **0,039** | **0,310** | 0,335 | 0,241 | 0,362 | 294 |
| oráculo: dorsal perfecto | 0,401 | 0,559 | 0,004 | 0,040 | 0,364 | 0,394 | 0,281 | 0,457 | 267 |
| oráculo: enlaces perfectos | 0,401 | 0,517 | 0,005 | 0,055 | 0,370 | 0,400 | 0,285 | 0,449 | 292 |
| oráculo: dorsal + enlaces | 0,451 | 0,643 | 0,000 | 0,038 | 0,405 | 0,439 | 0,311 | 0,506 | 276 |
| oráculo: posición exacta (22) | 0,331 | 0,430 | 0,025 | 0,042 | 0,320 | 0,346 | 0,248 | 0,374 | 293 |
| oráculo: posición por los pies (22) | 0,325 | 0,420 | 0,017 | 0,041 | 0,313 | 0,338 | 0,243 | 0,366 | 294 |
| oráculo: dos cámaras A↔B (3.0) | 0,449 | 0,575 | 0,007 | 0,032 | 0,396 | 0,429 | 0,305 | 0,501 | 289 |

- **La capa pasa el criterio en el laboratorio:** triplica el nombre correcto de las reglas (0,321 frente a 0,104),
  con ECE 0,039 (< 0,05), y la métrica principal sube de 0,162 a 0,310.
- La cobertura al 95 % es casi nula en todos (≤ 0,025): ningún método llega a nombrar con esa precisión.
- **Filtro 22 (fase 3a), no pasa:** la posición por los pies da +0,4 puntos de nombre correcto y +0,004 de IDF1
  (hacía falta +3 puntos o +0,02). Ni la posición exacta llega (+1,0 puntos, +0,012).
- **Filtro 3.0 (fase 3b), pasa en el laboratorio:** +12,8 puntos de nombre correcto y +0,139 de IDF1. Pero en el
  render no (siguiente apartado).

### Resultados en el render (COMPROBAR, media de 4 clips; `outputs/ident/fase1/render_resumen.json`)

| método | nombre correcto | precisión | cobertura 95 % | ECE | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios/jug. |
|---|---|---|---|---|---|---|---|---|---|
| v3 | 0,148 | 0,602 | 0,111 | — | 0,521 | 0,564 | 0,455 | 0,550 | 17,7 |
| v3 + grupos | 0,151 | 0,605 | 0,109 | — | 0,520 | 0,564 | 0,454 | 0,557 | 17,7 |
| reglas (dorsal) | 0,148 | 0,602 | 0,111 | — | 0,521 | 0,564 | 0,454 | 0,550 | 17,7 |
| capa: hacia delante | 0,144 | 0,416 | 0,120 | 0,285 | 0,515 | 0,557 | 0,452 | 0,547 | 17,7 |
| capa: + plantilla | 0,106 | 0,626 | 0,093 | 0,399 | **0,525** | 0,568 | 0,459 | 0,556 | 17,7 |
| oráculo: dorsal perfecto | 0,269 | 0,838 | 0,237 | 0,130 | 0,519 | 0,561 | 0,454 | 0,546 | 17,9 |
| oráculo: enlaces perfectos | 0,118 | 0,547 | 0,101 | 0,333 | 0,527 | 0,571 | 0,459 | 0,563 | 17,7 |
| oráculo: dorsal + enlaces | 0,309 | 0,859 | 0,251 | 0,122 | 0,529 | 0,574 | 0,461 | 0,566 | 17,9 |
| oráculo: dos cámaras | 0,188 | 0,432 | 0,019 | 0,470 | 0,514 | 0,554 | 0,453 | 0,536 | 18,1 |

- En tracking, todo cabe en el ruido (±0,01): la capa con plantilla da +0,004 en la métrica principal.
- En identidad, **la capa no supera a las reglas en el render** (nombre correcto 0,106 frente a 0,148) y su
  confianza no está calibrada (ECE 0,40).
- El oráculo de dorsal perfecto casi duplica el nombre correcto (0,269): **el lector es la palanca** en el render. Los
  enlaces perfectos apenas suman (0,118).
- El oráculo de dos cámaras sube el nombre correcto (0,188) pero hunde la precisión (0,432) y la calibración (ECE
  0,47): las lecturas de la otra cámara se suman como independientes y arrastran sus errores repetidos.

### Medida única en real (prueba1 y Gòtics; `outputs/ident/fase1/real.json`)

Modelos del render (ELEGIR), sin ajustar nada en real; sin dorsal (esos vídeos no lo tienen).

| clip | método | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios/jug. |
|---|---|---|---|---|---|---|
| prueba1 | v3 | 0,528 | 0,583 | 0,444 | 0,616 | 7,6 |
| prueba1 | v3 + grupos | 0,533 | 0,590 | 0,447 | 0,632 | 7,8 |
| prueba1 | capa | 0,528 | 0,583 | 0,444 | 0,616 | 7,6 |
| Gòtics | v3 | 0,407 | 0,443 | 0,351 | 0,429 | 2,7 |
| Gòtics | v3 + grupos | 0,401 | 0,434 | 0,347 | 0,419 | 2,7 |
| Gòtics | capa | 0,407 | 0,443 | 0,351 | 0,429 | 2,7 |

- **La capa da exactamente v3**: sin dorsal, los 23 números de cada equipo empatan y la etiqueta más probable de
  cada tramo es «otra persona» o árbitro; ningún tramo recibe nombre de jugador y todos conservan su pista de v3.
  Pasa el criterio (no baja más de 0,01), pero no aporta nada. (El contador `con_nombre` de `real.json`, 0,94–0,99,
  contaba también esas etiquetas; corregido para contar solo nombres de jugador.)
- La media de v3 (0,513 de HOTA@0,5; 0,523 de IDF1) reproduce la receta 1 de la tanda 7.

## Fase 2. Dorsal y color por tramo

### Prueba 0: ¿la cabeza y la talla separan a los compañeros? (`tracking_lab/cabeza_talla.py`)

Datos: 1.601 recortes de 23 jugadores de Hospitalet, identificados por dorsal. La medida es el AUC entre pares de
compañeros (mismo jugador frente a otro del mismo equipo).

| descriptor | AUC |
|---|---|
| `clean` (cuerpo entero) | **0,572** (A 0,601; B 0,580) |
| cabeza: HSV de pelo, piel y casco | 0,516 |
| piernas (medias, botas) | 0,506 |
| talla relativa | 0,513 |
| todo junto (validado por jugadores) | 0,560 (`clean` en los mismos pares: 0,573) |
| DINOv2 de la cabeza, sin afinar | 0,522 (A 0,555; B 0,499) |
| DINOv2 del cuerpo, sin afinar | 0,540 (A 0,559; B 0,540) |
| CLIP de la cabeza, sin afinar | 0,524 (A 0,546; B 0,531) |
| CLIP del cuerpo, sin afinar | 0,530 (A 0,544; B 0,540) |

- La cabeza mide 20 px de mediana en A y 25 px en B; es ≥ 15 px en el 83 % / 92 % de los recortes.
- A la vista las cabezas sí se distinguen (gorros, rapados, color de pelo), pero la luz cambia mucho entre vídeos y
  ningún descriptor lo aprovecha.
- **Conclusión:** la información está en los píxeles, pero ni nuestros modelos ni los genéricos la aprovechan sin
  afinar. La técnica 32 (cabeza y talla) no se sigue por ahora.

### Los errores del lector se repiten dentro de una pista (`tracking_lab/ident_fase2.py`)

Medida: de las lecturas equivocadas con confianza ≥ 0,9, parejas de la misma pista de v3 a ≤ 5 s que dan **el mismo
número equivocado**. Si los errores fueran independientes, la fracción sería la de la columna «si fueran al azar».

| dónde | lector | lecturas ≥ 0,9 | precisión | mismo número equivocado | si fueran al azar |
|---|---|---|---|---|---|
| Hospitalet (188 pistas con el dorsal leído por los subagentes) | `dorsal_veo2` (solo render) | 3.979 | 0,40 | **0,85** | 0,19 |
| Hospitalet (las mismas) | afinado con los subagentes (sesgado: vio estas pistas) | 2.292 | 0,79 | 0,82 | 0,09 |
| render, 8 clips de la tanda 4 | `dorsal_veo2` | 4–1.200 por clip | 0,82–0,95 | 0,55–0,99 (mediana ~0,86) | 0,15–0,24 |
| laboratorio (fase 0) | simulado independiente | 19.319 | 0,47 | 0,41 | 0,07 |
| laboratorio | simulado «pegajoso» (ρ = 1, τ = 60 s) | 19.319 | 0,47 | 0,58 | 0,08 |

- **En real y en el render, cuando el lector se equivoca, se equivoca igual una y otra vez** (la misma espalda mal
  leída, el mismo vecino tapando). La fase 1 multiplicaba las lecturas como si fueran independientes: diez lecturas
  iguales y equivocadas parecían una certeza.
- El laboratorio de la fase 0 tenía errores independientes: por eso allí la capa salía tan bien. Con un lector
  «pegajoso» (cada jugador tiene un número equivocado que se repite y cambia cada ~60 s) sube a 0,58; no llega a 0,85
  porque en el laboratorio también hay lecturas del vecino y pistas impuras. **Para el dorsal manda el render.**
- La evidencia de un solo tramo no es demasiado segura de sí misma (ningún tramo da < 0,01 a su equipo verdadero): la
  sobreconfianza aparece al multiplicar a lo largo de los enlaces tramos del mismo jugador con errores correlados.

### Evidencia por tramo (`ident_fase2.EvidenciaTramo`, opción `--evidencia fase2`)

En vez de sumar el logaritmo de cada lectura, cada tramo da **una** probabilidad por número y otra por equipo, con
regresiones logísticas sobre resúmenes del tramo:

- dorsal: por número candidato, suma de ganancias, nº de lecturas seguras, fracción, si es el más leído, margen con el
  segundo, nº total de lecturas y de candidatos, solape medio de las cajas; tope de 0,98 en total;
- equipo y árbitro: media y dispersión del logit del color, fracción de cajas que votan cada equipo, nº de cajas;
- un peso global (λ) para el dorsal y otro para el color, elegidos por verosimilitud en el banco de ajuste.

Se ajusta solo con el banco de entrenamiento (render: los 4 clips ELEGIR; laboratorio: s7100 A) y se mide en otro.

**Sola, sin enlaces (render, ajustada en ELEGIR, medida en COMPROBAR):** la etiqueta correcta por tramo pasa de 0,214
a 0,244 y el equipo de 0,869 a 0,887; la verosimilitud mejora (NLL 3,02 → 2,88).

### Resultados en el render con la evidencia por tramo (COMPROBAR, media de 4 clips)

Bancos: los 4 clips COMPROBAR de la tanda 4 (melé y touche-maul, cámaras A y B; simulación). Detector receta 1,
re-ID `clean`, tracker v3 y lector `dorsal_veo2`; todo ajustado en los 4 clips ELEGIR (λ dorsal 0,5, λ color 1,0).
`outputs/ident/fase2/render/render_resumen.json`.

| método | nombre correcto | precisión | ECE | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios/jug. |
|---|---|---|---|---|---|---|---|---|
| v3 | 0,148 | 0,602 | — | 0,521 | 0,564 | 0,455 | 0,550 | 17,7 |
| reglas (dorsal) | 0,148 | 0,602 | — | 0,521 | 0,564 | 0,454 | 0,550 | 17,7 |
| capa fase 1: + suavizado | 0,137 | 0,348 | 0,239 | 0,516 | — | — | 0,547 | — |
| capa fase 1: + plantilla | 0,106 | 0,626 | 0,399 | 0,525 | 0,568 | 0,459 | 0,556 | 17,7 |
| **capa fase 2: + suavizado** | **0,163** | 0,336 | 0,233 | 0,521 | 0,564 | 0,457 | 0,553 | 17,6 |
| capa fase 2: + plantilla | 0,113 | 0,438 | 0,322 | 0,515 | 0,558 | 0,451 | 0,544 | 17,8 |
| oráculo: dorsal perfecto | 0,325 | 0,726 | 0,105 | 0,523 | 0,565 | 0,458 | 0,552 | 17,8 |
| oráculo: dorsal + enlaces | 0,344 | 0,809 | 0,124 | 0,536 | 0,582 | 0,466 | 0,581 | 17,9 |

- La evidencia por tramo sube el nombre correcto de la capa con suavizado de 0,137 a 0,163, **por encima de las reglas
  (0,148) por primera vez**, pero con poca precisión (0,34) y lejos de estar calibrada (ECE 0,23; el criterio es
  < 0,05).
- La exclusividad y la plantilla (fase 1) empeoran en el render: imponen «cada número una vez» sobre lecturas que no
  lo merecen.
- En tracking todo cabe en el ruido (±0,01).
- El oráculo de dorsal perfecto duplica el nombre correcto (0,325): **el lector sigue siendo la palanca.**

### Laboratorio con errores repetidos (5 bancos de prueba de 10 min; ajuste en s7100 A)

Bancos: los 3 partidos simulados de 10 min (cámaras A y B; simulación), con el lector «pegajoso». Mismo código que la
tabla de la fase 1; solo cambian el lector simulado y, en la última columna, la evidencia (por tramo, ajustada en
s7100 A: λ dorsal 0,5, λ color 0,5). `outputs/ident/fase2/lab_f1/` y `outputs/ident/fase2/lab_f2/`.

Nombre correcto (fracción del tiempo de jugador con el nombre bien puesto):

| método | fase 1, lector independiente | fase 1, lector pegajoso | **fase 2, lector pegajoso** |
|---|---|---|---|
| reglas (dorsal) | 0,104 | 0,123 | 0,123 |
| capa: hacia delante | 0,302 | 0,115 | 0,279 |
| capa: + suavizado | 0,308 | 0,112 | **0,286** |
| capa: + plantilla | 0,321 | 0,131 | 0,223 |
| oráculo: dorsal perfecto | 0,401 | 0,401 | 0,331 |
| oráculo: dos cámaras | 0,449 | 0,182 | 0,121 |

Fase 2 con el lector pegajoso, resto de medidas:

| método | precisión | cobertura 95 % | ECE | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios/jug. |
|---|---|---|---|---|---|---|---|---|
| v3 | 0,552 | 0,009 | — | 0,162 | 0,174 | 0,128 | 0,105 | 307 |
| reglas (dorsal) | 0,544 | 0,004 | — | 0,198 | 0,213 | 0,156 | 0,165 | 311 |
| capa fase 1: + suavizado | 0,136 | 0,000 | 0,042 | 0,335 | 0,362 | 0,259 | 0,351 | 239 |
| **capa fase 2: + suavizado** | 0,363 | 0,018 | 0,043 | 0,318 | 0,344 | 0,246 | 0,380 | 219 |
| capa fase 2: + plantilla | 0,606 | 0,040 | 0,045 | 0,251 | 0,271 | 0,196 | 0,257 | 307 |

- **Con errores repetidos, la capa de la fase 1 se hunde** (0,308 → 0,112, al nivel de las reglas, 0,123): reproduce
  lo que ya pasaba en el render. El laboratorio de la fase 0 era demasiado amable.
- **La evidencia por tramo lo recupera casi todo**: 0,112 → 0,286 (2,3 veces las reglas), con la confianza calibrada
  (ECE 0,043 < 0,05) y precisión 0,36 → con plantilla 0,61.
- Tracking: IDF1 +0,029 y −20 cambios por jugador frente a la fase 1; la métrica principal baja 0,017 (0,335 → 0,318).
  Con la plantilla baja más (0,251): la exclusividad corta enlaces buenos.
- El oráculo de dos cámaras se hunde con errores repetidos (0,449 → 0,121): sumar las lecturas de la otra cámara
  como independientes arrastra los mismos errores. La fase 3b tendría que juntar cámaras por tramo, no por lectura.
- Los oráculos de la fase 2 cambian algo respecto a la fase 1 porque su evidencia de color también es la nueva.

![Laboratorio: evolución de la capa con suavizado](identidad/fase2_lab_evolucion_suavizado.png)

### Comparar lectores: Qwen3-VL sin entrenar frente a DorsalNet (tanda 10, `tracking_lab/lectores.py`, `lector_vlm.py`)

**Qué se prueba.** Leer el dorsal con un modelo de visión y lenguaje ya entrenado por terceros (Qwen3-VL, Apache 2.0),
sin afinarlo con nada nuestro: se le da el recorte del torso y se le pide el número o «X». La legibilidad es la
probabilidad de que la primera palabra sea una cifra y la confianza la del número entero; s = legibilidad × confianza.
Se compara con DorsalNet entrenado solo con el render (`dorsal_veo2`) y con DorsalNet afinado con las lecturas de los
subagentes, medido por pliegues de pistas (ningún recorte se mide con un modelo que vio su pista).

**Bancos.**
- **Hospitalet (real):** los 1.200 recortes de torso leídos por los subagentes (195 con número; «null» si dudaban),
  ninguno del tramo de examen ni de su margen.
- **Render ELEGIR (simulación):** 3.000 recortes de los 4 clips ELEGIR, la mitad de espaldas.
- **Render COMPROBAR (simulación):** todas las cajas ≥ 40 px de los 4 clips COMPROBAR (53.093 recortes; solo mide).

**Elección (fijada antes del banco):** la suma del AP de Hospitalet y de ELEGIR; entre las configuraciones a ≤ 0,02 de
la mejor, la más barata. Las cuatro (4B u 8B, a 224 o 320 px) empatan en Hospitalet (AP 0,916–0,924): sale **4B a
224 px** (70 recortes/s en una RTX 4090).

| banco | lector | AP [IC 90 %] | recall con precisión ≥ 0,90 | acierto en legibles | ECE |
|---|---|---|---|---|---|
| Hospitalet | DorsalNet de render | 0,15 [0,12–0,20] | 0,00 | 0,40 | 0,21 |
| Hospitalet | DorsalNet afinado (pistas apartadas) | 0,57 [0,50–0,64] | 0,14 | 0,68 | 0,04 |
| Hospitalet | **Qwen3-VL 4B, 224 px** | **0,92 [0,89–0,94]** | **0,81** | **0,95** | 0,24 |
| render ELEGIR | DorsalNet de render | 0,51 [0,38–0,63] | 0,34 | 0,56 | 0,08 |
| render ELEGIR | Qwen3-VL 4B, 224 px | 0,51 [0,40–0,64] | 0,34 | 0,57 | 0,19 |
| render COMPROBAR | DorsalNet de render | 0,45 [0,29–0,57] | 0,12 | 0,57 | 0,08 |
| render COMPROBAR | Qwen3-VL 4B, 224 px | 0,48 [0,33–0,61] | 0,00 | 0,61 | 0,21 |

![Lectores de dorsal en los tres bancos](identidad/fase2_lectores_banco.png)

- **En vídeo real, el modelo de visión y lenguaje lee casi todo lo que se puede leer** (AP 0,92 frente a 0,57 del
  mejor DorsalNet), sin haber visto nunca Hospitalet. La diferencia está muy por encima del ruido.
- **Su precisión real es mejor de lo que mide el banco.** Con s ≥ 0,9 da 230 lecturas: 177 coinciden con los subagentes,
  solo 3 dan otro número y 50 caen en recortes que los subagentes dejaron en «null». Mirados a ojo, buena parte de esos
  50 tienen el número a la vista (los subagentes dudaban y ponían «null», como se les pidió); los errores verdaderos
  son cifras sueltas de un número de dos (un «1» de un 14), la espalda del vecino y un logotipo en una chaqueta.
  El banco no se ha corregido a mano: la cifra que cuenta sigue siendo la medida.
- **Su confianza no está calibrada** (ECE 0,24): no se puede leer como probabilidad. El umbral de lectura segura para
  Hospitalet se elige con los 1.200 recortes (abajo) y la capa de identidad la recalibra con su propia regresión.
- **En el render empata.** Motivo, visto en los recortes: **el «1» de los dorsales del render casi no se ve** (un 14
  sobre rayas se ve «4», un 12 sobre gris «:2»). De los 261 errores del modelo en ELEGIR con s ≥ 0,9, 117 son leer
  una sola cifra del número verdadero. El modelo lee lo que hay en la imagen; DorsalNet de render había aprendido el
  defecto. **El banco del render no sirve para elegir lectores** hasta que el render dibuje los números como en real.

**Capa de identidad del render con las lecturas de Qwen3-VL** (COMPROBAR, media de 4 clips; la evidencia por tramo se
reajusta en ELEGIR con las lecturas nuevas; `outputs/ident/fase2/render_vlm/`):

| método | nombre correcto | precisión | ECE | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios/jug. |
|---|---|---|---|---|---|---|---|---|
| v3 | 0,148 | 0,523 | — | 0,521 | 0,564 | 0,454 | 0,550 | 17,7 |
| reglas (dorsal) | 0,146 | 0,517 | — | 0,521 | 0,565 | 0,455 | 0,550 | 17,7 |
| capa fase 2: + suavizado | 0,127 (con DorsalNet 0,163) | 0,306 | 0,221 | 0,509 | 0,553 | 0,443 | 0,550 | 17,2 |
| capa fase 2: + plantilla | 0,048 | 0,337 | 0,446 | 0,520 | 0,563 | 0,454 | 0,549 | 17,8 |
| oráculo: dorsal perfecto | 0,418 (con DorsalNet 0,325) | 0,829 | 0,084 | 0,538 | 0,584 | 0,466 | 0,567 | 18,1 |

- Con el render tal como está, la capa empeora (0,163 → 0,127): recibe más lecturas (7.886 seguras frente a 2.951) y
  muchas son la cifra visible de un número de dos. Es lo esperable por el defecto de arriba, no una señal sobre el
  vídeo real.
- El oráculo sube a 0,418 porque el modelo nuevo encuentra el número en más sitios: **si sus lecturas fueran tan buenas
  como en real, el techo de la capa en el render pasaría de 0,33 a 0,42.**

![Render: capa con suavizado según la fase y el lector](identidad/fase2_render_lectores_evolucion.png)

### Hospitalet con las lecturas de Qwen3-VL (real, sin GT; `hosp_dorsal_releer --lecturas`, `hosp_dorsal_unir`)

**Qué se hace.** Los 160.000 recortes de torso de la tanda 8 (las dos cámaras, todo el partido salvo el tramo de examen y
su margen) se leen con Qwen3-VL 4B a 224 px (40 min en la GPU). Luego se cortan y unen las pistas por dorsal con el
mismo procedimiento de antes (`hosp_dorsal_unir`), solo cambiando el lector y el umbral de lectura segura.

**Umbral (elegido con los 1.200 recortes de los subagentes, fuera del examen):** legibilidad y confianza ≥ 0,98, en
vez de 0,9. Con los filtros del procedimiento (torso ≥ 100 px, caja sin solape), da 125 lecturas, 108 iguales a las
de los subagentes (0,86). El DorsalNet afinado, medido con pistas apartadas, da 40 lecturas, 35 iguales (0,875): la
misma precisión con 3 veces más lecturas.

**Comparación** (antes: DorsalNet afinado con las lecturas de los subagentes, `outputs/tanda8/unidas`; ahora:
`outputs/tanda8/unidas_vlm`, resumen en `comparacion.json`):

| cámara | lector | tiempo de jugador con número | jugadores con número (suma por vídeo) | lecturas válidas | pistas cortadas | pistas aún mezcladas |
|---|---|---|---|---|---|---|
| A (iPhone, en alto; 21,3 h de jugador) | DorsalNet afinado | 12,4 % | 38 | 3.716 | 28 | 23 |
| A | **Qwen3-VL** | **20,9 %** | **61** | 8.205 | 56 | 43 |
| B (Nothing, a ras; 10,9 h) | DorsalNet afinado | 7,6 % | 71 | 1.596 | 4 | 13 |
| B | **Qwen3-VL** | **15,3 %** | **133** | 3.769 | 22 | 18 |

![Hospitalet: cortar y unir por dorsal según el lector](identidad/fase2_hosp_lector_vlm.png)

- **El tiempo con número casi se duplica en las dos cámaras** (A 12 % → 21 %, B 8 % → 15 %). Los números asignados
  son verosímiles: en la cámara A van del 1 al 25 y el equipo de rayas oscuras, que el lector anterior casi no leía
  (6 números en la 1.ª parte), pasa a 18.
- **Las lecturas «equivocadas» destapan pistas impuras.** En las 188 pistas con número de los subagentes, el 24 % de
  las lecturas seguras del modelo no coincide con el número de la pista (el DorsalNet afinado: 12 %, pero vio esas
  pistas al entrenarse y lee la mitad). En una muestra de 40 de esas discrepancias, unas 26 son el número correcto de
  quien está en el recorte: la pista del tracker ha cambiado de persona. El resto son errores de verdad: el dorsal del
  vecino, una cifra suelta de un número de dos y alguna lectura borrosa. Por eso el procedimiento corta el doble de
  pistas (A 28 → 56, B 4 → 22).
- **Lo que hay que vigilar:**
  - quedan más pistas mezcladas (A 23 → 43), porque ahora se ven mezclas que antes pasaban sin lecturas;
  - el parecido de aspecto entre los trozos unidos, frente a trozos del mismo equipo con otro número, baja un poco
    (AUC 0,674 → 0,647). Hay más uniones y entre trozos más lejanos en el tiempo, pero también puede haber alguna
    unión mala.
  - Sin GT no se puede saber más. Lo dirá el tramo de examen, cuando esté etiquetado.
- Errores repetidos dentro de la pista con este lector (misma medida que arriba, confianza ≥ 0,9): 0,80 de pares con
  el mismo número equivocado, frente a 0,09 si fueran independientes. Sigue haciendo falta la evidencia por tramo.
  Parte de esos «errores» son la pista impura de arriba, que se repite por definición.

**Gasto de la tanda 10:** 0,93 $ (crédito 11,80 $ → 10,87 $; RTX 4090 de centro de datos en el Reino Unido,
0,608 $/h, 1 h 20 min de trabajo). Banco 16 min, render entero 23 min (94.348 recortes), torsos 40 min (159.585
recortes, 67/s); uso medio de la GPU 59 % (mediana 78 %). Fallo: faltaba scikit-learn para elegir y se relanzó con
`run_tanda10b.sh` (unos 30 s de máquina parada).

### Cierre de la fase 2: qué queda y qué no

- **Lector:** Qwen3-VL 4B a 224 px pasa a ser el lector de Hospitalet. Los puntos 1 (recorte por pose) y 2
  (clasificador de legibilidad) del plan ya no hacen falta: el modelo separa «tiene número» con AUC 0,99 y acierta el
  95 % de los legibles. PARSeq no se prueba: le saca 0,35 de AP al mejor DorsalNet y no hay margen que justifique otro
  lector.
- **Contaminación (punto 5):** ya está en forma simple. En la capa, la probabilidad de acierto de cada lectura depende
  de la confianza y del solape de la caja (`modelo(conf, sol)` en la evidencia por tramo). En Hospitalet solo cuentan
  las lecturas de cajas sin solape. El error que queda, el dorsal del vecino, se ve en las muestras pero es minoritario.
- **Render:** para usarlo con este lector hay que dibujar los dorsales como en real, con el «1» visible. Hasta
  entonces, las decisiones sobre el lector se toman con los recortes de Hospitalet.
- **Siguiente (fase 3b, dos cámaras):** el oráculo A↔B se hundía con errores repetidos porque sumaba lecturas de la
  otra cámara como independientes. Con un lector que acierta el 95 %, el dorsal puede servir de ancla entre A y B en
  el solape. Antes de construir nada, hay que rehacer el filtro 3.0 juntando cámaras por tramo.

## Fase 3b. Dos cámaras

### Filtro 3.0 rehecho: la otra cámara entra por tramo (`identidad_prob.tramos_otra_camara`, 2026-12-10)

**Qué se prueba.** Es un oráculo: se sabe qué jugador de la cámara B es cada tramo de la cámara A, y se mide cuánto
ganaría la capa de identidad si usara lo que B lee de ese jugador. Antes, cada lectura de B se sumaba por separado como
si fuera independiente. Con un lector que repite el mismo error, eso hundía la capa (laboratorio: nombre correcto
0,223 → 0,121). Ahora las lecturas de B de ese jugador en los frames del tramo se tratan **como un tramo más**. Dan una
sola evidencia, con la misma regresión calibrada de la fase 2. Cada lectura da la probabilidad de cada número, con un
tope de 0,98 en total. Variantes:
- **por tramo (suavizado)**, el mejor paso de la escalera en la fase 2;
- **por tramo (plantilla)**, para compararla con la antigua de lectura a lectura;
- **tramo de A+B juntos**: las lecturas de las dos cámaras forman un solo conjunto, que sustituye a la evidencia del
  tramo.

**Dónde y con qué.**
- **Laboratorio** (simulación sin imagen). Son los 3 partidos de 10 min con las cámaras A y B y el lector de errores
  repetidos. Se ajusta todo en s7100 A (modelo de lectura, regresiones, calibración, umbral) y se mide en los otros
  5 bancos.
- **Render** (clips de imagen). Se usan los 8 clips de la tanda 4 (dos cámaras por escena) con el lector `veo2`. Se
  ajusta en ELEGIR y se mide en COMPROBAR (4 clips de 20 s).
- Ningún banco de medida entra en el ajuste.

| banco | método | nombre correcto | precisión | ECE | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios/jug. |
|---|---|---|---|---|---|---|---|---|---|
| lab | capa: + suavizado | 0,286 | 0,363 | 0,043 | 0,318 | 0,344 | 0,246 | 0,380 | 219 |
| lab | capa: + plantilla | 0,223 | 0,606 | 0,045 | 0,251 | 0,271 | 0,196 | 0,257 | 307 |
| lab | oráculo: dorsal perfecto (en A) | 0,331 | 0,650 | 0,087 | 0,321 | 0,347 | 0,249 | 0,369 | 285 |
| lab | oráculo A↔B lectura a lectura | 0,121 | 0,174 | 0,028 | 0,251 | 0,271 | 0,196 | 0,264 | 310 |
| lab | **oráculo A↔B por tramo (suavizado)** | **0,400** | 0,494 | 0,065 | **0,375** | 0,406 | 0,289 | **0,492** | 233 |
| lab | oráculo A↔B por tramo (plantilla) | 0,379 | 0,648 | 0,039 | 0,341 | 0,370 | 0,264 | 0,414 | 308 |
| lab | oráculo A↔B: tramo de A+B juntos | 0,396 | 0,490 | 0,069 | 0,372 | 0,403 | 0,288 | 0,489 | 231 |
| render | capa: + suavizado | 0,163 | 0,336 | 0,233 | 0,521 | 0,564 | 0,457 | 0,553 | 17,6 |
| render | capa: + plantilla | 0,113 | 0,438 | 0,322 | 0,515 | 0,558 | 0,451 | 0,544 | 17,8 |
| render | oráculo: dorsal perfecto (en A) | 0,325 | 0,726 | 0,105 | 0,523 | 0,565 | 0,458 | 0,552 | 17,8 |
| render | oráculo A↔B lectura a lectura | 0,202 | 0,345 | 0,490 | 0,507 | 0,547 | 0,447 | 0,533 | 18,0 |
| render | **oráculo A↔B por tramo (suavizado)** | **0,211** | 0,323 | 0,166 | 0,517 | 0,560 | 0,453 | 0,533 | 17,2 |
| render | oráculo A↔B por tramo (plantilla) | 0,210 | 0,437 | 0,307 | 0,521 | 0,564 | 0,456 | 0,553 | 17,8 |
| render | oráculo A↔B: tramo de A+B juntos | 0,215 | 0,332 | 0,165 | 0,516 | 0,559 | 0,453 | 0,540 | 17,3 |

![Filtro 3.0: antes y después](identidad/fase3_filtro30_antes_despues.png)

**Diferencia por banco** (por tramo con suavizado menos la capa con suavizado):

| | nombre correcto | IDF1 | HOTA 0,50–0,75 | cambios/jug. |
|---|---|---|---|---|
| lab (5 bancos) | **+0,114** (de +0,052 a +0,174) | **+0,112** (de +0,050 a +0,175) | +0,057 | +14 |
| render (4 clips) | +0,049 (de +0,002 a +0,091) | −0,020 (de −0,044 a −0,002) | −0,004 | −0,4 |

**Lectura.**
- **Laboratorio: pasa con margen en los 5 bancos.** Ningún banco sube menos de 5 puntos de nombre ni menos de 0,05 de
  IDF1. La métrica principal sube de 0,318 a 0,375.
- **Supera al oráculo de dorsal perfecto en A** (con la plantilla, 0,379 frente a 0,331). Ese oráculo lee bien todo lo
  que A ve de espaldas, y aun así B da más. Hay tramos de A en los que nunca se ve el número, y B los ve desde el otro
  lado. La segunda cámara cubre lo que A no ve; no se limita a repetir lecturas.
- **Juntar por tramo era lo que faltaba.** Con la plantilla, lectura a lectura daba 0,121 y por tramo da 0,379.
  Juntar las dos cámaras en un solo conjunto (0,396) empata con sumar B como un tramo aparte (0,400).
- **Render: en el umbral.** El nombre correcto sube +4,9 puntos de media (de +0,2 a +9,1) y el IDF1 baja 0,02 en los
  4 clips. Formalmente no pasa: el umbral son +5 puntos o +0,03 de IDF1.
  - Los clips duran 20 s: B tiene poco que añadir en tan poco tiempo.
  - El lector `veo2` lee mal los renders, y el «1» de los dorsales del render casi no se ve.
  - Es el mismo reparto que en la fase 1: pasa en el laboratorio y no en el render.

**Decisión: seguir con la fase 3b, empezando por lo barato.** Hay dos motivos para seguir:
- En Hospitalet el lector es mucho mejor (Qwen3-VL acierta el 95 % de los legibles).
- B, a ras de campo, lee números de muchos más jugadores que A (133 frente a 61 con las lecturas seguras).

Pero este premio supone una correspondencia A↔B perfecta, y en Hospitalet la homografía A→B derivaba en ~40 s.
Antes de construir el filtro de Kalman de B (3.2), conviene medir en el laboratorio **cuánto premio queda con una
correspondencia realista**. Para eso, emparejar tramos de A y B por la posición en el campo, con errores de
calibración de 0,5 a 4 m, y por el equipo, con probabilidades (técnica 18) frente a un emparejamiento duro. La curva
«premio frente a error en metros» dice qué precisión tiene que alcanzar la calibración de B.

### Hospitalet: lecturas del dorsal por número y equipo, y equipo por color de pista (real, sin GT, 2026-12-10)

**Qué hay** (lecturas de Qwen3-VL seguras, ≥ 0,98, y limpias, caja sin solape; `outputs/tanda8/dorsal_vlm`): 11.974
lecturas en ~6.800 frames. El dorsal se mira en ~2 frames por segundo (1 de cada ~15). A 1.ª parte: 5.653 lecturas en
2.939 de 5.340 frames mirados; A 2.ª: 2.552 en 1.503; B 1.ª: 2.395 en 1.502; B 2.ª: 1.374 en 858. Por equipo: naranja
6.939, rayas oscuras 2.335 y 2.700 (23 %) en cajas sin equipo. Naranja: 1–15 con 150–680 lecturas cada uno; rayas
oscuras: sobre todo 19, 18, 16, 25, 22, 11, 7 y 1.

**Revisión a ojo** (`tracking_lab/hosp_hojas_revision.py`, 30 recortes por caso repartidos entre pistas, hojas en
`outputs/ident/revision_dorsales/`):

| caso | recortes con el número leído | otros |
|---|---|---|
| rayas oscuras 19 | 30/30 | — |
| rayas oscuras 18 | 29/30 | 1 tapado, no se ve |
| rayas oscuras 16 | 27/30 | un «10», un espectador con capucha, 1 borroso |
| rayas oscuras 11 | 28/30 | 2 son naranjas: el **equipo** de la caja está mal, no la lectura |
| naranja 11 | 30/30 | — |
| sin equipo 13 | 30/30, todos naranjas | — |
| sin equipo 14 | 30/30 (29 naranjas, 1 rayas oscuras) | — |

- **Las lecturas seguras son fiables (~97 % en estos casos dudosos).** Los números raros del equipo de rayas oscuras
  (16, 18, 19, 22, 25) son jugadores de verdad: ese equipo lleva otra numeración. Hay un 11 en cada equipo.
- Los errores que quedan son más de **equipo** que de número, y las cajas sin equipo son casi todas naranjas.

**Equipo por el color de la pista** (`hosp_dorsal_unir --equipo-color`, `equipo_por_color`): las cajas sin equipo
toman el de su pista según el R − B medio de su torso (umbral por vídeo entre las medianas de los dos equipos).
Se rellenan 492.486 cajas en A y 302.858 en B. Comparación con la misma ejecución sin la opción
(`outputs/tanda8/unidas_vlm_ref` frente a `unidas_vlm_eq`):

| cámara | horas de jugador con número | % del tiempo | jugadores con número | trozos unidos | pistas mezcladas |
|---|---|---|---|---|---|
| A sin / con | 4,46 → **4,72** (+6 %) | 20,9 % → 21,0 % | 61 → 63 | 386 → 406 | 43 → 47 |
| B sin / con | 1,67 → **1,76** (+5 %) | 15,3 % → 15,0 % | 133 → 136 | 128 → 146 | 18 → 23 |

- Ganancia pequeña: +5–6 % de horas con número. El porcentaje no sube porque también entran en la cuenta las pistas
  que antes no tenían equipo. Las lecturas sin equipo de caja estaban casi siempre en pistas que ya tenían equipo (la
  regla del 70 % ignora las cajas sin equipo), así que el 23 % no era evidencia perdida.
- Sin GT no se puede saber si las uniones nuevas son buenas (las mezclas suben un poco). Se queda como opción, no por
  defecto, hasta medir con el tramo de examen.

### Dos cámaras con una correspondencia realista (`tracking_lab/ident_ab_real.py`, laboratorio, 2026-12-10)

**Qué:** el filtro 3.0 sabía qué caja de la otra cámara era el mismo jugador. Aquí se empareja como en un partido
real: pies de cada caja al suelo con la homografía de su cámara (con el error de las cajas en los montones), más un
error de calibración de la otra cámara que cambia despacio (σ = 0–4 m), y el mismo equipo. Duro: la caja más cercana,
recíproca y a menos de 2,5·√(σ² + 1) m; probabilístico (técnica 18): entra si P(misma persona) ≥ 0,9 frente a las
demás del equipo y a «ninguna». Las lecturas emparejadas hacen un tramo más (`EvidenciaTramo.dorsal_tramo`), capa en
modo suavizado. **Bancos:** los 5 de prueba (simulación, lector pegajoso); todo lo ajustado sale de s7100 A.

| correspondencia | nombre correcto | Δ por banco | lecturas de la otra cámara que son del jugador |
|---|---|---|---|
| solo cámara A (suavizado) | 0,286 | — | — |
| oráculo (B perfecto) | **0,400** | +0,052…+0,174 | 1,00 |
| duro, σ 0 | 0,340 | +0,021…+0,101 | 0,58 |
| duro, σ 1 m | **0,342** | +0,012…+0,104 | 0,57 |
| duro, σ 2 m | 0,329 | +0,014…+0,097 | 0,53 |
| duro, σ 4 m | 0,311 | −0,002…+0,065 | 0,46 |
| probabilístico, σ 0 / 1 / 2 / 4 m | 0,331 / 0,334 / 0,319 / 0,297 | | 0,71 / 0,73 / 0,76 / 0,74 |

(IDF1 y HOTA de esta tabla van sin el umbral de nombre, así que no se comparan con los de la tabla del filtro 3.0.
Con la misma medida, HOTA_050_075 0,200 → 0,213 con duro σ 1 m y 0,240 con el oráculo.)

![Premio de la segunda cámara según el error de calibración](identidad/fase3_ab_real_sigma.png)

- **Con un emparejamiento realista queda la mitad del premio**: +0,054 de nombre correcto frente a +0,114 del
  oráculo, y mejora en los 5 bancos hasta σ 2 m.
- **Lo que limita no es la calibración, sino emparejar dentro de los montones.** Incluso con σ = 0, solo el 58 % de
  las lecturas emparejadas son del jugador correcto: los pies proyectados de jugadores juntos caen a menos de 1 m. De
  0 a 1 m de error casi no cambia nada, a 2 m baja poco y a 4 m se pierde la mayor parte.
- El probabilístico es más puro (0,71–0,76) pero deja fuera muchas lecturas y gana menos.
- **Qué cambia:** a la calibración de B le basta con ~1–2 m. Antes de pulirla más, el siguiente paso barato es
  emparejar **por tramo y no por frame** (votar durante todo el tramo qué pista de B lo acompaña y usar solo
  jugadores separados de los demás), que debería subir la pureza hacia el oráculo.

## Fase 6: re-ID afinado con los nombres seguros de la capa (CPU, 2026-12-11)

- **Datos:** 1.208 recortes de 25 jugadores de Hospitalet, tomados de los tramos que la capa de identidad nombra con
  P ≥ 0,95 (`hosp_identidad_unidas` → `hosp_reid_datos`), sin el margen del examen. Antes (reglas de dorsal): 1.601
  recortes de 23 jugadores.
- **Entrenamiento:** `clean` afinado igual que el de dorsales (1.000 pasos en CPU, `outputs/reid_capa/capa.pt`).
- **Medida (solo medir, prueba1 y Gòtics, v3 con la receta 1 y solo el re-ID cambiado):**

| | `clean` | dorsal reglas | capa P ≥ 0,95 |
|---|---|---|---|
| acierto a la salida prueba1 / Gòtics | **0,542 / 0,661** | 0,420 / 0,633 | 0,529 / 0,645 |
| v3 HOTA@0,5 prueba1 / Gòtics | **0,583** / 0,442 | 0,567 / 0,435 | 0,571 / **0,444** |
| v3 IDF1 prueba1 / Gòtics | **0,616 / 0,430** | 0,587 / 0,420 | 0,593 / 0,427 |
| v3 cambios de id por jugador | **7,58 / 2,69** | 7,48 / 2,81 | 7,77 / 2,84 |
| capa: HOTA_050_075 / HOTA@0,75 (v3) | — | — | 0,520 / 0,441 ; 0,408 / 0,352 |

Media de HOTA@0,5 0,513 → 0,508 e IDF1 0,523 → 0,510: **no mejora a `clean`** (Gòtics empata, prueba1 pierde). Es
menos malo que el de reglas (las identidades son más limpias), pero 25 jugadores de un solo partido no bastan. La
medida en la simulación se cortó (el proceso murió tras embeber, probablemente por memoria) y no se repitió: el
veredicto real ya es claro. **No se gasta GPU**: más recortes no añaden identidades. Gráfico: `docs/fase6_reid.png`.

## SAM 3 en los contactos (tanda 11, 2026-12-11/12)

- **Qué:** al entrar una pista de v3 en un grupo (`grupos.eventos`), se siembra SAM 3 (`facebook/sam3`, tracker de vídeo de
  transformers 5) con su última caja fuera del grupo y se propaga la máscara por todo el contacto. Cada detección de v3
  dentro del contacto recibe el id de la máscara que más solapa (húngaro con IoU mínimo), mientras la máscara sea fiable
  (sin saltos, área estable, poco solape con otras). `tracking_lab/sam_contactos.py`. Sin entrenar nada.
- **Ajuste:** rejilla de 48 configuraciones en la simulación ELEGIR (partido y rucks, cámaras A y B); comprobado en
  COMPROBAR (melé y touche/maul). Medida única en prueba1. **Gòtics no se midió**: el vigía destruyó la máquina (2,5 h)
  mientras lo procesaba.
- **Resultado (v3 → v3 + SAM 3):**

| banco | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios id/jugador |
|---|---|---|---|---|---|
| Sim ELEGIR (mejor de 48) | 0,521 → 0,512 | 0,568 → 0,552 | 0,444 → 0,445 | 0,585 → 0,550 | 8,4 → 16,9 |
| Sim COMPROBAR | 0,521 → 0,521 | 0,564 → 0,567 | 0,455 → 0,458 | 0,550 → 0,549 | 17,7 → 37,8 |
| prueba1 (real) | 0,528 → 0,509 | 0,583 → 0,559 | 0,444 → 0,430 | 0,616 → 0,522 | 7,6 → 12,9 |

- **Conclusión:** empeora en todos los bancos, sobre todo en identidad (IDF1 −0,09 en real, cambios de id casi el doble).
  La máscara de SAM se pasa al jugador de al lado en los montones, igual que la caja: con jugadores pequeños y pegados
  (cámara alta, 50–100 px) no separa mejor que v3. DetA sube un poco (0,617 → 0,629) por las cajas de la máscara, pero no
  compensa. No seguir con SAM como asociador automático; sí puede servir en una herramienta de etiquetado con clics (plan B).
- **Gasto:** 1,55 $ (crédito 10,84 → 9,29 $), RTX 4090 Reino Unido 0,594 $/h. Plan de identidad: 2,51 $ de 6 $.
  Lecciones: preparar el vídeo en CPU (`processing_device="cpu"`, `video_storage_device="cpu"`) y propagar por grupos de
  ≤ 8 jugadores; si no, SAM 3 agota los 24 GB en melés de 35 jugadores. Poner el vigía con margen.

![SAM 3 frente a v3](sam3_contactos.png)

### SAM 3.1 (tandas 12 y 12b, 2026-12-12)

- **Instalación:** código de Meta (`facebookresearch/sam3`; transformers no trae 3.1) con `sam3.1_multiplex.pt`. En el
  entorno de la GPU (Python 3.13): `uv pip install --no-deps git+…/sam3.git` + `timm ftfy regex iopath einops pycocotools
  opencv-python-headless` + `setuptools<81` (usa `pkg_resources`); su `pyproject` pide numpy < 2, sin ruedas para 3.13.
  Su `start_session` pasa `offload_state_to_cpu`, que el modelo 3.1 no acepta (se envuelve `init_state`).
- **En 3.1 no se puede seguir a un jugador elegido**: una caja es un ejemplo de concepto («busca cosas como esta») y los
  clics solo corrigen objetos que ya existen. Sembrado solo con clics, se pierde desde el segundo frame.
- **Cómo se usó (`_propagar_evento_31`):** texto «person» sobre la zona del grupo, en trozos de 150 frames que se solapan
  10 (en una 4090 el pico es 21,4 GB con 60 frames y 23,2 GB con 150; 300 no caben). Las pistas de SAM se encadenan entre
  trozos por el IoU de sus máscaras (húngaro, ≥ 0,3) y a cada jugador de v3 se le da la pista cuya caja coincide con la
  suya al entrar en el grupo. Las cajas del trozo anterior van como ejemplos al siguiente (ayudan poco: 17 → 18 personas).
- **Problemas que hubo que resolver:**
  - Cada trozo vuelve a detectar desde cero y no ve a quien el anterior seguía tapado: con trozos de 60 se perdía el
    ~20 % de los jugadores en cada frontera (64 % de filas vacías en la melé); con 150, 28 %.
  - Tras quedarse sin memoria, reintentar dentro del `except` retenía la memoria (sin memoria hasta con 9 frames):
    reintentar fuera, cerrar sesiones y `gc.collect()`.
  - El rastreador de 3.1 a veces falla por dentro («No points are provided») y cortaba a la vez las pistas de todos:
    pasó en prueba1, Gòtics y una melé. Ahora el trozo se parte en dos y se encadenan (`_sesion_31_seguro`), pero **la
    medida en real se hizo antes de ese arreglo**: SAM 3.1 solo cubrió el 30 % (prueba1) y el 15 % (Gòtics) de las filas.
- **Las pistas de SAM 3.1 son más puras que las de v3** en los mismos frames de los contactos (simulación, los 8 clips,
  `tracking_lab/sam_pureza.py`): pureza 0,866 frente a 0,807, pistas puras 50 % frente a 34 %, cambios de jugador por pista
  4,3 frente a 7,8 (SAM 3: 0,792 / 32 % / 11,8). Pero al reescribir los ids de v3 con ellas se troceaban las pistas donde
  SAM pierde al jugador. **Relevo** (nuevo parámetro de la rejilla, también para SAM 3): la identidad sigue con la pista de
  v3 que llevaba su caja la última vez. Sube SAM 3.1 de 0,483 a 0,508 en ELEGIR.
- **Ajuste:** rejilla de 96 configuraciones en ELEGIR (partido y rucks, cámaras A y B); comprobado en COMPROBAR (melé y
  touche/maul); medida única en prueba1 y Gòtics. No se ha entrenado nada.
- **Resultado (v3 → v3 + SAM 3.1, con relevo):**

| banco | HOTA 0,50–0,75 | HOTA@0,5 | HOTA@0,75 | IDF1 | cambios id/jugador |
|---|---|---|---|---|---|
| Sim ELEGIR (mejor de 96) | 0,521 → 0,508 | 0,568 → 0,550 | 0,444 → 0,437 | 0,585 → 0,556 | 8,4 → 10,1 |
| Sim COMPROBAR | 0,521 → 0,516 | 0,564 → 0,556 | 0,455 → 0,455 | 0,550 → 0,532 | 17,7 → 18,8 |
| prueba1 (real) | 0,528 → 0,507 | 0,583 → 0,560 | 0,444 → 0,428 | 0,616 → 0,563 | 7,6 → 9,0 |
| Gòtics (real) | 0,407 → 0,405 | 0,443 → 0,440 | 0,351 → 0,347 | 0,429 → 0,433 | 2,7 → 2,9 |

  SAM 3 con relevo, como referencia: ELEGIR 0,517, COMPROBAR 0,515, prueba1 0,522 (sin relevo era 0,512 / 0,521 / 0,509).
- **Conclusión:** no mejora a v3 en ningún banco; en COMPROBAR y Gòtics empata dentro del ruido (±0,01) y en ELEGIR y
  prueba1 pierde. SAM 3.1 sí sigue mejor a las personas dentro del contacto, pero lo que se gana se pierde al conectarlo
  con v3: jugadores sin pista de SAM al entrar (no coincide ninguna caja), pistas que se pierden en las fronteras y
  emparejar máscaras (solo la parte visible) con cajas de v3. Como asociador automático, no seguir; la pureza apunta a que
  sirve como **propuesta para una herramienta de etiquetado** (plan B), donde una persona corrige los fallos.
- **Gasto:** tanda 12 ~0,25 $ y tanda 12b 1,09 $ (crédito 8,95 → 7,86 $; RTX 4090 Reino Unido, 0,554 $/h, ~2 h). Tope
  de la 12b subido de 1 $ a 1,5 $ para llegar a los clips reales. Plan de identidad: 3,94 $ de 6 $.

![SAM 3.1 frente a v3](sam31_contactos.png)

![prueba1: HOTA por umbral de IoU](sam31_curva_prueba1.png)

### SAM solo en la decisión de salida de los grupos (`tracking_lab/sam_salida.py`, CPU, 2026-12-14)

- **Pregunta:** ¿hay una forma mejor de combinar SAM con v3 que reescribir sus ids frame a frame?
- **Dónde están los errores de v3** (los 8 clips de simulación): el 91 % de sus 2.991 cambios de id ocurre a ≤ 15
  frames de un grupo (`GRUPO_ELEGIDO`), es decir, donde actúa SAM.
- **Acierto a la salida** (240 salidas de grupo en la simulación, ±3 %; la medida fijada para validar una pista de
  identidad): ¿a quién de los que entraron asigna cada uno el tramo que sale?

| pista | acierto |
|---|---|
| azar | 15 % |
| re-ID `clean` (apariencia, lo de hoy) | 68 % |
| SAM 3 solo, donde decide (90 % de las salidas) | 66 % (19 % se lo da a alguien que no entró) |
| SAM 3.1 solo, donde decide (75 %) | 67 % (13 % fuera) |
| **SAM 3; si no lo tiene o se sale de los candidatos, re-ID** | **77 %** (ELEGIR 64 → 75 %, COMPROBAR 77 → 81 %) |
| SAM 3.1; si no, re-ID | 70 % |
| cuando SAM 3 y el re-ID señalan al mismo (38 % de las salidas) | 99 % (SAM 3.1: 96 %) |
| cuando discrepan (35 %) | SAM 3 acierta el 64 %, el re-ID el 38 % |

  SAM y la apariencia fallan en casos distintos, y juntos se complementan. Sigue lejos del 90 % que haría falta.
- **En el tracker:** la unión de `grupos.py` (configuración elegida antes: `GRUPO_ELEGIDO`, `w_app` 2, `w_pos` 0,
  `w_orig` 1, `beta` 1) con una rebaja `w` en el enlace que propone SAM. **Ojo:** la unión encadena «antes → dentro →
  después» por la pista de v3, así que la rebaja va al último tramo de *dentro* del grupo de la pista sembrada. Premiar
  el salto directo «antes → después» dejaba huérfano el tramo de dentro y empeoraba con `w` grande. `w` ∈ {0,25, 0,5,
  1, 2, 4} se eligió en ELEGIR: **2** para los dos SAM. Nada entrenado.

| banco | v3 | + grupos | + grupos con salida de SAM 3 | + grupos con salida de SAM 3.1 |
|---|---|---|---|---|
| ELEGIR (sim): HOTA 0,50–0,75 / IDF1 / cambios por jugador | 0,521 / 0,585 / 8,4 | 0,523 / 0,593 / 8,4 | **0,530 / 0,600 / 8,6** | 0,526 / 0,596 / 8,5 |
| COMPROBAR (sim) | 0,521 / 0,550 / 17,7 | 0,520 / 0,557 / 17,7 | **0,524 / 0,562 / 17,8** | 0,519 / 0,555 / 17,8 |
| prueba1 (real, medida única) | 0,528 / 0,616 / 7,6 | 0,533 / 0,632 / 7,8 | **0,538 / 0,641 / 8,0** | 0,533 / 0,632 / 7,9 |
| Gòtics (real) | 0,407 / 0,430 / 2,7 | 0,401 / 0,419 / 2,7 | sin caché de SAM 3 | 0,401 / 0,419 / 2,7 |

  HOTA@0,5 en prueba1: 0,583 → 0,594; HOTA@0,75: 0,444 → 0,452. Con SAM 3 ningún clip de simulación empeora frente a
  v3; en COMPROBAR la subida es de un solo clip (melé A, 0,461 → 0,472) y los otros tres quedan igual. SAM 3.1 no
  ayuda: sus trozos pierden a los tapados y, en real, su caché está casi vacía (70 % y 85 % de filas sin máscara).
- **Lectura:** es la primera forma de usar SAM que no empeora a v3 y mejora algo en real (+0,010 de HOTA, en el borde
  del ruido; +0,025 de IDF1, fuera). Sube el tiempo con la identidad correcta (IDF1), pero los cambios de id por
  jugador suben un poco (7,6 → 8,0 en prueba1). El techo es bajo: con salidas perfectas, grupos solo da +0,015–0,034
  en la simulación, porque dentro de los montones manda la caja. Lo más útil es la señal de acuerdo: cuando SAM 3 y la
  apariencia coinciden aciertan el 99 %. Sirve como enlace seguro para la capa de identidad. En una herramienta de
  etiquetado, solo habría que preguntar a una persona en las salidas en que discrepan (~1/3).
- Gráficos: `python -m tracking_lab.sam_salida_grafico`.

![SAM en la salida de los grupos](sam_salida.png)

![Tracking con SAM solo en la salida](sam_union.png)

![prueba1: HOTA por umbral de IoU con SAM 3 en la salida](sam_union_curva_prueba1.png)

### SAM para las cajas de los montones (`tracking_lab/sam_cajas.py`, CPU, 2026-12-14)

- **Diagnóstico** (los 8 clips de simulación, fotogramas con grupo, GT solo para medir): en los jugadores que
  encuentran los dos, la caja de SAM 3 se ajusta mejor que la de v3. IoU medio con la caja verdadera 0,791 → 0,817;
  IoU ≥ 0,75 67 % → 72 %. Gana en los 8 clips. SAM 3.1: 0,809 → 0,836.
  - De las 17.328 apariciones de jugadores que v3 no encuentra en los montones, SAM 3 tiene 8.367 (48 %).
  - De las 5.419 cajas sobrantes de v3, SAM sigue 3.820 (70 %): lo sembramos con ellas, así que no las quita.
- **En el tracker**, sin entrenar nada. τ y el modo se eligieron en ELEGIR:
  - las filas de v3 dentro del grupo cambian su caja por la de SAM, o por la media de las dos, si se emparejan con
    IoU ≥ τ;
  - o se añaden las cajas de SAM que v3 no tiene.
  - Elegido: **media de las dos cajas con τ 0,3**, sobre lo mejor hasta ahora (grupos con la salida de SAM 3).

| banco | grupos + salida SAM 3 | + cajas media v3/SAM | (HOTA@0,75) | IDF1 | cambios id/jugador |
|---|---|---|---|---|---|
| ELEGIR (sim) | 0,530 | **0,534** | 0,451 → 0,458 | 0,600 → 0,601 | 8,6 → 8,8 |
| COMPROBAR (sim) | 0,524 | **0,528** | 0,457 → 0,463 | 0,562 → 0,568 | 17,8 → **20,6** |
| prueba1 (real, medida única) | 0,538 | **0,544** | 0,452 → 0,459 | 0,641 → 0,643 | 8,0 → 8,2 |

- **Resultado:** +0,004–0,006 de HOTA 0,50–0,75, dentro del ruido. La subida sale sobre todo de α altos (HOTA@0,75
  +0,007) y de DetA, pero los cambios de id suben, mucho en COMPROBAR (+16 %). Al mover las cajas en los montones,
  algunas pasan a emparejarse con el vecino. Con τ 0,7 los cambios no suben, pero la ganancia es la mitad.
- **Con las cajas de SAM 3.1** (misma prueba, salida del grupo con SAM 3; elegido en ELEGIR: media con τ 0,5): ELEGIR
  0,530 → 0,533, COMPROBAR 0,524 → 0,526 (IDF1 igual, cambios 17,8 → 18,2), prueba1 0,538 → 0,541 (HOTA@0,75 0,452 →
  0,457, cambios 8,0 → 8,1); Gòtics, sobre v3, 0,407 → 0,407. Algo menos de HOTA que con SAM 3 pero muchos menos
  cambios de id de más. En real su caché está casi vacía (prueba1 70 %, Gòtics 85 % de filas sin máscara, hecha antes
  del arreglo de `_sesion_31_seguro`): la medida real de 3.1 se queda corta.
- **Añadir** los jugadores que SAM ve y v3 no **empeora** (COMPROBAR −0,02): como ya vimos en `diag_cajas`, añadir
  cajas en los montones multiplica los cambios de id.
- **Lectura:** SAM hace cajas algo mejores, pero el premio es pequeño. Lo que limitaba las cajas en `diag_cajas` eran
  las sobrantes y la imprecisión del detector, y SAM, sembrado con las de v3, hereda las sobrantes. De v3 a todo lo
  de SAM junto, en prueba1: 0,528 → 0,544, IDF1 0,616 → 0,643, cambios 7,6 → 8,2.

![SAM 3 para las cajas de los montones](sam_cajas.png)

### Dos cámaras para decidir quién sale de cada grupo (`tracking_lab/sam_dos_camaras.py`, CPU, 2026-12-14)

- **Pregunta:** si cada montón se ve desde las dos bandas (como en Hospitalet), ¿la otra cámara ayuda a decidir quién
  sale? Hoy, con una cámara (SAM 3 y, si no lo tiene, el re-ID), acierta el **77 %** de las salidas; para que valga la
  pena hacía falta acercarse al 90 %.
- **Banco:** los 4 partidos de la tanda 4 con sus dos cámaras (ELEGIR: partido y rucks; COMPROBAR: melé y touche-maul),
  240 salidas de grupo, cada cámara hace de principal una vez. GT solo para medir. Nada se entrena; las reglas se
  fijaron antes de medir.
- **Voto de la otra cámara:** buscar en ella al que sale, seguirlo hacia atrás (por su pista o, si allí también estaba
  en un grupo, con su propia decisión de salida) y ver cuál de los que entraron es, por posición en el campo.
  - **Oráculo:** se sabe por el GT qué pista de la otra cámara es el mismo jugador (pero con sus errores de
    seguimiento).
  - **Realista:** pies proyectados al campo con la calibración de cada cámara (error de 0,4 m fuera de los montones) más
    un error de la otra cámara de 0, 1, 2 o 4 m.
- **Reglas:** «desempate» (si SAM y el re-ID de la cámara coinciden, eso; si no, la otra cámara; si no vota, lo de
  siempre) y «mayoría de 3 votos».

| acierto a la salida (240) | ELEGIR | COMPROBAR | todo | la otra cámara vota en | y acierta |
|---|---|---|---|---|---|
| una cámara (SAM 3; si no, re-ID) | 75 % | 81 % | **77 %** | — | — |
| + otra, emparejada perfecta (oráculo), desempate | 79 % | 78 % | **79 %** | 35 % | 81 % |
| + otra por posición, error 0 m | 77 % | 74 % | 76 % | 17 % | 61 % |
| + otra por posición, error 1 m | 75 % | 73 % | 75 % | 21 % | 55 % |
| + otra por posición, error 2 m | 71 % | 70 % | 71 % | 31 % | 42 % |
| + otra por posición, error 4 m | 64 % | 62 % | 63 % | 51 % | 32 % |

- La mayoría de 3 votos da lo mismo o algo menos (oráculo 77 %).
- **Resultado: no ayuda.** Ni con la correspondencia perfecta pasa del 79 % (+2 puntos, dentro del ruido de ±3 %, y en
  COMPROBAR baja). Con posiciones reales empeora siempre.
- **Por qué:**
  - Un montón también es un montón desde la otra banda. Cuando alguien sale de un grupo en una cámara, en la otra está
    en un grupo el 24 % de las veces y sin seguir el 15 %. Solo el 61 % está fuera.
  - Cuando la otra cámara sí vota, acierta como la primera (81 % frente a 77 %): tiene el mismo problema.
  - Por posición, al salir del montón el más cercano en el campo suele ser un compañero (lo mismo que en
    `ident_ab_real`: dentro de los grupos solo el 58 % de los emparejamientos A↔B son correctos).
  - Los casos en que las dos cámaras y el re-ID coinciden aciertan el 100 %, pero son el 8–11 % de las salidas. Que SAM
    y el re-ID coincidan en una sola cámara ya daba 99 % en el 38 %.
- **Lectura:** las dos cámaras de Hospitalet no sirven para la decisión de salida de los grupos. Para identidad siguen
  sirviendo fuera de los montones (dorsal visible desde un lado y no desde el otro), como ya medimos en el filtro 3.0.
  No merece la pena pasar SAM por Hospitalet con este fin.

![Dos cámaras para decidir quién sale de cada grupo](sam_dos_camaras.png)
