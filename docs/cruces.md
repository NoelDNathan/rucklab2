# Cruces: qué información los resuelve (oráculos)

Fecha: 2026-12-02. Banco: `python -m tracking_lab.cruces correr|tabla --out outputs/cruces`.
Datos: `docs/tracking/cruces_resumen.json`.

## Cómo se mide

**Cruce:** las cajas completas de dos jugadores se solapan en la imagen (IoU > 0,15).
En los 15 partidos del laboratorio (2 min cada uno) hay **≈ 28.700 cruces**.

**Acierto:** comparar la identidad que da el tracker a cada jugador antes del cruce (último segundo en que
están separados) y después (primer segundo tras separarse).
- **Bien:** los dos conservan su identidad.
- **Intercambio:** uno sale con la identidad del otro.
- **Identidad nueva:** el resto. El diagnóstico muestra que ~85–90 % de estos casos también son
  intercambios, pero con un **tercer** jugador del mismo grupo. El problema son los grupos, no las
  parejas.

**Base nueva:** v3 + opción de no emparejar + CMC + unión por parejas + dorsal; cámara simulada.

## Resultados (% de cruces bien resueltos)

| Variante | HOTA | Todos | Mismo equipo | Distinto equipo | Contacto (< 1,5 m) | Tapado fuerte |
|---|---|---|---|---|---|---|
| Base nueva | 0,409 | 28 % | 27 % | 30 % | 17 % | 21 % |
| *Geometría* | | | | | | |
| Oráculo cámara exacta | 0,407 | 29 % | 28 % | 30 % | 17 % | 21 % |
| Oráculo caja completa (pies del tapado) | 0,413 | 32 % | 31 % | 34 % | 18 % | 23 % |
| Las dos | 0,420 | 33 % | 33 % | 34 % | 19 % | 24 % |
| *Equipo y dorsal* | | | | | | |
| Oráculo equipo perfecto | 0,423 | 33 % | 31 % | 36 % | 21 % | 25 % |
| Oráculo dorsal en todas las cajas | 0,535* | 33 % | 32 % | 35 % | 23 % | 27 % |
| *Apariencia* (peso 4, el actual) | | | | | | |
| Perfecta | 0,571 | 55 % | 55 % | 54 % | 46 % | 49 % |
| *Apariencia con peso 12* | | | | | | |
| Perfecta | 0,722 | 84 % | 84 % | 84 % | 79 % | 83 % |
| Perfecta, peso 30 | 0,756 | 91 % | 91 % | 92 % | 89 % | 91 % |
| σ 1 (rank-1 entre compañeros ≈ 100 %) | 0,702 | 78 % | 78 % | 78 % | 73 % | 77 % |
| σ 2 (rank-1 ≈ 95 %) | 0,649 | 65 % | 65 % | 64 % | 60 % | 61 % |
| σ 3 (rank-1 ≈ 70 %) | 0,583 | 49 % | 50 % | 49 % | 44 % | 43 % |
| σ 4,5 (rank-1 ≈ 33 %, **como el re-ID de hoy**) | 0,498 | 36 % | 37 % | 36 % | 30 % | 29 % |
| σ 4,5, peso 4 | 0,456 | 32 % | 32 % | 33 % | 22 % | 25 % |
| Perfecta + reenganche con tracks perdidos | 0,557 | 54 % | 54 % | 53 % | 46 % | 48 % |

\* El dorsal sube HOTA troceando tramos (6,8 identidades por jugador): no resuelve los cruces.

**Rank-1 entre compañeros:** dada una vista de un jugador, ¿es el más parecido de su equipo él mismo?
El re-ID afinado con maniquíes da 0,33 (`outputs/reid_v3.log`); al azar sería 0,07.

## Lectura

1. **La geometría no es el problema.** Con la cámara exacta y la caja completa del tapado, los cruces bien
   resueltos solo pasan del 28 % al 33 %. Programar profundidad, oclusión o pies del tapado da poco.
2. **El equipo perfecto** solo arregla los cruces entre equipos distintos (intercambios del 6 % al 2 %).
   Los difíciles son los de compañeros: el 62 % de los cruces.
3. **La apariencia es la palanca, y necesita peso.**
   - Con el peso actual (4), ni la apariencia perfecta pasa del 55 %: la geometría la arrolla en los grupos.
   - Con peso 12–30, llega al 84–91 %.
4. **Hace falta un re-ID mucho mejor que el de hoy.**
   - Con rank-1 entre compañeros del 33 % (el actual) y peso 12: 36 % de cruces bien y HOTA +0,09.
   - Con rank-1 del 95 %: 65 % y HOTA +0,24.
   - **Objetivo de entrenamiento: rank-1 entre compañeros ≥ 0,9** con render de personas MPFB.
5. **El reenganche con tracks perdidos no aporta**: los fallos no son tracks perdidos sin recuperar, son
   intercambios dentro de los grupos.
6. **En el clip 1080p real**, con los histogramas de color, el mejor peso es 8: HOTA +0,007 (cámara
   simulada) y +0,013 (por líneas). Es poco porque la apariencia actual es floja.

## Siguiente paso

1. Entrenar un re-ID con el lote MPFB (tanda 2): identidades de 48 partidos, con pérdida contrastiva
   **entre compañeros** (negativos del mismo equipo) y solo con recortes limpios.
2. Medir su rank-1 entre compañeros y llevarlo al tracker con peso alto.

## Decisión diferida (2026-12-02): revisar el cruce cuando los jugadores se separan

`tracking_lab/cruce_diferido.py`, post-proceso sobre la salida del tracker y sin etiquetas:

1. episodio = pareja de tracks con cajas solapadas (IoU > 0,1), más quien toque a uno de los dos mientras
   dura;
2. prototipo de apariencia de cada track 1,5 s antes y 1,5 s después, solo con recortes limpios;
3. húngaro antes → después; si mejora a «nadie cambia» en más de un margen, se reetiqueta.

**No funciona.** En el clip de validación MPFB (re-ID centrado, peso 12):

| | HOTA | ids/jugador | cruces bien |
|---|---|---|---|
| sin corregir | 0,747 | 1,20 | 70 % |
| diferido, margen 0,05 | 0,696 | 1,53 | 62 % |
| diferido, margen 0,3 | 0,719 | 1,43 | 65 % |

**Con apariencia perfecta (oráculo) tampoco:** sobre la base sin apariencia, solo hace 7–10 cambios. HOTA
pasa de 0,612 a 0,631 y los cruces bien del 52 % al 53 %.

### Por qué: las identidades «parpadean», y es culpa del detector

Medido en los 6 clips, se cuenta cada cambio de identidad de un jugador. Se clasifica según si vuelve a
su id anterior en menos de medio segundo («parpadeo») o no:

| | cambios de id | parpadeos |
|---|---|---|
| detector MPFB, sin apariencia | 1.488 | 31 % |
| detector MPFB + re-ID centrado (peso 12) | 1.327 | 46 % |
| cajas perfectas | **158** | 28 % |

- Todos los cambios ocurren en frames en los que la caja del tracker tiene detección: no son predicciones
  a ciegas.
- En los grupos, el detector junta a dos jugadores en una caja o pierde al tapado. La recuperación con
  visibilidad baja es del 0,33. La caja de un vecino «se queda» un rato con su identidad.
- Con cajas perfectas hay **nueve veces menos** cambios de identidad.
- Así no hay un instante limpio de intercambio A↔B que corregir después: los tramos antes y después del
  contacto ya vienen mezclados.

**Conclusión:** el cuello de botella de los cruces está ahora en **detectar bien a los jugadores
agrupados**, no en asociar. Siguiente palanca:

- detector con más ejemplos de tapados (el render da la caja completa del tapado);
- detección por articulaciones (el render ya exporta 14 puntos por jugador) para separar a los que se
  solapan;
- caja completa (amodal) en vez de la visible.

## ¿Qué parte del detector frena el tracking? (2026-12-02)

`tracking_lab/escalera_det.py`, sobre los 6 clips MPFB. Oráculo con la verdad del render; cuatro factores:

- **caja:** caja visible exacta;
- **sobrantes:** sin detecciones que no son de nadie;
- **equipo:** equipo verdadero;
- **perdidos:** se añaden los jugadores con ≥ 3 articulaciones visibles que el detector no encuentra, lo
  que daría un detector de pose.

Media de los 6 clips, con re-ID centrado (peso 12):

| | HOTA | cruces bien | cambios de id |
|---|---|---|---|
| detector MPFB | 0,781 | 69 % | 1.335 |
| oráculo completo | **0,946** | **88 %** | 708 |
| completo sin «equipo» | 0,860 | **69 %** | 1.836 |
| completo sin «perdidos» | 0,858 | 78 % | 840 |
| completo sin «sobrantes» | 0,930 | 86 % | 783 |
| completo sin «caja» | 0,880 | 87 % | 947 |
| solo «equipo» | 0,798 | 75 % | 998 |
| solo «perdidos» | 0,793 | 66 % | 2.387 |
| solo «caja» | 0,825 | 70 % | 1.175 |

Sin apariencia: detector 0,664 y 47 %; oráculo completo 0,901 y 85 %.

### Lectura

1. **El equipo es el factor que más pesa.** Quitarlo del oráculo completo devuelve los cruces al 69 % del
   detector. El clasificador de color (`team_classifier.fit_assign`) en los clips MPFB:
   - acierta el 91 % de las que decide, con un 71 % en el peor clip;
   - **deja sin decidir el 28 %**, el 24 % incluso de los jugadores solos.
   - Con equipo dudoso, la puerta por equipo del tracker no separa a los rivales y la unión de tramos se
     equivoca.
2. **Los perdidos son el segundo factor**, y es lo que aportaría un detector por articulaciones: +9 puntos
   de cruces dentro del oráculo completo.
   - Solo, empeora: más detecciones de tapados con equipo dudoso y recorte contaminado multiplican los
     parpadeos.
   - Sirve cuando el equipo ya está bien.
3. **La caja no es problema.**
   - El detector ya ajusta muy bien: IoU mediana con la verdad 0,96 y cuartil inferior 0,91.
   - La variante «cajas con 3 px de error» es peor que el detector real: las cajas miden unos 46 × 106 px.
     Además las métricas castigan mucho la localización en cajas tan pequeñas.
4. **El re-ID no sirve para el equipo**: k-means sobre él da un 53 % de acierto. Se entrenó para separar
   compañeros, así que ignora la equipación. Juntarlo con el color tampoco ayuda (81 %).

### Siguiente paso

1. **Clasificador de equipo mejor** (CPU): embedding de equipación entrenado con triplete «mismo equipo /
   otro equipo» en el lote MPFB, agrupado por clip, más voto por track.
2. Después, el **detector de pose**, para recuperar a los tapados, que ya rinde cuando el equipo es fiable.
