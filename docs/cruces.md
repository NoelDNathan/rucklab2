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
