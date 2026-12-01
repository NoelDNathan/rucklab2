# Laboratorio de tracking v1 — resultados sin render (capa A')
Secuencias sintéticas de 120 s a 30 fps vistas por un móvil en la grada (3–8 m de altura, paneo + zoom). Cajas de verdad = **parte visible** (política de etiquetado acordada); un jugador cuenta como etiquetado si su visibilidad ≥ 10 % y su parte visible ≥ 40 px.
Variantes con `@det-gt` usan detecciones perfectas y con `@cam-gt` la cámara exacta (experimentos oráculo). Sin `@cam-gt`, la cámara/homografía lleva un error de calibración suave (~0.25° y ~1.5 % de zoom).

## Escenario `partido` (3 semillas)
| variante | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | IDs/jugador |
|---|---|---|---|---|---|---|---|
| `sort` | 0.24 | 0.08 | 0.71 | 0.18 | 0.83 | 1607 | 25.0 |
| `bytetrack` | 0.25 | 0.09 | 0.71 | 0.20 | 0.83 | 1418 | 17.3 |
| `bytetrack+cmc` | 0.28 | 0.11 | 0.73 | 0.22 | 0.86 | 1149 | 15.0 |
| `pitch` | 0.25 | 0.08 | 0.78 | 0.21 | 0.80 | 9428 | 5.3 |
| `pitch-sin-equipo-ni-dorsal` | 0.24 | 0.08 | 0.78 | 0.20 | 0.83 | 6530 | 5.8 |
| `pitch-sin-dorsal` | 0.25 | 0.08 | 0.78 | 0.21 | 0.80 | 9605 | 5.6 |
| `pitch@cam-gt` | 0.28 | 0.11 | 0.77 | 0.25 | 0.80 | 9186 | 4.7 |
| `pitch-v2` | 0.27 | 0.09 | 0.77 | 0.23 | 0.82 | 8010 | 6.1 |
| `pitch-v2@det-gt,cam-gt` | 0.42 | 0.19 | 0.97 | 0.35 | 0.96 | 3096 | 5.3 |
| `bytetrack@det-gt` | 0.31 | 0.12 | 0.82 | 0.23 | 0.92 | 1048 | 14.6 |
| `bytetrack+cmc@det-gt` | 0.35 | 0.14 | 0.85 | 0.27 | 0.95 | 767 | 12.4 |
| `pitch@det-gt,cam-gt` | 0.43 | 0.19 | 0.97 | 0.35 | 0.96 | 3037 | 5.0 |

Supervivencia de ID al salir de cada evento (fracción de participantes que conserva su ID):

| variante | lineout | maul | ruck | scrum |
|---|---|---|---|---|
| `sort` | 0.00 | 0.04 | 0.10 | 0.00 |
| `bytetrack` | 0.00 | 0.04 | 0.13 | 0.03 |
| `bytetrack+cmc` | 0.04 | 0.04 | 0.11 | 0.16 |
| `pitch` | 0.19 | 0.17 | 0.23 | 0.00 |
| `pitch-sin-equipo-ni-dorsal` | 0.27 | 0.09 | 0.22 | 0.06 |
| `pitch-sin-dorsal` | 0.25 | 0.22 | 0.20 | 0.06 |
| `pitch@cam-gt` | 0.30 | 0.26 | 0.25 | 0.10 |
| `pitch-v2` | 0.25 | 0.17 | 0.20 | 0.06 |
| `pitch-v2@det-gt,cam-gt` | 0.28 | 0.26 | 0.59 | 0.19 |
| `bytetrack@det-gt` | 0.00 | 0.13 | 0.18 | 0.03 |
| `bytetrack+cmc@det-gt` | 0.14 | 0.22 | 0.21 | 0.10 |
| `pitch@det-gt,cam-gt` | 0.26 | 0.26 | 0.56 | 0.19 |

## Escenario `rucks` (3 semillas)
| variante | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | IDs/jugador |
|---|---|---|---|---|---|---|---|
| `sort` | 0.25 | 0.09 | 0.72 | 0.20 | 0.84 | 1624 | 23.7 |
| `bytetrack` | 0.25 | 0.09 | 0.71 | 0.20 | 0.84 | 1450 | 16.2 |
| `bytetrack+cmc` | 0.26 | 0.09 | 0.73 | 0.21 | 0.85 | 1217 | 14.5 |
| `pitch` | 0.23 | 0.07 | 0.77 | 0.19 | 0.77 | 11311 | 5.2 |
| `pitch-sin-equipo-ni-dorsal` | 0.22 | 0.06 | 0.78 | 0.18 | 0.80 | 8676 | 5.6 |
| `pitch-sin-dorsal` | 0.23 | 0.07 | 0.78 | 0.19 | 0.77 | 11537 | 5.4 |
| `pitch@cam-gt` | 0.27 | 0.09 | 0.77 | 0.24 | 0.78 | 11049 | 4.4 |
| `pitch-v2` | 0.24 | 0.08 | 0.77 | 0.20 | 0.79 | 10202 | 6.3 |
| `pitch-v2@det-gt,cam-gt` | 0.41 | 0.17 | 0.98 | 0.34 | 0.96 | 3171 | 5.0 |
| `bytetrack@det-gt` | 0.31 | 0.12 | 0.83 | 0.23 | 0.93 | 995 | 13.7 |
| `bytetrack+cmc@det-gt` | 0.32 | 0.13 | 0.84 | 0.24 | 0.94 | 837 | 12.6 |
| `pitch@det-gt,cam-gt` | 0.42 | 0.18 | 0.98 | 0.34 | 0.96 | 3130 | 4.4 |

Supervivencia de ID al salir de cada evento (fracción de participantes que conserva su ID):

| variante | ruck | scrum |
|---|---|---|
| `sort` | 0.06 | 0.00 |
| `bytetrack` | 0.10 | 0.00 |
| `bytetrack+cmc` | 0.08 | 0.07 |
| `pitch` | 0.14 | 0.06 |
| `pitch-sin-equipo-ni-dorsal` | 0.10 | 0.06 |
| `pitch-sin-dorsal` | 0.12 | 0.06 |
| `pitch@cam-gt` | 0.14 | 0.06 |
| `pitch-v2` | 0.18 | 0.06 |
| `pitch-v2@det-gt,cam-gt` | 0.40 | 0.19 |
| `bytetrack@det-gt` | 0.13 | 0.06 |
| `bytetrack+cmc@det-gt` | 0.13 | 0.06 |
| `pitch@det-gt,cam-gt` | 0.42 | 0.25 |

## Escenario `mele` (3 semillas)
| variante | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | IDs/jugador |
|---|---|---|---|---|---|---|---|
| `sort` | 0.25 | 0.09 | 0.71 | 0.20 | 0.83 | 1541 | 23.0 |
| `bytetrack` | 0.27 | 0.11 | 0.70 | 0.23 | 0.82 | 1366 | 15.3 |
| `bytetrack+cmc` | 0.30 | 0.13 | 0.71 | 0.24 | 0.84 | 1113 | 13.5 |
| `pitch` | 0.28 | 0.11 | 0.75 | 0.25 | 0.75 | 11192 | 4.9 |
| `pitch-sin-equipo-ni-dorsal` | 0.27 | 0.10 | 0.76 | 0.24 | 0.80 | 6826 | 5.2 |
| `pitch-sin-dorsal` | 0.28 | 0.11 | 0.76 | 0.24 | 0.75 | 11175 | 4.9 |
| `pitch@cam-gt` | 0.29 | 0.11 | 0.76 | 0.25 | 0.76 | 10441 | 4.1 |
| `pitch-v2` | 0.28 | 0.11 | 0.75 | 0.24 | 0.77 | 9648 | 5.5 |
| `pitch-v2@det-gt,cam-gt` | 0.45 | 0.21 | 0.97 | 0.37 | 0.96 | 2756 | 4.8 |
| `bytetrack@det-gt` | 0.35 | 0.15 | 0.83 | 0.27 | 0.93 | 1006 | 12.7 |
| `bytetrack+cmc@det-gt` | 0.38 | 0.17 | 0.85 | 0.30 | 0.94 | 798 | 11.9 |
| `pitch@det-gt,cam-gt` | 0.46 | 0.22 | 0.97 | 0.38 | 0.96 | 2768 | 4.6 |

Supervivencia de ID al salir de cada evento (fracción de participantes que conserva su ID):

| variante | ruck | scrum |
|---|---|---|
| `sort` | 0.10 | 0.04 |
| `bytetrack` | 0.12 | 0.07 |
| `bytetrack+cmc` | 0.15 | 0.06 |
| `pitch` | 0.21 | 0.11 |
| `pitch-sin-equipo-ni-dorsal` | 0.18 | 0.10 |
| `pitch-sin-dorsal` | 0.20 | 0.05 |
| `pitch@cam-gt` | 0.22 | 0.09 |
| `pitch-v2` | 0.16 | 0.07 |
| `pitch-v2@det-gt,cam-gt` | 0.55 | 0.30 |
| `bytetrack@det-gt` | 0.26 | 0.08 |
| `bytetrack+cmc@det-gt` | 0.25 | 0.16 |
| `pitch@det-gt,cam-gt` | 0.50 | 0.27 |

## Escenario `touche_maul` (3 semillas)
| variante | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | IDs/jugador |
|---|---|---|---|---|---|---|---|
| `sort` | 0.28 | 0.11 | 0.71 | 0.23 | 0.83 | 1695 | 23.2 |
| `bytetrack` | 0.30 | 0.13 | 0.71 | 0.25 | 0.83 | 1538 | 15.8 |
| `bytetrack+cmc` | 0.32 | 0.14 | 0.72 | 0.27 | 0.84 | 1122 | 13.7 |
| `pitch` | 0.28 | 0.11 | 0.76 | 0.26 | 0.77 | 10787 | 4.6 |
| `pitch-sin-equipo-ni-dorsal` | 0.28 | 0.11 | 0.77 | 0.25 | 0.81 | 7301 | 4.9 |
| `pitch-sin-dorsal` | 0.28 | 0.11 | 0.76 | 0.25 | 0.77 | 10778 | 4.7 |
| `pitch@cam-gt` | 0.30 | 0.12 | 0.77 | 0.28 | 0.78 | 9881 | 4.0 |
| `pitch-v2` | 0.31 | 0.13 | 0.76 | 0.28 | 0.78 | 9278 | 5.1 |
| `pitch-v2@det-gt,cam-gt` | 0.47 | 0.23 | 0.97 | 0.40 | 0.96 | 2915 | 4.6 |
| `bytetrack@det-gt` | 0.37 | 0.17 | 0.83 | 0.30 | 0.93 | 1115 | 13.3 |
| `bytetrack+cmc@det-gt` | 0.40 | 0.19 | 0.85 | 0.32 | 0.95 | 741 | 11.4 |
| `pitch@det-gt,cam-gt` | 0.45 | 0.21 | 0.98 | 0.38 | 0.96 | 2878 | 4.1 |

Supervivencia de ID al salir de cada evento (fracción de participantes que conserva su ID):

| variante | lineout | maul | ruck | scrum |
|---|---|---|---|---|
| `sort` | 0.00 | 0.15 | 0.07 | 0.00 |
| `bytetrack` | 0.00 | 0.11 | 0.10 | 0.00 |
| `bytetrack+cmc` | 0.08 | 0.16 | 0.10 | 0.00 |
| `pitch` | 0.19 | 0.15 | 0.19 | 0.06 |
| `pitch-sin-equipo-ni-dorsal` | 0.11 | 0.17 | 0.12 | 0.06 |
| `pitch-sin-dorsal` | 0.17 | 0.12 | 0.16 | 0.06 |
| `pitch@cam-gt` | 0.15 | 0.06 | 0.19 | 0.12 |
| `pitch-v2` | 0.15 | 0.13 | 0.19 | 0.06 |
| `pitch-v2@det-gt,cam-gt` | 0.33 | 0.31 | 0.47 | 0.12 |
| `bytetrack@det-gt` | 0.00 | 0.17 | 0.18 | 0.00 |
| `bytetrack+cmc@det-gt` | 0.19 | 0.20 | 0.18 | 0.00 |
| `pitch@det-gt,cam-gt` | 0.33 | 0.33 | 0.50 | 0.06 |

## Escenario `patadas` (3 semillas)
| variante | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | IDs/jugador |
|---|---|---|---|---|---|---|---|
| `sort` | 0.22 | 0.07 | 0.71 | 0.18 | 0.82 | 1839 | 25.5 |
| `bytetrack` | 0.23 | 0.08 | 0.70 | 0.19 | 0.83 | 1640 | 17.2 |
| `bytetrack+cmc` | 0.25 | 0.08 | 0.72 | 0.19 | 0.85 | 1365 | 15.3 |
| `pitch` | 0.21 | 0.06 | 0.77 | 0.17 | 0.75 | 12099 | 5.2 |
| `pitch-sin-equipo-ni-dorsal` | 0.20 | 0.06 | 0.78 | 0.16 | 0.79 | 9466 | 5.6 |
| `pitch-sin-dorsal` | 0.21 | 0.06 | 0.77 | 0.18 | 0.75 | 12158 | 5.6 |
| `pitch@cam-gt` | 0.25 | 0.08 | 0.77 | 0.22 | 0.76 | 11302 | 4.1 |
| `pitch-v2` | 0.23 | 0.07 | 0.77 | 0.19 | 0.76 | 11379 | 6.3 |
| `pitch-v2@det-gt,cam-gt` | 0.38 | 0.15 | 0.97 | 0.31 | 0.95 | 3521 | 4.7 |
| `bytetrack@det-gt` | 0.29 | 0.10 | 0.81 | 0.22 | 0.92 | 1116 | 14.6 |
| `bytetrack+cmc@det-gt` | 0.32 | 0.12 | 0.84 | 0.24 | 0.94 | 867 | 13.2 |
| `pitch@det-gt,cam-gt` | 0.38 | 0.15 | 0.97 | 0.31 | 0.96 | 3447 | 4.4 |

Supervivencia de ID al salir de cada evento (fracción de participantes que conserva su ID):

| variante | lineout | maul | ruck | scrum |
|---|---|---|---|---|
| `sort` | 0.00 | 0.10 | 0.09 | 0.00 |
| `bytetrack` | 0.00 | 0.00 | 0.09 | 0.03 |
| `bytetrack+cmc` | 0.03 | 0.00 | 0.07 | 0.00 |
| `pitch` | 0.03 | 0.00 | 0.11 | 0.00 |
| `pitch-sin-equipo-ni-dorsal` | 0.06 | 0.00 | 0.10 | 0.03 |
| `pitch-sin-dorsal` | 0.03 | 0.10 | 0.15 | 0.03 |
| `pitch@cam-gt` | 0.12 | 0.10 | 0.17 | 0.00 |
| `pitch-v2` | 0.16 | 0.00 | 0.13 | 0.03 |
| `pitch-v2@det-gt,cam-gt` | 0.25 | 0.10 | 0.42 | 0.07 |
| `bytetrack@det-gt` | 0.00 | 0.00 | 0.15 | 0.00 |
| `bytetrack+cmc@det-gt` | 0.09 | 0.00 | 0.18 | 0.03 |
| `pitch@det-gt,cam-gt` | 0.38 | 0.20 | 0.40 | 0.17 |

## Supervivencia de ID tras desaparecer (todas las secuencias)

**Desaparición por oclusión** (fracción que recupera el mismo ID):

| variante | 0.3-1s | 1-2s | 2-4s | 4-8s | >8s |
|---|---|---|---|---|---|
| `sort` | 0.10 | 0.07 | 0.02 | 0.01 | 0.00 |
| `bytetrack` | 0.12 | 0.12 | 0.02 | 0.01 | 0.00 |
| `bytetrack+cmc` | 0.15 | 0.11 | 0.01 | 0.02 | 0.00 |
| `pitch` | 0.16 | 0.11 | 0.04 | 0.05 | 0.09 |
| `pitch-sin-equipo-ni-dorsal` | 0.20 | 0.11 | 0.11 | 0.11 | 0.03 |
| `pitch-sin-dorsal` | 0.17 | 0.13 | 0.03 | 0.04 | 0.11 |
| `pitch@cam-gt` | 0.18 | 0.14 | 0.10 | 0.03 | 0.04 |
| `pitch-v2` | 0.18 | 0.17 | 0.07 | 0.06 | 0.02 |
| `pitch-v2@det-gt,cam-gt` | 0.38 | 0.30 | 0.16 | 0.00 | 0.11 |
| `bytetrack@det-gt` | 0.13 | 0.03 | 0.01 | 0.00 | 0.00 |
| `bytetrack+cmc@det-gt` | 0.17 | 0.03 | 0.01 | 0.00 | 0.00 |
| `pitch@det-gt,cam-gt` | 0.36 | 0.25 | 0.20 | 0.02 | 0.00 |

![huecos occlusion](img/huecos_occlusion.png)

**Desaparición por salir de plano** (fracción que recupera el mismo ID):

| variante | 0.3-1s | 1-2s | 2-4s | 4-8s | >8s |
|---|---|---|---|---|---|
| `sort` | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| `bytetrack` | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 |
| `bytetrack+cmc` | 0.13 | 0.00 | 0.00 | 0.00 | 0.00 |
| `pitch` | 0.58 | 0.33 | 0.44 | 0.20 | 0.04 |
| `pitch-sin-equipo-ni-dorsal` | 0.57 | 0.31 | 0.39 | 0.22 | 0.01 |
| `pitch-sin-dorsal` | 0.58 | 0.34 | 0.39 | 0.19 | 0.02 |
| `pitch@cam-gt` | 0.62 | 0.38 | 0.46 | 0.19 | 0.05 |
| `pitch-v2` | 0.66 | 0.41 | 0.38 | 0.29 | 0.13 |
| `pitch-v2@det-gt,cam-gt` | 0.75 | 0.54 | 0.53 | 0.37 | 0.19 |
| `bytetrack@det-gt` | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| `bytetrack+cmc@det-gt` | 0.16 | 0.00 | 0.00 | 0.00 | 0.00 |
| `pitch@det-gt,cam-gt` | 0.70 | 0.46 | 0.51 | 0.32 | 0.06 |

![huecos out_of_frame](img/huecos_out_of_frame.png)

## Barrido: calidad del detector

`level` 0 = perfecto, 1 = por defecto, 2 = muy ruidoso.

| nivel | HOTA bytetrack+cmc | HOTA pitch | IDF1 bytetrack+cmc | IDF1 pitch |
|---|---|---|---|---|
| 0.0 | 0.35 | 0.39 | 0.27 | 0.32 |
| 0.5 | 0.32 | 0.33 | 0.25 | 0.26 |
| 1.0 | 0.28 | 0.26 | 0.23 | 0.22 |
| 1.5 | 0.25 | 0.19 | 0.21 | 0.17 |
| 2.0 | 0.22 | 0.16 | 0.20 | 0.14 |

![ruido](img/ruido.png)

## Barrido: duración de los rucks

Supervivencia de ID de los participantes al salir del ruck.

| duración (s) | bytetrack+cmc | pitch | pitch (det+cam perfectas) |
|---|---|---|---|
| 2.0 | 0.09 | 0.14 | 0.43 |
| 4.0 | 0.10 | 0.09 | 0.43 |
| 7.0 | 0.03 | 0.09 | 0.40 |
| 10.0 | 0.04 | 0.11 | 0.40 |

## Barrido: altura de la cámara

Mismo partido y mismas semillas; cámara a 8 m de la banda, a la altura del medio campo.

| altura (m) | visibilidad media | HOTA bytetrack+cmc | HOTA pitch-v2 | IDF1 pitch-v2 | HOTA pitch-v2 (det+cam perfectas) | supervivencia ruck pitch-v2 |
|---|---|---|---|---|---|---|
| 3 | 0.78 | 0.29 | 0.27 | 0.25 | 0.45 | 0.20 |
| 5 | 0.82 | 0.37 | 0.36 | 0.35 | 0.48 | 0.33 |
| 8 | 0.86 | 0.42 | 0.43 | 0.43 | 0.64 | 0.36 |
| 12 | 0.88 | 0.43 | 0.47 | 0.50 | 0.67 | 0.39 |
