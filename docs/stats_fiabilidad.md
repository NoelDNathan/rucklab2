# ¿Qué estadísticas de partido salen bien con nuestro tracking? (`tracking_lab/stats_fiabilidad.py`, CPU, 2026-12-16)

Estadísticas como las de `pitch-replay`: forma del equipo (centro, largo, anchura, área), mapa de calor, distancias,
velocidad máxima (0,6 s) y sprints (≥ 5,5 m/s durante ≥ 1 s). Las pistas se proyectan al campo: pies = centro de la
base de la caja, con la calibración de la cámara. Equipo de cada pista = color mayoritario de sus filas.

## Bancos y reglas

- **Simulación** (8 clips de la tanda 4, 20 s, 30 fps, 225 jugadores). Verdad = posiciones del simulador mientras el
  jugador sale en imagen.
  - **ELEGIR** (`partido_s4600`, `rucks_s4601`, con sus cámaras B) elige el suavizado y el filtro.
  - **COMPROBAR** (`mele_s4602`, `touche_maul_s4603`, con sus cámaras B) confirma.
- **Real, solo medir: prueba1** (30 s, etiquetado a 10 fps, 29 jugadores).
  - Referencia = las cajas etiquetadas a mano, proyectadas con la calibración por líneas y suavizadas igual que las
    nuestras. Equipo de referencia = color mayoritario de las detecciones que casan con cada caja (no hay equipo en el
    GT).
  - Es una referencia peor que la de la simulación: hereda los errores de la calibración y el temblor del etiquetado.
  - Aquí no se ajusta nada.
- **Nada se entrena.** Lo único que se elige (3 opciones de suavizado, 4 filtros) se elige en ELEGIR.

## Qué se ha cambiado

1. **Suavizado.**
   - Antes: media móvil de 0,5 s.
   - Ahora: **filtro de Kalman de velocidad constante + suavizador RTS**.
   - El ruido de cada medida depende de la profundidad: el error de 5 px de una caja aislada (30 px en contacto) se pasa
     a metros con la jacobiana de la proyección. Al fondo, 1 px pesa mucho más que delante.
   - Rellena huecos de hasta 2 s dentro de una pista.
   - Elegido en ELEGIR con identidad perfecta: error de distancia por jugador **3,2 %**, frente a 14 % de la media de
     0,5 s y 28 % en crudo.
2. **Filtro de pistas.**
   - Quita las pistas de menos de 1 s y las que pasan ≥ 80 % del tiempo en la banda (2–3 m de la línea) o fuera del
     campo: jueces de línea, público, suplentes.
3. **Forma robusta.** Largo y anchura del equipo entre los percentiles 10 y 90, no entre los extremos: un falso
   positivo o un jugador perdido ya no los cambia.
4. **Definición más justa de la distancia por jugador.**
   - Solo cuentan los jugadores con ≥ 20 m recorridos.
   - En el primer informe salía un 48 % porque un error de 2 m en un jugador que corre 3 m es un 70 %.
   - **Es un cambio de definición, no una mejora.** Con la definición nueva, «antes» da 18 % / 16 %.

## Resultados (error, mediana; antes = v3 con media de 0,5 s, sin filtro)

| estadística | ELEGIR (sim) | COMPROBAR (sim) | prueba1 (real) |
|---|---|---|---|
| centro del equipo, por frame | 3,68 → **3,47 m** | 2,79 → **2,04 m** | 1,73 → **1,62 m** |
| anchura del equipo (extremos) | 6,3 → 4,8 m | 4,1 → 1,35 m | 3,1 → 3,1 m |
| anchura del equipo, P10–P90 | 5,26 → **4,54 m** | 3,87 → **3,84 m** | 2,59 → **2,33 m** |
| largo del equipo, P10–P90 | 2,47 → 2,40 m | 2,02 → 1,47 m | 1,94 → 1,68 m |
| mapa de calor (correlación) | 0,78 → 0,80 | 0,80 → 0,83 | 0,80 → 0,82 |
| velocidad máxima por jugador | 1,05 → **0,51 m/s** | 1,91 → **0,74 m/s** | 3,09 → **0,73 m/s** |
| distancia por jugador («la pista que más le sigue = él») | 18 % → 13 % | 16 % → 22 % | 28 % → 28 % |
| … tiempo que su pista le sigue | 52 % | 38–41 % | 59 % |
| distancia por jugador, solo tramos seguros (fuera de grupo) | 5,5 % → **4,4 %** | 5,8 % → **3,5 %** | 18 % → **5,1 %** |
| … parte del tiempo que cubren | 50 % | 24 % | 42 % |
| distancia total del equipo | 12 % → 9 % | 29 % → 20 % | 12 % → 29 % |

Con la unión de grupos + SAM 3 («final») encima, el centro baja algo más (ELEGIR 3,30, COMPROBAR 1,76, prueba1 1,56 m)
y lo demás queda igual dentro del ruido.

### Oráculos (simulación)

| oráculo | centro | anchura P10–P90 | distancia por jugador | velocidad máxima |
|---|---|---|---|---|
| cajas perfectas | 0,11 / 0,21 m | 0,19 / 0,30 m | 2,4 % / 3,2 % | 0,27 / 0,33 m/s |
| nuestras cajas con identidad perfecta | 0,77 / 0,79 m | 0,80 / 1,15 m | 3,2 % / 4,5 % | 0,31 / 0,33 m/s |
| v3 mejorado con equipo perfecto | 2,16 / 1,40 m | 2,59 / 2,07 m | — | — |

(ELEGIR / COMPROBAR)

## Lectura

- **Velocidad máxima: arreglada.** De 1–3 m/s de error a 0,5–0,7 m/s en los tres bancos, real incluido. El temblor de
  los pies proyectados (sobre todo al fondo) era lo que la inflaba.
- **Forma del equipo y mapa de calor: algo mejor, y ya útiles para ver por dónde se juega.**
  - Centro a 1,6–3,5 m; anchura P10–P90 a 2,3–4,5 m.
  - Lo que queda es sobre todo **el equipo por color**: con el equipo perfecto, el centro baja a 1,4–2,2 m y la
    anchura casi a la mitad.
  - El color acierta entre el 61 % y el 98 % de las detecciones según el clip.
- **Distancia por jugador: la limita la identidad, no el suavizado.**
  - Tomando la pista como jugador, el error no baja de forma consistente: 13 %, 22 % y 28 %. Su pista solo le sigue el
    40–60 % del tiempo.
  - En los **tramos seguros** el error es del 4–5 % en los tres bancos, real incluido, pero solo cubren el 24–50 % del
    tiempo.
  - Con identidad perfecta y nuestras cajas sería del 3–4,5 %: el suavizado ya no es el problema.
- **Distancia total del equipo: no es fiable.** Que en la simulación salga bien es casualidad: se compensan dos errores.
  - Nos falta un 10–30 % del tiempo-jugador: jugadores sin pista, sobre todo en montones.
  - El ritmo medido (m/s) sale un 30–50 % alto: temblor restante, árbitro, duplicados.
  - En el real el balance es otro (falta un 19 % del tiempo y el ritmo sale un 13 % bajo frente a la referencia, que
    también tiembla), y el error pasa de 12 % a 29 %. No darla hasta corregir las dos cosas por separado.

## Probado y descartado (elegido en ELEGIR, confirmado en COMPROBAR)

| regla | qué hace | resultado |
|---|---|---|
| quitar al árbitro por color (≥ 50 % o ≥ 70 % de filas aisladas sin color de equipo) | árbitro y jueces son el grueso de las cajas sobrantes (800–1.400 filas por clip) | **empeora**: centro 3,47 → 4,9–5,6 m; quita jugadores reales |
| equipo por tramo (mayoría) | partir la pista en los grupos antes de votar | acierto por fila 0,79 → 0,73 / 0,74 → 0,64 |
| equipo por k-means del color medio de la pista | agrupar pistas en lugar de filas | 0,82 en ELEGIR, pero 0,62 en COMPROBAR (touche 0,45 / 0,34): inestable |
| centro del equipo por mediana | robusto a pistas sueltas | mejor en ELEGIR, peor en COMPROBAR: se queda la media |
| media móvil de 1 s | más suavizado | 22 % en distancia por jugador: borra carreras |

## Siguiente

- **Equipo por color más fiable.** Es lo que más pesa en las estadísticas de equipo (techo: la mitad de error en el
  centro).
- **Por jugador, solo lo que la capa de identidad asigna con seguridad**, y decir qué parte del partido cubre.
- **Distancia total del equipo**: estimar por separado el tiempo-jugador que falta (jugadores en imagen que no tienen
  pista) y el ritmo. Hasta entonces, no publicarla.

![Error de las estadísticas](stats_fiabilidad.png)

Datos: `outputs/stats/fiabilidad.json` (simulación) y `outputs/stats/fiabilidad_real.json` (prueba1). Repetir:
`python -m tracking_lab.stats_fiabilidad` (2 min), `python -m tracking_lab.stats_fiabilidad real` (20 s) y
`python -m tracking_lab.stats_grafico`.
