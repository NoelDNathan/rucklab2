# ¿Qué estadísticas de partido salen bien con nuestro tracking? (`tracking_lab/stats_fiabilidad.py`, CPU, 2026-12-16)

- **Banco:** simulación, los 8 clips de la tanda 4 (4 partidos × 2 cámaras, 20 s), 225 jugadores. Verdad = posiciones
  del simulador mientras el jugador sale en imagen. Medido = pistas de v3, pies proyectados al campo con la calibración
  de la cámara y equipo por color. Nada se entrena.
- **Estadísticas** (como `pitch-replay`): forma del equipo, mapa de calor, distancias, velocidad máxima (0,6 s) y
  sprints (≥ 5,5 m/s durante ≥ 1 s; en la simulación nadie pasa de 7 m/s).

| estadística | error (mediana) |
|---|---|
| centro del equipo, por frame | 3,2 m |
| largo / anchura del equipo, por frame | 1,8 m / 5,6 m (p90 11 / 16 m) |
| área del equipo | 20 % |
| mapa de calor del equipo | correlación 0,78 |
| distancia total del equipo | 22 % |
| distancia por jugador, «la pista = el jugador» | **48 %**; su pista cubre el 47 % de su tiempo |
| velocidad máxima por jugador | 1,5 m/s |
| distancia por jugador, solo tramos fuera de grupo | **14 %** (pureza 0,95), pero cubre el 40 % de su distancia |

- **Lectura:**
  - Las estadísticas **por jugador** salen mal si se toma cada pista como un jugador: la mitad de su partido es de otro
    o no está. En los tramos seguros el error baja a ~14 %, pero solo se ve el 40 % de lo que corre.
  - Las **de equipo** son aproximadas: el centro y el mapa de calor valen para ver por dónde se juega; la anchura
    falla porque depende de los dos extremos (un falso positivo o un jugador perdido la cambia) y de la profundidad,
    que con cámara baja es lo peor medido.
  - Lo que limita no es solo la identidad: también los pies proyectados (0,4 m fuera de los montones, mucho peor
    lejos) y las cajas de más o de menos.
- **Siguiente:** estadísticas robustas (anchura con percentiles 10–90, distancias solo con posiciones seguras) y
  mostrar por jugador solo lo que la capa de identidad asigna con seguridad.

![Fiabilidad de las estadísticas](stats_fiabilidad.png)
