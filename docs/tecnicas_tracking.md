# Técnicas de tracking: cuánto aporta cada una

Fecha: 2026-12-02. Banco: `python -m tracking_lab.banco correr|entrenar|tabla --out outputs/banco`.
Datos: `docs/tracking/banco_resumen.json`.

**Casos**
- **Laboratorio:** 15 secuencias de 2 min (partido, rucks, melé, touche/maul y patadas; 3 semillas cada uno).
  Detecciones simuladas con el ruido medido de YOLO11m a 1080p: recall por visibilidad 0,29 / 0,61 / 0,85 / 0,98;
  equipo desconocido en ~25 % de las cajas; dorsal leído en ~15 %.
- **Render:** el clip 1080p de 20 s con YOLO11m real, equipo «limpio», lecturas de dorsal y apariencia.
- **Dos cámaras** en cada caso:
  - «simulada»: deriva suave de calibración, σ 0,25°;
  - «líneas»: además, episodios de 1–2 s con la calibración perdida, como la calibración real por líneas.

**Base** = tracker v3 + unión por parejas + identidad por dorsal. Δ = variante − base (HOTA; AssA mide
mantener la identidad).

## 1. Resultados (ΔHOTA)

| Técnica | Lab simulada | Lab líneas | Render simulada | Render líneas |
|---|---|---|---|---|
| **Base (HOTA)** | 0,379 | 0,340 | 0,704 | 0,639 |
| *Quitar lo que ya hay* | | | | |
| − IoU con la caja compensada (CMC) | −0,024 | −0,027 | −0,031 | −0,046 |
| − identidad por dorsal | **−0,083** | **−0,084** | −0,006 | +0,002 |
| − equipo | −0,008 | −0,015 | −0,007 | +0,002 |
| − dos pasadas por confianza | −0,002 | −0,004 | −0,001 | −0,013 |
| − hipótesis cabeza | −0,003 | 0,000 | +0,004 | +0,007 |
| − unión por parejas | **+0,015** | **+0,014** | −0,002 | +0,002 |
| *Técnicas nuevas* | | | | |
| **+ opción de no emparejar** (arreglo del húngaro) | **+0,033** | **+0,018** | **+0,012** | **+0,021** |
| + CMC con la homografía real (por imagen) | +0,005 | +0,006 | 0,000 | +0,010 |
| + cámara suavizada (gaussiana, σ 5 frames) | −0,002 | +0,016 | +0,015 | +0,002 |
| + corrección OC tras hueco | +0,003 | −0,003 | −0,012 | +0,010 |
| + cascada por IoU | +0,001 | −0,004 | −0,055 | −0,034 |
| Unión global (programa lineal, reglas de equipo y dorsal) | +0,002 | −0,003 | 0,000 | 0,000 |
| Unión global + tramos puros | +0,022 | −0,001 | −0,027 | −0,009 |
| Unión global + tramos puros + coste aprendido | +0,062 ⚠ | +0,049 ⚠ | −0,110 | −0,069 |
| *Combinaciones* | | | | |
| No emparejar + CMC | +0,030 | +0,032 | +0,012 | **+0,042** |
| No emparejar + CMC + cámara suavizada | +0,031 | +0,045 | +0,009 | +0,019 |
| **No emparejar + CMC + cámara suavizada − unión** | **+0,052** | **+0,069** | +0,007 | +0,020 |

⚠ El coste aprendido sube HOTA en el laboratorio solo porque apenas une: deja ~40 identidades por jugador.
Trocear tramos impuros mejora la métrica, pero no sirve para seguir jugadores. **Descartado.**

## 2. Lectura

1. **El hallazgo más útil fue un fallo, no una técnica.**
   - `linear_assignment` usaba el húngaro sin opción de «no emparejar». Empareja todo lo posible, aunque sea
     mediante una cadena de emparejamientos malos: si el jugador B no se detecta en un frame, su track roba
     la caja de A, y el track de A coge otra peor.
   - Arreglo: coste fijo de dejar un track o una detección sin pareja (`unmatched_cost=16`), como hace ByteTrack.
   - Mejora en los cuatro casos (+0,012 a +0,033) y quita ~800 cambios de identidad por secuencia en el laboratorio.
2. **Combinado con el CMC por imagen**, es lo mejor en el render con cámara por líneas: +0,042 HOTA, +0,067 AssA.
3. **La cámara suavizada** ayuda cuando la calibración salta (lab líneas +0,016, render simulada +0,015);
   si no, es neutra.
4. **Lo que ya había y sí importa:**
   - el IoU de cajas compensadas por el movimiento de cámara: sin él, el doble o triple de cambios de identidad;
   - la identidad por dorsal en partidos largos: −0,08 en el laboratorio si se quita.
5. **No funcionan (ahora):** cascada, corrección OC, unión global y tramos puros. La razón es la misma: **los
   tramos que salen del tracker no son puros.**
   - El 80–89 % de los cambios de identidad son *intercambios* entre dos jugadores, no identidades nuevas.
   - Causas (render): agrupamiento 37 %, cruce 34 % (cajas solapadas en la imagen aunque los jugadores
     estén a metros en el campo), oclusión 25 %, salida de imagen solo un 2 %.
   - Unir tramos impuros encadena errores; por eso, en el laboratorio, quitar la unión por parejas mejora (+0,015).
6. **Laboratorio frente a render:** las secuencias del laboratorio son 6 veces más largas (2 min) y con más
   agrupamientos. El AssA es bajo en términos absolutos (0,2), pero los signos coinciden con el render en lo
   que importa.

## 3. Configuración recomendada

- `PitchTracker(..., unmatched_cost=16)` y CMC por registro de imagen.
- Cámara suavizada si la calibración es por líneas.
- Unión por parejas solo en clips cortos.
- Siguiente paso: **purificar los tramos online**. Hay que atacar el intercambio en agrupamientos y cruces:
  - apariencia o re-ID afinada con render MPFB;
  - más peso al dorsal;
  - no actualizar un track con una caja solapada.
  - Después tendrá sentido volver a la unión global.
