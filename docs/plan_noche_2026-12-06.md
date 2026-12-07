# Plan de la noche del 2026-12-06: mejorar la asociación

> **Resultado** (detalle en `docs/real_prueba1.md`, «Noche del 6 al 7 de diciembre»):
> - Aprobado todo y ejecutado por 0,70 $.
> - La simulación reproduce el problema real y ordenó bien las opciones.
> - Ni cortar + unir ni los re-ID nuevos superan al sistema actual (v3 + `clean`): se queda como está.
> - Sant Boi en R2 resultó ser una sola grabación duplicada.

**Objetivo:** subir la asociación (AssA 0,40–0,43; IDF1 0,58) en el clip real.

**Techo medido** (`oraculo_cortes.py`): cortar las pistas en los contactos y unir los trozos sin errores daría
HOTA 0,649 / IDF1 0,80. Hoy estamos en 0,532 / 0,58.

**Dos líneas de trabajo:**
1. Cortar bien y unir bien, todo ajustado en la simulación.
2. Un re-ID que distinga a compañeros de equipo, entrenado con vídeos reales sin etiquetas.

**Regla que se mantiene:** el GT de prueba1 (1:20–1:50) solo sirve para medir, una vez al final. Los umbrales, los
pesos y la elección de modelo salen de la simulación o de vídeo sin etiquetas.

Horas en UTC; en España, una más.

## Fase 1. Cortar y unir (CPU de la sesión, sin coste)

| Paso | Qué | Cuándo |
| --- | --- | --- |
| 1.0 | Detecciones RF-DETR (COCO) de los 8 clips sintéticos de la tanda 4: 4 de 20 s a 30 fps, cada uno con 2 cámaras, en total 4.800 frames. Corre en segundo plano, ~70 min. Con su GT (`boxes.npz`) mido pureza, HOTA e IDF1 igual que en el real. | 22:50–00:00 |
| 1.1 | Pasar `best_pipeline_v3` a esos clips. Medir lo mismo que en el real: % de cambios de id en contacto y pureza de tramos con y sin contacto. Así compruebo que la simulación reproduce el problema; si no lo hace, lo digo y no sigo ajustando ahí. | 00:00–00:30 |
| 1a | **Cortes dentro de los contactos.** Además de cortar al entrar y al salir, cortar cuando cambia con quién se toca y cuando la caja salta de posición o de tamaño. Umbrales elegidos con la pureza en la mitad de los clips y comprobados en la otra mitad. | 00:30–01:30 |
| 1b | **Unión global de tramos** por flujo de coste mínimo (matrices dispersas y enlaces podados). El coste combina apariencia (prototipo por tramo con `clean` + histogramas de color), movimiento (hueco y distancia), equipo y una opción de «no unir». No se pueden unir dos tramos que se solapan en el tiempo. Pesos ajustados en la simulación con la misma partición. | 01:30–03:30 |
| 1c | Enchufar el re-ID nuevo de la fase 2 cuando llegue. Si en la simulación y en la validación sin etiquetas no supera a `clean`, se queda `clean`. | 03:30–04:30 |
| 1d | **Una sola medida en el real** con lo elegido: HOTA, HOTA@0,5, IDF1, cambios de id por jugador y contactos bien resueltos. Si sale peor, lo cuento tal cual; no hay segunda vuelta mirando el GT. | 04:30–05:00 |

## Fase 2. Re-ID entre compañeros con vídeo real sin etiquetas (GPU de centro de datos)

### 2.1 Preparación (CPU, sin coste)

**Script `tracking_lab/tramos_reales.py` (nuevo).** Para cada vídeo:
- frames a 30 fps;
- RF-DETR, máscara de la banda y `best_pipeline_v3`;
- corte en los contactos (`oraculo_cortes.contactos`) y nos quedamos con los tramos **sin contacto**, que son puros
  (0,997 en el real);
- recortes de ≥ 40 px de alto en tramos de ≥ 1 s;
- equipo por color.

Lo pruebo con 20 s de prueba1 **fuera** de la ventana etiquetada.

**Script `tracking_lab/train_reid_tramos.py` (nuevo).**

Pares para entrenar:
- **Positivos:** dos recortes del mismo tramo separados ≥ 1 s.
- **Negativos:** solo tramos que **coinciden en el tiempo**, porque entonces son seguro personas distintas. Prioridad a
  los compañeros de equipo. Así se evitan los negativos falsos del muestreador de octubre.

Modelo:
- DINOv2-base, con las últimas capas descongeladas;
- SupCon + triplete con margen blando;
- arranca de `clean.pt` (R2 `experimentos/2026-10-29/reid_train/clean.pt`).

**Validación sin etiquetas** sobre un partido que no entra en el entrenamiento: acierto rank-1 entre tramos simultáneos
del mismo equipo. Con esa cifra se elige la época y el modelo.

**Vídeos**, recortados y pasados a 720p aquí antes de subirlos (~1,3 GB en total):
- Sant Boi sub-23: hasta 20 min de cada parte;
- Daventry: 2 min 47 s;
- solo en la variante C: el resto de prueba1, 0:00–1:15 y 1:55–2:30.

**Calendario:** scripts y pruebas en pequeño, 22:50–00:15; preparación de vídeos, 00:15–00:30.

### 2.2 Tanda 6 en GPU (`scripts/gpu/run_tanda6.sh`, todo encadenado en un solo script)

**Máquina:** RTX 4090 en un **centro de datos** europeo (`ofertas --datacenter`, subida ≥ 200 Mbps,
fiabilidad ≥ 0,98).
- Hace un rato la más barata que cumplía estaba en Reino Unido a ~0,59 $/h. Si hay otra más barata, la cojo.
- Las ofertas cambian en minutos.

| Paso | Tiempo estimado |
| --- | --- |
| Entorno mínimo (como en la tanda 5) y subida en trozos | ~10 min |
| Detección a 30 fps de ~45 min de vídeo | ~40 min |
| Tramos y recortes | ~15 min |
| Re-ID variante **A**: entrena con Sant Boi y valida con Daventry | ~30 min |
| Re-ID variante **C**: A + resto de prueba1 sin etiquetas (solo si lo apruebas) | ~30 min |
| Bajar pesos, logs y tramos, por prioridad y en secuencia | ~10 min |

**Total:** ~2–2,5 h, unos **1,2–1,5 $**. Arranque hacia las 00:30, fin hacia las 03:00.

**Reglas de parada:**
- Tope de **2 $**. Saldo actual: 6,65 $.
- El vigía destruye la máquina a las **3,5 h** pase lo que pase.
- Si un paso falla dos veces: bajo lo que haya, destruyo y lo cuento.
- Destruir en cuanto acabe.

**Después:**
- pesos, logs y tramos a R2 `rucklab2/tanda6/`;
- ningún vídeo ni recorte en git;
- informe del gasto real (crédito antes/después).

### 2.3 Medida (CPU)

1. En la simulación: rank-1 entre compañeros frente a `clean` (hoy 0,73) y efecto en la unión de la fase 1.
2. Validación sin etiquetas en Daventry.
3. La medida final en el real va dentro de 1d. Objetivo orientativo: ≥ 0,85 entre compañeros y ≥ 90 % de contactos
   bien resueltos (hoy 80 %).

## Lo que necesito que apruebes

- **A. Alquiler:** una RTX 4090 en un centro de datos europeo, ~0,45–0,60 $/h, ~2–2,5 h, **tope 2 $**, vigía 3,5 h.
- **B. Tus vídeos privados en esa máquina:**
  - qué se sube: Sant Boi sub-23 (las dos partes, recortadas a 720p), Daventry (2 min 47 s) y prueba1-corte;
  - dónde: solo en un centro de datos, nunca en un host de particular;
  - para qué: solo detección y re-ID sin etiquetas;
  - después: todo se borra al destruir la máquina; los recortes de jugadores se quedan en tu R2 (`rucklab2/tanda6/`),
    nunca en git.
- **C. Variante C:** entrenar también con el resto de prueba1, sin etiquetas y fuera de 1:20–1:50 con 5 s de margen.
  - Es el mismo partido y los mismos jugadores que el GT, así que su resultado en el real sería optimista (adaptación
    al partido).
  - Lo daría aparte, nunca como cifra principal.
  - Si dices que no, solo se hace la A.

Lo de CPU (fase 1, scripts y preparación) es gratis y no toca nada fuera de la sesión. Lo empiezo en cuanto respondas,
aunque solo apruebes una parte.

## Entregable por la mañana

- Sección nueva en `docs/real_prueba1.md`:
  - qué cortes y qué unión salieron de la simulación;
  - re-ID A (y C) frente a `clean`;
  - la medida única en el real;
  - gasto real y tiempos.
- `CLAUDE.md` actualizado.
- Todo en la rama.
- Si algo no mejora, se dice con los números.
