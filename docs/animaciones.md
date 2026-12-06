# Animaciones: desorden en el juego abierto, caídas, levantarse y rucks (2026-12-06)

El usuario veía a los jugadores «muy ordenados y super bien alineados», y pedía mejorar ir al suelo, placar y los
rucks. Plan en cuatro pasos:
1. Desorden en el juego abierto.
2. Caídas y placajes.
3. Rucks, mauls y melés.
4. Movimiento sacado de vídeo, con GPU.

Este documento recoge los pasos 1 y 2 y la mayor parte del 3. Todo corre en CPU.

## 1. Referencias reales (sin etiquetas)

| Fuente | Qué hay | Estado |
|---|---|---|
| Vídeos propios (Sant Boi, Daventry, `video_720p`) | partidos amateur, planos abiertos | en `outputs/real/otros/` |
| archive.org | Kanto University Spring Game 2022 (Teikyo v Meiji, 95 min, 540p, TV) | R2 `rucklab2/referencias/` |
| Wikimedia Commons (CC BY / BY-SA) | 7 clips cortos de partidos (Maroochydore, Nambour, Uruguay…) | R2 `rucklab2/referencias/`; `catalogo.json` con autor y licencia |
| YouTube | 60 vídeos de entrenamiento de placaje, ruck, jackal y maul de adultos (173 min) | catálogo en `docs/referencias/youtube_entrenos.md`; **hay que bajarlos desde un PC** |

Notas:
- **YouTube no deja descargar desde la nube.** A las IP de centros de datos les pide «confirmar que no eres un
  bot». No se intenta saltar.
- **Wikimedia** limita los originales a clientes automáticos (429). Las versiones transcodificadas (720p) sí se
  bajan, pero solo las que están en su caché; el script para tras tres 429 seguidos.
- **Precauciones:**
  - nada de vídeos de menores (se descartaron 11 por el título y se revisarán al procesarlos);
  - uso interno: medir y extraer movimiento, nunca en git;
  - el clip etiquetado `prueba1-80s` no se usa para nada de esto (es solo para medir el tracking).

## 2. Métrica de «orden» frente a vídeo real (`scripts/orden_jugadores.py`)

Para comparar vídeo real (cualquier cámara, sin calibrar) con la simulación táctica (sin render) se mide en
alturas de persona en la imagen:
- **Alineados:** fracción en la fila más larga. Una recta del campo es recta en la imagen.
- **Huecos:** regularidad de los huecos dentro de esa fila.
- **Quietos:** fracción a menos de 0,5 m/s.
- **v50 y v90:** mediana y percentil 90 de la velocidad.

Real: YOLO11n con el movimiento de cámara compensado (ORB + homografía). Simulación: las cajas proyectadas, más
ruido de detector. Solo planos abiertos.

| | Sant Boi | Daventry | 720p | Universidad | sim antes | sim desorden (§3) | sim balón parado (§7) |
|---|---|---|---|---|---|---|---|
| alineados | 0,61 | 0,58 | 0,59 | 0,30 | 0,53 | 0,51 | 0,44 |
| huecos (cv) | 0,77 | 0,64 | 0,65 | 0,75 | 0,69 | 0,69 | 0,72 |
| quietos | 0,55 | 0,46 | 0,61 | 0,48 | 0,30 | 0,30 | 0,49 |
| v50 (m/s) | 0,59 | 0,74 | 0,58 | 0,60 | 1,68 | 1,20 | 0,69 |
| v90 (m/s) | 1,42 | 2,15 | 1,31 | 1,66 | 2,98 | 2,60 | 1,91 |

La simulación son 10 semillas × 60 s con el escenario `partido` y la cámara `veo2`.

Lo que dicen los números:
- **La colocación no distingue.** Con cámara baja, los jugadores a la misma distancia de la cámara salen en fila
  también en el real (alineados 0,6) y los huecos son igual de irregulares. Lo de «demasiado ordenado» que se ve
  a ojo era la línea de defensa perfecta y que todos se movieran a la vez; eso se corrige abajo.
- **La diferencia grande estaba en el movimiento.**
  - En el real la mitad de los jugadores está casi quieta y la mediana es 0,6 m/s.
  - La simulación iba al triple (1,7 m/s); con el desorden, a 1,2 m/s.
  - Con el balón parado, el respiro y la zona muerta lejos del balón (§7), las tres medidas de movimiento quedan
    dentro del rango de los cuatro vídeos reales.
- Con 3 semillas la medida era muy ruidosa (un cambio altera qué fases salen); hacen falta 10.
- Para ver dónde sobra movimiento sin cámara: velocidad por fase sobre el simulador (2 s de ventana de 0,4 s, sin
  cámara). Da más que la métrica con cámara (solo planos abiertos), pero ordena bien las causas.

## 3. Juego abierto con desorden (`rucksim/tactical/world.py`, `director.py`)

`TacticalConfig.desorden` vale 1 por defecto. Con 0 las secuencias son idénticas a las de antes (comprobado),
porque el desorden sortea con su propio generador.

**Por jugador:**
- **Reacción:** el objetivo efectivo sigue al del director con 0,15–0,5 s de retraso.
- **Deambular:** desvío lento del objetivo (Ornstein-Uhlenbeck, σ 0,4–1,2 m, 4–10 s).
- **Zona muerta:** quien está a 1–3 m de su sitio se para, con histéresis.
- **Esfuerzo:** varía con el tiempo y con la personalidad.
- **Distancia al balón:** solo va a tope quien está a menos de 6–12 m; más lejos anda o trota suave.
- **Hacia dónde mira:** a ritmo bajo, con el balón de lado o detrás, no se gira. Se desplaza de lado (hasta
  2,4–3,4 m/s) o de espaldas (hasta 2 m/s) mirando al balón.
- **Tras una agrupación:** vuelve andando 1–4 s.
- **Tras estar en el suelo:** se queda agachado 1,1–1,7 s, el tiempo de levantarse.

**Defensa:**
- Huecos desiguales y ancho de 18–28 m.
- Algunos jugadores retrasados hasta 4 m.
- El triángulo de atrás descolocado unos metros.

**Fijos:** portador, receptor, placadores, agrupados y fila de touche siguen al director al pie de la letra.

**Touche y melé:** se va andando; el saque espera a que la fila esté formada (máximo 25 s).

## 4. Locomoción en todas las direcciones y de pie (`rucksim/blender/mocap.py`, `humans.py`)

La biblioteca de CMU pasa de 23 a 58 clips. El archivo `cmu_ciclos.npz` ocupa 0,45 MB y está en git.

| Familia | Clips | Velocidades |
|---|---|---|
| de frente (como antes) | 23 | 1,2–6,9 m/s |
| de espaldas | 9 (andar normal, inclinado, pasos largos) | 0,6–2,8 m/s |
| de lado | 7 a cada lado (andar de lado, sigilo, defensa de baloncesto) | 0,35–3,1 m/s |
| empujar agachado | 4 (empujar algo pesado) | 0,5–0,9 m/s |
| de pie | 6 bucles de 4 s (esperar, cambiar el peso) | — |
| levantarse | 9 (boca abajo, de lado, boca arriba) | 2–4 s |

- **Alineación por la cara:** los clips de lado o de espaldas se alinean con la cara, no con la trayectoria. La
  cara sale de la línea de caderas. Se guarda la dirección del paso respecto al cuerpo.
- **Reflejo:** el lado derecho es el izquierdo reflejado (cuaternión `(w, x, −y, −z)` y huesos `_l` ↔ `_r`).
- **Elección en el render:** el personaje elige la familia por el ángulo entre desplazamiento y cara (55° y 125°,
  con 10° de margen) y gira el cuerpo para que los pies vayan con el desplazamiento. `render_seq` le pasa la
  dirección del desplazamiento.
- **De pie:** quien está quieto reproduce un bucle de espera en vez de una pose fija.

## 5. Caer, quedarse tumbado y levantarse

Antes, `GROUND` era una pose fija a la que se llegaba en 0,3 s girando el cuerpo entero.

Ahora:
1. **Caída (0,4–0,6 s):** acelera hasta la primera pose de un clip de levantarse elegido al azar: boca abajo
   45 %, de lado 35 %, boca arriba 20 %. La cabeza queda hacia donde iba el jugador, o al revés si cae de
   espaldas.
2. **Tumbado:** mantiene esa pose.
3. **Levantarse:** al acabar el suelo reproduce el clip a 2,0–2,6× (los de CMU son pausados) y luego mezcla
   0,3 s con lo que diga la simulación.

**Recorte de los clips:** el comienzo lo marca la cabeza, no la pelvis. Al incorporarse desde de lado se sienta
antes de que suba la pelvis; recortando por la pelvis el clip empezaba sentado.

**Caídas reales de LaFAN1 (`rucksim/blender/lafan.py`, `bvh.py`):** si está `outputs/assets/lafan1/lafan_caidas.npz`,
la caída entera (caer, tumbado y levantarse) sale de una captura real en vez de la interpolación de arriba.
- **Datos:** LaFAN1 (Ubisoft La Forge; Harvey et al., «Robust Motion In-betweening», SIGGRAPH 2020), licencia
  CC BY-NC-ND 4.0. El zip y lo que se saca de él están solo en `outputs/assets/lafan1/` y en R2 `rucklab2/lafan1/`,
  **nunca en git**. Sin el archivo, el render usa CMU como antes. `RUCKSIM_SIN_LAFAN=1` lo desactiva.
- **Conversión:** cada toma empieza en postura T, como el reposo de CMU de la biblioteca. Cada hueso se expresa
  respecto a esa postura T y se pasa al reposo de CMU, así que el retarget de siempre sirve tal cual.
- **Qué caídas:** de las tomas de caer y levantarse, de empujones y de tropiezos se buscan los momentos en que el
  cuerpo pasa del 90 % de su altura al suelo en 1 s como mucho y se levanta en 3 s como mucho: 34 caídas (boca
  abajo 10, de lado 16, boca arriba 8). Llegan al suelo en 0,8 s (mediana) y se levantan en 2 s.
  - Descartadas: las tomas de arrastrarse por el suelo y de obstáculos (se tumban despacio) y las de peleas,
    deportes y varias acciones (se levantan con acrobacias, como en una salida de velocista).
- **Cuál se usa:** la que mejor encaja con la pista del placaje (cómo queda tumbado y hacia dónde la cabeza,
  respecto a hacia dónde mira al empezar), con la velocidad y con cuánto va a estar en el suelo; entre las
  parecidas, al azar.
- **Reproducción:**
  - cae a velocidad real y se queda quieto en el suelo mientras la simulación diga «suelo»;
  - si la simulación lo levanta antes de que acabe la caída, el clip sigue a velocidad triple hasta donde empieza
    a levantarse (mezclar dos posturas muy distintas daba posturas raras, como un brazo levantado);
  - se levanta a 1–1,25× (ya van a ritmo de partido);
  - **la pelvis va anclada a la simulación:** al avance horizontal del clip se le resta lo que la captura se
    desplaza (de 0 al tocar el suelo hasta todo al quedarse quieto). Antes el placado acababa ~1,5 m fuera del ruck.
    El resbalón con la inercia de la carrera ya lo lleva la simulación (frenada de 12 m/s² en el suelo: ~1 m a
    5 m/s).

**Placaje por parejas (`render_seq.pistas_caida`):** sobre la simulación completa se decide cómo cae cada uno:
- el placador cae hacia el portador, boca abajo o de lado;
- el portador placado de frente cae hacia atrás (boca arriba o de lado, la cabeza lejos del placador); placado
  por detrás o de lado, hacia delante;
- en un placaje fallado, el placador se lanza hacia donde corría;
- dentro de un ruck, el defensor limpiado cae de espaldas lejos del balón y el atacante que se va al suelo, encima;
- **a la vez:** placador y placado llegan al suelo en el mismo momento, 0,45–0,75 s tras el contacto (`t_suelo`,
  sorteado con su propio generador). Cada caída de LaFAN tarda lo suyo (0,8 s de mediana), así que el tramo de caer
  de cada clip se acelera o se frena (0,6–2,5×). Antes uno tocaba el suelo cuando el otro aún estaba de pie;
- **entrada:** en los 0,4 s antes del contacto el placador mezcla la carrera con una postura de entrada
  (`humans.ENTRADA`): pecho adelante con la cabeza levantada, zancada larga y brazos al frente y abiertos para
  agarrar (hasta el 85 %);
- **cada uno en su sitio:** la simulación deja las dos pelvis a menos de 1 m. Como los dos caen hacia el mismo lado
  (el placado de espaldas, el placador de cara a él), el placado acababa sentado encima de la espalda del placador. El
  placador se retrasa mientras cae lo que falte hasta ~1,3 m, y queda con la cabeza en los muslos del placado
  (`pista["atras"]`).

## 6. Rucks

**Simulación (`director.py`, `world.py`; solo con `desorden` > 0):**
- **Choque:** portador y placador siguen juntos con la velocidad media y en el suelo se frenan enseguida
  (12 m/s²). Antes se cruzaban y el placado se deslizaba 1,8 m de media (hasta 3 m) y acababa detrás de los
  defensores; ahora 0,4 m (1,4 m como mucho, placajes por detrás a toda velocidad). Medido en 37 rucks.
- **Sitio del ruck:** se forma donde queda el placado (lo sigue el primer 0,8 s).
- **Balón:** el placado lo deja hacia los suyos (0,6 m), donde lo recoge el medio de melé. Antes quedaba del lado
  de los defensores.
- **Jackal:** el placador que se levanta a por el balón se pone junto al placado.
- **Limpieza** (`p_limpieza` 0,4, +0,25 si hacía jackal): cuando chocan el primer atacante y el primer defensor, el
  defensor acaba en el suelo empujado hacia su lado y, al levantarse, vuelve a su línea. Con `p_sellar` 0,15 el
  atacante también se va al suelo encima del balón. En casi la mitad de los rucks queda un tercer jugador tumbado,
  como en los partidos amateur.

**Posturas (`humans._ruck_spec`, papel de `render_seq.roles_ruck`):** el ciclo de «empujar un objeto pesado» de
CMU llevaba los brazos estirados y de lejos parecía que los jugadores volaban en horizontal sobre el montón. Ahora
cada agrupado tiene un papel:

| Papel | Quién | Postura |
|---|---|---|
| frente | los dos primeros de cada equipo cuando ya hay contacto | tronco casi horizontal, cabeza arriba y a un lado del rival, pies atrás, brazos agarrando |
| atado | los demás | más erguido, un brazo sobre la espalda del compañero y el otro a su cintura |
| jackal | el defensor junto al balón antes de que llegue ningún atacante | piernas abiertas, caderas altas, manos al balón |

- Todos empujan con pasos cortos (0,9–1,5 pasos/s, el jackal la mitad), con la variación de cada jugador.
- En el maul, sin papel, todos van «atados».

Queda:
- rucks que se hunden enteros;
- maul y melé con más detalle.

## 7. Balón parado, respiro, fuelle y descanso

Medido sin cámara, la simulación se movía de más en tres sitios:

| Fase | Tiempo | v50 | Por qué |
|---|---|---|---|
| juego abierto | 27 % | 2,5 m/s | toda la línea sigue al portador; nadie se para (quietos 0,06) |
| ruck | 24 % | 1,3 m/s | los libres van a recolocarse sin pararse |
| touche | 12 % | 1,7 m/s | todos andan a 1,8 m/s de 11 a 44 m hasta su sitio, y el saque sale nada más llegar |

**Simulación (`director.py`, `world.py`; solo con `desorden` > 0):**
- **Esperas de un partido amateur** (`TacticalConfig.espera_*`):
  - melé: 15–35 s del silbato a meter el balón;
  - touche: el saque espera a que la fila esté formada y luego 3–10 s más (cantar la jugada), 45 s como mucho;
  - ensayo, conversión y volver a sacar: 30–70 s.
- **Penalti** (`Phase.PENAL`, `p_penal` 0,15 por ruck, 60 % para el que ataca):
  - el infractor recula andando hasta 10 m;
  - el pateador va a la marca;
  - a los 15–40 s, patea a la banda (75 %, saca su equipo) o juega rápido.
- **Respiro:** al pitar, el 70 % se queda 0–6 s de pie (2–10 s tras un ensayo) antes de ir a su sitio.
- **Paso de andar propio** (1,0–1,6 m/s) en balón parado, en vez de 1,8 m/s para todos.
- **Fuelle:** correr a más de 4 m/s lo gasta en 6–12 s y andar lo recupera en 15–30 s. Sin fuelle, anda (a más de
  10 m del balón) o trota (a 5–10 m) hasta recuperar la mitad.
- **Lejos del balón se relaja antes:** a tope solo a menos de 4–8 m; trote suave de 0,9–2,2 m/s a 8 m más.
- **Zona muerta que crece con la distancia al balón** (`ZM_CRECE` 2, `ZM_ENTRA` 0,7): un r_stop más por cada 2 m más
  allá de `far`. En juego abierto los libres estaban a 6–24 m de su sitio del dibujo táctico (se queda lejos tras cada
  ruck o patada). Nunca entraban en la zona muerta de 1–3 m y se pasaban el juego andando hacia un sitio que se
  movía con el portador. Ahora el ala del otro lado mira hasta que el hueco es grande.

| Ajuste de la zona muerta (con cámara) | quietos | v50 | v90 |
|---|---|---|---|
| sin crecer más (8; 0,5) | 0,41 | 0,78 | 1,96 |
| 3; 0,7 | 0,41 | 0,81 | 2,08 |
| 2; 0,7 (elegido) | 0,49 | 0,69 | 1,91 |

El ritmo del partido no cambia con la zona muerta: los mismos rucks, patadas, touches y penaltis por cada 10 minutos,
dentro del ruido (10 semillas × 3 min).

**Render (`humans.py`, `render_seq.py`):**
- **Posturas de descanso** para quien está quieto: manos en las rodillas (tronco inclinado, respirando) o en la
  cadera. Con balón parado (`render_seq.PARADO`: melé, touche, ensayo, reinicio y penalti) el 30 % y el 15 %; en
  juego, el 12 % y el 5 %. El resto, el bucle de espera de CMU. Se sortea al pararse y se mantiene hasta que echa a
  andar.
- La respiración se ve en el tronco y los hombros (0,35–0,6 respiraciones/s, fase propia).
- Error corregido: en «manos en la cadera» el giro del codo tenía el signo cambiado y los antebrazos subían como
  encogiéndose de hombros.

## Pendiente

- **Placaje a dos:** ya entran, caen a la vez y en direcciones coherentes, pero cada uno con su clip; falta el abrazo
  en el suelo (los brazos del placador en las piernas del placado).
- **LaFAN1, más usos:** apartarse rodando del ruck (tomas `ground`), tropiezos sin llegar a caer (`pushAndStumble`).
- **Vídeos de YouTube**, bajados desde un PC, para extraer movimiento con GPU (GVHMR/WHAM), en un centro de datos
  y preguntando antes.
