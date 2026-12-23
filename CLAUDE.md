# Notas para Claude (memoria del proyecto)

Proyecto: análisis de partidos de rugby (detector + tracking que no pierda jugadores), con simulación
sintética en Blender. Resultados y estado en `docs/informe_2.md`. El usuario escribe en español:
responder en español.

## Métricas e informes (decisión del usuario, 2026-12-10)
- **Métrica principal: HOTA medio de α 0,50–0,75** (`HOTA_050_075`: media de los 6 umbrales 0,50, 0,55, …, 0,75 de la
  curva por IoU; `eval.metrics.hota_banda`, ya en `trackeval_metrics`, `eval_real.track_quality`, `grupos.resumen`,
  `eval_reid_dorsal.medidas` e `identidad_prob`). Vale para prueba1, Gòtics, los bancos de simulación y el tramo examen
  de Hospitalet. Motivo: HOTA@0,5 no mira la calidad de la caja, y por encima de ~0,75 el GT de prueba1 (un tercio
  copiado del detector de COCO) premia al detector que «dibuja como el anotador».
- Darla **siempre junto a HOTA@0,5, HOTA@0,75, IDF1 y cambios de id por jugador**. El HOTA estándar (0,05–0,95), solo
  como referencia. Fijar la métrica antes de comparar; nunca cambiarla según quién gane.
- **Cómo informar de cada resultado (lo pidió el usuario, 2026-12-10).** No dar nada por sabido: el usuario no
  recuerda los detalles de cada paso. En cada resultado decir, en lenguaje llano:
  1. **en qué vídeos o bancos se ha probado** (p. ej. «los 4 clips de render de COMPROBAR», «prueba1 y Gòtics»,
     «Hospitalet, 188 pistas con el dorsal leído por los subagentes»), y si es simulación o real;
  2. **qué técnica se ha probado y contra qué se compara** (qué es v3, qué son «las reglas», etc., en una frase);
  3. **con qué se han entrenado o ajustado sus modelos** (qué vídeos, qué etiquetas) y confirmar que no es el
     mismo vídeo con el que se mide;
  4. **si ha supuesto una mejora**, con la cifra antes → después y si cabe o no en el ruido;
  5. **si es relevante lo que nos ha enseñado** y qué cambia en los siguientes pasos.
- **Gráficos en cada informe** (`tracking_lab/graficos.py`): curva de HOTA por α con la banda marcada, barras de
  métodos (bases en gris, capa en azul, oráculos en naranja; v3 y reglas siempre visibles) con las métricas de
  tracking y las de identidad (nombre correcto, precisión de nombres, cobertura al 95 %, ECE), y evolución entre
  versiones. Mandarlos como imagen en el chat, guardarlos en `outputs/` y, si pesan poco, en `docs/` junto al documento.

## GPU alquilada (vast.ai): decisiones tomadas

### Conexión (la sesión en la nube solo sale por HTTPS 443: nada de SSH)
- `scripts/gpu/vast.py` habla con la API de vast.ai. La clave está guardada como secreto de red del
  entorno *Default* para `console.vast.ai`: el proxy la inyecta y Claude nunca ve su valor. Nunca
  pedirla por el chat; si falta, usar `request_credential`.
- `scripts/gpu/agente.py` corre en la instancia detrás de un túnel de Cloudflare sin cuenta
  (`*.trycloudflare.com`), con un token aleatorio por instancia (guardado en `outputs/vast/`, que no
  se sube a git). Por ahí se sube el código (`subir-repo`, con `git archive`), se ejecutan comandos y
  se bajan los resultados. **Ningún token de GitHub en la máquina alquilada.**
- La URL del túnel se lee en la etiqueta de la instancia o en sus logs (orden `url`).

### Uso responsable (lo pidió el usuario)
- **Preguntar antes de alquilar**, con precio por hora y horas estimadas. Primera tanda autorizada
  el 2026-12-01 con un tope de 3 $.
- **2026-12-10: hasta 6 € de GPU sin preguntar para ejecutar `docs/plan_identidad.md`** (fases 0–7). Se cuenta como
  6 $ por prudencia; informar igualmente del gasto real de cada tanda. Crédito de vast.ai al empezar (tras recargar):
  **11,80 $**. Gasto del plan = 11,80 $ − crédito actual: no pasar de 6 $.
- **Vigía:** la instancia se destruye sola a las 8 h (`--vigia-horas`, ampliable con `vigia ID H`).
- Destruir en cuanto acabe el trabajo. Informar siempre del **gasto real** (crédito antes/después)
  y de la **aceleración medida** frente a CPU con las mismas órdenes (`scripts/gpu/bench.sh`).
- Nada de vídeos privados del usuario en hosts de particulares: para eso, solo centros de datos
  (`ofertas --datacenter`).

### Qué máquina elegir
- **RTX 4090**: la mejor relación potencia/precio del mercado (en 2026-12: unos 300 TFLOPS FP32
  por $/h y 340 de DLPerf por $/h; precio de 0,27 a 0,45 $/h).
- Filtros:
  - preferir Europa (se sube código privado);
  - fiabilidad ≥ 0,98;
  - ≥ 16 vCPU: etiquetas, guardado de frames y aumentos de móvil van por CPU;
  - `cuda_max_good` ≥ 12.8: el PyTorch de `setup.sh` trae CUDA 13;
  - disco ≥ 120 GB.
- **Precio real** = `dph_base + storage_cost × GB / 730`, más el tráfico. Ojo con hosts que cobran
  39 $/TB de tráfico.
- **No** A100/H100: caras y sin núcleos de *ray tracing* (Blender OptiX va peor). **5090** solo si
  el render va justo de GPU y el tiempo importa más que el dinero. **3090** (≈ 0,15 $/h) si la GPU
  pasa media vida esperando a la CPU: decidirlo con el uso medido en `outputs/bench/gpu_uso.csv`.
- Las ofertas desaparecen en minutos: buscar y alquilar seguido.

### Problemas ya resueltos
- La API no filtra ofertas por `id` y devuelve como mucho 64: se busca dentro de las de esa GPU.
- `/api/v0/instances/` (listado) está obsoleto: se usa `/api/v1/instances/`. El detalle, los logs y
  el borrado siguen en v0.
- **`security.ubuntu.com` colgaba `apt-get update`** en un host: `setup.sh` usa tiempos límite.
- **`pkill -f` y `pgrep -f` coinciden con su propia orden** cuando se lanzan por el agente (la orden
  entera va en `bash -lc "…"`). Me pasó dos veces: me maté y me pausé a mí mismo. Usar PIDs
  explícitos o scripts en archivo.
- El túnel da 502 sueltos: el cliente reintenta solo.
- La imagen `pytorch/pytorch:*-runtime` solo aporta `python3`: `setup.sh` crea su propio entorno
  (uv + Python 3.13 + bpy).

### Medidas (RTX 4090, Finlandia, 0,42 $/h, 32 vCPU)
- `setup.sh`: 1 min 52 s (Blender 5.3 con OptiX, PyTorch con CUDA, tests OK).
- Aceleración frente a la CPU de la sesión (4 vCPU): ver la tabla de `docs/gpu_vastai.md` §4.
- Primera tanda (2026-12-01): unas 3 h 55 min de máquina por **1,60 $**, de un tope de 3 $. Se
  hicieron el render 1080p de 6.360 frames, YOLO11m a 1280 px con 60 épocas, la comparación de
  detectores y 6 clips a 30 fps para calibrar.
- Lo que más tiempo perdió: esperar a mano entre pasos. Encadenar todo en un único script por tanda.
- Segunda tanda (2026-12-02, Finlandia 0,42 $/h, `run_tanda2.sh` + `run_entreno2.sh`): render MPFB
  (6 clips de 20 s a 30 fps, 48 secuencias a 2 fps, 400 imágenes de dorsales) en 2 h 11 min con 6
  procesos, más detector YOLO11m (40 épocas) y re-ID: unas 4 h 25 min, **1,54 $**. MPFB en GPU:
  2,1 s/frame frente a 9,0 s en CPU (un proceso, 960×540).
- El lote empaquetado en JPEG ocupa 10 GB; por el túnel bajan unos 24 MB/s (7 min).
- **Entrenar con PyTorch en la GPU**: el re-ID y el lector de dorsales iban en CPU (`CNNEmbedder` ya
  usa `RUCKSIM_TORCH_DEVICE`; `DorsalNet` todavía no). En CPU tardaban horas pagando la máquina.
- `vast.py crear`: buscar la oferta con filtros de vCPU (la API devuelve solo las 64 más baratas).
- Tercera tanda (2026-12-03, Alemania 0,466 $/h, `run_tanda3.sh`): render estilo Veo 720p (53 secuencias en 21 min)
  + RF-DETR-M afinado (15 épocas, ~20 min): **0,54 $**. En una 4090, **como mucho 7 renders MPFB a la vez** (8 se
  quedan sin memoria de GPU). Entrenar RF-DETR pide `gcc` (Triton) y `uv` está en `~/.local/bin`.
- `vast.py bajar` va archivo a archivo (no carpetas). Los PNG del lote ocupan mucho: bajar el COCO en JPEG.
- **`vast.py subir-repo` no incluye archivos nuevos sin `git add`** (usa `git archive`): subirlos con `vast.py subir` o
  añadirlos antes. Perdí 10 min de máquina por eso.
- Tanda IA (`run_ia.sh`, imagen `pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel`): TRELLIS (MIT) necesita nvcc y torch 2.4;
  nvdiffrast y diff-gaussian-rasterization se instalan con `pip install --no-build-isolation`. FLUX.1-schnell pide
  aceptar la licencia con cuenta de HF: uso Z-Image-Turbo (Apache 2.0, sin registro) en otro entorno (uv).
  Los Spaces de HF sin cuenta agotan el cupo de ZeroGPU enseguida. `hf_transfer` se colgaba y el CDN de HF iba a
  3 MB/s por conexión en ese host: `aria2c -x16 -s16 -j4` llega a ~29 MB/s. open3d choca con la libstdc++ de conda:
  módulo vacío en `$HOME/stubs`. Medido: Z-Image ~6 s/foto, TRELLIS ~20 s/modelo; 24 jugadores por **0,73 $**.
- Cuarta tanda (2026-12-06, Alemania 0,467 $/h, `run_tanda4.sh`, dos cámaras veo2): 130 partidos de 30 s × 2 cámaras
  (15.600 imágenes) + 4 clips de 20 s a 30 fps × 2 cámaras en 3 h 34 min con 7 procesos; RF-DETR-M 10 épocas en 75 min.
  6 h de máquina por **2,77 $** (tope 3 $). En R2 `rucklab2/tanda4/`.
  - En el render la GPU va al **17 %** y la CPU al 28 % (32 vCPU): manda la memoria de GPU (7 procesos, pico 22,8 GB) y
    la parte en Python de cada proceso. Para renderizar, una 3090 de 24 GB rendiría casi igual por la mitad; para
    entrenar, la 4090 (70 %).
  - **Mirar `inet_up` de la oferta** (`vast.py ofertas` ya pide ≥ 200 Mbps): este host subía a 40 Mbps y los 13 GB
    bajaron a 4 MB/s (unos 50 min pagando la máquina), igual con 8 conexiones. Bajar por orden de prioridad (pesos,
    logs, clips, lote) y no en paralelo: si se corta, se pierde solo el final.
  - Clip real (solo medir): el afinado de la tanda 4 da el mejor IDF1 (0,595) y menos cambios de id, pero HOTA 0,49
    frente a 0,53 del de COCO. **Por umbral de IoU** (`hota_por_iou.py`), hasta α 0,65 es igual o mejor que el de COCO
    (HOTA@0,5 0,574 frente a 0,562). Toda la diferencia está en α ≥ 0,75: el de COCO aún empareja el 31 % con
    IoU ≥ 0,95, así que el GT casi seguro salió de corregir cajas de un detector de COCO. Comparar detectores también
    con HOTA@0,5, IDF1 y cambios de id.
  - **Las etiquetas del render son ~1 px por lado más ajustadas** que las cajas de un detector de COCO sobre los mismos
    frames (`cajas_convencion.py`, medido solo en la simulación). Es la huella del pase de índice sin suavizar. Sumar
    esos márgenes a las cajas del afinado sube el HOTA real de 0,490 a 0,509. Entrenar con `train_rfdetr --margen`.
- Quinta tanda (2026-12-06, España 0,433 $/h, `run_tanda5.sh`): reentrenar con `--margen` (mismo lote desde R2,
  subido con `subir_trozos.py` a 22 MB/s; el túnel no acepta cuerpos grandes: piezas de 90 MB). 62 min de
  entrenamiento, GPU al 86 %; **0,55 $**. En el clip real, HOTA 0,501 / IDF1 0,574: lo mismo que sumar el margen a
  posteriori.
  - **El GT de prueba1-80s lleva un tercio de cajas copiadas del RF-DETR de COCO** (IoU ≥ 0,98 con él; el usuario
    confirma: manual más algunas detecciones de ese modelo). El HOTA medio favorece a ese detector. Al 50 % de solape
    todos empatan (0,56–0,57). Comparar con HOTA@0,5, IDF1 y cambios de id, y conseguir un clip etiquetado desde cero.
  - El detector ya no es el cuello de botella: la asociación (AssA 0,40–0,43; oráculo 0,79) es donde está la ganancia.
  - `vast.py salud` necesita `vast.py url ID` antes (guarda la URL del túnel en el estado).
- Sexta tanda (2026-12-06/07, RTX 3090 en un centro de datos de Chequia, 0,437 $/h, `run_tanda6.sh`): re-ID con vídeo
  real sin etiquetas + detecciones y embeddings de la simulación. 1 h 22 min, **0,70 $** (tope 2 $). En R2
  `rucklab2/tanda6/`.
  - Una 4090 de Reino Unido quedó «created/stopped» con un error CDI de la GPU: host roto. Mirar `status_msg` de la
    instancia, destruir y buscar otra. `vast.py crear` ya busca también centros de datos con vCPU.
  - Los embeddings (un proceso por clip y modelo, preproceso en Python) fueron el paso más lento (29 min): cargar
    cada modelo una vez y preprocesar en paralelo.
  - Un script en marcha no se edita, pero un módulo de Python sí se puede resubir con `vast.py subir` entre pasos:
    cada paso lo carga de nuevo.
- Séptima tanda (2026-12-09, RTX 4090 en un centro de datos del Reino Unido, 0,594 $/h, 80 vCPU, `run_tanda7.sh` +
  T5): detectores entrenados con el GT de un partido y medidos en el otro (`docs/detectores_reales.md`). **1,70 $**.
  - Gana la receta 1 (RF-DETR-M afinado con la simulación, tanda 4): media de HOTA@0,5 0,513 frente a 0,470 de COCO.
    Las recetas 1, 2 y 5 empatan dentro del ruido (±0,01 en la media de dos clips; el tracker amplifica perturbaciones
    mínimas de las cajas: medido con `tanda7_ruido.py`). Afinar solo con un partido real no generaliza al otro.
  - Un RF-DETR de dos clases da a veces la misma caja una vez por clase: `eval_detectores.dedup_clases` (IoU > 0,9).
    Desde un punto de partida de una clase sale además una clase 2 espuria.
  - `subir_trozos` manda también los archivos pequeños como `.c000`: renombrarlos al recomponer. Instalar `.[eval]`
    (trackeval) en la GPU. La detección de la banda no encuentra el campo en Gòtics: se mide sin banda.
  - Hospitalet a 30 fps: A (HEVC) 29 fps decodificando con OpenCV; **PyAV con hilos decodifica 3,4× más rápido**.
  - **Los MOV del iPhone (y los cortes con `-c copy`) tienen paquetes que la lista de edición descarta**
    (`packet.is_discard`, tiempos negativos): no salen como frames. Contarlos corre toda la numeración respecto a la
    de CVAT. El índice de frames de `hosp_pasada.py` los quita y comprueba el primer frame decodificado.
  - `r2_a_gpu.py` pasa objetos de R2 a la GPU sin guardarlos aquí: ~40 MB/s con dos procesos a la vez (la API de R2 no
    acepta `Range`: una conexión por objeto).
- Octava y novena tanda (2026-12-09, la misma 4090, `run_tanda8.sh`, `run_tanda8b.sh`, `run_tanda9.sh`): autoetiquetas
  de Hospitalet con el maestro (`hosp_pasada.py`, `hosp_track.py`) y alumno (`hosp_alumno_datos.py`).
  - **Varios vídeos largos de Hospitalet tienen bloques de 4 KB a cero** (`1era parte.MOV` y otros dos; lista en
    `outputs/hosp_ceros.json` en la GPU). Un paquete roto lanza `InvalidDataError`, `ValueError("cannot decode unknown
    codec")` o `BlockingIOError` en `to_ndarray`, y mataba el hilo que decodificaba (trozos truncados). Ahora:
    demultiplexar, `pk.decode()` paquete a paquete saltando el que falla, y apuntar los frames dañados (`danados`)
    para que no entren en ninguna etiqueta.
  - **PyAV abre un hilo por núcleo por proceso**: 40 procesos × 80 hilos agotan los recursos (`EAGAIN`), y un
    `except` que salta paquetes lo convierte en pérdida silenciosa (139 imágenes de 7.000). Fijar `thread_count`,
    contar lo que se salta y parar si sale mucho menos de lo previsto.
  - Preproceso de RF-DETR en la GPU: tensor BCHW `.div_(torch.tensor(255.0))` y `predict(…, include_source_image=
    False)`, idéntico y 2× más rápido. Dividir por el entero 255 (CUDA multiplica por el inverso) mueve confianzas
    hasta 0,03. Con hilos para CMC, histogramas y recortes del re-ID: 8 fps por proceso, 40 fps con 5 procesos.
  - El tracker por trozos necesita la numeración real de frames: si se salta un hueco, junta frames lejanos.
  - **No encadenar scripts por PID ni buscando «FALLO» en un log**: la 8b, que esperaba al PID de la 9, arrancó con la
    8 aún en marcha. Un único script por tanda, o lanzar a mano.
  - Poner el vigía con margen al crear (4 h se quedaron cortas: 0,86 h de reserva en un momento).
  - Resumen y cifras en `docs/hospitalet_autoetiquetas.md`. Exportación a CVAT for video 1.1: `tracking_lab/hosp_cvat.py`
    (frames absolutos; `--sin-rotar` si CVAT no gira los `VID…` del Nothing). Resultados de CPU en R2
    `rucklab2/tanda9_cpu/`.
  - **Mirar imágenes del conjunto antes de entrenar**: salieron espectadores pegados a la cámara como jugadores
    (`hosp_cvat.cerca_camara`: caja mediana ancho/alto > 0,7 y alto > 150 px) y el árbitro casi nunca como árbitro.
  - Dorsales con subagentes: hojas de 30 recortes, 5 hojas por subagente (Opus), «null» si hay duda; 16 % legibles.
    Afinar el lector con eso: precisión@0,9 0,54 → 0,71. El lector entrenado solo con renders se inventa «13».
  - Equipo del tracker frente a color de camiseta (R − B de los torsos, Otsu por vídeo): 92 % de acuerdo. El «tercer
    equipo verdiblanco» era **el árbitro** (aros verdes y blancos apagados: H 46–62, S 35–55; umbral S ≥ 25, V ≥ 70).
    Árbitro = T5 menos pistas sin verde (`hosp_arbitro.py`); añadir pistas solo por el verde da ~50 % de falsos.
  - **Resultado de la tanda 9: el alumno S1 pierde** (media HOTA@0,5 0,456 frente a 0,513 de la receta 1; IDF1 0,453
    frente a 0,523): afinar con autoetiquetas de otro partido empeora. F no se entrenó. Tandas 7–9: **4,13 $** de 5 $.
  - **Lecturas de dorsal contaminadas**: el recorte del torso de quien está tapado lee la espalda del vecino. Usar solo
    lecturas limpias (la caja comparte ≤ 20 % de su área) antes de cortar o unir por dorsal (`hosp_dorsal_unir.py`).
  - Bajar un tar de la GPU antes de que se cierre da un sha distinto: esperar a que el proceso que lo escribe termine.
  - **Dos cámaras (`hosp_dos_camaras.py`)**: una homografía del suelo A→B sembrada a mano y propagada con el movimiento
    de cada cámara aguanta como mucho ~40 s (acuerdo de equipo 0,83–0,97); luego deriva. No reajustar H con los pies (B a ras
    de suelo: al fondo 1 px ≈ 2 m) ni relocalizar solo con jugadores (acuerdo 0,6 = azar). Hace falta calibrar cada
    cámara con el campo. Validar sin GT emparejando sin equipo y midiendo el acuerdo de equipo.
    Segundo intento (reajuste global, fotogramas clave, solo puntos del suelo, anclas por dorsal): 0,74–0,76, lejos
    de 0,9. El césped seco de A no da puntos de suelo, y solo 2 jugadores tienen número en las dos cámaras. Techo con
    calibración perfecta: ~11 pistas de A con número nuevo en 3 min (medido donde funciona: 1 en 40 s). Poco premio.
  - `r2.py` espera 60 s ante un 429 de la API de Cloudflare (subir muchos archivos seguidos lo dispara).
  - **Re-ID afinado con identidades por dorsal de Hospitalet** (`hosp_reid_datos.py`, `train_reid_dorsal.py`,
    `eval_reid_dorsal.py`): 1.601 recortes de 23 jugadores. **Empeora** frente a `clean`: acierto a la salida real
    0,61 → 0,54, HOTA@0,5 0,513 → 0,501, IDF1 0,523 → 0,504 (sim 0,68 → 0,66). Faltan identidades, no recortes.
    `eval_reid_dorsal real` con `clean` reproduce la tanda 7: banco para probar cualquier re-ID en prueba1 y Gòtics.
    `RucklabReID.embed` prepara todo de golpe (68 k recortes = OOM): embeber por lotes. El contenedor se reinicia a
    veces y mata los procesos: guardar resultados por partes y relanzar lo que falte.
- Décima tanda (2026-12-10, RTX 4090 de centro de datos del Reino Unido, 0,608 $/h, `run_tanda10.sh` + `run_tanda10b.sh`):
  lector de dorsales con **Qwen3-VL sin entrenar** (`lector_vlm.py`, Apache 2.0; transformers 5). **0,93 $**.
  - En los 1.200 recortes reales de Hospitalet: AP 0,92 frente a 0,57 del DorsalNet afinado (pistas apartadas) y 0,15
    del de render; acierta el 95 % de los legibles. 4B y 8B a 224 y 320 px empatan: 4B a 224 px (67 recortes/s).
    Confianza mal calibrada (ECE 0,24): umbral de lectura segura 0,98, elegido con los 1.200 recortes
    (`hosp_dorsal_unir --pl 0.98 --conf 0.98`).
  - Muchos «errores» frente a los subagentes son números visibles que ellos dejaron en «null», o pistas impuras (lee
    bien a quien está en el recorte). Mirar los recortes antes de fiarse de la precisión medida.
  - **El render dibuja el «1» casi invisible** (un 14 sobre rayas se ve «4»): en el render empata con DorsalNet y la
    capa empeora. No elegir lectores con el render hasta arreglar los dorsales.
  - Hospitalet, cortar y unir por dorsal: tiempo con número A 12 % → 21 %, B 8 % → 15 % (`outputs/tanda8/unidas_vlm`).
  - Instalar `scikit-learn` en la GPU antes de `lectores medir` (paró la elección).
- Tandas 11–12b (2026-12-11/12, `sam_contactos.py`): SAM 3 y SAM 3.1 en los contactos. **No mejoran a v3** (detalle en
  `docs/identidad_resultados.md`). SAM 3.1 solo con código de Meta (`--no-deps` + dependencias a mano, `setuptools<81`):
  - En 3.1 no se siembra un objeto: cajas = ejemplos de concepto, clics = solo corrigen. Texto «person» y trozos de 150
    frames (24 GB) encadenados por IoU de máscara (≥ 0,3): cada trozo vuelve a detectar y no ve a los tapados.
  - Reintentar tras un OOM **fuera** del `except` (si no, el error retiene la memoria) y cerrar sesiones.
  - Su rastreador falla a veces por dentro («No points are provided»): partir el trozo (`_sesion_31_seguro`).
  - Sus pistas son más puras que v3 en los contactos (0,87 frente a 0,81, `sam_pureza.py`): útil como propuesta para
    etiquetar a mano, no como asociador automático.
  - **Lo que sí funciona (`sam_salida.py`): SAM solo para decidir quién sale de cada grupo**, como rebaja en la unión
    de `grupos.py` (re-ID si SAM no lo tiene). Acierto a la salida 68 % → 77 % con SAM 3; cuando SAM 3 y el re-ID
    coinciden, 99 %. prueba1 0,528 → 0,538 (IDF1 0,616 → 0,641). La rebaja va al tramo de *dentro* del grupo (la
    unión encadena antes → dentro → después): premiar «antes → después» deja huérfano el de dentro.
  - **La otra cámara no ayuda a decidir la salida** (`sam_dos_camaras.py`, sim): ni emparejada perfecta (77 % → 79 %,
    ruido); por posición empeora. Un montón también lo es desde la otra banda (allí el que sale está en grupo o perdido
    el 39 %) y su decisión falla igual. Las cajas de SAM (`sam_cajas.py`) suben +0,004–0,006, ruido, con más cambios.
- **Las dos «partes» de Sant Boi en R2 (`fuentes/propios/santboi-sub23/`) son la misma grabación** (mismo tamaño,
  fotogramas idénticos) con bloques de 4 KB a cero distintos. Falta la segunda parte. Los intervalos dañados están en
  `outputs/videos_privados/intervalos_danados.json` (se calculan con los paquetes de `ffprobe` que caen en bloques a
  cero).

## Almacenamiento (Cloudflare R2, bucket `rucklab`)
- El token de `api.cloudflare.com` es un secreto de red del entorno (lo inyecta el proxy). `scripts/r2.py`
  sube/baja/lista por la API: trozos de 90 MB (`.partNNN`) e `INDICE.json` con SHA-256 por prefijo.
- Lo de este repo va bajo `rucklab2/` (modelos, tandas de GPU). Lo demás del bucket es de antes (vídeos
  propios, CVAT, datasets): no tocarlo.
- `outputs/` no está en git y la sesión es efímera: **subir a R2 todo lo que cueste generar** (GPU, horas).
- **Copia automática:** un hook `Stop` (`.claude/settings.json` → `scripts/r2_sync_hook.sh` → `scripts/r2_sync.py`)
  sube al acabar cada turno lo nuevo de `outputs/` a `rucklab2/sync/<carpeta>/`.
  - No sube vídeos, fotogramas, audio, `vast/`, `assets/` ni renders de prueba.
  - **Más de 0,1 GB por pasada espera revisión** (lo pidió el usuario): el hook para el turno con «Copia en R2: …
    esperan tu revisión». Ejecutar `r2_sync.py --revisar`, mirar qué es cada cosa (¿viene de un tar de R2? ¿hace falta
    guardarlo?) y decidir: `--aprobar [RUTA…]` o `--marcar RUTA…`. Decir al usuario qué se subió y cuánto ocupa.
  - Manifiesto en `outputs/.r2_sync.json` y registro en `outputs/.r2_sync.log`.
  - Tras extraer a mano un tar bajado de R2: `r2_sync.py --marcar RUTA` (`r2.py bajar` ya lo marca).
  - Qué hay en cada sitio: `docs/inventario_datos.md`.
- Vídeo real etiquetado bien: `cvat/prueba1-80s/` (30 s, 10 fps, 1280×720, 31 ids, `gt_final_mot.zip`).
- **Segundo etiquetado de prueba1, puesto a mano por Claude sin detector** (R2
  `cvat/prueba1-80s/manual_sin_detector_2026-12-23/`, cajas de cuerpo entero, equipo y dorsal). Frente al GT:
  HOTA@0,5 0,830 (DetA 0,821, AssA 0,839), IDF1 0,902; v3 da 0,587 (`docs/etiquetas_claude_prueba1.md`). Es el mismo
  partido: no entrenar ni ajustar con él si se mide en prueba1.
- **Gòtics** (`cvat/gotics/`): vídeo original `part1.MOV/1parte.MOV` y exportación CVAT for video 1.1 con imágenes
  (`Sin confirmar 332784.crdownload`, es un zip completo): 1920×1080, un frame de cada 10 (0–1790), 128 pistas.
  Bien hasta el frame ~1200; el final son interpolaciones sin revisar. El usuario partió de cajas de un detector,
  pero la mayoría las hizo a mano. Equipo y dorsal casi vacíos.
  - **El frame 0 de CVAT es el 2700 del vídeo** (90,1 s; encontrado buscando fotogramas clave). `prep_gotics.py` deja
    el GT (claves ≤ 1190 para medir, todas para entrenar; las interpoladas son zonas que no puntúan) en
    `outputs/real/gotics/` y los frames a 30 fps en `outputs/real/gotics-corte/frames30/`.
  - El MOV tiene 1004 bloques de 4 KB a cero (5 tramos entre 1,83 y 2,58 GB), fuera del tramo etiquetado: evitarlos
    para autoetiquetar. ffmpeg con `select` decodifica todo el archivo (8 min).
- **Hospitalet** (`fuentes/propios/hospitalet/`, 14-11-2026, sin etiquetas, `sha256.txt` comprobado): **dos cámaras
  en bandas opuestas**. A = iPhone 13, en alto tras una barandilla (`1era parte.MOV` 17:29:40–18:19:11,
  `2da parte A.MOV`); B = Nothing, a ras de campo, dorsales legibles (17 clips `VID…` con huecos en la 1.ª parte,
  ~31 min a la vez que A; `2nda Parte B.mp4`, cuya hora no cuadra con A: sincronizar por audio). Todo está bajo
  `camB/` (el usuario quizá mueva los de A a `camA/`). Sondeo en `outputs/videos_privados/hospitalet_sondeo.json`.
  - **Tramo reservado para el examen final (no entra nunca en ningún entrenamiento ni autoetiqueta):** 17:46:00–17:46:30
    por reloj = A `1era parte.MOV` 980–1010 s, B `VID20261114174306.mp4` 173,8–203,8 s (afinar con la sincronía de
    audio: B 173,98–203,98 s). Margen excluido: 17:45:00–17:47:30 en las dos cámaras. Lo etiquetará el usuario desde
    cero al final.
  - **Sincronía por audio** (`tracking_lab/sincro_audio.py`, resultado en `outputs/videos_privados/hospitalet/
    sincro.json`): envolvente 1–6 kHz, correlación con solape completo y GCC-PHAT; t_A = t_B + desfase por clip
    (p. ej. `VID…174306` 806,018 s). El reloj de los Nothing va truncado al segundo (±1 s): no fiarse de él. Los
    iPhone tienen paquetes AAC rotos: extraer el audio con `aresample=async=1:first_pts=0` o se desplaza ~16 s.
    `VID…175613` no da un pico fiable. **En la 2.ª parte no hay solape entre cámaras** (A graba el principio y B
    el final): ahí solo hay una cámara a la vez.
- **Regla del usuario: nunca entrenar ni ajustar con el partido con el que se mide** (sobreajuste). Se puede entrenar
  con el GT de un partido y medir en otro (prueba1 ↔ Gòtics). El modelo final, entrenado con todo, no se mide: solo
  sirve para sacar etiquetas de Hospitalet. Lo que se ajuste, con el partido de entrenamiento, la simulación o sin
  etiquetas.

## Realismo v2 (personas): decisiones
- `--personas mpfb` en `render_seq`, `batch` y `dorsal_dataset` (por defecto siguen los maniquíes).
- Cuerpos **MPFB2 2.0.18** (MakeHuman; mallas CC0, código GPL usado como herramienta, no copiado):
  `rucksim/blender/humans.py`. Esqueleto `game_engine` (nombres de UE). Se borran las mallas de ayuda
  menos los ojos y se aplican las *shape keys*. La equipación se pinta por zonas según el hueso
  dominante de cada vértice, con unos milímetros de volumen. El dorsal es texto hijo de `spine_03`
  con *shrinkwrap*.
- Movimiento: **CMU** vía Hugging Face `codepawl/cmu-mocap-glb` (nivel `engine/`, nombres de UE;
  mocap.cs.cmu.edu está bloqueado por la red).
  - Ciclos en el sitio en `rucksim/blender/data/cmu_ciclos.npz` (0,4 MB, en git), regenerables con
    `python -m rucksim.blender.mocap preparar`.
  - Retarget propio en numpy: alinear con la postura T del fuente y copiar la rotación delta en el mundo.
  - Las posturas de contacto son procedurales, con un convenio de ejes descrito en `humans.py`.
- Instalar en una máquina nueva: `bash scripts/assets_realismo.sh` (ya lo llama `setup.sh`; baja también los HDRI).
- **Estilo `veo2`** (`entorno.py`): HDRI reales de Poly Haven (CC0, `api.polyhaven.com` y `dl.polyhaven.org`
  accesibles), césped artificial oscuro, líneas multideporte, vallas, focos, porterías, gente en la banda sin etiqueta.
  Lo que se añade tiene `pass_index` 0: **nunca una red o cristal entre la cámara y el campo** (taparía a todos en el
  índice). Un plano de suelo hasta el horizonte se ve como una franja lisa tras la valla: cortarlo cerca.
- El sorteo nuevo de un parámetro de cámara cambia todas las secuencias antiguas: sortear solo si se usa.
- Personas veo2 (`aspecto.py`): pelo y pieles del paquete CC0 de MakeHuman. **`add_mhclo_asset` de MPFB borra todos
  los materiales sin usuarios** (equipaciones y pieles recién creadas): protegerlos con `use_fake_user` mientras
  carga. Cargar el pelo antes de aplicar las shape keys y borrar las mallas de ayuda. Las cachés de materiales mueren
  al reiniciar la escena entre secuencias: comprobar que siguen vivos.
- Césped: el `Sheen` del Principled blanquea el campo a contraluz; con más de ~0,2 parece nieve. Y el especular
  (> ~0,2) refleja el cielo en ángulo rasante: campo turquesa. Mate, y medir con `scripts/realismo_color.py` frente a
  varios vídeos reales (solo imágenes; vídeos en R2: `cvat/prueba1-80s/clip.mp4`, `fuentes/propios/santboi-sub23/`,
  `pruebas/daventry-…_t42m15-45m02.mp4`; los que no tienen `INDICE.json` se bajan con `r2._curl(r2._url(clave))`).
- Líneas del campo (`entorno.line_material`): blanco 0,25–0,45 crema con algo de verde, nunca 0,85 (destacaban el
  doble que en el real); las de otros deportes casi del color del césped.
- El `sol_dir` de `setup_world_hdri` estaba girado 180° (corregido 2026-12-05): comprobar la luz con la sombra de un
  poste visto desde arriba. Las sombras grandes del campo salen de árboles/edificios invisibles a la cámara.
- Las «carreras» de CMU van como mucho a ~7 m/s; por encima, la zancada crece un 25 % y el resto es cadencia.
- **Mallas externas** (`externo.py`, `--personas ia`): cualquier GLB en postura A recibe el esqueleto `game_engine`
  ajustado (YOLO-pose en vistas renderizadas + proporciones MPFB) y los pesos de una MPFB deformada encima; la
  equipación blanca se recolorea multiplicando por la luminancia. La orientación se guarda en `*.orient.json`.
  Objaverse casi no tiene escaneos libres de cuerpo entero (los de «connectionsxr» son solo caras).
  - **Importar GLB con `merge_vertices=True`**: glTF parte la malla en cada costura de UV (la de TRELLIS en cientos de
    trozos); sin unir, la limpieza de islas borraba el 21 % de las caras (agujeros) y las etiquetas no se suavizan.
  - Pesos: cada vértice toma pesos solo de su extremidad (`_ALLOWED`). La extremidad sale de la plantilla MPFB
    deformada (en manos/piernas debe coincidir con la del hueso más cercano) y lo dudoso se rellena por la superficie
    (Dijkstra). La distancia a los huesos sola da los brazos al tronco (ancho): antebrazos que se quedan quietos.
  - Corte cabeza/cuello: logístico en (y, z) aprendido de la plantilla; cuello y cabeza anclados a los ojos (YOLO).
  - Retarget: el tronco de una malla externa conserva su reposo (`Retarget(keep=…)`); alinearlo con el mocap doblaba
    la pelvis 36°. Para revisar deformaciones: estiramiento de aristas con caras en una pose de trote.
  - La máscara del blanco va en el *shader*, en color lineal (umbrales HSV lineales, no sRGB). Más atributo `tela`
    (tronco, hombros, manga, pantalón por geometría): ahí todo lo que no sea piel es equipación (tapa manchas).
  - Fotos con los brazos levantados: el esqueleto sale mal. Usar postura A relajada.
  - Comparativa en `docs/realismo_personas.md`: a la vista la IA parece gente real, pero los detectores COCO dan la
    misma confianza a MPFB y a IA. Decidir con un lote por opción, afinando RF-DETR y midiendo en el clip real.
  - MetaHuman espera al usuario (PC con UE 5.6).
- **BEDLAM** (`--personas bedlam`, `scripts/bedlam_cuerpos.py`): SMPL-X del *add-on* 2022 y pieles de
  `bedlam_body_textures_meshcapade/smpl/` (sus UV coinciden con las del *add-on*). Todo eso es no comercial y no
  redistribuible: solo en `outputs/assets/bedlam/` y en R2 `rucklab2/bedlam/`, nunca en git.
  - El GLB lleva la equipación pintada en blanco sobre la piel (rasterizando la malla en UV: zona por posición en
    reposo de cada píxel) y pasa por `externo.py` como la IA. Sin pasar por la interfaz del *add-on*: forma con su
    regresor medidas → betas, articulaciones con betas → articulaciones, correcciones de pose con (R − I).
  - Bordes de la ropa por geometría, no por hueso dominante (salta de triángulo en triángulo: dientes de piel en
    hombros y cuello). El pelo necesita volumen (shape key), no solo color: pintado, de lejos parecen calvos.
  - Botas: los dedos de SMPL-X no se borran suavizando ni con la envolvente convexa (garras) ni con bilaplaciano
    (las paredes entre dedos se pliegan). Sí con una membrana armónica abombada y luego +1 cm por las normales nuevas.
    Mover por normales del pie original vuelve a marcar los dedos. Probar la convexidad con números, no solo a ojo.
  - Pelo: **por hebras** (curvas de Blender + Principled Hair por melanina; BEDLAM 1 no trae pelo, BEDLAM2 sí publica
    peinados por hebras con registro). El glTF no guarda curvas: van en `bXX.pelo.npz` (coordenadas del GLB) y
    `ExtBody._hebras` las transforma como la malla y las cuelga del hueso `head`. Las tarjetas de MakeHuman parecían
    plástico; peinar todo desde la coronilla hacía un casco con flequillo (delante, hacia arriba y atrás).
  - IMC > 30 en SMPL-X sale obeso, no musculado. Los ejes locales de sus huesos son los de SMPL (y arriba, z delante).
  - Al regenerar GLB, borrar sus `*.orient.json` (caché por nombre de archivo).
- **Dos cámaras** (`batch --camaras 2`, `docs/real_prueba1.md`): la B en la otra banda, misma escena, salida en `<nombre>_B`.
  La validación agrupa A y B del mismo partido. En la GPU, `compactar.py` mientras renderiza (si no, no cabe).
  Parar una cola de `xargs` por PID: **padre primero** (si cae antes un hijo, xargs lanza el siguiente).
- Lección: la variación por jugador de las poses es **aditiva**. Multiplicar los ángulos locales de
  una cadena (pelvis → muslo → pierna) descuadra la suma y salen posturas raras.

## Animaciones (`docs/animaciones.md`)
- **Referencias de internet:**
  - YouTube no deja descargar desde la nube (pide iniciar sesión a IP de centros de datos): el usuario las baja
    desde su PC (`docs/referencias/youtube_entrenos.md`).
  - Wikimedia da 429 a los originales. Las transcodificaciones `…/transcoded/a/ab/N/N.720p.vp9.webm` solo si están
    en caché; parar tras tres 429.
  - archive.org va bien (partidos completos de TV).
  - Nada de vídeos de menores; uso interno, nunca en git.
- **Métrica `scripts/orden_jugadores.py`:**
  - En planos abiertos reales la mitad de los jugadores está casi quieta y la mediana va a ~0,6 m/s.
  - Con cámara baja, «alineados» y la regularidad de huecos no distinguen real de simulado.
  - Usar ≥ 10 semillas: con 3, un cambio cambia las fases y el resultado es ruido.
- **`TacticalConfig.desorden`** (1 por defecto): sortea con su propio generador. Con 0, las secuencias son
  idénticas a las de antes.
- **Exceso de movimiento:** para ver de dónde sale, medir la velocidad por fase sobre el simulador, sin cámara.
  - Lo que más pesaba: en juego abierto los libres quedan a 6–24 m de su sitio del dibujo táctico y nunca entraban
    en la zona muerta. Por eso la zona muerta crece con la distancia al balón (`world.ZM_CRECE`).
  - Con el balón parado (esperas, penalti, respiro al pitar) la métrica de orden queda en el rango real
    (`docs/animaciones.md` §7).
  - Tests de rucks: descartar el ruck que corta el final de la simulación (los apoyos aún no han llegado).
- **CMU de lado o de espaldas:** alinear por la cara, no por la trayectoria. La cara es la línea de caderas girada
  −90°: `(h_y, −h_x)`. Los `127_13/14` «side-step» son carreras con quiebro, no pasos laterales.
- **CMU de levantarse:** el comienzo lo marca la cabeza; por la pelvis empezaba sentado. Reproducir a 2–2,6×.
- **Semillas de personaje:** el público de la banda tiene ids negativos; las semillas deben ser no negativas.
- **LaFAN1** (caídas reales, `lafan.py`): CC BY-NC-ND, como BEDLAM: el zip y `lafan_caidas.npz` solo en
  `outputs/assets/lafan1/` y R2 `rucklab2/lafan1/`, nunca en git. GitHub da 403 desde aquí, pero
  `media.githubusercontent.com` (LFS) sí baja. En una máquina de GPU, subir el npz con `vast.py subir` (sin él, CMU).
  - Las tomas empiezan en postura T: los giros se pasan al reposo de CMU y sirve el retarget de siempre.
  - Al levantar antes de tiempo, seguir el clip deprisa en vez de mezclar posturas lejanas (salen brazos raros).
  - Las tomas de peleas/deportes se levantan con acrobacias, y las de `ground` son arrastrarse: fuera.
- **Ruck:** el ciclo de «empujar un objeto pesado» de CMU parecía gente volando sobre el montón. Posturas por papel
  (frente, atado, jackal) en `humans._ruck_spec`. Los ángulos nominales de la columna salen a ~0,7× en el cuerpo:
  comprobar siempre con un primer plano.

## Lecciones de trabajo (no de GPU)
- **No editar un módulo mientras un lote lanza procesos con él**: cada proceso nuevo carga el código
  del momento y los resultados quedan mezclados. Me pasó con `calib_lineas.py`: parar el lote (por PID),
  cerrar el código y relanzar.
- Calibración por líneas (`tracking_lab/calib_lineas.py`): lo que más pesa es la **altura** de la
  cámara (las líneas no la fijan: el coste es casi plano en ±10 cm). Elegir entre hipótesis con la
  puntuación F simétrica, nunca con «puntos sobre líneas» (favorece abrir el zoom).

- **Tracking (banco `tracking_lab/banco.py`, `docs/tecnicas_tracking.md`)**: el húngaro necesita la opción
  de «no emparejar» (`unmatched_cost=16`); sin ella hay cadenas de robos de detecciones. Los tramos son
  impuros (80–89 % de los cambios son intercambios en agrupamientos y cruces), así que la unión de tramos
  (por parejas o global) no ayuda todavía. Ojo con HOTA: trocear tramos impuros la sube sin servir de nada
  (mirar siempre identidades por jugador).
- `milp` de scipy con restricciones densas puede comerse >8 GB: usar matrices dispersas y podar enlaces.
- **re-ID**: la pérdida de clasificación por identidad lo arruina (rank-1 0,08). Solo triplete entre
  compañeros con margen blando: rank-1 entre compañeros 0,84 con personas MPFB. Ojo: con margen duro
  los embeddings colapsan (todas las similitudes ≈ 1) aunque el ranking sea bueno; centrar ayuda.
- **Vídeo real (`docs/real_prueba1.md`)**: el re-ID entrenado con el render no transfiere (rank-1 0,17); los
  histogramas de color sí (0,62) y superan a DINOv2/CLIP sin afinar. Trackear con el vídeo original a 30 fps
  y medir en los frames etiquetados (k ↔ 3k). En real manda la precisión: sin máscara del campo, más recall
  (detectores combinados) empeora el tracking. El campo real es multideporte: confirmar líneas antes de calibrar.
- **Clip real (`docs/real_prueba1.md`), estado 2026-12-03:** mejor sistema `eval_mejoras.best_pipeline_v3` (RF-DETR
  COCO 30 fps + banda + re-ID en el tracker + unión): HOTA 0,532 / IDF1 0,583. No ayudan: rellenar huecos, trozos 2×2,
  pose, tracking en metros (cámara baja: 1 px ≈ 0,5 m al fondo), puerta por equipo. Oráculos: detecciones perfectas con
  equipo perfecto 0,84; asociación perfecta con nuestras detecciones 0,79.
- RF-DETR afinado con renders: con un solo clase predice `class_id` 0. Sus confianzas no se pueden igualar por
  cuantiles (premia sus falsos positivos); alinear con el umbral de mejor F1 en la validación sintética.
- El GT real marca la parte visible y **no etiqueta a quien no se ve claro**. Render con `min_vis` 0,1: muchos falsos
  positivos en montones (HOTA 0,45); con 0,5: precisión 0,93 pero recall en montones 0,71 (HOTA 0,48). El COCO sigue
  mejor (0,53). No elegir `min_vis` mirando el GT real.
- Oráculos de cruces (`docs/cruces.md`): la geometría casi no ayuda; la apariencia sí, con peso alto.
- **Asociación en el clip real (`oraculo_cortes.py`):** el 99 % de los cambios de id ocurre en contactos y el 68 % entre
  compañeros. Los tramos de pista sin contacto son puros (0,997); los tramos en contacto, no (0,83), y con la cámara
  baja el 69 % de las cajas toca a otra. Cortar en los contactos y unir perfectamente da 0,649 / IDF1 0,80 (hoy
  0,532 / 0,58). Elegir los cortes y los pesos de la unión con la simulación, no con el GT real.
- **Banco de asociación en la simulación (`tracking_lab/asociacion.py sim`)**: los 8 clips de la tanda 4 con RF-DETR
  reproducen el real (HOTA 0,44–0,55, el 97–100 % de los cambios en contacto, pureza 0,64–0,92 en contacto, techo
  0,51–0,62) y **ordenaron bien** lo que luego se midió en el real. Usarlo para decidir. Con detecciones perfectas v3
  ya da 0,95: el problema son las cajas de los montones.
  - Cortar + unir (húngaro con «no unir» y rebaja por seguir la pista del tracker) **no supera a v3** con `clean`: sin
    una pista de identidad mejor, la unión no sabe quién es quién al salir del contacto.
  - Re-ID con tramos limpios de vídeo real sin etiquetas (positivos del mismo tramo, negativos simultáneos):
    **peor que `clean`** (sim 0,55–0,60 frente a 0,64; real 0,49–0,51 frente a 0,53). Atajo probable: mismo tramo =
    mismo fondo y sitio. La validación «recorte frente al prototipo del mismo tramo» se satura (0,97): no sirve para
    elegir.
- **Errores de las cajas (`tracking_lab/diag_cajas.py`, banco de simulación, 2026-12-07):** las cajas exactas (L) son
  lo que más sube el HOTA (+0,09, sobre todo DetA; la apariencia del recorte limpio no aporta). Los cambios de id los
  causan las detecciones sobrantes (quitarlas todas: −33 % de cambios, IDF1 +0,05), pero ningún tipo solo, y un filtro
  aprendido (`calidad_det.py`, AUC 0,78–0,93 fuera de muestra) no mejora en COMPROBAR. Añadir los no detectados dobla
  los cambios. Con cajas perfectas las meles siguen en 0,67–0,72. El 25 % de las sobrantes son árbitro y jueces de
  línea (el GT de la simulación solo cuenta jugadores). **El clip real (solo medida, `diag_cajas_real.py`) lo
  confirma**: quitar sobrantes −35 % de cambios, añadir las que faltan los sube, L + P 0,651 (sim 0,662), cajas
  perfectas 0,762; L y R solos ayudan menos que en la simulación.
- **Dorsal (`tracking_lab/dorsal_sim.py`, 2026-12-07):** en clips de 20 s **casi no ayuda a la asociación**, ni con un
  lector perfecto en todo lo que se ve de espaldas (+0,003–0,009 de HOTA): los cambios de id ocurren en contactos,
  donde no se ve. Sirve, si acaso, para reidentificar a lo largo de un partido entero.
  - El lector de la tanda 2 no leía los renders veo2 (precisión 0,58 con confianza 0,9). Reentrenado en la CPU con el
    lote de la tanda 4 (`outputs/modelos/dorsal_veo2`, R2 `rucklab2/modelos/dorsal_veo2/`): 0,86; con 0,99 y caja
    ≥ 100 px, 0,95.
  - En el render, el color del número solo contrasta con el color principal: **las rayas/aros/mitades lo tapan** a
    menudo (número negro sobre rayas negras). El segundo color no está en `render_meta.json`: etiquetar «legible»
    solo en camisetas lisas.
  - Clip real: cajas de 55 px de mediana y números perfilados (otra tipografía): el lector no lee nada útil.
  - Un trozo `.partNN` (≥ 01) de un tar partido con `split` se puede extraer solo: tar salta a la siguiente cabecera.
- **Melés como grupo (`tracking_lab/grupos.py`, 2026-12-07):** cortar las pistas al entrar y salir de un grupo y unir
  en conjunto cerrado **empata con v3** con el re-ID actual (COMPROBAR 0,499 frente a 0,498; real 0,529 frente a 0,532,
  IDF1 0,589 frente a 0,583).
  - Techo con uniones perfectas: solo +0,015 (+0,034 cortando también dentro). En las melés manda la caja.
  - La posición relativa al grupo empeora siempre. Quitar las cajas de dentro hunde el DetA.
  - **v3 casi no aprovecha un re-ID mejor** (perfecto: 0,49 → 0,50); los grupos sí (+0,02–0,04). Ahí se conecta un
    re-ID nuevo.
  - **Validar un re-ID por el «acierto a la salida»** (`grupos.py salida`): elegir entre los que entraron al grupo.
    `clean` 0,68 y los de la tanda 6 0,59–0,65. Hace falta ≥ 0,9.
  - No fiarse del rank-1 por caja: un ruido sintético con el mismo rank-1 da 0,94, porque se cancela al promediar el
    tramo y el error real no.
- **Estadísticas de partido (`tracking_lab/stats_fiabilidad.py`, `docs/stats_fiabilidad.md`, 2026-12-16):** suavizar
  los pies proyectados con Kalman + RTS y ruido por profundidad (jacobiana de la proyección; 5 px aislado, 30 px en
  contacto) arregla la velocidad máxima (1–3 → 0,5–0,7 m/s, real incluido). La forma del equipo, con P10–P90. Lo que
  queda: el equipo por color (techo: mitad de error en el centro) y la identidad (distancia por jugador 13–28 %; 4–5 %
  solo en tramos seguros, que cubren el 24–50 %). **La distancia total del equipo «sale bien» en la simulación por
  casualidad** (falta tiempo-jugador y el ritmo sale alto; en real 29 %): medir tiempo y ritmo por separado. Quitar
  al árbitro por color quita jugadores reales. Error relativo de distancia solo con ≥ 20 m (si no, se infla).
