# Personas más realistas: comparativa de opciones (2026-12-04)

Petición: «prueba con BEDLAM, prueba con todas las opciones y te digo cuál es mejor». Esto es lo que se ha podido
probar y lo que necesita una acción del usuario.

| Opción | Estado | Cómo se ve | Coste |
|---|---|---|---|
| **MPFB (MakeHuman) v5** | Integrada (`--personas mpfb`) | Cuerpos variados con silueta de rugby y ropa suelta. De cerca, piel lisa y cara genérica: se nota que es un muñeco. | Solo CPU |
| **IA: foto → 3D** | Integrada (`--personas ia`), 24 jugadores | Personas que parecen reales (barba, pelo, tripa, cara propia) a la distancia de una cámara Veo. De cerca: cara blanda y algún fallo en el cuello y en las manos. | 0,73 $ de GPU para 24 modelos |
| **Escaneos libres** (Objaverse, Sketchfab CC) | Probada y descartada | No hay escaneos libres de cuerpo entero: los de «connectionsxr» son solo caras. Con escaneos propios valdría el mismo conducto que la opción IA. | 0 |
| **BEDLAM** (SMPL-X + texturas de piel Meshcapade) | **Bloqueada por el usuario** | Hay que registrarse en el MPI (formulario con usuario y contraseña) y subir los archivos a R2. | — |
| **MetaHuman** | **Bloqueada por el usuario** | Necesita un PC con Unreal Engine 5.6 y una cuenta de Epic. | — |
| **Comerciales** (RenderPeople y similares) | No probada | Son de pago, o piden cuenta incluso para las muestras gratis. | — |

## 1. Imágenes

Las mismas tres jugadas con las mismas semillas de la escena `veo2`: posiciones, cámara, luz y equipaciones son
idénticas. Solo cambian los cuerpos y la gente de la banda.

![fotograma entero](img/personas_mpfb_vs_ia_frame.jpg)

Recortes de los jugadores más grandes de cada fotograma: arriba MPFB, abajo IA.

![recortes](img/personas_mpfb_vs_ia_recortes.jpg)

De cerca, con la misma luz y el mismo movimiento CMU (de pie, andando y trotando). El jugador IA es `j00_0`.

![de cerca](img/personas_mpfb_vs_ia_cerca.jpg)

## 2. Medida con detectores COCO

Proxy: confianza que dan dos detectores entrenados con fotos reales (RF-DETR-M y YOLO11n, COCO) a cada jugador del
GT sintético. Se cuentan los jugadores con visibilidad > 0,5 y altura ≥ 20 px, emparejados con IoU ≥ 0,5. No se usa
ningún dato real. Script: `scripts/coco_realismo.py`; cifras en `docs/realismo/coco_mpfb_vs_ia.json`.

| Cuerpos | Jugadores | RF-DETR: conf. media | RF-DETR: recall@0,5 | YOLO11n: conf. media | YOLO11n: recall@0,5 |
|---|---|---|---|---|---|
| MPFB | 157 | 0,57 | 0,62 | 0,54 | 0,67 |
| IA | 161 | 0,53 | 0,54 | 0,54 | 0,65 |

Para un detector, a esta distancia los dos tipos de cuerpo parecen igual de «persona». La muestra es pequeña (6
fotogramas), pero no hay ninguna ventaja clara de la IA. Lo que se ve mejor a simple vista no se traduce aquí en
nada.

La prueba que de verdad decide es la siguiente:
1. Renderizar un lote con cada opción.
2. Afinar RF-DETR con cada lote.
3. Medir en el clip real, solo para medir.

Cuesta una tanda de GPU: unos 0,5 $ por opción, como la tanda 3.

## 3. Opción IA: cómo funciona

1. **Foto** con Z-Image-Turbo (Apache 2.0, sin registro), unos 6 s por imagen en una 4090.
   - 12 descripciones de jugadores (pilier isleño, ala delgado, tercera línea con barba…), 2 semillas cada una.
   - Equipación blanca y lisa, postura A relajada, fondo gris.
   - Script: `scripts/gpu/ia/gen_fotos.py`.
   - FLUX.1-schnell pide aceptar la licencia con una cuenta, por eso no se usa.
2. **3D** con TRELLIS-image-large (MIT): unos 20 s por modelo.
   - Salida: GLB de ~5.000 vértices con textura de 2048 px.
   - Script: `scripts/gpu/ia/trellis_glb.py`.
   - Tanda entera: `scripts/gpu/run_ia.sh`.
3. **Esqueleto** (`rucksim/blender/externo.py`), en CPU. La orientación se calcula una sola vez por modelo y se guarda en `*.orient.json`:
   - YOLO-pose en cuatro vistas ortográficas da la orientación y las articulaciones;
   - el rig `game_engine` de MPFB se ajusta a esas articulaciones;
   - la profundidad, la columna, las clavículas y los pies salen de las proporciones de una MPFB.
4. **Pesos**:
   - se deforma una MPFB hasta encima de la malla y se copian sus pesos por vecinos;
   - cada vértice solo toma pesos de su extremidad (tronco, brazo, antebrazo y mano, pierna, cabeza);
   - se cortan las caras que unen mano y muslo, porque TRELLIS funde los brazos con la cadera.
5. **Equipación**: un *shader* pinta el blanco de la foto con los colores del equipo y conserva pliegues y sombras.
   Camiseta, pantalón y medias se separan por la altura en reposo. Lo demás (piel, pelo, botas) queda con su textura.
6. **Movimiento**: el mismo retarget CMU y las mismas posturas de contacto que MPFB. Los árbitros siguen siendo MPFB.

Uso:
```bash
RUCKSIM_IA_GLB=outputs/assets/ia/glb python -m rucksim.blender.render_seq ... --estilo veo2 --personas ia
```

Los 24 GLB, las fotos y los registros están en R2, en `rucklab2/ia/` (`ia_glb.tgz` e `ia_fotos.tgz`).

**Tiempos en CPU** (4 vCPU, escena veo2, 1280×720):

| | MPFB | IA |
|---|---|---|
| Montaje por secuencia | 49–57 s | 55–60 s (169 s la primera vez) |
| Render por fotograma | 12,6–16,7 s | 12,6–16,7 s |

**Tanda de GPU** (2026-12-04, RTX 4090):
- 24 fotos en 4,4 min y 24 modelos en 8,1 min;
- la instalación y las descargas fueron lo más lento: el CDN de HF iba a 3 MB/s por conexión en ese host, y con aria2c a 16 conexiones subió a 29 MB/s;
- crédito de 10,780 $ a 10,046 $: **0,73 $**.

**Fallos conocidos**, solo visibles de cerca y arreglables si se elige esta opción:
- cuñas oscuras en el cuello de la camiseta;
- agujeros pequeños en el pantalón donde la mano estaba fundida con la cadera;
- trozos sueltos junto a las manos;
- cara blanda: TRELLIS no da detalle facial.

Fotos con los brazos levantados (para separarlos del cuerpo): el esqueleto sale mal. Descartado.

## 4. Lo que falta de las opciones bloqueadas

**BEDLAM**. Licencia no comercial; el proyecto no lo es. Los archivos no se pueden redistribuir: se guardan solo en el
R2 privado.
1. Registrarse en `smpl-x.is.tue.mpg.de` y en `bedlam.is.tue.mpg.de`.
2. Bajar:
   - el *add-on* SMPL-X para Blender;
   - de BEDLAM, las texturas de cuerpo (`bedlam_body_textures_meshcapade`) y las texturas de ropa superpuesta.
3. Subirlo todo a R2, en `rucklab2/bedlam/`. El panel web admite archivos de hasta 300 MB; si son más grandes, partirlos.

Con eso, el cuerpo SMPL-X se monta con su piel escaneada y se le aplican el esqueleto, la equipación y el
movimiento. La ropa simulada de BEDLAM va por secuencia de movimiento y no sirve aquí.

**MetaHuman**. Hace falta un PC con Unreal Engine 5.6 y una cuenta de Epic.
1. Crear los personajes en MetaHuman Creator.
2. Exportarlos a FBX con el esqueleto de UE.
3. Subirlos a R2.

Ese esqueleto tiene los mismos nombres que el `game_engine` que ya usamos.
