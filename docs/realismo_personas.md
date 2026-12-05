# Personas más realistas: comparativa de opciones (2026-12-04, BEDLAM el 2026-12-05)

Petición: «prueba con BEDLAM, prueba con todas las opciones y te digo cuál es mejor». Esto es lo que se ha podido
probar y lo que necesita una acción del usuario.

| Opción | Estado | Cómo se ve | Coste |
|---|---|---|---|
| **MPFB (MakeHuman) v5** | Integrada (`--personas mpfb`) | Cuerpos variados con silueta de rugby y ropa suelta. De cerca, piel lisa y cara genérica: se nota que es un muñeco. | Solo CPU |
| **IA: foto → 3D** | Integrada (`--personas ia`), 24 jugadores | Personas que parecen reales (barba, pelo, tripa, cara propia) a la distancia de una cámara Veo. De cerca, la cara es algo blanda. Las deformaciones de la primera versión están corregidas (§3). | 0,73 $ de GPU para 24 modelos |
| **Escaneos libres** (Objaverse, Sketchfab CC) | Probada y descartada | No hay escaneos libres de cuerpo entero: los de «connectionsxr» son solo caras. Con escaneos propios valdría el mismo conducto que la opción IA. | 0 |
| **BEDLAM** (SMPL-X + texturas de piel Meshcapade) | Integrada (`--personas bedlam`), 24 jugadores | Piel escaneada de verdad (poros, venas, cara con rasgos) sobre un cuerpo SMPL-X limpio. Pelo por hebras (rapado, corto o afro, Principled Hair) en el 95 %; a veces barba. Ropa holgada con pliegues, camiseta por fuera del pantalón, medias con vuelta y botas con puntera. Ver §4. | Solo CPU (unos 10 s por jugador) |
| **MetaHuman** | **Bloqueada por el usuario** | Necesita un PC con Unreal Engine 5.6 y una cuenta de Epic. | — |
| **Comerciales** (RenderPeople y similares) | No probada | Son de pago, o piden cuenta incluso para las muestras gratis. | — |

## 1. Imágenes

Las mismas tres jugadas con las mismas semillas de la escena `veo2`: posiciones, cámara, luz y equipaciones son
idénticas. Solo cambian los cuerpos y la gente de la banda.

**Las tres opciones integradas** (MPFB, IA y BEDLAM):

![fotograma, tres opciones](img/personas_3_frame.jpg)

![recortes, tres opciones](img/personas_3_recortes.jpg)

![de cerca, tres opciones](img/personas_3_cerca.jpg)

Cinco jugadores BEDLAM, de pie y trotando:

![jugadores BEDLAM animados](img/personas_bedlam_animadas.jpg)

Las imágenes de la primera comparativa (MPFB frente a IA):

![fotograma entero](img/personas_mpfb_vs_ia_frame.jpg)

Recortes de los jugadores más grandes de cada fotograma: arriba MPFB, abajo IA, el mismo jugador en cada columna.

![recortes](img/personas_mpfb_vs_ia_recortes.jpg)

De cerca, con la misma luz y el mismo movimiento CMU (de pie, andando y trotando). El jugador IA es `j00_0`.

![de cerca](img/personas_mpfb_vs_ia_cerca.jpg)

Cinco jugadores IA, de pie y trotando (de frente y de lado), ya con las deformaciones corregidas:

![jugadores IA animados](img/personas_ia_animadas.jpg)

## 2. Medida con detectores COCO

Proxy: confianza que dan dos detectores entrenados con fotos reales (RF-DETR-M y YOLO11n, COCO) a cada jugador del
GT sintético. Se cuentan los jugadores con visibilidad > 0,5 y altura ≥ 20 px, emparejados con IoU ≥ 0,5. No se usa
ningún dato real. Script: `scripts/coco_realismo.py`; cifras en `docs/realismo/coco_personas.json`.

| Cuerpos | Jugadores | RF-DETR: conf. media | RF-DETR: recall@0,5 | YOLO11n: conf. media | YOLO11n: recall@0,5 |
|---|---|---|---|---|---|
| MPFB | 157 | 0,57 | 0,62 | 0,54 | 0,67 |
| IA | 160 | 0,54 | 0,54 | 0,53 | 0,66 |
| BEDLAM (pelo por hebras) | 161 | 0,53 | 0,57 | 0,55 | 0,65 |

Para un detector, a esta distancia los tres tipos de cuerpo parecen igual de «persona». La muestra es pequeña (6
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
   - la extremidad sale de la plantilla MPFB. En manos y piernas, además, tiene que coincidir con la del hueso más
     cercano. Lo dudoso se rellena desde lo seguro siguiendo la superficie (Dijkstra);
   - el corte cabeza/cuello es el de la plantilla: una recta en (y, z) aprendida con regresión logística, que por
     delante baja hasta la barbilla;
   - se cortan las caras que unen mano y muslo, porque TRELLIS funde los brazos con la cadera.
5. **Equipación**: un *shader* pinta el blanco de la foto con los colores del equipo y conserva pliegues y sombras.
   - Camiseta, pantalón y medias se separan por la altura en reposo.
   - Donde la geometría dice que hay tela (tronco, hombros, manga y pantalón), se pinta todo lo que no sea
     claramente piel: así se tapan las manchas grises de la textura.
   - Lo que queda más de 4 cm por encima de la base del cuello (cabeza, pelo) y las manos conservan su textura.
6. **Movimiento**: el mismo retarget CMU y las mismas posturas de contacto que MPFB.
   - El tronco (pelvis, columna, cuello, cabeza y clavículas) conserva su reposo propio: alinearlo con el del
     mocap doblaba la pelvis 36° y sacaba la tripa.
   - Los árbitros siguen siendo MPFB.

Uso:
```bash
RUCKSIM_IA_GLB=outputs/assets/ia/glb python -m rucksim.blender.render_seq ... --estilo veo2 --personas ia
```

Los 24 GLB, las fotos y los registros están en R2, en `rucklab2/ia/` (`ia_glb.tgz` e `ia_fotos.tgz`).

**Tiempos en CPU** (4 vCPU, escena veo2, 1280×720):

| | MPFB | IA |
|---|---|---|
| Montaje por secuencia | 49–57 s | 71–90 s (más la orientación, una vez por modelo) |
| Render por fotograma | 12,6–16,7 s | 16,7–17,4 s |

**Tanda de GPU** (2026-12-04, RTX 4090):
- 24 fotos en 4,4 min y 24 modelos en 8,1 min;
- la instalación y las descargas fueron lo más lento: el CDN de HF iba a 3 MB/s por conexión en ese host, y con aria2c a 16 conexiones subió a 29 MB/s;
- crédito de 10,780 $ a 10,046 $: **0,73 $**.

**Deformaciones corregidas** (el usuario vio la primera versión «deforme»). La malla de TRELLIS está bien; los
fallos venían del montaje:

| Lo que se veía | Causa | Arreglo |
|---|---|---|
| Agujeros oscuros en hombro y antebrazos | glTF parte la malla en cada costura de la textura (3.708 bordes abiertos). La limpieza de «islas sueltas» borraba el 21 % de las caras. | Unir los vértices al importar (`merge_vertices`): 0 bordes abiertos y solo 17–37 caras cortadas. |
| Antebrazo duplicado, «palos» desde las manos | El tronco es ancho y la distancia a los huesos le daba parte del brazo: esa parte se quedaba quieta al mover el brazo. | Extremidad por plantilla y relleno por la superficie. |
| Tripa salida, cabeza hacia atrás | El retarget alineaba la pelvis (un hueso corto y mal inclinado en el ajuste) con la del mocap. | El tronco conserva su reposo. |
| Cara estirada al trotar (pilier con pelo rizado) | Su cabeza es más grande que la de la MPFB: la cara quedaba dudosa y se rellenaba desde el cuello. | Corte cabeza/cuello de la plantilla, y cuello y cabeza anclados a los ojos detectados. |
| Cuello blanco roto, rayas en el pelo, mancha en el hombro | La equipación excluía el cuello por hueso; la regla del hombro cogía el pelo. | Exclusión por altura y máscara de tela por geometría. |

Quedan solo detalles de la textura: la cara es algo blanda, porque TRELLIS no da detalle facial, y hay alguna mancha
clara en el pelo.

Fotos con los brazos levantados (para separarlos del cuerpo): el esqueleto sale mal. Descartado.

## 4. Opción BEDLAM: cómo funciona

Licencia no comercial (el proyecto no lo es) y sin redistribución: el *add-on* SMPL-X, las texturas y los GLB
generados están solo en `outputs/assets/bedlam/` y en el R2 privado (`rucklab2/bedlam/`), nunca en git.

`scripts/bedlam_cuerpos.py` (en CPU, unos 10 s por jugador) hace un GLB por jugador:
1. **Forma**: altura 1,74–1,96 m e IMC 24–30 con el regresor medidas → betas del *add-on*, más ruido en las betas
   altas. Las articulaciones se recolocan con el regresor betas → articulaciones. Con IMC > 30, SMPL-X engorda en vez
   de ganar músculo: salen obesos.
2. **Postura A** (hombros a 45–55°, manos relajadas), con las correcciones de pose de SMPL-X.
3. **Textura**: una piel BEDLAM de hombre (50, de 7 orígenes; sin repetir). Encima se pintan:
   - en blanco, la equipación: camiseta con escote redondo, manga corta, pantalón a medio muslo y medias;
   - en negro, las botas (hasta el tobillo);
   - el cuero cabelludo, del color del pelo (debajo de las hebras);
   - barba de pocos días en un 35 %, sin labios.

   Las zonas salen de la posición en reposo de cada píxel: se rasteriza la malla en el espacio UV. El hueso dominante
   solo separa extremidades y cabeza; el escote es geométrico, una U alrededor del eje del cuello, más honda por
   delante. En la primera versión el escote salía del hueso dominante, que salta de triángulo en triángulo en el
   cuello y los hombros: quedaban dientes de piel sobre los hombros (el usuario lo vio).
4. **Volumen** (en una *shape key*, antes del esqueleto). La holgura cambia con cada jugador (×0,7–1,2):
   - camiseta: de 0,6 cm en el pecho a 2 cm en el bajo, y la manga abre hacia el codo. Además, la tela no entra en
     los huecos del cuerpo (bajo el pecho, en la espalda baja): se rellenan las concavidades, solo hacia fuera;
   - pantalón: 1 cm en la cadera y 2–3 cm de vuelo en el bajo; la entrepierna queda rellena;
   - los bajos hacen escalón: la camiseta queda por encima del pantalón. Encima, pliegues suaves de ruido de 3–5 mm;
   - medias de 3 mm, con la vuelta de arriba más gruesa;
   - botas: los dedos se cambian por una puntera lisa y todo el pie crece 1 cm (detalle más abajo);
5. **Pliegues en la textura**: en el blanco se pintan sombras suaves. El *shader* de la equipación multiplica el
   color del equipo por esa luminancia, así que las sombras salen también con color:
   - arrugas en la cintura, diagonales en las axilas y en la entrepierna;
   - la línea de la vuelta de las medias;
   - suela gris o blanca en algunas botas.
6. El GLB lleva las alturas del bajo de la camiseta y de la vuelta de las medias (`rucksim_bajo`, `rucksim_rodilla`,
   en fracción de la altura). `externo.py` las usa para cambiar de color justo en el escalón de la geometría.

**Pelo por hebras** (95 % de los jugadores; el resto, calvos). BEDLAM 1 no publicó pelo: sus personajes lo llevan
como tarjetas de Unreal que no se pueden bajar. La versión anterior trasplantaba el pelo de MakeHuman (tarjetas con
transparencia) y se veía de plástico. Ahora cada jugador lleva 30.000–40.000 hebras de verdad (curvas de Blender,
que Cycles pinta como cilindros finos), con el *shader* Principled Hair por melanina:
- raíces repartidas por área sobre el cuero cabelludo, más ralas en el nacimiento del pelo;
- peinados: **rapado** (3–8 mm, casi de punta), **corto** de jugador (lados y nuca de degradado, arriba 2–5 cm, la
  parte de delante hacia arriba y atrás, puntas juntas en mechones) y **afro** (3–5 cm, de punta y rizado en hélice;
  sobre todo en pieles oscuras);
- color por melanina, de negro a rubio, con algo de rojo; los colores claros, casi solo en pieles claras. Debajo, el
  cuero cabelludo y la barba se pintan del mismo color;
- el glTF no guarda curvas: van aparte (`bXX.pelo.npz`, en coordenadas del GLB). `externo.py` las lleva a las de la
  malla con la misma transformación (orientación y escala), las cuelga del hueso `head` y les pone el `pass_index`
  del jugador. Las máscaras y las cajas siguen saliendo solo de las mallas, así que el pelo no las cambia.

Una primera versión del corto peinaba todo desde la coronilla: delante caía sobre la frente y parecía un casco.

![pelo](img/personas_bedlam_pelo.jpg)

**Botas** (lo que costó). Los dedos de SMPL-X están muy separados:
- el suavizado no los borra;
- la envolvente convexa, proyectando a la cara más cercana, deja caer el fondo de los pliegues en la suela;
- proyectando por rayos salen garras;
- con el bilaplaciano, las paredes entre dedos se pliegan.

Lo que funciona: la zona de los dedos pasa a ser una membrana tensa sobre el resto del pie (armónica, que no se
pliega), abombada hacia delante hasta el largo que tenían los dedos, y después todo el pie crece 1 cm por las
normales nuevas. En `externo.py` se suavizan además los pesos del pie (afecta también a la IA), para que la bota se
doble entera.

Después, el mismo conducto que la IA (`externo.py`): esqueleto `game_engine`, pesos, color del equipo, dorsal y
movimiento CMU. El blanco pintado es lo que el *shader* de la equipación toma por tela.
- Al trotar: 47 aristas estiradas ×3 de 31.373, casi todas en las axilas y el cuello (`scripts/revisar_externo.py`).
- Las UV de las texturas BEDLAM (carpeta `smpl/`) coinciden con las del *add-on* de 2022: no hace falta el mapa UV
  de 2021.
- Arreglo en `externo.py`: la zona de la equipación deja subir los hombros hasta 7 cm por encima del cuello (antes,
  4 cm). El trapecio de SMPL-X queda alto y conservaba el blanco de la textura.

**Tiempos** (escena veo2, 1280×720, 4 vCPU):
- montaje: 78–86 s por secuencia, más unos 2 min la primera vez (orientación de cada modelo);
- render: 24–25,5 s por fotograma, frente a 17 s de la IA (las hebras suman 1–2 s; antes, 22,5–23 s). Mallas de 10.475 vértices y texturas de 2048 px por
  jugador.

**Qué le falta**:
- tela simulada: la ropa sigue al cuerpo, no cuelga ni se mueve sola;
- tacos y detalle en las botas;
- pelo largo: las hebras van rígidas con la cabeza (sin simulación), así que solo hay cortes cortos;
- pelo escaneado: BEDLAM2 publica peinados por hebras para SMPL-X (y zapatos), con registro en su web.

Uso:
```bash
python scripts/bedlam_cuerpos.py --n 24        # una vez: outputs/assets/bedlam/glb
python -m rucksim.blender.render_seq ... --estilo veo2 --personas bedlam
```

## 5. Lo que falta de las opciones bloqueadas

**MetaHuman**. Hace falta un PC con Unreal Engine 5.6 y una cuenta de Epic.
1. Crear los personajes en MetaHuman Creator.
2. Exportarlos a FBX con el esqueleto de UE.
3. Subirlos a R2.

Ese esqueleto tiene los mismos nombres que el `game_engine` que ya usamos.
