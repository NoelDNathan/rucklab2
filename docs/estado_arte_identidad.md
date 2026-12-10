# Estado del arte: identidad en contactos, dos cámaras e identidad probabilística

Investigación del 2026-12-10. Objetivo: mejorar al máximo la identidad de los jugadores en Hospitalet (sus etiquetas
servirán para entrenar modelos). Para cada línea: qué hay publicado, qué hemos probado ya y qué se podría probar.

## 1. Identidad probabilística: ¿tiene sentido?

Sí. Es un problema clásico con nombre propio, **identity management**: separar *dónde* está cada objetivo (el filtro
de posición) de *quién* es (una distribución sobre identidades).

- **Matriz de creencias doblemente estocástica** (Shin, Guibas y Zhao). `P[pista, jugador]` es la probabilidad de
  que esa pista sea ese jugador. Filas y columnas suman 1.
  - **Predicción:** cuando dos pistas se juntan, sus filas se mezclan y la incertidumbre crece.
  - **Corrección:** una observación de identidad (dorsal, color, la otra cámara) la reduce. Se renormaliza con
    Sinkhorn.
  - Es el análogo exacto del filtro de Kalman para la identidad.
- **Identity Management Kalman Filter** (Schumitsch, Thrun, Guibas y Olukotun, RSS 2006). Guarda la media y la
  covarianza de las posiciones, más una matriz de información de las asociaciones. Coste cuadrático.
- **Distribuciones sobre permutaciones con Fourier** (Huang, Guestrin y Guibas, JMLR 2009). Representación compacta
  de la incertidumbre de «quién es quién» entre n objetivos, cuyas combinaciones crecen como n!.
- **Conjuntos aleatorios etiquetados** (GLMB / LMB, Vo y Vo). Filtro bayesiano con etiquetas.
  - MV-GLMB-OC: varias cámaras en 3D con oclusiones.
  - MS-GLMB: varios sensores.
- **Asociación probabilística en MOT reciente:**
  - PKF (2024–25): Kalman con probabilidades de asociación calculadas como permanentes.
  - Inferencia marginal: probabilidad de cada emparejamiento sumando todas las asociaciones.
  - UTrack y UncertaintyTrack: incertidumbre de las detecciones.
- **En deportes, a nivel de tramo:**
  - Lu, Ting, Little y Murphy (PAMI 2013) identifican jugadores con un CRF sobre tramos, con poca supervisión.
  - En hockey, la plantilla sola da un 86 % de acierto.
  - En baloncesto se usa como restricción que hay 10 en pista.

**Por qué nos vendría bien** (en diferido, con todo el vídeo):

1. Las pruebas de identidad son débiles y dispersas: dorsal legible en el 16 % de los recortes, con precisión 0,71 a
   confianza 0,9, y equipo por color al 92 %. Las reglas duras (≥ 3 lecturas, 70 % de acuerdo) tiran casi todo.
   Sumarlas con su probabilidad aprovecha cada lectura.
2. Da una **fiabilidad por etiqueta**:
   - para revisar en CVAT solo lo dudoso;
   - para **entrenar solo con identidades seguras**.
3. Recibe de forma natural la segunda cámara: una correspondencia A↔B con su incertidumbre de calibración es una
   prueba más.
4. Como es en diferido, se puede **suavizar hacia delante y hacia atrás**: una lectura posterior al contacto también
   informa antes.

**Límite:** no crea información dentro del contacto. La propaga desde fuera. Rinde según la densidad de pruebas y la
calidad de la mezcla en los contactos.

## 2. Asociación global en diferido (deportes)

- **GTA** (Sun et al., ACCVW 2024; código `sjc042/gta-link`). Parte las pistas con varias identidades y une las de la
  misma, por apariencia. Funciona encima de cualquier tracker.
  - SportsMOT: HOTA 81,0.
  - SoccerNet: de 79,4 a 83,1.
  - Lo usa el ganador de SoccerTrack 2025 (fuente secundaria).
  - *Nosotros ya probamos cortar y unir*: no superó a v3, porque el re-ID no sabe quién es quién al salir del
    contacto (`docs/real_prueba1.md`).
- **SUSHI** (CVPR 2023) y **SportsSUSHI** (Koshkina y Elder, WACVW 2025; `mkoshkina/sports-SUSHI`). Jerarquía de grafos
  con redes de grafos que une tramos a escalas crecientes.
  - SportsSUSHI añade dorsal, equipo y **coordenadas en el campo**. Según los autores, mejoran mucho la asociación.
  - Hay que entrenarlo: lo podríamos hacer con la simulación.
- **Máscaras propagadas en los contactos:**
  - **McByte** (2025, sin entrenar): SAM2 como pista de asociación, útil en oclusiones fuertes.
  - McByte++ (2026): memoria de identidad a largo plazo.
  - SAMIDARE y SAM-Deep-EIoU (2026): SAM2 solo cuando hay duda, con control de la deriva de la máscara hacia el vecino.
  - Es lo único de la lista que actúa *dentro* del contacto. Cuesta GPU.

## 3. Dorsales

- Receta habitual en SoccerNet 2024–25:
  1. filtro de legibilidad;
  2. recorte del torso guiado por pose (ViTPose);
  3. lectura con PARSeq;
  4. **voto por tramo**.
- Lector de una etapa con incertidumbre (CVPRW 2025): dígitos por separado e incertidumbre de Dirichlet. 85,6 % de
  acierto por tramo en SoccerNet.
- En 2025 entraron los modelos de visión y lenguaje (Qwen2-VL, LLaMA-Vision), incluso con una función de «zoom».
- Todos coinciden: es el componente más débil (lejos, tapado, movido).
- Para nosotros:
  - lectura por tramo con incertidumbre, en vez de por recorte con umbral;
  - un modelo de visión y lenguaje como lector o juez (ya usamos subagentes para etiquetar);
  - modelar la **contaminación** (el torso tapado lee la espalda del vecino).

## 4. Calibración de las cámaras

- **PnLCalib** (CVIU 2026; antes No Bells Just Whistles, 2024). Puntos y líneas del modelo 3D del campo, con
  refinamiento no lineal. El mejor en SoccerNet. Sufre con pocas marcas visibles («Can Geometry Save Central Views?»,
  CVPRW 2025).
- **BroadTrack** (WACV 2025; `evs-broadcast/BroadTrack`). Seguimiento temporal de una cámara de retransmisión con
  **modelo de cámara y trípode**, y estrategia de reinicio. Divide por dos el error de reproyección.
  - Es justo el caso de A: posición fija, solo gira y hace zoom.
- **Calibrar con las personas** (para B, que se mueve):
  - Takahashi et al. (CVPRW 2018), «Human pose as calibration pattern».
  - **CasCalib** (FG 2024): sincronía, intrínsecos y extrínsecos con personas, en cámaras dispersas.
  - Calibración espacio-temporal con gente moviéndose (2025): asocia personas que se parecen (uniformes).
  - Calibración en línea solo con puntos clave del cuerpo (Pätzold et al.).
  - **Idea nueva para nosotros:** usar los 17 puntos del cuerpo y no solo los pies. La altura de la persona da la
    distancia, justo lo que le falta a B a ras de suelo.
- En el campo de Hospitalet las líneas apenas se ven. Palos, banderines y focos son las referencias fijas más seguras.
  Un detector de puntos del campo se puede entrenar con la simulación, porque ahí la cámara es exacta.

## 5. Varias cámaras

- **MvMHAT / Self-MVA** (2024): asociación entre vistas sin calibración y con cámaras que se mueven; autosupervisado.
- **DIVOTrack + CrossMOT** (IJCV 2024): 3 cámaras móviles, embeddings dentro de cada vista y entre vistas.
- **MV-GLMB-OC:** filtro bayesiano en 3D con oclusiones (etiquetas probabilísticas).
- **Hand Held MOT in American Football** (MMSports 2025): dos cámaras de mano, vista amplia y cerrada, en un deporte
  de choques. Es el caso más parecido al nuestro, pero solo es un conjunto de datos.
- No hay nada específico reciente de rugby. R7 (2022) son 3 clips de rugby a 7 con rucks y melés, con licencia no
  comercial.

## 6. Qué haría, en orden

1. **Capa de identidad probabilística en diferido** (CPU):
   - tramos entre contactos;
   - mezcla en cada grupo (quien entra sale);
   - pruebas: dorsal con su matriz de confusión, color, re-ID y la otra cámara;
   - exclusividad (un jugador no está en dos tramos a la vez) y plantilla (cada número una vez por equipo);
   - suavizado hacia delante y hacia atrás.

   Se valida en la simulación (identidad y legibilidad conocidas). Así se ve también **cuánto vale cada prueba**,
   incluida una correspondencia A↔B perfecta, antes de calibrar.
2. **Mejores pruebas de dorsal:** lectura por tramo con incertidumbre, recorte guiado por pose y, si hace falta, un
   modelo de visión y lenguaje.
3. **Dos cámaras con calibración seguida en el tiempo:**
   - A: modelo de trípode (como BroadTrack) con referencias fijas;
   - B: Kalman con puntos del cuerpo y anclas cada cierto tiempo;
   - salida: probabilidades de correspondencia que entran en el paso 1.
4. **Opcional, con GPU:** máscaras propagadas en los contactos (como McByte) para que los tramos salgan más limpios.

## Fuentes

- [SoccerNet 2025 Challenges Results](https://arxiv.org/pdf/2508.19182) ·
  [SoccerNet 2024 Challenges Results](https://arxiv.org/pdf/2409.10587) ·
  [SoccerNet 2026 Challenges Results](https://arxiv.org/pdf/2607.07320) ·
  [From Broadcast to Minimap](https://arxiv.org/pdf/2504.06357) ·
  [SoccerNet Game State Reconstruction](https://arxiv.org/pdf/2404.11335)
- [IMKF (RSS 2006)](https://roboticsproceedings.org/rss02/p29.html) ·
  [Fourier theoretic inference over permutations (JMLR)](https://jmlr2020.csail.mit.edu/papers/volume10/huang09a/huang09a.pdf) ·
  [Efficient inference for distributions on permutations (NIPS 2007)](https://proceedings.nips.cc/paper_files/paper/2007/file/d9896106ca98d3d05b8cbdf4fd8b13a1-Paper.pdf)
- [MV-GLMB-OC](https://arxiv.org/pdf/2001.04118v3) · [MS-GLMB](https://arxiv.org/pdf/1702.08849) ·
  [PKF](https://arxiv.org/html/2411.06378v2) · [UTrack](https://arxiv.org/pdf/2408.17098)
- [Learning to track and identify players (PAMI)](https://www.cs.ubc.ca/~murphyk/Papers/weilwun-pami12.pdf) ·
  [TrackID3x3](https://arxiv.org/pdf/2503.18282)
- [GTA](https://arxiv.org/pdf/2411.08216) · [gta-link](https://github.com/sjc042/gta-link) ·
  [SUSHI](https://arxiv.org/pdf/2212.03038) · [SportsSUSHI](https://arxiv.org/html/2502.21242v1) ·
  [McByte](https://arxiv.org/pdf/2506.01373) · [McByte++](https://arxiv.org/pdf/2608.15688) ·
  [SAMIDARE](https://arxiv.org/abs/2604.22162) · [Selective Mask Propagation](https://arxiv.org/pdf/2606.13033)
- [Single-Stage Uncertainty-Aware Jersey Number Recognition](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Grad_Single-Stage_Uncertainty-Aware_Jersey_Number_Recognition_in_Soccer_CVPRW_2025_paper.pdf)
- [PnLCalib](https://arxiv.org/pdf/2404.08401) ·
  [Can Geometry Save Central Views?](https://arxiv.org/pdf/2504.20052) ·
  [BroadTrack](https://arxiv.org/pdf/2412.01721)
- [Human Pose as Calibration Pattern](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w34/Takahashi_Human_Pose_As_CVPR_2018_paper.pdf) ·
  [CasCalib](https://arxiv.org/html/2405.06845v1) ·
  [Spatiotemporal calibration from moving people](https://arxiv.org/pdf/2502.12546v3) ·
  [Online marker-free calibration](https://arxiv.org/pdf/2209.07393)
- [Self-MVA](https://arxiv.org/pdf/2401.17617) · [DIVOTrack](https://arxiv.org/pdf/2302.07676) ·
  [Hand Held MOT in American Football](https://arxiv.org/html/2511.09455v1) ·
  [Rugby sevens dataset](https://arxiv.org/pdf/2204.04049)
