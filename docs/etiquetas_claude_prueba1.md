# prueba1: etiquetas puestas a mano por Claude frente a las reales (2026-12-23)

- **Vídeo:** `prueba1-80s` (real, 30 s, 300 fotogramas a 10 fps). Solo medida; no se entrena ni se ajusta nada.
- **Se mide:** las etiquetas que otra sesión de Claude puso mirando cada fotograma, sin detector
  (R2 `cvat/prueba1-80s/manual_sin_detector_2026-12-23/`, 30 pistas, 7.868 cajas, cuerpo entero con la parte tapada
  estimada). Según esa sesión, las cerró sin abrir las reales, `pred.mot.txt` ni `annotations.zip`.
- **Referencia:** `gt_final_mot.zip`, solo jugadores (30 pistas, 7.516 cajas; quitadas 263 cajas del árbitro).
  Un tercio de esas cajas salen copiadas de un detector de COCO.
- **Comparación:** v3, nuestro tracker automático, con la misma referencia.
- **Alineación:** con desfase 0 casan el 92 % de las cajas reales; con ±1 fotograma, el 84 %. No se ha movido nada.

| | HOTA@0,5 | DetA@0,5 | AssA@0,5 | HOTA 0,50–0,75 | HOTA@0,75 | IDF1 | cambios de id/jugador |
|---|---|---|---|---|---|---|---|
| etiquetas de Claude | **0,830** | 0,821 | 0,839 | 0,723 | 0,565 | 0,902 | 2,47 |
| v3 (automático) | 0,587 | 0,733 | 0,470 | 0,531 | 0,446 | 0,616 | 7,73 |

- IDSW de CLEAR (mantiene la pareja anterior): 15 en total para las de Claude, 183 para v3.
- **Dónde no coinciden las de Claude:** las cajas libres casan el 99,2 %; las marcadas como tapadas, el 70,8 %.
  De sus 926 cajas sin pareja, 887 son tapadas. 604 tienen una caja real al lado que no llega al 50 % de solape, 280
  caen sobre una real ya ocupada y 42 no tienen nada cerca. 4 caen sobre el árbitro.

![HOTA por umbral](etiquetas_claude_prueba1.png)

**Qué enseña:** dos etiquetados de un mismo clip coinciden 0,83 a solape 0,5, no 1,0: un sistema medido contra el GT de
prueba1 no tiene por qué poder llegar a 1. No es un techo exacto: una de las dos partes es un etiquetado por IA y la
otra tiene cajas de detector.

Repetir: `python -I tracking_lab/comparar_etiquetas.py DATOS outputs/comparacion_prueba1` (ver la cabecera del script;
los datos se bajan de R2 y no van a git).
