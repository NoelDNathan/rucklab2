# Tanda 2: personas MPFB, re-ID entre compañeros y cruces

Fecha: 2026-12-02. GPU: RTX 4090 (Finlandia, 0,42 $/h), unas 4 h 25 min, **1,54 $** (crédito 13,40 → 11,86 $).
Scripts: `scripts/gpu/run_tanda2.sh` (render) y `scripts/gpu/run_entreno2.sh` (entrenamiento).
Evaluación: `python -m tracking_lab.eval_mpfb` → `docs/tracking/mpfb_clips.json`.

## Qué se hizo

| Parte | Detalle |
|---|---|
| Render (2 h 11 min, 6 procesos) | 6 clips de 20 s a 30 fps y 1080p con agrupamientos (partido ×2, rucks, melé, touche/maul, patadas); 48 secuencias de 60 s a 2 fps (5.760 frames); 400 imágenes de dorsales. Todo con personas MPFB y **articulaciones 2D** (`keypoints.npz`). |
| Aceleración | MPFB a 960×540, un proceso: 2,1 s/frame en GPU frente a 9,0 s en la CPU de la sesión (×4,3). |
| Detector | YOLO11m a 1280 px, 40 épocas con el lote MPFB. En el clip de validación: precisión **0,96**; recall por visibilidad 0,33 / 0,76 / 0,95 / 0,98. El detector de maniquíes, en estos cuerpos: precisión 0,65. |
| re-ID | Solo triplete entre compañeros, margen blando, lr 3e-4, 30×200 lotes (≈3 min de GPU). **Rank-1 entre compañeros 0,84** (mAP 0,91) en el clip de validación. Referencias: histogramas 0,53; red sin afinar 0,27; re-ID de maniquíes 0,33. |
| Lector de dorsales MPFB | Entrenado en la CPU de la sesión (12 épocas, unos 40 min): acierto en dorsales legibles 0,44; con confianza ≥ 0,9 lee el 10 % y acierta el 85 %. En los clips lee el 2–8 % de las detecciones y **no cambia el tracking** (HOTA 0,664 → 0,664). Hacen falta muchas más imágenes que 400. |

**Lecciones del re-ID**
- Con la pérdida de clasificación por identidad (1.440 identidades), el modelo se estropea: rank-1 0,08.
- Con triplete y margen duro, el ranking es bueno (0,81), pero los embeddings colapsan: todas las
  similitudes ≈ 1,000 y el tracker no las puede usar.
- El margen blando lo evita en parte: mismo jugador 0,97, compañero 0,79.
- **Centrar** los embeddings (restar la media del clip, sin etiquetas) abre el reparto: mismo jugador
  ≈ 0,76, compañero ≈ 0,0.

## Tracking en los 6 clips (media; cámara simulada, detector MPFB)

Los 6 clips son secuencias que el re-ID no vio al entrenar: semillas 0 y 500–504, frente a 2000+ del lote.

| Variante | HOTA | AssA | Ids/jugador | Cruces bien | Intercambios |
|---|---|---|---|---|---|
| Base nueva (no emparejar + CMC + unión + dorsal) | 0,664 | 0,545 | 1,06 | 47 % | 10 % |
| + histogramas de color (peso 8) | 0,664 | 0,543 | 1,11 | 46 % | 10 % |
| + re-ID MPFB (peso 4) | 0,680 | 0,570 | 1,11 | 49 % | 9 % |
| + re-ID MPFB (peso 12) | 0,700 | 0,600 | 1,11 | 55 % | 7 % |
| + re-ID MPFB (peso 20) | 0,725 | 0,639 | 1,09 | 59 % | 6 % |
| + re-ID MPFB centrado (peso 4) | 0,739 | 0,660 | 1,15 | 62 % | 5 % |
| + re-ID MPFB centrado (peso 8) | 0,761 | 0,699 | 1,15 | 65 % | 4 % |
| **+ re-ID MPFB centrado (peso 12)** | **0,777** | **0,727** | 1,18 | **69 %** | **3 %** |
| Cajas perfectas (referencia: asociación sin errores de detección) | 0,935 | 0,884 | 1,03 | 91 % | 1 % |

Por clip, con el re-ID centrado y peso 12: melé 0,668 → 0,856; rucks 0,681 → 0,817; patadas 0,649 → 0,783;
partido_s0 0,612 → 0,747; partido_s503 0,690 → 0,747; touche/maul 0,684 → 0,711.

## Lectura

1. **El re-ID entre compañeros con personas realistas funciona.**
   - HOTA +0,11 (0,664 → 0,777), AssA +0,18.
   - Los cruces bien resueltos pasan del 47 % al 69 %.
   - Los intercambios bajan del 10 % al 3 %.
   - Concuerda con los oráculos: un rank-1 de 0,84 queda entre σ 2 y σ 3.
2. **Peso alto y centrado:** las dos cosas cuentan, como predijeron los oráculos.
3. **Los histogramas de color ya no aportan** cuando hay un re-ID.
4. **Lo que más se resiste es la touche/maul** (55 % de cruces bien): grupos compactos y largos.
5. **Queda un hueco grande hasta las cajas perfectas** (0,777 frente a 0,935). Ahora el límite es tanto el
   detector (jugadores muy tapados: recall 0,33) como la asociación.
6. **Cautela:** se entrena y se prueba con el mismo generador de personas. En vídeo real el re-ID rendirá
   menos; hará falta comprobarlo con vídeo real etiquetado.

## Siguiente

- Lector de dorsales con personas MPFB (en GPU).
- Probar pesos > 12 y la decisión aplazada en cruces (comparar solo recortes limpios tras separarse).
- Llevar el re-ID al banco del laboratorio no es posible (no hay imágenes); validar en más clips 30 fps.
