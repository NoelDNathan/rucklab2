# Usar una GPU alquilada (vast.ai) con RuckSim

La sesión de Claude en la nube solo sale a Internet por HTTPS (puerto 443) a través de un proxy, así
que **no puede conectarse por SSH a una máquina de vast.ai**. Hay dos formas de usarla:

- **A. Tú lanzas dos scripts** por SSH: el render y el entrenamiento van solos y los resultados
  (pesos y métricas, unos MB) vuelven por git.
- **B. Claude Code dentro de la máquina de vast.ai**: una sesión de Claude que trabaja directamente
  allí, y que puedes seguir desde la app del móvil.

## 1. Alquilar la máquina

1. Cuenta en vast.ai y algo de crédito (10 $ sobran para una sesión).
2. En *Search*, filtra:
   - **GPU:** 1× RTX 4090 (o 3090 / A5000 / A6000);
   - **CPU:** ≥ 16 vCPU (el cálculo de etiquetas y la carga de datos usan CPU);
   - **RAM:** ≥ 32 GB; **disco:** ≥ 100 GB;
   - **CUDA** ≥ 12.4 y fiabilidad ≥ 99 %.
3. Plantilla: **PyTorch** (o Ubuntu 22.04 + CUDA), con acceso **SSH**.
4. Precio orientativo: 0,3–0,6 $/h para una 4090. El trabajo completo son 4–6 h.

## 2. Entrar y preparar

En tu ordenador, con el comando SSH que te da vast.ai (tipo `ssh -p PUERTO root@IP`):

```bash
tmux new -s rucksim
```

El repositorio es privado: necesitas acceso a GitHub en esa máquina. Lo más seguro es un *token*
de grano fino con permiso solo sobre `rucklab2` (lectura y escritura de contenido), que borras al
terminar. Nunca lo pegues en un chat.

```bash
git clone https://github.com/noeldnathan/rucklab2.git
```

```bash
cd rucklab2 && git checkout claude/adoring-davinci-p3w8ni
```

El repositorio usa formato SHA-256: hace falta git ≥ 2.29 (`git --version`).

```bash
bash scripts/gpu/setup.sh
```

Al final debe decir `CUDA True` y `Cycles GPU: OPTIX` (o `CUDA`).

## 3A. Lanzar el lote (opción A)

```bash
N=60 MODELO=yolo11m.pt EPOCAS=60 IMGSZ=1280 bash scripts/gpu/run_lote.sh
```

Qué hace:
1. Renderiza el clip de validación del informe (`partido_s0`, frames 840–1440) a 1920×1080.
2. Renderiza **60 secuencias variadas** (7.200 frames a 1920×1080) con etiquetas exactas.
3. Entrena **YOLO11m a 1280 px, 60 épocas, sin congelar**, con efectos de móvil.
4. Deja los pesos y las métricas en `resultados_gpu/`.

Puedes cerrar el SSH: `Ctrl-b d` deja el trabajo corriendo en tmux, y `tmux attach -t rucksim`
vuelve a él. Si se corta, relanza el mismo comando: continúa donde iba.

Para traerme los resultados:

```bash
git add -f resultados_gpu && git commit -m "Resultados del lote en GPU" && git push
```

## 3B. Claude Code en la máquina (opción B)

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

```bash
cd ~/rucklab2 && claude
```

Inicia sesión con tu cuenta y pídele: *"Lee docs/gpu_vastai.md y docs/informe_2.md y ejecuta el
lote en GPU"*. Si quieres seguirlo desde la app del móvil, usa `/remote-control` dentro de esa sesión.

## 3C. Claude se conecta solo (sin SSH)

La sesión de Claude no puede abrir SSH, pero sí HTTPS. Con `scripts/gpu/vast.py` y
`scripts/gpu/agente.py`:

1. **API de vast.ai:** Claude busca ofertas, crea la instancia, mira su estado y la destruye. La
   clave de la API la guardas tú en un **formulario seguro** de la sesión (no en el chat). El proxy
   de la sesión la añade solo a las peticiones a `console.vast.ai`, y Claude nunca ve su valor.
2. **Túnel HTTPS:** al arrancar, la instancia lanza un agente pequeño detrás de un túnel de
   Cloudflare (`https://….trycloudflare.com`, sin cuenta). Cada petición necesita un token aleatorio
   de 43 caracteres que Claude genera al crear la instancia.
3. **Por ese túnel** Claude sube el código, ejecuta comandos (preparar, renderizar, entrenar), sigue
   la salida en directo y baja los resultados. **No hace falta ningún token de GitHub** en la
   máquina alquilada.

Lo que haces tú, una sola vez:

1. Cuenta en vast.ai con crédito (10–20 $).
2. En la consola, sección de claves de la cuenta (*API Keys*), crea una clave. Si te deja limitar
   permisos, basta con instancias (crear, ver, destruir) y lectura de la facturación.
3. Dile a Claude que ya la tienes: te saldrá el formulario para guardarla.

A partir de ahí Claude te propone la máquina (precio por hora y horas estimadas) y **solo la alquila
si dices que sí**. Al terminar baja los resultados y la destruye. Para cortar el acceso en cualquier
momento, borra la clave en vast.ai.

## 4. Lo medido en la primera tanda (2026-12-01)

RTX 4090 en Finlandia (32 vCPU, 0,42 $/h con 120 GB de disco) frente a la CPU de la sesión de Claude
(4 vCPU), con las mismas órdenes y los mismos datos:

| Trabajo | CPU (4 vCPU) | RTX 4090 | Aceleración |
|---|---|---|---|
| Render 960×540, 16 muestras, 1 proceso | 7,8 s/frame | 1,1 s/frame | ×7 |
| Render 1920×1080, 32 muestras, 1 proceso | 43 s/frame | 1,7 s/frame | ×25 |
| Render 1920×1080, 32 muestras, 5 procesos en paralelo | 43 s/frame | 0,5 s/frame | **×86** |
| Imágenes del lector de dorsales (960×540) | 25 s/imagen | 1,8 s/imagen | ×14 |
| Entrenar YOLO11s (960 px, lote 8, 10 capas congeladas) | 5 s/iteración | 0,034 s/iteración | **×145** |
| Detectar con YOLO11n (960 px, frame a frame) | 85 ms/frame | 14 ms/frame | ×6 |
| Preparar la máquina (`setup.sh`) | — | 1 min 52 s | — |
| Bajar resultados por el túnel | — | 22 MB/s | — |

Lecciones:
- **El *denoise* de Cycles va por defecto en CPU** aunque el render sea en GPU. Con él en CPU, la GPU
  estaba al 6 % y la CPU al 97 %. Pasarlo a GPU (`denoising_use_gpu`, ya en `build.py`) dio ×2,5 por
  proceso.
- **Un solo proceso de render no llena la GPU** (actualizar la escena, guardar el EXR y calcular las
  etiquetas van por CPU). Con 5 procesos en paralelo la GPU llega al 97 %: `run_lote.sh` lo hace con
  `P`.
- El lote completo a 1080p (48 secuencias más la validación, 6.360 frames) tardó ~1 h 45 min. En la
  CPU de la sesión habrían sido ~76 h.

**Coste real de la tanda:** unas 3 h 55 min de máquina, **1,60 $** (crédito de 15,00 $ a 13,40 $).
Hizo:
- el render 1080p;
- YOLO11m a 1280 px, 60 épocas en 1 h 50 min (en CPU serían semanas);
- la comparación de detectores;
- 6 clips de 10 s a 30 fps para la calibración.

Todo eso en la CPU de la sesión habría sido más de 100 h de cálculo.

## 5. Al terminar

- **Destruye la instancia** en vast.ai: mientras existe se cobra, aunque esté parada (al menos el disco).
- Borra el token de GitHub que creaste para ella.
- Las máquinas de vast.ai son de terceros: no subas a ellas vídeos que no quieras compartir. Para
  tus partidos, mejor una GPU propia o un proveedor con centros de datos (RunPod *secure cloud*,
  Lambda…).
