<!-- VERSION: EXP-P4-bitacora-v2 -->
# EXP-P4 — Bitácora

**Experimento 4: Cuantización de los modelos de denoising con TensorRT y efecto de la precisión numérica sobre la calidad**

- Identificador: EXP-P4. Inicio: 2026-12-11.
- Etiquetas: [V] verificado en la Jetson o en un CSV/log; [E] estimación; [I] inferencia.
- Decisiones: continúan la numeración global. EXP-P3 terminó en D71 [V, P4_paso1_repo.txt]; EXP-P4 empieza en D72.

## Objetivo

Convertir los 7 modelos de P3 en engines de TensorRT en FP32, FP16 e INT8; medir cuánta calidad pierde cada precisión y en qué capas; y dejar los engines y su manifiesto listos para que P5 mida el coste por perfil. Todo en MAXN. Los números de coste de esta fase son sondas de cordura y no resultados.

## Paso 1a — Diagnóstico del entorno (2026-12-11 12:10, 25W con escritorio)

Ficheros: `P4/resultados/P4_paso1_{sistema,repo,entorno}.txt`, `P4_paso1_entorno.json`, `P4_paso1_pip_freeze.txt`. Resultado: 47 OK, 3 AVISO, 0 FALLO [V].

**Entorno [V]**
- L4T R36.4.7, kernel 5.15.148-tegra. Python 3.10.12 (/usr/bin/python3).
- numpy 1.26.4, torch 2.5.0a0+872d972e41.nv24.08 (CUDA 12.6, cuDNN 9.3.0), onnx 1.23.2, onnxruntime 1.23.2 (solo CPU), protobuf 7.37.0, matplotlib 3.5.1, pip 26.1.2 (en ~/.local).
- TensorRT 10.3.0.30 (dpkg; bindings en /usr/lib/python3.10/dist-packages). trtexec en /usr/src/tensorrt/bin (TensorRT v100300).
- polygraphy, onnx_graphsurgeon y modelopt: no instalados.
- GPU Orin, cc 8.7, 7620 MB visibles; num_DLA_cores = 0. TensorRT informa platform_has_tf32 / fast_fp16 / fast_int8 = True.
- Flags por defecto de torch: cudnn.allow_tf32 = True, matmul.allow_tf32 = False (coincide con D53).
- torch.backends.quantized.supported_engines = ['qnnpack', 'none']: el Paso 9 es viable.
- Disco: 72 GB libres.
- pip freeze de referencia, antes de cualquier instalación (A6): `P4_paso1_pip_freeze.txt`.

**Calibración implícita obsoleta [V]**
- La documentación de los bindings de TensorRT 10.3 marca IInt8Calibrator, IInt8EntropyCalibrator(2), IInt8MinMaxCalibrator e IInt8LegacyCalibrator como "[DEPRECATED] Deprecated in TensorRT 10.1. Superseded by explicit quantization".
- La API de cuantización explícita está disponible (INetworkDefinition.add_quantize / add_dequantize).
- Es la evidencia de partida para la PARADA 1 (Paso 2).

**Modelos [V]**
- Los 7 .onnx coinciden en SHA-256 con modelos_onnx.json (EXP-P3-paso8-v2), también el del teacher (65,2 MB, solo en la Jetson).
- Todos tienen opset 17, entrada "entrada" [batch, 2, 1024] y salida "salida" [batch, 2, 1024].
- Nodos ONNX en los 7 modelos: 19 Conv, 18 Relu, 4 MaxPool, 4 ConvTranspose, 4 Concat, 1 Sub. No hay ningún nodo BatchNormalization.
- Hay 46 inicializadores, compatibles con 23 capas con pesos y sesgo cada una (19 Conv + 4 ConvTranspose). [I] BatchNorm quedó plegada en el peso y el sesgo de cada Conv al exportar en eval(). Esto contesta a la pregunta de A3 de si BN aparece como nodo propio: no aparece.
- El parser de TensorRT acepta los 7 modelos sin errores: 374 capas antes de construir. 19 CONVOLUTION, 4 DECONVOLUTION, 4 POOLING, 18 ACTIVATION y 1 ELEMENTWISE; el resto (SHAPE, CAST, GATHER, SHUFFLE y CONSTANT, 54 de cada una salvo CONSTANT 81, y 31 CONCATENATION) son capas de manejo de formas. [I] Salen de la conversión de las operaciones 1D a 2D con batch dinámico y se espera que el builder las elimine o fusione; se comprobará en el Paso 5.

**Datos [V]**
- Los 15 .npy coinciden con hashes.txt.
- train 40000×2×1024, val y test 5000×2×1024 (float32), con sus ficheros _snr_db, _escala y _canal.
- train_snr_db.npy está presente, necesario para estratificar la calibración (A1).

**Repo y medida [V]**
- medir.py versión P2-4c-v1. La documentación de medir_inferencia exige que infer_fn ejecute en el stream actual de CUDA ("para TensorRT: torch.cuda.current_stream().cuda_stream"). El instrumento prevé TensorRT, pero P2 no lo validó con TensorRT (limitación de EXP-P2).
- Perfiles en P1/perfiles/set_profile.sh. Lanzador P2/scripts/p2_lanzar.sh (P2-4a-v1):
  - rechaza la ejecución si display-manager está activo;
  - pide la temperatura ambiente;
  - aplica el perfil con set_profile.sh y estabiliza 60 s;
  - comprueba el estado con `medir.py estado`.
- Modos en /etc/nvpmodel.conf (enlace a nvpmodel_p3767_0003_super.conf): 0 = 15W, 1 = 25W, 2 = MAXN_SUPER, 3 = 7W.
- .gitignore: *.engine, *.plan y datos/*.npy se ignoran. engines/manifest.json y engines/calib/*.cache no se ignoran, que es lo correcto (A12). **engines/timing_cache.bin NO se ignora**: se corrige con D73.

**Estado de la placa al empezar [V]**
- 25W (ID 1), sin jetson_clocks (gobernador schedutil, GPU de 306 a 918 MHz), ventilador en control dinámico (nvfancontrol, pwm1 = 52).
- Escritorio activo (default graphical.target). RAM usada 2,4 GB. Temperaturas de 42 a 45 °C.
- En la lectura por sysfs, tres zonas (soc1, soc2, tj) devolvieron "Resource temporarily unavailable"; tegrastats sí dio tj = 44,75 °C. [I] Fallo transitorio de lectura; se vuelve a comprobar en la parte 1b.

**Discrepancia con D70 [V]**
- Los .pth del teacher (unet64_no_s1/s2/s3.pth) y su .onnx solo existen dentro del repo local (modelos/, ignorados por git).
- La búsqueda en ~ (profundidad 6) no encontró la "copia fuera del repo" que menciona D70. Si el directorio del repo se borra o se vuelve a clonar, el teacher se pierde. Se corrige con D72.

## Paso 1b — Condiciones de medida en MAXN

Estado: preparado (P4_paso1b_maxn.txt).

## Reglas fijadas antes de ver resultados (A5)

Pendientes (Paso 2). No se construye ni se evalúa ningún engine hasta tener escrita esta sección.

## Decisiones

- **D72. Copia de seguridad del teacher fuera del repo.** Se copian los tres .pth y el .onnx del teacher a ~/ABARAN/respaldo_P3_teacher/, con un fichero de SHA-256. Motivo: D70 daba por hecha una copia externa que no existe [V]. Es una copia (no se mueve nada) y se deshace borrando la carpeta.
- **D73. La timing cache no se versiona.** Se añade la regla `timing_cache*` a engines/.gitignore. Motivo: depende de la GPU y de la versión de TensorRT (A12), y la comprobación con git check-ignore mostró que no estaba cubierta [V].

## Avisos metodológicos abiertos

- **Perfil de optimización 1/8/32.** TensorRT elige las tácticas para la forma "opt" (8). Si P5 mide batch 1 y 32 con ese engine, la latencia se mide con tácticas que no se eligieron para esos tamaños [I]. Se resuelve en el Paso 2.
- **medir_inferencia con TensorRT no está validado (P2).** Antes de la sonda del Paso 8, un control: el mismo engine medido con medir_inferencia y con un cronómetro independiente (trtexec o la sincronización explícita del stream) tienen que coincidir.
- **Sobrecorriente en modo texto.** En P3 el aviso "System throttled due to Over-current" se vio en el escritorio. En modo texto no hay ventana emergente. [I] Los contadores de hwmon "soctherm_oc" (hwmon2) registran esos eventos. En la parte 1b se toma su línea base; en cada construcción oficial se leerán antes y después.

## Pendientes

- Paso 1b: instalabilidad de polygraphy, onnx-graphsurgeon y nvidia-modelopt (simulación de pip, sin instalar), copia del teacher, MAXN con condiciones de medida, línea base de soctherm_oc.
- Paso 2: decisiones de construcción, reglas A5 y PARADA 1.
