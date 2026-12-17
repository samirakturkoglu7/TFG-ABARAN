<!-- VERSION: EXP-P4b-bitacora-v1 -->
# EXP-P4b — Bitácora

**Experimento 4b: Poda semiestructurada 2:4 y aceleración por dispersión en la GPU Ampere de la Jetson Orin Nano**

- Identificador: EXP-P4b. Inicio: 2026-12-17. Se integra en la fase P4 (misma conversación, mismas herramientas y reglas).
- Etiquetas: [V] verificado (Jetson, CSV o documentación citada); [E] estimación; [I] inferencia.
- Decisiones: continúan la numeración global. EXP-P4 terminó en D105; EXP-P4b empieza en D106.
- Criterio de alcance (usuario, 2026-12-17): la opción más viable para un TFG.

## Objetivo

Cubrir la poda de la propuesta del TFG de la forma que tiene sentido en este hardware: dispersión 2:4, que los Tensor Cores de Ampere pueden acelerar con TensorRT. Medir si TensorRT la aprovecha en estos modelos, cuánta calidad se pierde y, solo si acelera, cuánta se recupera con fine-tuning. Todo en MAXN. Un resultado negativo bien explicado es válido.

## Conceptos (formato a-e, breve)

- **Poda no estructurada / estructurada / semiestructurada.** Quitar pesos sueltos / quitar filtros o canales enteros / quitar pesos con un patrón fijo (2:4) que el hardware sabe aprovechar.
- **Por qué podar pesos sueltos no acelera en una GPU.** Los ceros sueltos siguen ocupando su sitio en la matriz y la GPU los multiplica igual; solo ahorra si el kernel sabe saltárselos, y eso exige un patrón regular.
- **Patrón 2:4.** De cada 4 pesos consecutivos (en TensorRT, 4 canales de entrada consecutivos), 2 valen cero. El Tensor Core disperso guarda solo los 2 no nulos y un índice, y hace la mitad de multiplicaciones.
- **Criterio de magnitud.** En cada grupo de 4 se conservan los 2 de mayor valor absoluto.
- **Máscara fija y fine-tuning.** Se fija qué pesos son cero y se reentrena el resto, volviendo a poner a cero los podados después de cada paso del optimizador.
- **Qué capas son elegibles.** Convoluciones con canales de entrada múltiplos de 4. TensorRT solo aplica la dispersión a Convolution y MatrixMultiply en FP16 o INT8.
- **Cómo decide TensorRT.** Con el flag SPARSE_WEIGHTS, cronometra las tácticas dispersas y las densas, y usa la dispersa solo si es más rápida.
- **"Tener ceros" no es "ser más rápido".** El modelo podado tiene un 50 % de ceros en las capas elegibles, pero si TensorRT no elige el kernel disperso, el engine es igual de rápido que el denso.

## Paso 1 — Soporte y herramientas (documentación) [V]

- **La GPU de la Orin Nano soporta dispersión.** NVIDIA (blog técnico de la Jetson Orin Nano) indica que los Tensor Cores de tercera generación de Ampere añaden soporte de dispersión, y la ficha del Orin Nano Super da sus TOPS en "Sparse TOPS" (67).
- **TensorRT (documentación 10.x, "I/O Formats / Sparsity"):**
  - Flag: `config.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)`, con FP16 o INT8 activados.
  - Requisito de los pesos: con forma [K, C, R, S] y C % 4 == 0, cada grupo de 4 valores consecutivos en C tiene como mucho 2 no nulos.
  - Con log VERBOSE, TensorRT informa de qué capas son elegibles ("(Sparsity) Found N layer(s) eligible…") y en cuáles eligió el kernel disperso.
  - "A veces las tácticas con dispersión estructurada son más lentas que las normales, y TensorRT elige las normales."
  - `polygraphy inspect sparsity` comprueba el patrón en un ONNX (polygraphy 0.53.6 ya está instalado, Paso 2 de P4).
- **Herramienta para la máscara:** máscara propia en PyTorch (unas 10 líneas), sin compilar apex/ASP en la Jetson. Motivo: ASP hace lo mismo (máscara 2:4 por magnitud y reaplicarla tras cada paso) y compilar apex en la Jetson es costoso y toca el entorno.
- **Conv1d en TensorRT:** el parser convierte la Conv1d en una convolución 2D; los pesos ONNX (K, C, k) pasan a 4D con un eje espacial de tamaño 1. El agrupamiento de 4 se hace en C, que no cambia [I: se comprueba con el log del Paso 6/Etapa A].

## Paso 2 — Elegibilidad por capa (desde P3/modelos.py; regla C % 4 == 0 y solo Conv) [V, cálculo]

| modelo | capas | elegibles | MACs en capas elegibles |
|---|---|---|---|
| unet64 (teacher) | 23 | 18 | 93,8 % de 2035 M por señal |
| unet16 | 23 | 18 | 93,7 % de 127,3 M |
| unet4 | 23 | 18 | 93,3 % de 8,0 M |

- No elegibles: encoders.0 red.0 (2 canales de entrada, I y Q) y las 4 ConvTranspose (TensorRT no aplica dispersión a la deconvolución).
- Reparto del cálculo en el w16: bottleneck.red.3 y decoders.0.red.0 suman el 33 % de los MACs (C = 256, longitud 64-128); las capas de resolución completa (C = 16, longitud 1024), entre el 1 y el 2 % cada una.
- **PARADA 1 no aplica:** los students tienen 18 capas elegibles por el requisito de formato.
- [I] Que sean elegibles no significa que vayan a usar el kernel disperso: con 4-16 canales en las capas de resolución completa y batch 1, cuesta más organizar el kernel disperso que lo que ahorra (es el mismo mecanismo por el que P4 no tuvo ninguna capa INT8 en el w4). Lo decide TensorRT y se mide en la Etapa A.

## Decisiones de diseño (fijadas ANTES de ejecutar)

- **D106. Orden en dos etapas, con decisión intermedia.**
  - El plan original hacía el fine-tuning (3 semillas) antes de saber si TensorRT acelera. Se invierte: **Etapa A** (viabilidad): poda por magnitud sin reajustar, engines con y sin dispersión y sonda de coste. La velocidad de un kernel disperso no depende del valor de los pesos, solo del patrón, así que la Etapa A responde a "¿acelera?" sin reentrenar.
  - **Etapa B** (fine-tuning con máscara fija, 3 semillas, verificación, engines finales, calidad, sonda y figuras) solo para los modelos y precisiones con GO según D109.
  - Motivo: si TensorRT no acelera, el fine-tuning recuperaría la calidad de un modelo que no es más rápido, y no aportaría nada a P5. Ahorra 1-2 días [E] en el caso negativo.
- **D107. Modelos y máscara.**
  - unet64_no_s2 (teacher), unet16_resp_a0.3_s1 (el student con KD con efecto consistente en P3) y unet4_no_s3 (control barato del modelo más pequeño), con sus semillas representativas de P3.
  - Máscara 2:4 por magnitud en las 18 Conv1d elegibles, sobre los pesos de PyTorch antes de exportar. Al exportar, la BatchNorm se pliega multiplicando cada canal de salida por un factor, así que los ceros se conservan; se comprueba en el ONNX.
  - Patrón verificado al 100 % en PyTorch y en el ONNX (comprobación propia y `polygraphy inspect sparsity`).
- **D108. Engines de la Etapa A.**
  - Por modelo: fp16 e int8, cada uno sin el flag de dispersión (dos construcciones) y con SPARSE_WEIGHTS (una). Todos con el modelo podado: la única diferencia entre el par es el flag.
  - **Sin timing cache.** La caché oficial tiene los tiempos de las tácticas densas y podría hacer que el builder no cronometrara las dispersas. Como sin caché el builder tiene azar (Paso 7 de P4: hasta un 17 % con batch 1), el engine denso se construye dos veces y su diferencia mide ese azar.
  - INT8 implícito con entropía (el calibrador de R1) y el mismo conjunto de calibración de P4 (D82), con caché propia del modelo podado (engines/calib/<run>_p24_entropia.cache): las activaciones del modelo podado son otras.
  - Se registran en la sección **"p4b"** de engines/manifest.json, con los mismos campos que los de P4. No en "engines", para que evaluar_engines.py y P5 no los tomen como oficiales.
  - Log de dispersión de TensorRT y tácticas del inspector en P4b/resultados/capas_dispersas_<engine>.txt.
- **D109. Regla GO / NO-GO de la Etapa A.** Para cada (modelo, precisión): **GO** si (1) al menos una convolución usa táctica dispersa (log de TensorRT o inspector) y (2) el engine disperso mejora al denso (media de las 2 construcciones) en **al menos un 10 %** y en más del doble de la diferencia entre las 2 construcciones densas, en latencia p50 con batch 1 o en throughput con batch 32 (medir_inferencia, MAXN, stream propio D87).
  - Por qué 10 %: por debajo, la ganancia no justifica una variante más en la matriz de P5 ni los días de fine-tuning, y es del orden del azar del builder medido en P4.
  - Si ninguna combinación da GO, P4b se cierra como resultado negativo, explicado con los logs, sin fine-tuning.
- **Desviaciones declaradas respecto al enunciado de P4b:**
  - El fine-tuning y la PARADA 2 (duración) pasan a la Etapa B y solo se hacen con GO (D106).
  - modelos/calidad.csv solo recibe filas de las variantes dispersas que se recomienden para P5 (Etapa B). La calidad "en bruto" de la Etapa A va a P4b/resultados/P4b_calidad_bruto.csv.
  - El criterio de pérdida se da en mejora de SNR (como P4) y en PSNR (como pide la PARADA 3).

## Pendientes

- Etapa A en la Jetson (podar, engines, sonda) y decisión D109.
