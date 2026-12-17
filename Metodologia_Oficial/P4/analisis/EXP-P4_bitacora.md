<!-- VERSION: EXP-P4-bitacora-v18 -->
# EXP-P4 — Bitácora

**Experimento 4: Cuantización de los modelos de denoising con TensorRT y efecto de la precisión numérica sobre la calidad**

- Identificador: EXP-P4. Inicio: 2026-12-11.
- Etiquetas: [V] verificado en la Jetson o en un CSV/log; [E] estimación; [I] inferencia.
- Decisiones: continúan la numeración global. EXP-P3 terminó en D71 [V]; EXP-P4 empieza en D72.

## Objetivo

Convertir los 7 modelos de P3 en engines de TensorRT en FP32, FP16 e INT8; medir cuánta calidad pierde cada precisión y en qué capas; y dejar los engines y su manifiesto listos para que P5 mida el coste por perfil. Todo en MAXN. Los números de coste de esta fase son sondas de cordura y no resultados.

---

## Paso 1a — Diagnóstico del entorno (2026-12-11 12:10, 25W con escritorio)

Ficheros: `P4/resultados/P4_paso1_{sistema,repo,entorno}.txt`, `P4_paso1_entorno.json`, `P4_paso1_pip_freeze.txt`. Resultado: 47 OK, 3 AVISO, 0 FALLO [V].

**Entorno [V]**
- L4T R36.4.7, kernel 5.15.148-tegra. Python 3.10.12.
- numpy 1.26.4, torch 2.5.0a0+872d972e41.nv24.08 (CUDA 12.6, cuDNN 9.3.0), onnx 1.23.2, onnxruntime 1.23.2 (CPU), protobuf 7.37.0, matplotlib 3.5.1, pip 26.1.2.
- TensorRT 10.3.0.30 (bindings del sistema); trtexec en /usr/src/tensorrt/bin.
- GPU Orin, cc 8.7, 7620 MB; 0 DLA. TensorRT: tf32, fast_fp16 y fast_int8 disponibles.
- Valores por defecto de torch: cudnn.allow_tf32 = True, matmul.allow_tf32 = False.
- qnnpack disponible (Paso 9).
- La documentación de los bindings marca como "[DEPRECATED] Deprecated in TensorRT 10.1. Superseded by explicit quantization" todos los calibradores (IInt8Calibrator y derivados). add_quantize y add_dequantize están disponibles.

**Modelos y datos [V]**
- Los 7 .onnx coinciden en SHA-256 con modelos_onnx.json.
- Todos: opset 17, entrada y salida [batch, 2, 1024]. Nodos: 19 Conv, 18 Relu, 4 MaxPool, 4 ConvTranspose, 4 Concat, 1 Sub. **Ningún nodo BatchNormalization.**
- 46 inicializadores = 23 capas con peso y sesgo. [I] BatchNorm quedó plegada en cada Conv al exportar.
- El parser de TensorRT acepta los 7 modelos: 374 capas antes de construir, la mayoría de manejo de formas (SHAPE, GATHER, SHUFFLE...). [I] Salen de la conversión 1D a 2D con batch dinámico; se comprueba en el Paso 5.
- Los 15 .npy coinciden con hashes.txt; train_snr_db.npy está presente.

**Repo [V]**
- medir.py P2-4c-v1. medir_inferencia exige ejecutar en el stream actual de CUDA, "para TensorRT: torch.cuda.current_stream().cuda_stream".
- Lanzador P2-4a-v1 y set_profile.sh disponibles.
- Modos nvpmodel: 0 = 15W, 1 = 25W, 2 = MAXN_SUPER, 3 = 7W.
- .gitignore: engines/*.engine, *.plan y datos/*.npy se ignoran. manifest.json y calib/*.cache se versionan. timing_cache no se ignoraba (corregido con D73).

**Discrepancia con D70 [V]:** no había copia del teacher fuera del repo (corregido con D72).

## Paso 1b — Copia del teacher, instalabilidad y condiciones en MAXN (2026-12-15)

Ficheros: `P4_paso1b_previo.txt`, `P4_paso1b_condiciones.txt`.

- **D72 hecha [V]:** ~/ABARAN/respaldo_P3_teacher/ (262 MB) con los 3 .pth y el .onnx del teacher; sha256sum -c da 4 de 4 OK.
- **Instalabilidad (pip --dry-run, sin instalar; pip freeze sin cambios) [V]:**
  - polygraphy 0.53.6: solo se instalaría él mismo.
  - onnx-graphsurgeon 0.6.1: solo él mismo; usa los ml-dtypes, numpy, onnx y protobuf ya instalados.
  - nvidia-modelopt[onnx] 0.48.1: instalaría torch 2.14.1 (requiere torch >= 2.8), la pila CUDA 13 (cuda-toolkit 13.0.3, cudnn-cu13, nccl-cu13, triton...), onnx 1.21.0 y onnxruntime 1.22.1 (bajadas de versión), entre otros. **No es instalable sin romper el entorno.** Las versiones anteriores no se probaron [I].
- **Condiciones en MAXN (lanzador P2-4a-v1, 11:28) [V]:**
  - MAXN_SUPER (ID 2); CPU 6 × 1728 MHz; GPU 1020 MHz; EMC 3199 MHz; 4 TPC.
  - Ventilador pwm1 = 255, nvfancontrol inactivo, zona tj desactivada.
  - multi-user.target, display-manager inactivo.
  - `medir.py estado`: 29 de 29 OK, sin condiciones inválidas, temperatura máxima 41,7 °C.
  - Temperatura ambiente 23,5 °C [E: estimación del usuario].
  - Línea base de sobrecorriente: soctherm_oc oc1/oc2/oc3_event_cnt = 0 y throt_en = 1.
  - Zonas cv0 a cv2 no legibles. [I] Los aceleradores de visión están apagados; no afecta, porque medir.py lee la temperatura máxima de las zonas legibles.
  - VDD_IN instantáneo de 7,50 W unos 3 min después de aplicar el perfil. No es una medida; la referencia sigue siendo 7,341 W.

---

## Paso 2 — Decisiones de construcción (2026-12-15)

### PARADA 1 resuelta

- **D74. Método de cuantización: opción D** (decisión del usuario en la PARADA 1, 2026-12-15).
  - **Principal:** cuantización implícita de TensorRT con dos calibradores, entropía (IInt8EntropyCalibrator2) y min-max (IInt8MinMaxCalibrator), para los 7 modelos.
  - **Contraste:** cuantización explícita con nodos Q/DQ insertados por un script propio (onnx-graphsurgeon), con escalas calculadas en numpy sobre las activaciones de calibración (min-max, percentil 99,99 y entropía/KL). Solo para los 2 modelos más informativos: unet16_resp_a0.3_s1 y unet4_no_s3.
  - **Motivos:**
    - La implícita está obsoleta desde TensorRT 10.1, pero funciona en 10.3, la versión congelada de la campaña.
    - Model Optimizer no es instalable sin riesgo [V].
    - El contraste explícito permite comprobar si la pérdida medida depende del método.
    - El contraste deja hecha la herramienta de mitigación para la PARADA 2 (quitar los Q/DQ de las capas sensibles).
  - **Coste:** unos 2 pasos más que la opción A [E].

### Herramientas y configuración del builder

- **D75. Herramienta principal: API de Python de TensorRT.**
  - Permite controlar los flags y registrar el manifiesto sin interpretar texto de salida.
  - **trtexec solo como contraste:** se construye un engine FP32 con trtexec y se compara su salida con la del engine de la API. trtexec también sirve de cronómetro independiente para validar medir_inferencia con TensorRT (Paso 8).
- **D76. Un único optimization profile: batch mínimo 1, óptimo 8, máximo 32** (el que pide el enunciado).
  - La calidad no depende del perfil.
  - Para el coste, TensorRT elige las tácticas pensando en el batch 8 [I]. Control en el Paso 8: para un student, engine con perfil 1/8/32 frente a engines con batch fijo de 1 y de 32, midiendo la latencia en batch 1 y 32. Si la diferencia es apreciable, P5 decide si usa engines por batch.
- **D77. Límite del pool WORKSPACE: 1 GiB.**
  - La memoria es unificada (8 GB compartidos con la CPU), y P5 limitará memoria con cgroups.
  - [E] 1 GiB sobra para estos modelos: las activaciones del teacher en batch 32 son del orden de decenas de MB.
  - Si alguna táctica necesitara más, TensorRT la descarta. Queda registrado en el manifiesto.
- **D78. Timing cache: un único fichero persistente**, engines/timing_cache_trt10.3.0.bin.
  - Es local y no se versiona (D73); su SHA-256 se anota en el manifiesto.
  - Con la caché, reconstruir un engine reutiliza los mismos tiempos y, por tanto, las mismas tácticas: la reconstrucción es reproducible.
  - Si en una construcción sube un contador de soctherm_oc o aparece throttling, se borran la caché y los engines construidos desde ese momento y se repite (A7).
- **D79. Determinismo.**
  - TensorRT no tiene semilla: elige las tácticas cronometrando. Dos construcciones sin caché pueden dar engines distintos (en bytes y en tácticas) [I].
  - Control en el Paso 3: el engine FP32 del unet16_resp se construye dos veces y se comparan el SHA-256 del engine y la diferencia máxima de salida.
- **D80. Variantes de precisión y flags.**

  | precisión | flags de TensorRT | qué mide |
  |---|---|---|
  | fp32 | ninguno, TF32 desactivado | FP32 estricto: referencia numérica (A4) |
  | tf32 | TF32 activado (valor por defecto de TensorRT) | lo que se compara en P5 con PyTorch "FP32 (TF32 permitido)" |
  | fp16 | FP16, TF32 desactivado | error de FP16 solo (las capas que no van en FP16 caen a FP32 estricto) |
  | int8 | INT8 + FP16, TF32 desactivado | despliegue realista: las capas que no van en INT8 caen a FP16, no a FP32 |

  - La pérdida de INT8 incluye la de FP16 en las capas que no se cuantizan. Se separan con la fila fp16 y el informe por capa (Paso 5).
  - Los engines explícitos (Q/DQ) usan los mismos flags que int8, para que el contraste sea justo.
- **D81. Dónde se guardan los resultados de calidad.**
  - En modelos/calidad.csv entran solo los engines oficiales que medirá P5: runtime = tensorrt, precision = fp32 | tf32 | fp16 | int8 (int8 = implícito con el calibrador elegido), con la semilla de P3.
  - "tf32" es un valor nuevo de la columna precision y se declara.
  - Todo lo demás va a P4/resultados/P4_calidad_variantes.csv, con columnas adicionales metodo (implicita | explicita) y calibrador: el calibrador no elegido, los engines explícitos y las semillas adicionales.
  - Motivo: la clave de calidad.csv no tiene columna de calibrador; mezclarlos provocaría duplicados y confundiría a P5.
- **D82. Conjunto de calibración.**
  - 1000 muestras de train, 200 por tramo de SNR: [0,4), [4,8), [8,12), [12,16) y [16,20] dB, según train_snr_db.npy.
  - Muestreo sin reemplazo con semilla 20261215. Índices guardados en engines/calib/calib_indices.json (versionado).
  - Las mismas 1000 muestras para todos los calibradores, los dos métodos y todos los modelos.
  - Lotes de calibración de 8 (el batch óptimo del perfil).
  - La normalización se comprueba (RMS de la entrada aproximadamente 1 por muestra) antes de calibrar; no se da por hecha.
- **D83. ProfilingVerbosity.DETAILED en todos los engines**, necesario para el inspector por capa del Paso 5.
  - [I] Solo añade información al engine y no cambia los kernels; se anota en el manifiesto.
- **D84. Protección del test.** evaluar_engines.py se niega a evaluar en test un engine int8 hasta que exista engines/calib/seleccion_calibrador.json, escrito con la regla R1 a partir de la validación.
- **D85. Semillas adicionales (A9): sí.**
  - Se exportan a ONNX las otras 2 semillas de unet16_resp_a0.3 (s2, s3) y de unet4_no (s1, s2) con P3/exportar_onnx.py.
  - Se construyen sus engines int8 con los dos calibradores.
  - Coste bajo [E]: son students; cada construcción tarda del orden de un minuto.
  - La pérdida por semilla se compara con PyTorch FP32 de la misma semilla, que está en calidad.csv.

### Reglas fijadas ANTES de construir ningún engine (A5)

Escritas el 2026-12-15, antes del Paso 3. Cualquier criterio añadido después se declarará como añadido a posteriori.

**Convenio de signo.** Pérdida L = mejora_SNR(PyTorch FP32 del mismo modelo y semilla) − mejora_SNR(engine), en dB. L > 0 significa que el engine es peor. La referencia de calidad es "FP32 (TF32 permitido)" (calidad.csv en test; la misma evaluación de P3 en val), con un error menor de 0,0004 dB (A4).

- **R1. Elección del calibrador (A5a), solo con VALIDACIÓN.**
  - Para cada método se elige UN calibrador común a todos sus modelos.
  - Criterio: la pérdida media L_val (mejora de SNR global en val, 5000 ejemplos) sobre los modelos del método (7 en el implícito, 2 en el explícito).
  - Desempate: si los dos mejores difieren en menos de 0,01 dB, gana el de menor pérdida máxima entre modelos; si siguen a menos de 0,01 dB, gana entropía.
  - Por qué un calibrador común y no uno por modelo: menos elecciones sobre val significa menos sesgo de selección, y es una regla que P5 puede aplicar tal cual.
  - Se informa la L_val de todos los modelos con todos los calibradores.
- **R2. PARADA 2 y criterios de calidad (A5b), en TEST.**
  - PARADA 2: si algún engine int8 oficial (de los 7 modelos) tiene L_test global > 0,5 dB, se para. También se para si lo supera un engine explícito o de semilla adicional.
  - Se informa, sin parar, cualquier L > 0,03 dB (el efecto del KD), global o por grupo de SNR, en cualquier precisión.
  - Criterio de aceptación de FP16: L_test global < 0,1 dB en cada modelo.
  - Todas las pérdidas se dan global y por grupo (0, 5, 10, 15 y 20 dB), en mejora de SNR y en PSNR.
- **R3. Diferencia numérica aceptable de TensorRT fp32 (A5c).**
  - Engine fp32 (estricto) frente a PyTorch FP32 estricto en GPU (cudnn.allow_tf32 = False, matmul.allow_tf32 = False), en 500 ejemplos de test (100 por SNR; solo comprobación numérica, no se ajusta nada).
  - Criterio: diferencia absoluta máxima ≤ 1e-4 en w16 y w64, ≤ 1e-3 en w4. El w4 tiene un umbral mayor porque P3 ya midió 5,7e-4 y 8,8e-4 entre GPU estricta y CPU en FP32 [V, P3]; es un dato previo, no un resultado de P4.
  - Si se supera, se usa como árbitro una referencia en float64 (PyTorch en CPU): se acepta si error(TensorRT frente a f64) ≤ 2 × error(PyTorch estricto frente a f64). Si no, es un fallo y se investiga.
  - Se informa también la diferencia frente a ONNX Runtime en CPU.
  - Para tf32, fp16 e int8 no hay criterio elemento a elemento (con TF32, diferencias de 1e-2 son normales, A4): solo se informan.

### Plan de pasos actualizado por D74

| Paso | Contenido |
|---|---|
| 2 | Decisiones y reglas (esta sección). Instalar onnx-graphsurgeon y polygraphy. |
| 3 | construir_engines.py: fp32, tf32 y fp16 de los 7 modelos; manifest.json; R3; control de determinismo (D79); contraste con trtexec. |
| 4a | Conjunto de calibración (D82); int8 implícito, entropía y min-max, de los 7 modelos; evaluación en val; R1 y seleccion_calibrador.json. |
| 4b | Q/DQ explícitos para los 2 modelos de contraste (min-max, percentil 99,99, entropía); R1 en val. |
| 4c | Semillas adicionales (D85). |
| 5 | Informe por capa: qué capas quedan en cada precisión, fusiones, ConvTranspose, pesos por canal del w4 (A3). |
| 6 | Calidad en test de todos los engines; R2 (PARADA 2). |
| 7 | Portabilidad MAXN frente a 7W (un student, FP16). |
| 8 | Validación de medir_inferencia con TensorRT; control del perfil de batch (D76); sonda de coste. |
| 9 | PTQ en PyTorch (qnnpack, CPU), w16 con KD de respuesta. |
| 10 | Figuras. |

---

## Paso 2 — Instalación (2026-12-15 12:08) [V]

- Se instalaron polygraphy 0.53.6 y onnx-graphsurgeon 0.6.1 (--user, numpy, onnx, protobuf y onnxruntime fijados).
- La diferencia en pip freeze son solo esas 2 líneas.
- Comprobación final: "ENTORNO INTACTO: OK" (numpy 1.26.4, torch NVIDIA, onnx 1.23.2, TensorRT 10.3.0).

## Paso 3a — Construcción de los engines fp32, tf32 y fp16 (2026-12-15 12:27-13:15, MAXN, lanzador --ya-aplicado)

Ficheros: `P4_paso3_humo.txt`, `P4_paso3_construir.txt`, `P4_paso3_controles.txt`, `P4_paso3_engines.csv`, `engines/manifest.json`, script `construir_engines.py` (EXP-P4-paso3-v2).

- **Incidencia del script (v1 → v2).** La zona térmica cv0 no se podía leer (EAGAIN). Python lo convierte en TypeError y no estaba capturado; se corrigió ignorando las zonas no legibles. No se construyó nada con la v1.
- **Incidencia de registro.** P4_paso3_construir.txt (12:52) es una segunda ejecución de B6 que lo saltó todo; el log de la construcción real (12:27-12:34) se sobrescribió. Los datos de cada construcción están en el CSV y en manifest.json [V]. Lo mismo pasa con la primera línea de P4_paso3_controles.txt (rep-cache, construido a las 12:49).
- **Normalización [V].** La RMS por valor real de la entrada de test es 0,7071 en las 500 señales, es decir, potencia 1 por muestra compleja: los datos están normalizados (A1).
- **21 engines construidos y cargados [V].**
  - Tiempo de construcción: de 11 a 79 s cuando la timing cache no tenía las capas; de 1,1 a 1,7 s cuando las reutilizaba. Los modelos del mismo ancho comparten capas idénticas.
  - Tamaño: teacher 65,7 MB (fp32), 65,8 (tf32), 33,1 (fp16); w16 4,60 / 4,54 / 2,54 MB; w4 0,56 / 0,70 / 0,55 MB.
  - Capas tras la optimización, partiendo de las 374 del parser: fp32 97 (w4), 106 (w16), 107 (w64); tf32 111, 114 y 113; fp16 114, 115 y 116. [I] Las capas de más en tf32 y fp16 son de cambio de formato o precisión; se comprueba en el Paso 5.
- **Diferencia máxima frente a ONNX Runtime CPU (500 señales de test, batch 32) [V]:**
  - fp32: de 6,0e-6 a 3,0e-5 en los 7 modelos (escala de la salida aproximadamente 2,45-2,50).
  - tf32: de 1,5e-2 a 9,2e-2 en w64 y w16, y en el w4: 0,28 (no_s3), 0,09 (resp) y 0,12 (akd).
  - fp16: de 0,05 a 0,09 en w64 y w16, y en el w4: 0,54 (no_s3), 0,57 (resp) y 0,14 (akd).
  - El w4 se separa en tf32 y fp16, lo que concuerda con A3. Pero es el peor de 512 000 valores, no la calidad: la calidad se mide en el Paso 6.
  - La comparación en batch 1 usa solo 20 señales, todas del grupo de 0 dB, y no es comparable con la de batch 32.
- **D79, determinismo (unet16_resp_a0.3_s1, fp32) [V]:**
  - Reconstrucción con timing cache: SHA-256 distinto, 106 capas, salida idéntica bit a bit (diferencia 0,0).
  - Reconstrucción sin timing cache: 20,1 s, SHA-256 distinto, **105 capas** (una menos), salida idéntica (0,0).
  - Conclusión: los bytes del engine no son reproducibles, pero el cálculo sí, en estas 500 señales. El engine se identifica por su SHA-256 (manifest.json), no por "reconstruirlo igual".
- **D75, contraste con trtexec [V]:** mismo perfil, `--noTF32` y workspace de 1024 MiB. 20,3 s, 4,60 MB, 106 capas, salida idéntica a la del engine de la API (0,0). Memoria de activaciones según trtexec: 24,1 MB; pesos: 4,29 MB.
- **Eventos de sobrecorriente [V] y D86.**
  - soctherm_oc `oc3_event_cnt` pasó de 0 a 206 y de 206 a 292. Ningún salto ocurrió dentro de una construcción (el contador era igual antes y después de cada una): según D78, todos los engines son válidos.
  - Los saltos caen en la fase de comprobación posterior a construir, al ejecutar el **teacher en tf32 (0→206) y en fp16 (206→292) en batch 32**. Con fp32 no hubo ninguno.
  - [I] El teacher con Tensor Cores (tf32/fp16) en batch 32 supera el umbral de corriente de la alimentación. Es el mismo fenómeno que el incidente de P3.
  - **D86.** No afecta a la calidad: el recorte cambia la velocidad, no los números. Para cualquier medida de coste (sonda del Paso 8, P5), cada medida registrará soctherm_oc antes y después. Si sube, se marca y no se usa como dato válido sin explicarlo. Es un aviso que se traslada a P5.
- **Aviso de TensorRT: "Using default stream in enqueueV3() may lead to performance issues" [V] y D87.**
  - La comprobación usó el stream por defecto de torch. TensorRT avisa de que añade sincronizaciones: no afecta a la salida, pero sí a la latencia.
  - **D87.** En las medidas de coste (Paso 8 y P5), infer_fn ejecutará el engine en un stream propio: `with torch.cuda.stream(torch.cuda.Stream())`. Así, torch.cuda.current_stream() deja de ser el stream por defecto y medir.py sigue cronometrando en el stream correcto. La parte 3b ya lo usa.

## Paso 3b — Regla R3 (2026-12-15 13:32, comprobar_r3.py EXP-P4-paso3b-v1)

Ficheros: `P4_paso3b_r3.txt`, `P4_paso3b_r3.csv`. Mismos 500 ejemplos de test que en el Paso 3a (índices comprobados). Engines en stream propio (D87).

- **R3: OK en los 7 modelos [V].** Diferencia máxima entre TensorRT fp32 y PyTorch FP32 estricto en GPU:
  - w64: 2,5e-5;
  - w16: 1,2e-5 (no), 5,2e-5 (resp), 1,5e-5 (akd);
  - w4: 5,3e-4 (no, umbral 1e-3), 1,5e-4 (resp), 1,6e-5 (akd).
- **Árbitro float64: error máximo de cada variante frente a PyTorch en float64 [V]:**

  | run | PyTorch GPU estricto | PyTorch CPU | ONNX Runtime | TensorRT fp32 | PyTorch TF32 | TensorRT tf32 | TensorRT fp16 |
  |---|---|---|---|---|---|---|---|
  | unet64_no_s2 | 1,9e-5 | 9,1e-6 | 6,0e-6 | 1,4e-5 | 5,9e-3 | 1,5e-2 | 6,5e-2 |
  | unet16_no_s1 | 8,6e-6 | 1,2e-5 | 8,2e-6 | 9,7e-6 | 1,3e-2 | 6,3e-2 | 5,0e-2 |
  | unet16_resp_a0.3_s1 | 2,9e-5 | 2,3e-5 | 3,3e-5 | 4,8e-5 | 2,7e-2 | 8,1e-2 | 9,1e-2 |
  | unet16_akd_b0.03_s3 | 1,0e-5 | 1,8e-5 | 1,3e-5 | 1,3e-5 | 1,3e-2 | 1,8e-2 | 5,9e-2 |
  | unet4_no_s3 | 8,1e-5 | 4,9e-4 | 4,3e-4 | 4,5e-4 | 1,2e-1 | 2,8e-1 | 5,4e-1 |
  | unet4_resp_a0.3_s3 | 1,4e-4 | 7,5e-4 | 1,4e-4 | 1,5e-4 | 2,3e-1 | 9,2e-2 | 5,7e-1 |
  | unet4_akd_b0.03_s3 | 3,0e-5 | 3,5e-5 | 3,1e-5 | 2,5e-5 | 5,1e-2 | 1,2e-1 | 1,4e-1 |

- **Interpretación (A3).**
  - [V] En unet4_no_s3, tres implementaciones FP32 independientes (PyTorch CPU, ONNX Runtime y TensorRT) se alejan de float64 entre 4,3e-4 y 4,9e-4, unas 30 veces más que en los w16. PyTorch GPU estricto se aleja menos (8,1e-5).
  - [I] La sensibilidad está en los pesos entrenados (amplifican el redondeo de FP32), no en un runtime concreto. En P3, la diferencia "GPU estricto frente a CPU" (5,7e-4) era sobre todo error de la CPU, no de la GPU.
  - [V] unet4_resp_a0.3_s3 es sensible solo en PyTorch CPU (7,5e-4). unet4_akd_b0.03_s3 no es sensible (3e-5, como los w16).
  - [I] Por tanto no es una propiedad del ancho 4 en general, sino de modelos concretos. A3 queda matizada: hay que revisar en el Paso 5 los pesos por canal (BatchNorm plegada) de unet4_no_s3 frente a unet4_akd_b0.03_s3.
- **TF32 [V].** TensorRT tf32 se aleja de float64 entre 2 y 5 veces más que PyTorch "TF32 permitido" en 5 de los 7 modelos; en unet4_resp ocurre al revés.
  - [I] TensorRT aplica TF32 en más capas o tácticas que cuDNN dentro de PyTorch (que, además, tiene matmul.allow_tf32 = False).
  - Para P5: "PyTorch FP32 (TF32 permitido)" y "TensorRT tf32" no son numéricamente la misma configuración. Su efecto en la calidad se mide en el Paso 6.
- **FP16 [V].** Error máximo frente a float64: 0,05-0,09 (w64, w16); 0,54 (unet4_no), 0,57 (unet4_resp), 0,14 (unet4_akd). Es el peor elemento; la pérdida en calidad se mide en el Paso 6.

## Paso 4a — Preparación (decisiones de implementación, antes de construir ningún int8)

- **D88. Implementación del calibrador implícito.**
  - Clases trt.IInt8EntropyCalibrator2 e IInt8MinMaxCalibrator.
  - get_batch_size() = 1 y perfil de calibración fijo 8×2×1024: con batch explícito, el lote real es la forma del tensor. Es el mismo criterio que el calibrador de Polygraphy 0.53.6 (batch_size por defecto 1 y set_calibration_profile), comprobado en su código fuente.
  - Las 1000 muestras de D82 se entregan en un orden barajado fijo (misma semilla), para que cada lote mezcle SNR.
  - Si existe la caché de calibración, TensorRT la reutiliza: reconstrucción reproducible.
  - Si un contador de sobrecorriente sube durante la construcción y la calibración, no se guardan ni el engine ni la caché recién escrita (D78).
- **D89. Comprobación numérica de los int8 en VALIDACIÓN.** La diferencia máxima frente a ONNX Runtime tras construir se calcula en 500 ejemplos de val (100 por tramo), no de test. Así ningún int8 se ejecuta sobre test antes de elegir el calibrador (D84).
- **D90. Script de evaluación único (evaluar_engines.py)** para val (Paso 4a) y test (Paso 6). Métricas de P3/calidad.py sin modificar.
  - La referencia PyTorch se calcula con los ajustes de P3/evaluar.py (cudnn.allow_tf32 = True, matmul.allow_tf32 = False, lotes de 500).
  - En test, la referencia oficial es calidad.csv y se informa la diferencia con la recalculada como control de la tubería.
  - Grupos de val: tramos 0-4, ..., 16-20 dB (informativos).

## Paso 4a — Resultados (2026-12-15 13:47-13:59)

Ficheros: `P4_paso4a_humo.txt`, `P4_paso4a_construir.txt`, `P4_paso4a_engines.csv`, `P4_paso4a_val.txt`, `P4_calidad_variantes.csv`, `engines/calib/calib_indices.json`, `engines/calib/seleccion_calibrador.json`, `engines/calib/*.cache`.

- **Conjunto de calibración [V].** 1000 muestras de train, 200 por tramo; candidatos por tramo entre 7804 y 8166. SNR de 0,03 a 19,99 dB. RMS por valor real 0,7071 en todas: train está normalizado igual que test.
- **14 engines int8 construidos [V].** Las 14 calibraciones con 125 lotes de 8, todas recién calculadas (ninguna caché reutilizada). Flags INT8 + FP16.
  - Tiempo de construcción: teacher 141 s (entropía) y 26 s (min-max); students de 6 a 82 s.
  - Tamaño: teacher 16,8 MB (frente a 65,7 en fp32 y 33,1 en fp16); w16 2,35 MB; w4 0,61 MB.
  - Avisos de los bindings: DeprecationWarning en set_calibration_profile e int8_calibrator (implícito obsoleto desde 10.1, ya documentado).
- **Sobrecorriente [V].** oc3_event_cnt subió de 292 a 912 entre las 13:15 y las 13:47 (durante comprobar_r3.py, que ejecuta el teacher en tf32 y fp16), luego a 926 y a 930, siempre **fuera** de las construcciones. Ninguna construcción tuvo eventos: los engines son válidos (D78, D86).
- **Pérdida en VALIDACIÓN (L = mejora de SNR de PyTorch FP32 menos la del engine, global, 5000 ejemplos) [V]:**

  | modelo | fp32 | tf32 | fp16 | int8 entropía | int8 min-max |
  |---|---|---|---|---|---|
  | unet64_no_s2 | +0,0001 | −0,0002 | +0,0002 | **+0,2618** | **+4,8484** |
  | unet16_no_s1 | +0,0001 | −0,0002 | +0,0004 | +0,0003 | **+0,1066** |
  | unet16_resp_a0.3_s1 | −0,0001 | −0,0005 | −0,0000 | +0,0042 | **+0,9597** |
  | unet16_akd_b0.03_s3 | +0,0000 | +0,0001 | +0,0002 | +0,0007 | +0,0014 |
  | unet4_no_s3 | −0,0000 | +0,0021 | +0,0031 | +0,0031 | +0,0031 |
  | unet4_resp_a0.3_s3 | +0,0000 | +0,0011 | +0,0035 | +0,0035 | +0,0035 |
  | unet4_akd_b0.03_s3 | −0,0000 | +0,0005 | +0,0039 | +0,0039 | +0,0039 |

- **R1 aplicada [V].** Implícito: **entropía** (L_val media +0,0396 dB, máxima +0,2618) frente a min-max (+0,8467, máxima +4,8484). Criterio: menor media, sin empate. Fichero seleccion_calibrador.json (13:59). Es el calibrador oficial para el test.
- **Hallazgo 1: el INT8 implícito del w4 es en realidad FP16 [V].** En los tres w4, los engines int8-entropía, int8-minmax y fp16 dan métricas idénticas en todos los grupos (MSE igual con 7 cifras, diferencia máxima de salida igual).
  - Si alguna capa calculara en INT8, los dos calibradores (escalas distintas) darían salidas distintas.
  - [I] En modo implícito, TensorRT usa INT8 solo donde es más rápido, y con 4 a 64 canales las tácticas FP16 ganan (rellenar canales hasta los múltiplos que exigen los kernels INT8 cuesta más de lo que ahorra). Se comprueba en el Paso 5.
  - Consecuencias: (a) la "pérdida de INT8" del w4 en modo implícito es pérdida de FP16; (b) para P5, el w4 "int8" implícito no es un modelo INT8; (c) la cuantización explícita (4b) es necesaria para medir el efecto real de INT8 en el w4. Es justo la debilidad del modo implícito que motivó D74.
- **Hallazgo 2: min-max es catastrófico en los modelos grandes [V].** Teacher: 4,85 dB de pérdida global; su mejora queda en 1,20 dB (frente a 6,05) y en el tramo 16-20 dB es negativa (−0,87 dB: la salida es peor que la entrada). unet16_resp: 0,96 dB.
  - [I] Activaciones con valores atípicos muy grandes. Min-max los toma como umbral, la escala INT8 se hace enorme y los valores habituales pierden resolución. Entropía recorta esos picos. Se cuantifica en el Paso 5 con las cachés (cociente de rangos min-max/entropía por tensor).
- **Hallazgo 3: la pérdida crece con el SNR de entrada [V].**
  - Teacher con entropía: 0,054 dB (0-4) → 0,066 → 0,109 → 0,216 → 0,836 dB (16-20).
  - Min-max en unet16_resp: de 0,43 a 1,90 dB.
  - [I] El error de cuantización actúa como un suelo de ruido aproximadamente fijo en la salida. Con SNR alto, el error del modelo es pequeño y ese suelo pesa relativamente más, de modo que la mejora de SNR (y el PSNR) cae más. Es el mecanismo que relaciona el error de cuantización con la pérdida de PSNR.
- **Hallazgo 4 [V]:** con entropía, el teacher en INT8 (L_val 0,26 dB) pierde más que su ventaja sobre el w16 en P3 (0,044 dB en test). En validación, el teacher INT8 queda por debajo de los w16 en FP32. Se confirmará en test (Paso 6).
- **fp16 y tf32 [V]:** |L_val| ≤ 0,004 dB en los 7 modelos; muy por debajo del criterio de FP16 (< 0,1 dB, que se evalúa en test).

### Decisiones tras el Paso 4a

- **D91. Se adelanta el Paso 5 (informe por capa) a la parte 4b.** Motivo: el Hallazgo 1 hay que demostrarlo con el inspector (qué tipo de dato usa cada convolución), y la colocación de los Q/DQ en 4b depende de cómo traduce TensorRT las capas (fusiones, ConvTranspose, reformateos). Solo cambia el orden, no el contenido.
  - El Paso 5 añade: (a) los pesos por canal de salida de cada Conv (BatchNorm plegada) para A3; (b) los rangos de activación de las cachés de entropía y min-max, por tensor, para el Hallazgo 2.
- **D92. El teacher se añade al contraste explícito (4b) como caso adicional, FUERA de R1.** Motivo: es el único modelo con L > 0,03 dB usando el calibrador elegido.
  - Se declara que esta ampliación se decide **después** de ver los datos de validación. Para no alterar una regla prefijada, R1 del método explícito se aplica solo sobre los 2 modelos registrados en D74 (unet16_resp_a0.3_s1, unet4_no_s3); el teacher explícito se informa aparte.

## Paso 5 (adelantado, D91) — Informe por capa, pesos y rangos (informe_capas.py EXP-P4-paso5-v1)

Ficheros: `P4_paso5.txt`, `P4_paso5_capas_resumen.csv`, `P4_paso5_conv_precision.csv` (805 filas = 35 engines × 23 convoluciones), `P4_paso5_pesos.csv`, `P4_paso5_rangos.csv`, `P4/resultados/capas/<engine>.{json,txt}`.

- **Las 23 convoluciones del ONNX se localizan como capas propias del engine en los 35 engines [V].** Ninguna queda oculta en un bloque fusionado opaco. TensorRT fusiona cada Conv con su ReLU ("Conv + Relu"). La ConvTranspose queda como CaskDeconvolutionV2; en el teacher fp32, una como CaskGemmDeconvolution.
- **Reparto de convoluciones por tipo de dato de cálculo (Conv / ConvTranspose) [V]:**

  | engine | INT8 | FP16 | FP32 |
  |---|---|---|---|
  | fp32 y tf32 (los 7 modelos) | 0 | 0 | 19 / 4 |
  | fp16 de w16 y w64 | 0 | 19 / 4 | 0 |
  | fp16 de los w4 | 0 | 17 / 3 | 2 / 1 (encoders.2 ×2, subidas.3) |
  | int8 de los w4 (entropía y min-max) | **0** | 17 / 3 | 2 / 1 |
  | int8 de los w16 (entropía y min-max) | **4 / 0** (decoders.0 y decoders.1, ×2) | 15 / 4 | 0 |
  | int8 del teacher (entropía y min-max) | **19 / 4** | 0 | 0 (salida de la cabeza en FP32) |

- **Hallazgo 1 confirmado [V]:** el INT8 implícito de los w4 no tiene ninguna capa en INT8, y su asignación de precisiones es idéntica a la del fp16. Además, también el fp16 de los w4 deja 3 convoluciones en FP32: con el flag FP16, TensorRT puede elegir FP32 donde es más rápido.
- **Hallazgo 5 (nuevo): la pérdida del INT8 implícito no es comparable entre modelos [V].** TensorRT cuantizó 23 de 23 convoluciones en el teacher, 4 de 23 en los w16 y 0 de 23 en los w4. Que "el teacher pierda más" (0,26 frente a 0,004 y 0,003 dB) se debe en buena parte a cuántas capas quedan en INT8, no solo a la sensibilidad de cada modelo. Una comparación justa exige forzar las mismas capas a INT8 en todos: la cuantización explícita (4b). Es un argumento central para la memoria a favor de D74.
- **Hallazgo 2 cuantificado: rangos de min-max frente a entropía [V].**
  - Cociente máximo por tensor: teacher 13,7 (salidas de decoders.3: entropía 8,6 frente a min-max 117,9); unet16_no 14,6; unet16_resp 15,5 (subidas.2: 22,1 frente a 341,2); unet4 entre 12,4 y 14,7. **unet16_akd solo 2,1.** Mediana del cociente entre 1,25 (unet16_akd) y 2,79 (teacher).
  - Coincide con el orden de las pérdidas de min-max en validación: unet16_akd pierde 0,0014 dB (cociente 2,1), y unet16_resp (15,5) y el teacher (13,7) son los peores. [I] Un umbral 14 veces mayor hace el escalón INT8 14 veces más grueso: unas 196 veces más potencia de ruido de cuantización (unos 23 dB) en ese tensor.
  - Los atípicos se concentran en el **decodificador** (salidas de las ConvTranspose, las concatenaciones con los saltos y las ReLU de decoders.1 a 3).
  - Entrada: umbral de 2,66 (entropía) frente a 3,07 (min-max).
- **A3, pesos por canal con BatchNorm plegada [V].**
  - Máximo |w| global: 1,59 (teacher); 2,23 a 2,38 (w16); 2,29 (unet4_no), 2,92 (unet4_resp), 1,84 (unet4_akd).
  - Dispersión máxima entre canales (máx/mín del máximo por canal): 18,5 (teacher), 9,3-9,6 (w16), 12,7 (unet4_no), 11,3 (unet4_resp), 5,9 (unet4_akd).
  - **La hipótesis "BatchNorm plegada con varianzas pequeñas genera pesos extremos" no se sostiene:** los pesos del unet4_no no son mayores que los de los w16, y el teacher tiene más dispersión.
  - [V] Diferencia observada: en unet4_no y unet4_resp, la última convolución del decodificador (decoders.3/red.3) tiene pesos de hasta 2,3-2,9 y sesgos de hasta 10,1-13,6, frente a 1,8 y 5,6 en unet4_akd. [I] Candidato, no comprobado: activaciones grandes justo antes de la cabeza, seguidas de la resta residual (entrada − ruido estimado), que cancela números grandes y amplifica el error relativo de FP32. La causa de A3 queda abierta y se declara así.

## Paso 4b — Diseño de la cuantización explícita (fijado ANTES de ver resultados explícitos)

- **D93. Almacenamiento de los ONNX Q/DQ.** Se generan en engines/qdq/ y no se versionan (el del teacher pesa unos 65 MB). Se versionan los umbrales por tensor (engines/calib/<run>_qdq_umbrales.json), con los que el ONNX Q/DQ se regenera de forma determinista. Se añade la regla `qdq/*.onnx` a engines/.gitignore.
- **D94. Diseño del Q/DQ explícito (cuantizar_explicito.py EXP-P4-paso4b-v1).**
  - Q/DQ en la entrada de las 23 Conv y ConvTranspose (activaciones por tensor, simétricas, zero-point 0, escala T/127) y en sus pesos (por canal de salida: Conv eje 0, ConvTranspose eje 1; escala max|w|/127).
  - Umbrales calculados sobre las **mismas 1000 muestras** de D82 con ONNX Runtime en CPU (FP32), en dos pasadas (máximo e histograma de |x| con 2048 bins):
    - min-max: T = máximo;
    - percentil: T = percentil 99,99;
    - entropía: T que minimiza KL(P‖Q) con 128 niveles, con el mismo principio que el calibrador de TensorRT pero implementación propia; no es idéntico a la de NVIDIA, y se declara.
  - Flags INT8 + FP16, TF32 desactivado (como el implícito, D80).
  - Comprobación tras construir: frente a ONNX Runtime ejecutando el mismo ONNX Q/DQ (cuantización simulada en CPU), en 500 ejemplos de val.
  - R1 del método explícito solo sobre unet16_resp_a0.3_s1 y unet4_no_s3 (D92). evaluar_engines.py EXP-P4-eval-v2 lo aplica así (RUNS_R1).
  - Prueba previa en el PC con un ONNX de juguete (Conv, ReLU, MaxPool, ConvTranspose, Concat, Sub): 3 Conv/ConvT con Q/DQ (6 Q + 6 DQ), el ONNX pasa onnx.checker y ONNX Runtime lo ejecuta. Solo es una comprobación de mecánica.
- **Qué se espera ver [I, a contrastar]:** en el w4 explícito, convoluciones en INT8, que el implícito no consiguió. Si TensorRT no fusiona algún Q/DQ, la capa quedará en FP16/FP32 y se verá en el inspector (se repite informe_capas.py).

## Paso 4b — Resultados (2026-12-16 11:02-11:31)

Ficheros: `P4_paso4b_humo.txt`, `P4_paso4b_construir.txt`, `P4_paso4b_engines.csv`, `P4_calidad_variantes.csv`, `engines/calib/*_qdq_umbrales.json`, `seleccion_calibrador.json`.

- **Incidencia.** La placa se había reiniciado: nvpmodel seguía en MAXN, pero se habían perdido jetson_clocks, el ventilador fijo y la zona tj. El lanzador con --ya-aplicado paró correctamente. Se reaplicó MAXN con set_profile.sh (lanzador sin --ya-aplicado, 11:02, VÁLIDO) [V]. Tras el reinicio, los contadores soctherm_oc volvieron a 0. oc3 subió a 8 y luego a 20 durante las comprobaciones del teacher, nunca dentro de una construcción [V].
- **9 engines explícitos construidos [V].** 23 de 23 convoluciones con Q/DQ. Tamaño: 1,61 MB (w16, frente a 2,35 del implícito), 0,64 MB (w4), 16,96 MB (teacher). 119 capas (students) y 115 (teacher). Las estadísticas con ONNX Runtime tardaron 12 s (w16), 3 s (w4) y 92 s (teacher).
- **Umbrales [V]:** las colas de las activaciones del decodificador son muy largas.
  - unet16_resp, Concat_3: min-max 754,7 | p99,99 159,9 | entropía 50,9.
  - Teacher, Concat (primer decodificador): min-max 1178,7 | p99,99 64,5 | entropía 79,4.
  - Los umbrales de entropía propios están cerca de los de TensorRT (por ejemplo, teacher decoders.3 red.5: 8,34 propio frente a 8,58 de la caché de TensorRT).
- **Pérdida en VALIDACIÓN, L global en dB [V]:**

  | modelo | explícito min-max | explícito percentil | explícito entropía | implícito entropía (referencia) |
  |---|---|---|---|---|
  | unet16_resp_a0.3_s1 | 7,55 | 6,79 | **2,05** | 0,004 (4 de 23 capas en INT8) |
  | unet4_no_s3 | 17,75 | 11,81 | **2,80** | 0,003 (0 de 23 capas en INT8) |
  | unet64_no_s2 | 4,91 | 2,60 | **0,74** | 0,26 (23 de 23 capas en INT8) |

- **R1 explícito [V]:** entropía (media 2,43 dB sobre unet16_resp y unet4_no, D92), frente a percentil (9,30) y min-max (12,65).
- **Señales que no cuadran [V] e hipótesis [I]:**
  1. En el teacher, con las 23 convoluciones en INT8 en los dos métodos y umbrales de entropía parecidos, el explícito pierde 0,74 dB y el implícito 0,26 dB.
  2. La diferencia máxima entre el engine explícito y ONNX Runtime con el mismo ONNX Q/DQ es grande: 0,35 (w16, entropía), 0,33 (w4), 0,07 (teacher), y entre 1 y 4 con min-max. [I] Puede deberse a redondeos de un escalón INT8 que difieren entre implementaciones (con umbrales de 50, el escalón vale unos 0,4), o a que TensorRT traduce de otra forma alguna parte (por ejemplo, el eje por canal de las ConvTranspose, o la propagación de Q/DQ a través de Concat y MaxPool).
  3. Las pérdidas de min-max y percentil del explícito son mucho mayores que las del implícito.
- **PARADA 2 anticipada.** R2 (Paso 2) dice que también se para si un engine explícito pierde más de 0,5 dB en test. En validación, los tres explícitos con entropía ya superan 0,5 dB. Antes de proponer mitigaciones hay que saber de dónde sale la pérdida: D95.
- **D95. Diagnóstico de la pérdida explícita en CPU (diagnostico_qdq.py EXP-P4-diag-v1).** Se hace antes de la PARADA 2 y no toca el test.
  - (A) El mismo esquema Q/DQ simulado de forma ideal con ONNX Runtime sin optimizaciones (Q y DQ en coma flotante), en validación completa. Si L_ORT ≈ L_TensorRT, la pérdida es del esquema; si L_ORT << L_TensorRT, la añade TensorRT.
  - (B) Sensibilidad con entropía en 1000 ejemplos de val: solo pesos, solo activaciones, y una convolución cada vez (23).
  - Además se repite informe_capas.py para ver con el inspector en qué precisión calcula cada convolución de los engines explícitos (el fichero recibido como P4_paso4b_capas.txt era la salida de la evaluación, no la del inspector).

## Paso 4b — Diagnóstico D95 (inicio 2026-12-16 12:03; P4_diag.log, P4_diag_completo.csv, P4_diag_sensibilidad.csv)

- **(A) TensorRT reproduce la cuantización simulada ideal [V].** L_ORT frente a L_TensorRT en validación (5000), 9 casos: diferencia máxima 0,003 dB (w16 entropía 2,0515 / 2,0502; w4 2,8008 / 2,8020; teacher 0,7406 / 0,7408; igual con min-max y percentil). La pérdida es del ESQUEMA (umbrales por tensor), no de la traducción. Se descarta la hipótesis del eje de las ConvTranspose. La dif. máx. 0,35 frente a ORT eran saltos sueltos de un escalón INT8 que no cambian la media.
- **(B) Sensibilidad (entropía, 1000 val, 200/tramo; resolución de la medida ≈ ±0,03 dB) [V].**
  - Pesos solos: 0,03 (w16), 0,15 (w4), −0,01 (teacher). Activaciones solas: ≈ pérdida total. La pérdida es de las ACTIVACIONES.
  - Por capa, las sensibles son las de resolución completa (1024): encoders.0 red.3, decoders.3 red.0, decoders.3 red.3 y cabeza (y encoders.1 red.3 en w16). Ejemplos: w16 decoders.3 red.3 1,38 dB; w4 decoders.3 red.0 1,41 y cabeza 1,11; teacher encoders.0 red.3 0,44 y cabeza 0,34. Las 12 capas centrales: < 0,03 dB.
  - [I] Las últimas capas escriben directamente la señal de salida; con SNR alta el residuo es pequeño y el ruido de redondeo domina (la pérdida crece con la SNR desde el Paso 4a).
  - Coherente con el implícito: en w16, TensorRT eligió INT8 solo en decoders.0 y decoders.1, que son de las insensibles.
- **Informe por capa repetido [V].** Los 9 explícitos tienen 19/19 Conv y 4/4 ConvTranspose en INT8 (P4_paso5_capas_resumen.csv). En el implícito del teacher la cabeza recibe INT8 y saca FP32.
- **Sigue abierto:** teacher explícito 0,74 dB frente a implícito 0,26 dB con las mismas capas en INT8. Ya no puede ser TensorRT; queda la diferencia de umbrales (propios frente a la caché de TensorRT). Se comprueba en D96 (paso 1).

## PARADA 2 — Decisión (2026-12-16 12:50): opción B, cuantización explícita mixta

Opciones presentadas: A (cerrar el explícito como resultado negativo), B (A + mixta), C (QAT). El usuario elige **B**. Los INT8 oficiales siguen siendo los implícitos con entropía; los mixtos no son oficiales (metodo = mixta).

- **D96. Regla de la cuantización mixta (mixto_qdq.py EXP-P4-mixto-v1), fijada ANTES de ejecutarla.** Se declara que es posterior a ver la sensibilidad por capa (D95), que es justo lo que la motiva.
  1. Fuente de umbrales: propio (D94) o caché de entropía de TensorRT (Paso 4a); la de menor L_ORT en val completa con todas las convoluciones cuantizadas.
  2. Orden: sensibilidad por capa de P4_diag_sensibilidad.csv (umbrales propios), de mayor a menor.
  3. Voraz: se quitan los Q/DQ (FP16 en TensorRT) de las k capas más sensibles, k = 1, 2, …, hasta el primer k con L_ORT val (5000) ≤ 0,25 dB (mitad del umbral de R2, margen para el test).
  4. Se construye el engine (INT8+FP16, TF32 off, igual que D94) y se evalúa en val con evaluar_engines.py. seleccion_calibrador.json recibe "mixta" fijada por D96 (no por R1) para que el Paso 6 la acepte (D84).
  Modelos: unet16_resp_a0.3_s1, unet4_no_s3 y teacher. El test no se usa.
- **QAT:** no forma parte de B. Queda pendiente de decidir tras ver B (ver Pendientes).

## PARADA 2, opción B — Resultados D96 (2026-12-16 13:00-13:30)

Ficheros: P4_mixto.log, P4_mixto_fuentes.csv, P4_mixto_pasos.csv, engines/calib/*_mixto.json, P4_mixto_construir.txt, P4_mixto_engines.csv, P4_mixto_val.txt, P4_mixto_capas.txt, P4_paso5_conv_precision.csv.

- **Incidencia de codificación.** La primera construcción (B7) llegó a construir y guardar los 3 engines (manifest 13:18-13:19) y falló al final con UnicodeDecodeError ('ascii', byte 0xc3) al leer seleccion_calibrador.json, que entonces contenía "pérdida" en UTF-8 sin escapar. La consola está en es_ES.UTF-8 [V] (P4_mixto_locale.txt), así que el ASCII viene del entorno que crea el lanzador [I] (probablemente fija LC_ALL=C). Se repitió con `export PYTHONUTF8=1`: salta los 3 engines (SHA-256 coincide) y escribe la entrada "mixta" [V]. El fichero queda reescrito con los acentos escapados (\u00e9); su contenido no cambia.
- **Fuente de umbrales (D96 paso 1), L_ORT val con todas las convoluciones en INT8 [V]:**

  | modelo | umbrales propios | caché de TensorRT | elegida |
  |---|---|---|---|
  | unet16_resp_a0.3_s1 | 2,05 | 3,69 | propio |
  | unet4_no_s3 | 2,80 | 2,41 | TensorRT |
  | unet64_no_s2 | 0,74 | **0,23** | TensorRT |

  - **Se cierra lo abierto del teacher:** con los umbrales de TensorRT, el explícito con 23/23 capas en INT8 pierde 0,23 dB, igual que el implícito (0,26). La diferencia 0,74 frente a 0,26 eran los umbrales, no TensorRT. Ejemplo: /Concat_output_0, umbral propio 79,4 frente a 171,5 de TensorRT (el propio recortaba más).
  - **Hallazgo:** ninguno de los dos calibradores de entropía domina; cuál recorta mejor depende del modelo.
- **Voraz (D96 pasos 2-3), L_ORT val [V]:**
  - unet16_resp: 2,05 → 1,06 → 0,74 → 0,48 → 0,30 → **0,21** (k = 5: decoders.3 red.3, decoders.3 red.0, cabeza, encoders.1 red.3, encoders.2 red.3).
  - unet4_no: 2,41 → 1,45 → 1,37 → 1,36 → 0,26 → **0,15** (k = 5: decoders.3 red.0, cabeza, encoders.0 red.3, decoders.3 red.3, subidas.3). [I] Los efectos no se suman: los pasos 2 y 3 casi no bajan la pérdida y el 4 la baja de golpe; los errores de decoders.3 red.0 y red.3 se encadenan.
  - teacher: **0,23** con k = 0 (23/23 en INT8).
- **Engines mixtos [V].** Construidos en MAXN sin eventos de sobrecorriente durante la construcción (oc3 3293 antes y después; el contador había subido durante las inferencias de diagnóstico). Inspector: las capas excluidas quedan en FP16, salvo en el w4 encoders.0 red.3 y subidas.3, en FP32 (TensorRT elige el núcleo FP32, igual que en el engine fp16 del w4); el resto, en INT8. Tamaño: 1,68 MB (w16), 0,65 MB (w4), 16,96 MB (teacher).
- **Pérdida en VALIDACIÓN con TensorRT [V]** (coincide con la simulación en ≤ 0,004 dB):

  | engine | INT8 / FP16-FP32 | L global | L 16-20 dB |
  |---|---|---|---|
  | unet16_resp_a0.3_s1_qdq-mixto | 18 / 5 | 0,208 | 0,305 |
  | unet4_no_s3_qdq-mixto | 18 / 5 | 0,150 | 0,317 |
  | unet64_no_s2_qdq-mixto | 23 / 0 | 0,228 | **0,801** |

  - Los tres cumplen el objetivo de D96 (≤ 0,25) y quedan por debajo de R2 (0,5) en el global.
  - **Aviso:** el tramo de 16-20 dB del teacher pierde 0,80 dB, igual que el implícito oficial del teacher en ese tramo. R2 se definió sobre la L global; en el informe se dará también por tramo.
- **QAT:** con 5 capas protegidas ya se cumple el objetivo, así que la mitigación sin reentrenar basta. Se propone dejar QAT como trabajo futuro (decisión del usuario pendiente).

## Decisiones tras la PARADA 2 (2026-12-16 13:38)

- **D97. No se amplía la parte oficial a todas las semillas.** Se mantiene D85: semillas extra solo para unet16_resp_a0.3 (s2, s3) y unet4_no (s1, s2). Consecuencia que se declarará en el informe: las comparaciones entre tipos de KD frente a la cuantización se basan en una semilla por configuración (la representativa de P3) y no permiten separar el efecto del KD del de la semilla.
  - Criterio de P3 para esa semilla [V] (P3/exportar_onnx.py): la de mejora de SNR en test más cercana a la media de sus 3 semillas; ante empate, la menor.
- **D98. QAT queda como trabajo futuro.** Motivos: la cuantización mixta sin reentrenar (D96) ya cumple; QAT cambiaría los pesos del P3 que comparan P4 y P5; ModelOpt no es instalable en este entorno (Paso 1b); en el trabajo de Unai, QAT perdió más que PTQ.
- **D99. Implementación de D85 (semillas_d85.py EXP-P4-paso4c-v1).**
  - ONNX exportados con la misma función que P3 (P3/exportar_onnx.py, opset 17) en P4/onnx_semillas/, con su propio manifiesto (semillas_onnx.json). No se toca modelos/modelos_onnx.json. Se versionan, como los ONNX de students de P3.
  - Comprobación ONNX frente a PyTorch con el criterio de P3 (< 1e-4 u OK_FP32, D68), pero con 160 ejemplos de VALIDACIÓN, no de test.
  - INT8 implícito con entropía y min-max mediante cuantizar_implicito.py sin cambios en su lógica (mismo conjunto de calibración D82 y mismas flags D80).
  - Evaluación en validación con evaluar_engines.py. En el Paso 6 hay que impedir que estos engines se escriban en calidad.csv como oficiales (P5 usa una semilla por configuración): se resolverá al preparar el Paso 6.

## Paso 4c — Resultados (2026-12-16 13:54-14:07; semillas_d85.py EXP-P4-paso4c-v1)

Ficheros: P4_paso4c_exportar.txt, P4_paso4c_int8.txt, P4_paso4c_engines.csv, P4_paso4c_val.txt, P4/onnx_semillas/semillas_onnx.json.

- **ONNX [V]:** las 4 semillas OK con el criterio de P3 (dif. máx. ≤ 2,6e-5 frente a PyTorch CPU, 160 ejemplos de val).
- **Engines [V]:** 8 construidos en MAXN, sin eventos de sobrecorriente durante la construcción (oc3 6240 antes y después).
- **Pérdida en VALIDACIÓN, L global en dB [V]:**

  | modelo | s1 | s2 | s3 |
  |---|---|---|---|
  | unet16_resp entropía | 0,0042 | 0,0102 | 0,0032 |
  | unet16_resp min-max | 0,96 | 1,46 | 1,10 |
  | unet4_no entropía | 0,0075 | 0,0028 | 0,0031 |
  | unet4_no min-max | 0,0075 | 0,0028 | 0,0031 |

  - Lo medido con la semilla representativa se repite en las otras dos: la entropía pierde ≤ 0,01 dB y el min-max pierde mucho en el w16 (0,96-1,46 dB).
  - En el w4, entropía y min-max dan exactamente el mismo resultado en las tres semillas. [I] Encaja con el Hallazgo 1 (el w4 no tiene ninguna capa en INT8, así que el calibrador no cambia nada); para las semillas nuevas no se ha comprobado con el inspector.
- **Aviso:** evaluar_engines v2 marca estas filas como oficial = "si" (en val no tiene efecto). Se corrige en v3 (D100) antes del test.

## Paso 6 — Preparación (antes de tocar el test)

- **D100. Alcance de "oficial" y de R2 en test (evaluar_engines.py EXP-P4-eval-v3).**
  - Oficial (se escribe en modelos/calidad.csv): solo la semilla representativa de P3 (modelos_onnx.json), en fp32, tf32, fp16 y el int8 implícito con el calibrador de R1. Las semillas de D85 van solo a P4_calidad_variantes.csv.
  - PARADA 2 (L global > 0,5 dB) solo para los int8 candidatos a usarse: implícito con entropía (todas las semillas) y los 3 mixtos de D96. Los descartados en val (min-max implícito y explícitos con todas las capas en INT8) se evalúan y se informan, pero no paran: ya se sabe por val que no se usarán, y parar no cambiaría ninguna decisión.
  - Se informa además todo grupo de SNR con L > 0,5 dB en un candidato (aviso, sin parar), por lo visto en el teacher a 16-20 dB.
  - El test se evalúa una sola vez, con todos los engines del manifiesto.

## Paso 6 — Resultados en TEST (2026-12-16 14:14-14:16; evaluar_engines.py EXP-P4-eval-v3)

Ficheros: P4_paso6_test.txt, P4_calidad_variantes.csv (filas test), modelos/calidad.csv (filas runtime=tensorrt).

- **Tubería [V]:** la referencia PyTorch recalculada coincide con modelos/calidad.csv en ≤ 5e-5 dB en los 11 modelos.
- **R2 [V]: no hay PARADA 2.** Todos los candidatos (D100) pierden < 0,5 dB en el global. FP16: los 7 cumplen (máximo 0,0137 dB por grupo, w4_akd a 20 dB).
- **L global en test (dB) de los int8 candidatos [V]:**

  | modelo | implícito entropía (oficial) | val | mixto (D96) | val |
  |---|---|---|---|---|
  | unet64_no_s2 | **0,4627** | 0,2618 | 0,4360 | 0,2279 |
  | unet16_no_s1 | −0,0047 | 0,0003 | | |
  | unet16_resp_a0.3_s1 | −0,0165 | 0,0042 | 0,2114 | 0,2076 |
  | unet16_akd_b0.03_s3 | 0,0008 | 0,0007 | | |
  | unet4_no_s3 | 0,0036 | 0,0031 | 0,1628 | 0,1496 |
  | unet4_resp_a0.3_s3 | 0,0044 | 0,0035 | | |
  | unet4_akd_b0.03_s3 | 0,0046 | 0,0039 | | |

  Semillas D85 en test: unet16_resp s2 −0,0074 y s3 −0,0100; unet4_no s1 0,0090 y s2 0,0027 [V].
- **Hallazgo (teacher):** pasa R2 por poco (0,46 frente a 0,5 dB). La pérdida está en el grupo de 20 dB: 1,84 dB (implícito) y 1,85 dB (mixto), frente a < 0,26 dB en los demás grupos. En ese grupo, la desviación típica de la mejora sube de 0,48 dB (PyTorch) a 2,11 dB (int8) y el MSE pasa de 1,55e-3 a 2,70e-3. [I] Unos pocos ejemplos se degradan mucho (cola), no todos un poco. En val, el tramo 16-20 mezcla SNR y diluye el efecto (0,84 dB): por eso la L global en test (0,46) es mayor que en val (0,26).
- **Hallazgo (pérdidas negativas a 20 dB):** en los int8 implícitos de los w16, el grupo de 20 dB mejora frente a la referencia (unet16_resp −0,108 dB; s2 −0,086; s3 −0,092; unet16_no −0,029). En unet16_resp s1, la desviación típica de la mejora a 20 dB baja de 0,85 dB (PyTorch) a 0,39 dB (int8) [V]. [I] La referencia tiene a 20 dB unos pocos ejemplos que fallan (la desviación de P3 en ese grupo ya era alta), y el recorte de rango de INT8 los corrige por casualidad. No es una mejora del modelo; se informará como efecto sobre una cola de ejemplos.
- **Explícitos con todas las capas en INT8 y min-max (descartados en val) [V]:** se confirman en test (w16_resp entropía 2,29; w4_no 3,09; teacher 0,84; min-max implícito w16_resp 1,05 y teacher 4,87 dB).
- **Aviso de trazabilidad:** las filas runtime=tensorrt de calidad.csv llevan version = EXP-P3-paso3-v1, que es la versión del código de métricas (calidad.py), no del script de P4. La trazabilidad del engine está en P4_calidad_variantes.csv (sha_engine_16, EXP-P4-eval-v3).

## Paso 7 — Diseño (2026-12-17)

- **D101. Portabilidad MAXN / 7W (portabilidad_7w.py EXP-P4-paso7-v1), fijada ANTES de ejecutar.**
  - Pregunta para P5: ¿un engine construido en MAXN sirve tal cual en 7W (y al revés), o hay que construir uno por perfil?
  - Modelo: unet16_resp_a0.3_s1, fp16 (el student de contraste de D74).
  - Engines: A = oficial (MAXN, con timing cache); A0 = MAXN sin timing cache (control: separa "construir sin caché" de "cambiar de perfil", ya que D79 mostró que sin caché cambian las capas); B = 7W nativo sin timing cache; BC = 7W con la timing cache de MAXN en solo lectura (control: ¿la caché arrastra las tácticas de MAXN?).
  - Fases: fase1 MAXN (A, A0) → reinicio a 7W → fase2 (A, A0 en 7W; construir B y BC; B y BC en 7W) → reinicio a MAXN → fase3 (A, B, BC en MAXN; A repetido como control de deriva entre sesiones).
  - Medidas por "engine en perfil": deserialización y avisos de TensorRT; salida sobre el test completo comparada bit a bit con el mismo engine en el otro perfil; L en test frente a calidad.csv (global y por grupo); latencia **indicativa** con eventos de CUDA (batch 1, 8, 32; 5 repeticiones de 300 tras 100 de calentamiento), que solo compara engines entre sí. La latencia y la energía oficiales son de P5 con medir_inferencia.
  - No escribe en calidad.csv ni en manifest.json; no modifica la timing cache oficial (se comprueba su SHA-256). Salidas .npy y engines de control en engines/portabilidad/ (no se versionan). El test no ajusta nada.
  - Criterio de lectura, fijado antes: "portable" = deserializa sin error y da salida idéntica bit a bit en el otro perfil. Si B es más rápido que A en 7W en más de un 5 % [E: margen elegido por encima de la variación entre repeticiones esperada], se recomendará a P5 construir engines por perfil; si no, un engine por precisión.

## Paso 7 — Resultados (2026-12-17 11:03-11:24; portabilidad_7w.py EXP-P4-paso7-v1)

Ficheros: P4_paso7_fase1/2/3.txt, P4_paso7_portabilidad.json, P4_paso7_calidad.csv, P4_paso7_latencia.csv. Lanzador VÁLIDO en las tres fases (MAXN 4 TPC, 7W 2 TPC; CUDA ve 8 y 4 SM). soctherm_oc = 0 en todo el paso.

- **Numérica [V].** Los 4 engines (A, A0, B, BC) deserializan y funcionan en los dos perfiles. Sus salidas en el test completo son **idénticas bit a bit** entre perfiles, entre sesiones (A fase 1 frente a fase 3) y entre engines. L = −0,0005 dB global en los 12 casos (por grupo: 20 dB −0,0019; resto |L| ≤ 0,0002).
- **Aviso de TensorRT [V].** "Using an engine plan file across different models of devices..." aparece al cargar un engine en un perfil distinto del de construcción (A0 y B, BC). También aparece con A en MAXN, aunque A se construyó en MAXN (15-12). [I] TensorRT compara alguna propiedad del dispositivo que cambia entre sesiones o perfiles (probablemente el número de SM visibles); para A no está explicado. Sin efecto en la salida.
- **Timing cache [V].** La caché de MAXN se acepta en 7W sin error (BC: 2,2 s frente a 96,6 s de B). BC rinde igual que A en los dos perfiles (diferencia ≤ 0,5 %). [I] La caché arrastra las tácticas de MAXN: construir en 7W con ella no produce un engine "de 7W".
- **Latencia indicativa (eventos de CUDA; dispersión entre repeticiones < 0,1 %; deriva de A entre fase 1 y 3 ≤ 0,35 %) [V]:**
  - Razón 7W/MAXN del engine A: 2,34 (batch 1), 3,46 (8), 3,95 (32). [I] Con batch 1 domina el coste fijo de lanzamiento, que escala menos que el cómputo; con batch 32 se acerca al 4,86 que midió P2 con una carga limitada por cálculo.
  - A0 (MAXN sin caché) frente a A en MAXN: −0,4 / −0,6 / +0,35 %.
  - B (7W nativo) frente a A: en 7W +17,5 / −6,2 / −7,3 %; en MAXN +17,7 / +6,7 / −7,6 % (batch 1 / 8 / 32).
- **Lectura frente al criterio de D101.** Literalmente, B es más del 5 % más rápido que A en 7W con batch 8 y 32, y más del 17 % más lento con batch 1. Error de diseño propio: el criterio no fijó el batch. Pero el control lo resuelve. Con batch 1 y 32, B se separa de A lo mismo en MAXN que en 7W: es otra elección de tácticas del builder, no un efecto del perfil. Solo con batch 8 cambia de signo (−6,2 % en 7W, +6,7 % en MAXN), y ahí sí hay un efecto del perfil de unos 6 %. Con una sola construcción por perfil no se puede separar del azar del builder.
- **D102 (confirmada por el usuario, 2026-12-17). P5 usa en todos los perfiles los engines oficiales (construidos en MAXN, manifest.json): un engine por modelo y precisión.** Motivos: salida idéntica bit a bit; la construcción nativa en 7W no es mejor en general (pierde un 17,5 % con batch 1); usar el mismo engine en todos los perfiles hace que la comparación entre perfiles no mezcle engines distintos. Limitación que se declarará: con batch 8 una construcción en 7W podría ser hasta un ~6 % más rápida [E: un solo engine], y el aviso de TensorRT sobre el cambio de dispositivo.
- DLA: aviso de "falling back to GPU" al construir. Irrelevante: no se pide DLA.

## Alcance y Paso 8 — Decisiones (2026-12-17)

- **Criterio de alcance (usuario, 2026-12-17):** en cada decisión se elige la opción más viable para un TFG; solo se consulta cuando la elección cambia lo que se puede defender en la memoria.
- **D103. Se suprime el Paso 9 (PTQ con PyTorch qnnpack en CPU); la CPU entra por ONNX Runtime.**
  - Motivos: (a) torch.ao cuantiza solo para CPU, y el objetivo del TFG es la GPU de la Jetson; (b) la pérdida de INT8 sin reentrenar ya está medida, y D95 mostró que depende del esquema de cuantización, no de la herramienta (ONNX Runtime reprodujo a TensorRT con una diferencia de 0,003 dB), y PyTorch usa el mismo esquema [I]; (c) la comparación con Unai sería cualitativa de todos modos (otros datos y otro modelo); (d) no está comprobado que el PyTorch de NVIDIA traiga cuantización en CPU, y no se toca el entorno.
  - Lo que se pierde: un dato directo PyTorch-CPU frente a TensorRT sobre el mismo modelo. Trabajo futuro, junto con QAT (D98).
  - Sustituto: el resumen del TFG pide caracterizar CPU y GPU. La ejecución en CPU se hace con ONNX Runtime (ya instalado) sobre el ONNX FP32 y el ONNX Q/DQ mixto que ya existen.
- **D104. Paso 8 reducido (paso8_medicion.py EXP-P4-paso8-v1).**
  - El instrumento está en medicion/medir.py (P2-4c-v1), no en P2/ (corregido).
  - **Hallazgo al leer medir.py [V]:** el parser de tegrastats lee el uso de cada núcleo de CPU y el de la GPU (GR3D_FREQ %), pero ResultadoMedicion y mediciones.csv no los guardan. Memoria: ram_pico_mb (tegrastats), cuda_max_alloc_mb (solo lo que ve PyTorch, más cuda_extra_mb) y engine_mb.
  - Solución viable: no se cambia medir.py ni el esquema de mediciones.csv (ya tiene filas de P3). El uso de CPU y GPU se calcula con las muestras del sampler dentro de la ventana de throughput, con un sampler propio que se pasa a medir_inferencia. P5 hará lo mismo.
  - gpu: medir_inferencia con unet16_resp_a0.3_s1 fp16, batch 1 y 32 (comparación con el Paso 7), y memoria de los engines oficiales y mixtos (plan y activaciones según TensorRT; el valor de cuda_extra_mb para P5).
  - cpu: calidad en test con ONNX Runtime en CPU optimizado (ORT_ENABLE_ALL) del FP32 y del INT8 mixto para w16, w4 y teacher; nodos del grafo optimizado (¿QLinearConv?); comparación con la simulación de D95 en w16 y w4. Después, medir_inferencia con la carga en CPU (w16, batch 1). medir_inferencia exige CUDA aunque la carga sea de CPU: los eventos de CUDA miden bien solo si la GPU está ociosa [I]; se controla con la latencia por perf_counter que medir.py ya calcula.

## Paso 8 — Resultados (2026-12-17 11:55-12:21, MAXN, lanzador VÁLIDO; paso8_medicion.py v1 parte gpu, v2 parte cpu)

Ficheros: P4_paso8_gpu.txt, P4_paso8_cpu.txt, P4_paso8_medir.csv, P4_paso8_memoria.csv, P4_paso8_cpu_calidad.csv, P4_paso8_ort_nodos.json. La v1 de la parte cpu falló por un error del script (UnboundLocalError, comparación en el bucle equivocado); corregido en v2. Incidencia de git en la Jetson (`git rm --cached -r`), deshecha con `git reset` antes de commitear; sin pérdida de ficheros.

- **medir_inferencia con TensorRT funciona [V]** (estado OK, cobertura de energía 1,000, sin throttling, sin huecos), unet16_resp_a0.3_s1 fp16:
  - batch 1: latencia p50 0,621 ms; throughput 1866,8 muestras/s; energía neta 1,53 mJ por muestra; P media 10,19 W.
  - batch 32: latencia p50 2,404 ms; throughput 13590 muestras/s; energía neta 0,88 mJ por muestra; P media 19,32 W.
  - Frente al Paso 7: la latencia de medir.py es un 15,7 % mayor con batch 1 y un 1,9 % con batch 32. El throughput reproduce el Paso 7 (1/1866,8 = 0,536 ms; 32/13590 = 2,355 ms). [I] Dos causas: medir.py sincroniza tras cada iteración (es la definición de latencia de D11; el Paso 7 encadenaba 300 sin sincronizar), y el engine se lanzó en el stream por defecto, lo que provoca el aviso de TensorRT "Using default stream in enqueueV3()" y sincronizaciones extra. No invalida nada, pero P5 debe usar un stream propio (ver D105).
- **Uso de CPU y GPU [V]:** GPU (GR3D) 92 % con batch 1 y 98 % con batch 32; CPU media de los 6 núcleos 16,9 %, con un núcleo al ~100 %. [I] Es el hilo de Python que lanza y espera la GPU (1 de 6 núcleos = 16,7 %). GR3D es fracción de tiempo con la GPU ocupada, no de unidades de cálculo usadas: 92 % no significa que el modelo aproveche la GPU.
- **Memoria [V]:** medir.py ve 14,06 MB de CUDA (14,04 MB de cuda_extra_mb = plan + activaciones, más los tensores de PyTorch); RSS del proceso unos 633 MB (librerías de PyTorch y TensorRT). Memoria de los engines según TensorRT (activaciones para el perfil de batch hasta 32) en P4_paso8_memoria.csv: w16 fp16 2,54 + 11,5 MB; teacher fp32 65,7 + 96 MB, fp16 33,1 + 46, int8 16,8 + 28; w4 de 3,4 a 6,4 MB en total.
- **CPU con ONNX Runtime 1.23.2, 6 hilos [V]:**
  - FP32: misma calidad que PyTorch (|L| ≤ 0,0016 dB en los 3 modelos).
  - INT8 mixto: L en test 0,2119 (w16), 0,1603 (w4) y 0,4367 dB (teacher), igual que TensorRT mixto (0,2114; 0,1628; 0,436). Diferencia con la simulación de D95 en la calidad: ≤ 0,0022 dB.
  - **Hallazgo: en CPU no hay INT8 real.** El grafo optimizado conserva los QuantizeLinear/DequantizeLinear y las convoluciones quedan como FusedConv en coma flotante; no aparece ningún QLinearConv. Por eso el INT8 en CPU es un 36 % más lento que el FP32 (latencia p50 4,37 frente a 3,22 ms, batch 1). [I] Causa probable: los Q/DQ están colocados al estilo de TensorRT (solo en las entradas de cada convolución) y ONNX Runtime necesita también un Q en la salida para fusionar en QLinearConv.
  - medir_inferencia vale para una carga de CPU [V]: los eventos de CUDA y perf_counter difieren 0,04 ms (igual que en GPU); GPU 0 %, CPU 100 % en los 6 núcleos.
  - **CPU frente a GPU (w16, batch 1) [V]:** la CPU FP32 tiene 5,2 veces más latencia (3,22 frente a 0,62 ms), 6,0 veces menos throughput y 10,9 veces más energía neta por muestra (16,6 frente a 1,53 mJ) que TensorRT FP16. El teacher en CPU tarda unos 32 ms por ejemplo (5000 en 162 s, lote 32).
- **D105. Consecuencias para P5.**
  - TensorRT se mide dentro de `with torch.cuda.stream(torch.cuda.Stream()):`, para que el "stream actual" que exige medir.py no sea el de por defecto.
  - cuda_extra_mb = plan_mb + activaciones_mb de P4_paso8_memoria.csv.
  - El uso de CPU y GPU se calcula con las muestras del sampler en la ventana de throughput (función uso_en_ventana de paso8_medicion.py); mediciones.csv no se toca.
  - CPU en P5: solo ONNX Runtime FP32 (6 hilos). El INT8 en CPU no se mide: con estos ONNX no es INT8 real. Generar un ONNX con el formato de ONNX Runtime (quantize_static) queda como trabajo futuro, junto con D103.

## Paso 10 — Figuras (2026-12-17; figuras_p4.py EXP-P4-paso10-v1)

- Se generan en el PC desde los CSV versionados, sin números a mano, en P4/figuras/ (PNG a 150 ppp y PDF vectorial para la memoria). Paleta categórica de referencia en orden fijo, validada (CVD adyacente ΔE ≥ 11,8; aviso de contraste en 4 tonos, compensado con etiquetas de valor directas). Coma decimal.
  - F1: L global en test por modelo y precisión (FP32, TF32, FP16, INT8 implícito, INT8 mixto), con los límites de 0,1 y 0,5 dB.
  - F2: L por grupo de SNR en test de los INT8 con pérdida apreciable (teacher implícito y mixto, w16 y w4 mixtos) y del w16 implícito (pérdida negativa a 20 dB).
  - F3: D95 en validación: solo pesos, solo activaciones, todo (w64, w16 KD resp., w4 sin KD).
  - F4: sensibilidad por capa (solo esa capa en INT8, validación), con las capas excluidas en D96 marcadas.
  - F5: memoria de los engines (plan + activaciones) por precisión, un panel por modelo con escala propia.
  - F6: (a) mismo engine en MAXN y 7W (Paso 7, indicativa); (b, c) w16 batch 1, latencia y energía neta, GPU TensorRT FP16 frente a CPU ONNX Runtime FP32 (Paso 8).
- Probado con las copias de los CSV recibidas; en el PC, F4 marca también las exclusiones del w4 y el teacher si están sus <run>_mixto.json.

## Avisos metodológicos abiertos

- **medir_inferencia con TensorRT no está validado (P2):** se resuelve en el Paso 8, con stream propio (D87).
- **Codificación con el lanzador:** antes de cualquier comando con p2_lanzar.sh, `export PYTHONUTF8=1`.
- **Placa reiniciada:** tras cualquier reinicio, el lanzador se usa SIN --ya-aplicado la primera vez (reaplica set_profile.sh).
- **INT8 implícito del w4 = FP16 (Hallazgo 1):** hay que declararlo en P5. El engine w4 "int8" oficial no aporta un punto INT8 real; el coste INT8 real del w4 solo lo dará el engine explícito.
- **Sobrecorriente (D86):** leer soctherm_oc antes y después de cada construcción oficial y de cada medida de coste.

## Pendientes

- Informe de resultados de EXP-P4 (cuando el usuario lo pida).
