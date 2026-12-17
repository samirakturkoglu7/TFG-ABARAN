<!-- Marcador de versión: EXP-P4-informe-v1 -->
# EXP-P4 · Informe de resultados

**Experimento 4: Cuantización de los modelos de denoising con TensorRT y efecto de la precisión numérica sobre la calidad**

Identificador: **EXP-P4**. Fecha de cierre: 2026-12-17.

Leyenda de fiabilidad: **[V]** verificado con salida pegada o CSV · **[E]** estimación · **[I]** inferencia o hipótesis (no medida).
Las tablas de la sección 5 están construidas con los CSV y salidas de la Jetson entregados durante la fase (las de test, directamente de `P4_calidad_variantes.csv`). Lo que falta o es débil está en la sección 7.

---

## 1. Título e identificador

EXP-P4, fase 4 de la campaña experimental del TFG "Optimización de modelos de IA en NVIDIA Jetson Orin Nano". Las decisiones siguen la numeración global (P3 cerró en D71): P4 usa **D72 a D105**. La bitácora completa está en `P4/analisis/EXP-P4_bitacora.md` (v18).

## 2. Objetivo y papel dentro del TFG

**Objetivo.** Convertir los 7 modelos de P3 en engines de TensorRT y medir qué le hace cada precisión a la calidad:
1. engines FP32, TF32, FP16 e INT8 de los 7 modelos representativos de P3, con su manifiesto (`engines/manifest.json`);
2. la pérdida de calidad de cada precisión en test, global y por SNR, frente a PyTorch FP32;
3. **dónde** se pierde la calidad en INT8: qué capas calcula TensorRT en INT8 y cuáles son sensibles;
4. una cuantización INT8 que funcione cuando la automática no basta (cuantización mixta);
5. dejar preparada la medida de P5: portabilidad de los engines entre perfiles, memoria de cada engine, instrumento validado con TensorRT y con CPU.

**Papel.** P3 produjo los modelos y su calidad; P4 produce **las versiones optimizadas** de esos modelos y su calidad. P5 medirá el coste (latencia, energía, memoria, uso de CPU y GPU) de esos mismos engines bajo distintos perfiles.

**Qué NO es esta fase.** No mide el coste de las precisiones: las latencias de las secciones 5.8 y 5.9 son controles de un solo modelo (w16 KD resp., FP16), no la caracterización, que es de P5. No hay QAT (D98) ni PTQ de PyTorch (D103).

## 3. Entorno exacto

| Elemento | Valor |
|---|---|
| Placa | NVIDIA Jetson Orin Nano (8 GB; 7620 MB visibles), GPU Orin cc 8.7, sin DLA [V] |
| Sistema | L4T R36.4.7, kernel 5.15.148-tegra [V] |
| Perfil | MAXN (`MAXN_SUPER`, ID 2): 6 núcleos a 1728 MHz, GPU 1020 MHz, EMC 3199 MHz, 4 TPC, ventilador pwm1 = 255, sin escritorio; aplicado y verificado con el lanzador P2-4a-v1 en cada sesión [V]. Paso 7 también en 7W (ID 3: 4 núcleos a 960 MHz, GPU 408 MHz, EMC 2133 MHz, 2 TPC) [V] |
| Python / PyTorch | 3.10.12; torch 2.5.0a0+872d972e41.nv24.08 (CUDA 12.6, cuDNN 9.3.0) [V] |
| TensorRT | 10.3.0.30, API de Python (trtexec 10.3 como contraste) [V] |
| Bibliotecas | numpy 1.26.4 (fijado), onnx 1.23.2, onnxruntime 1.23.2 (CPU), protobuf 7.37.0; instaladas en P4 con `--user`: polygraphy 0.53.6 y onnx-graphsurgeon 0.6.1 (pip freeze: solo esas 2 líneas cambian) [V] |
| No instalable | nvidia-modelopt 0.48.1: arrastraría torch 2.14 y la pila CUDA 13 (pip --dry-run) [V] |
| Instrumento | `medicion/medir.py` P2-4c-v1, sin modificar [V] |
| Builder | perfil de batch 1/8/32, WORKSPACE 1 GiB, timing cache persistente, ProfilingVerbosity DETAILED (D76 a D78, D83) |
| Temperatura ambiente | 23,5 °C **[E]** (estimación del usuario, sin termómetro) |
| PC de análisis | figuras con matplotlib (Paso 10) |

## 4. Metodología y decisiones justificadas

### 4.1 Modelos (D85, D97)
Los 7 modelos de P3 con su semilla representativa (la de mejora de SNR en test más cercana a la media de 3 semillas): `unet64_no_s2` (teacher), `unet16_{no_s1, resp_a0.3_s1, akd_b0.03_s3}` y `unet4_{no_s3, resp_a0.3_s3, akd_b0.03_s3}`. Además, solo para INT8, las otras 2 semillas de `unet16_resp_a0.3` y de `unet4_no` (D85), para ver si la pérdida depende de la semilla. No se amplió a todas las semillas (D97).

### 4.2 Construcción de los engines (D75 a D80, D83)
API de Python de TensorRT (D75), con trtexec solo como contraste. Un único perfil de batch 1/8/32 (D76). Precisiones (D80):

| precisión | flags | qué mide |
|---|---|---|
| fp32 | ninguno, TF32 desactivado | FP32 estricto: referencia numérica |
| tf32 | TF32 (valor por defecto de TensorRT) | lo comparable con PyTorch "FP32 con TF32 permitido" |
| fp16 | FP16, TF32 desactivado | el error de FP16 solo |
| int8 | INT8 + FP16, TF32 desactivado | despliegue realista: lo que no va en INT8 cae a FP16 |

Cada engine queda identificado por su SHA-256 en `manifest.json`, porque los bytes no se reproducen al reconstruir (D79, sección 5.1).

### 4.3 Métodos de cuantización (D74, PARADA 1; D88, D94, D96, PARADA 2)
Todo es **PTQ** (cuantización después de entrenar, sin tocar los pesos).
- **Implícita (principal, D74, D88):** TensorRT calibra con `IInt8EntropyCalibrator2` o `IInt8MinMaxCalibrator` y **decide él** qué capas van en INT8 (solo donde es más rápido). Obsoleta desde TensorRT 10.1, pero funciona en 10.3, la versión congelada.
- **Explícita (contraste, D74, D94):** nodos QuantizeLinear/DequantizeLinear (Q/DQ) propios insertados con onnx-graphsurgeon en la entrada y los pesos de las 23 convoluciones: activaciones por tensor (T/127), pesos por canal (max|w|/127). Umbrales propios en numpy: min-max, percentil 99,99 y entropía (KL). Obliga a TensorRT a usar INT8 en esas capas. Modelos: `unet16_resp_a0.3_s1` y `unet4_no_s3`; el teacher se añadió después de ver la validación, fuera de R1 (D92, declarado).
- **Mixta (PARADA 2, opción B, D96):** la explícita, pero quitando los Q/DQ (FP16) de las capas más sensibles, en orden voraz, hasta que la pérdida simulada en validación sea ≤ 0,25 dB (la mitad del límite de R2). La regla se fijó antes de ejecutarla y después de ver la sensibilidad por capa, que es lo que la motiva (declarado).

### 4.4 Calibración (D82)
1000 muestras de **train** (200 por tramo de SNR de 4 dB), semilla 20261215, índices versionados. Las mismas para todos los calibradores, métodos y modelos. Lotes de 8.

### 4.5 Reglas fijadas antes de construir (2026-12-15)
- **Signo.** L = mejora de SNR (PyTorch FP32 del mismo modelo y semilla) − mejora de SNR (engine), en dB. L > 0: el engine es peor.
- **R1 (calibrador, solo validación):** un calibrador por método, el de menor L media; desempates prefijados.
- **R2 (test):** PARADA 2 si un INT8 pierde más de 0,5 dB en el global; FP16 debe perder < 0,1 dB; se informa toda L > 0,03 dB.
- **R3 (numérica):** TensorRT fp32 frente a PyTorch FP32 estricto, diferencia ≤ 1e-4 (w16, w64) y ≤ 1e-3 (w4); árbitro en float64 si se supera.
- **Protección del test (D84, D89):** ningún INT8 se ejecuta en test antes de elegir el calibrador en validación; las comprobaciones numéricas de INT8 se hacen en validación.
- **Cambio declarado (D100, antes del test, después de la validación):** R2 se restringió a los INT8 que se van a usar (implícito con entropía y los 3 mixtos). Los descartados en validación (min-max y explícitos con todas las capas en INT8) se evaluaron e informaron, pero no paraban, porque parar no cambiaba ninguna decisión. "Oficial" (filas en `modelos/calidad.csv`) = semilla representativa de P3.

### 4.6 Diagnóstico de la pérdida (D91, D95)
- **Inspector por capa (Paso 5, adelantado por D91):** qué tipo de dato calcula cada una de las 23 convoluciones en cada engine.
- **D95, en CPU y en validación:** (A) el mismo ONNX Q/DQ simulado de forma ideal con ONNX Runtime sin optimizaciones, para saber si la pérdida es del esquema o de TensorRT; (B) cuantizar solo pesos, solo activaciones, o una sola capa cada vez.

### 4.7 Portabilidad entre perfiles (D101, D102)
El engine FP16 del w16 KD resp. construido en MAXN se ejecuta en 7W y al revés, con dos controles: reconstrucción en MAXN sin timing cache (A0) y construcción en 7W con la caché de MAXN (BC). Dos reinicios (el cambio de grupo de TPC lo exige, EXP-P1). Criterio fijado antes: portable = salida idéntica bit a bit.

### 4.8 Preparación de la medida de P5 (D103 a D105)
- **D103:** se suprime la PTQ de PyTorch en CPU (qnnpack) del plan inicial: cuantiza solo para CPU, y el objetivo es la GPU; la pérdida de INT8 ya está medida y D95 mostró que depende del esquema, no de la herramienta. La CPU entra por ONNX Runtime.
- **D104:** se comprueba `medir_inferencia` con un engine de TensorRT y con una carga de CPU, se mide la memoria de cada engine según TensorRT y se calcula el uso de CPU y GPU desde las muestras de tegrastats (medir.py las lee pero no las guarda en `mediciones.csv`).
- **Criterio de alcance (usuario, 2026-12-17):** en cada decisión, la opción más viable para un TFG. Por eso el Paso 8 se redujo (sección 7).

## 5. Resultados

### 5.1 Numérica de FP32, TF32 y FP16 (Pasos 3a y 3b; 500 señales de test, solo comprobación) [V]
- **21 engines** construidos sin eventos de sobrecorriente durante la construcción. Tamaño del plan: teacher 65,7 MB (fp32), 33,1 (fp16); w16 4,60 / 2,54 MB; w4 0,56 / 0,55 MB.
- **R3 cumple en los 7 modelos:** TensorRT fp32 frente a PyTorch estricto, 1,2e-5 a 5,2e-5 (w16, w64) y hasta 5,3e-4 en `unet4_no_s3` (umbral 1e-3). Contra float64, en `unet4_no_s3` tres implementaciones FP32 independientes (PyTorch CPU, ONNX Runtime, TensorRT) se alejan 4,3e-4 a 4,9e-4: la sensibilidad está en ese modelo concreto, no en un runtime [I]. `unet4_akd` no la tiene (3e-5).
- **Determinismo (D79):** reconstruir el engine da otro SHA-256 (y sin caché, una capa menos), pero la salida es idéntica bit a bit. trtexec da la misma salida que la API.
- **TF32 y FP16 elemento a elemento:** peor valor frente a float64 de 1,5e-2 a 2,8e-1 (TF32) y de 5e-2 a 5,7e-1 (FP16, los mayores en w4). Es el peor de 512 000 valores; la calidad está en 5.7.

### 5.2 INT8 implícito en validación y elección del calibrador (Paso 4a; 5000 señales) [V]

| modelo | int8 entropía | int8 min-max |
|---|---|---|
| unet64_no_s2 | 0,2618 | **4,8484** |
| unet16_no_s1 | 0,0003 | 0,1066 |
| unet16_resp_a0.3_s1 | 0,0042 | 0,9597 |
| unet16_akd_b0.03_s3 | 0,0007 | 0,0014 |
| unet4 (3 modelos) | 0,0031 a 0,0039 | igual que entropía |

- **R1: entropía** (L media 0,040 frente a 0,847 dB). Es el INT8 oficial.
- **Min-max es catastrófico en los modelos grandes:** el teacher pierde 4,85 dB y en el tramo de 16-20 dB su salida es peor que la entrada. Causa [V, Paso 5]: activaciones con valores atípicos, sobre todo en el decodificador; el umbral de min-max llega a ser 14 veces el de entropía (teacher 117,9 frente a 8,6), lo que hace el escalón INT8 14 veces más grueso. En `unet16_akd`, cuyo cociente es solo 2,1, min-max casi no pierde.
- **La pérdida crece con la SNR de entrada** (teacher: 0,05 dB a 0-4 dB, 0,84 dB a 16-20 dB) [V]. [I] El error de cuantización actúa como un suelo de ruido casi fijo en la salida: con SNR alta el error del modelo es pequeño y ese suelo pesa más.

### 5.3 Qué capas calcula TensorRT en INT8 (Paso 5, inspector) [V]

| engine | convoluciones en INT8 (de 23) |
|---|---|
| int8 implícito del teacher | **23** |
| int8 implícito de los w16 | **4** (decoders.0 y decoders.1) |
| int8 implícito de los w4 | **0** (asignación idéntica al engine fp16) |
| explícitos y mixtos | 23 y 18 respectivamente (las excluidas, en FP16 o FP32) |

- **El "INT8 implícito" del w4 es en realidad FP16.** Por eso entropía y min-max dan resultados idénticos en los w4 (también en las semillas de D85).
- **La pérdida del INT8 implícito no es comparable entre modelos:** que el teacher pierda más se debe en buena parte a que es el único con todas sus capas en INT8. Es el argumento central para haber hecho también la cuantización explícita (D74).

### 5.4 INT8 explícito con todas las capas y diagnóstico D95 (validación) [V]

| modelo | explícito min-max | percentil 99,99 | entropía propia | implícito entropía |
|---|---|---|---|---|
| unet16_resp_a0.3_s1 | 7,55 | 6,79 | 2,05 | 0,004 (4 capas INT8) |
| unet4_no_s3 | 17,75 | 11,81 | 2,80 | 0,003 (0 capas INT8) |
| unet64_no_s2 | 4,91 | 2,60 | 0,74 | 0,26 (23 capas INT8) |

- **TensorRT no añade pérdida:** la simulación ideal en ONNX Runtime da la misma L que TensorRT (diferencia máxima 0,003 dB en los 9 casos). La pérdida es del **esquema** de cuantización (F3).
- **Es de las activaciones, no de los pesos:** cuantizar solo los pesos pierde 0,03 (w16), 0,15 (w4) y −0,01 dB (teacher); solo las activaciones, casi todo (F3).
- **Las capas sensibles son las de resolución completa (1024 muestras), al principio y al final de la red:** encoders.0 red.3, decoders.3 red.0 y red.3, y la cabeza; las 12 capas centrales pierden menos de 0,03 dB cada una (F4). Ejemplos: w16 decoders.3 red.3 1,38 dB; w4 decoders.3 red.0 1,41 dB. [I] Las últimas capas escriben casi directamente la señal de salida.
- **El caso del teacher (0,74 explícito frente a 0,26 implícito con las mismas 23 capas en INT8)** se explicó en D96: eran los umbrales. Con los de la caché de TensorRT, el explícito pierde 0,23 dB. Ninguno de los dos cálculos de entropía (el propio y el de TensorRT) es mejor en todos los modelos.

### 5.5 Cuantización mixta (D96, validación) [V]

| modelo | umbrales | capas protegidas (FP16) | L val simulada | L val TensorRT | L 16-20 dB |
|---|---|---|---|---|---|
| unet16_resp_a0.3_s1 | propios | 5: decoders.3 red.3 y red.0, cabeza, encoders.1 red.3, encoders.2 red.3 | 0,21 | 0,208 | 0,305 |
| unet4_no_s3 | TensorRT | 5: decoders.3 red.0, cabeza, encoders.0 red.3, decoders.3 red.3, subidas.3 | 0,15 | 0,150 | 0,317 |
| unet64_no_s2 | TensorRT | 0 (23/23 en INT8) | 0,23 | 0,228 | **0,801** |

Con 5 de 23 capas en FP16, los students en INT8 real pasan de 2 a 3 dB de pérdida a 0,15-0,21 dB. Los efectos de proteger capas no se suman (en el w4, proteger la 2.ª y 3.ª capa casi no ayuda y la 4.ª baja la pérdida de golpe) [V]; [I] los errores de decoders.3 red.0 y red.3 se encadenan.

### 5.6 Semillas adicionales (D85; validación y test) [V]
Con entropía, las 3 semillas pierden ≤ 0,01 dB en validación y entre −0,017 y +0,009 dB en test; con min-max, el w16 KD resp. pierde de 0,96 a 1,46 dB (val) y de 1,05 a 1,57 dB (test) según la semilla. Lo medido con la semilla representativa se repite en las otras dos.

### 5.7 Calidad en test (Paso 6; 5000 señales, 1000 por grupo; referencia `calidad.csv`) [V]
La referencia PyTorch recalculada coincide con `calidad.csv` en ≤ 5e-5 dB. **No hubo PARADA 2.**

**L global en test (dB)** (F1):

| modelo | mejora ref. (dB) | FP32 | TF32 | FP16 | INT8 implícito (oficial) | INT8 mixto |
|---|---|---|---|---|---|---|
| unet64_no_s2 | 6,0537 | +0,0002 | −0,0009 | +0,0002 | **+0,4627** | +0,4360 |
| unet16_no_s1 | 5,9909 | +0,0001 | −0,0003 | +0,0004 | −0,0047 | |
| unet16_resp_a0.3_s1 | 6,0306 | −0,0004 | −0,0021 | −0,0005 | −0,0165 | +0,2114 |
| unet16_akd_b0.03_s3 | 6,0060 | +0,0001 | +0,0000 | +0,0000 | +0,0008 | |
| unet4_no_s3 | 5,4175 | +0,0000 | +0,0023 | +0,0036 | +0,0036 | +0,1628 |
| unet4_resp_a0.3_s3 | 5,4705 | +0,0000 | +0,0013 | +0,0044 | +0,0044 | |
| unet4_akd_b0.03_s3 | 5,4638 | −0,0001 | +0,0002 | +0,0046 | +0,0046 | |

- **FP32, TF32 y FP16 no pierden calidad:** |L| ≤ 0,0046 dB global y ≤ 0,0137 dB en cualquier grupo (FP16 cumple < 0,1 dB en los 7).
- **INT8 implícito:** los students pierden ≤ 0,005 dB (en el w4 porque no hay INT8; en el w16 porque solo hay 4 capas). El teacher pierde 0,46 dB: pasa R2 por poco.
- **INT8 mixto:** 0,21 (w16), 0,16 (w4) y 0,44 dB (teacher).

**L por grupo de SNR en test (dB)** (F2):

| engine | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB | global |
|---|---|---|---|---|---|---|
| teacher, INT8 implícito | +0,0484 | +0,0615 | +0,1080 | +0,2529 | **+1,8425** | +0,4627 |
| teacher, INT8 mixto | +0,0246 | +0,0335 | +0,0748 | +0,1977 | **+1,8494** | +0,4360 |
| w16 KD resp., INT8 mixto | +0,2286 | +0,1628 | +0,1621 | +0,2459 | +0,2580 | +0,2114 |
| w4 sin KD, INT8 mixto | +0,0474 | +0,0656 | +0,1111 | +0,1920 | +0,3979 | +0,1628 |
| w16 KD resp., INT8 implícito | +0,0025 | +0,0043 | +0,0068 | +0,0121 | −0,1080 | −0,0165 |
| w16 sin KD, INT8 implícito | +0,0003 | +0,0011 | +0,0015 | +0,0026 | −0,0288 | −0,0047 |

- **Teacher a 20 dB:** pierde 1,84 dB. La desviación típica de la mejora en ese grupo sube de 0,48 dB (PyTorch) a 2,11 dB (INT8) y el MSE pasa de 1,55e-3 a 2,70e-3 [V]. [I] Unos pocos ejemplos se degradan mucho, no todos un poco. En validación, el tramo de 16-20 dB mezcla SNR y diluye el efecto (0,84 dB); por eso el global en test (0,46) es mayor que en validación (0,26).
- **Pérdidas negativas a 20 dB en los w16 implícitos:** en `unet16_resp_a0.3_s1` la desviación típica a 20 dB baja de 0,85 a 0,39 dB [V]. [I] La referencia tiene ahí unos pocos ejemplos que fallan, y el recorte de INT8 los corrige por casualidad. No es una mejora del modelo.
- **Descartados en validación, confirmados en test:** min-max implícito (teacher 4,87; w16 KD resp. 1,05; w16 sin KD 0,12 dB) y explícitos con todas las capas (entropía: 2,29 / 3,09 / 0,84 dB en w16, w4 y teacher; percentil y min-max, de 2,7 a 17,9 dB).

### 5.8 Portabilidad MAXN y 7W (Paso 7; w16 KD resp. FP16) [V]
- **Los 4 engines dan la misma salida bit a bit** en los dos perfiles, entre sesiones y entre engines; L = −0,0005 dB en los 12 casos.
- La caché de tiempos de MAXN se acepta en 7W y arrastra sus tácticas (BC rinde como A, ≤ 0,5 %).
- **Latencia indicativa** (eventos de CUDA, 300 inferencias encadenadas; dispersión < 0,1 %; deriva entre sesiones ≤ 0,35 %): el engine oficial en 7W es 2,34 veces más lento con batch 1, 3,46 con batch 8 y 3,95 con batch 32 (F6a). El engine construido en 7W (B) es un 17,5 % más lento con batch 1 y un 7,3 % más rápido con batch 32, **igual en MAXN que en 7W**: es otra elección de tácticas del builder, no un efecto del perfil. Solo con batch 8 cambia de signo (unos 6 %).
- **D102 (confirmada):** P5 usa los mismos engines oficiales en todos los perfiles.

### 5.9 medir_inferencia con TensorRT y con CPU (Paso 8; w16 KD resp.; MAXN) [V]

| | GPU TensorRT FP16, batch 1 | GPU TensorRT FP16, batch 32 | CPU ONNX Runtime FP32, batch 1 | CPU ONNX Runtime "INT8" mixto, batch 1 |
|---|---|---|---|---|
| estado | OK | OK | OK | OK |
| latencia p50 | 0,621 ms | 2,404 ms | 3,221 ms | 4,365 ms |
| throughput | 1867 señales/s | 13590 señales/s | 311 señales/s | 230 señales/s |
| energía neta por señal | 1,53 mJ | 0,88 mJ | 16,58 mJ | 21,71 mJ |
| potencia media | 10,19 W | 19,32 W | 12,50 W | 12,34 W |
| uso de GPU (GR3D) | 92 % | 98 % | 0 % | 0 % |
| uso de CPU (media de 6 núcleos) | 16,9 % (un núcleo al ~100 %) | 16,9 % | 100 % | 100 % |

- **El instrumento funciona con TensorRT y con CPU:** cobertura de energía 1,000, sin throttling ni huecos; eventos de CUDA y reloj de la CPU difieren 0,04 ms en los cuatro casos.
- **CPU frente a GPU (w16, batch 1):** la CPU tiene 5,2 veces más latencia y gasta 10,9 veces más energía neta por señal (F6b, F6c).
- **Calidad en CPU (test):** FP32 igual que PyTorch (|L| ≤ 0,0016 dB); el INT8 mixto, igual que TensorRT (0,2119 / 0,1603 / 0,4367 dB frente a 0,2114 / 0,1628 / 0,4360).
- **En CPU no hay INT8 real:** el grafo optimizado conserva los Q/DQ y las convoluciones quedan en coma flotante (ningún QLinearConv) [V]. Por eso el "INT8" en CPU es un 36 % más lento que el FP32. [I] ONNX Runtime necesita también un Q a la salida de cada convolución para fusionarla; los Q/DQ están colocados como los quiere TensorRT.
- **La latencia de medir.py con batch 1 es un 16 % mayor que la del Paso 7** (0,621 frente a 0,536 ms); el throughput sí la reproduce (1/1867 = 0,536 ms). [I] Por la sincronización de cada iteración (es la definición de latencia) y porque el engine se lanzó en el stream por defecto, en contra de D87 (error de este paso, sección 7).
- **Uso de CPU:** el núcleo al 100 % con la GPU es [I] el hilo de Python que lanza y espera a la GPU. GR3D mide tiempo ocupado, no aprovechamiento de la GPU.

### 5.10 Memoria de los engines según TensorRT (Paso 8; activaciones para batch hasta 32) [V] (F5)

| modelo | FP32 | TF32 | FP16 | INT8 implícito | INT8 mixto |
|---|---|---|---|---|---|
| unet64_no_s2 | 65,7 + 96,0 = 161,7 MB | 157,8 | 79,1 | 44,8 | 41,0 |
| unet16_resp_a0.3_s1 | 4,6 + 23,0 = 27,6 MB | 27,5 | 14,0 | 10,4 | 11,2 |
| unet4_no_s3 | 0,56 + 5,0 = 5,6 MB | 6,4 | 5,3 | 4,1 | 3,4 |

(pesos del plan + activaciones; el resto de modelos en `P4_paso8_memoria.csv`). La memoria de activaciones pesa más que los pesos en los students. El proceso completo ocupa unos 633 MB de RSS, sobre todo librerías.

### 5.11 Figuras (Paso 10, `P4/figuras/`, PNG y PDF)
F1 pérdida por precisión (test) · F2 pérdida por SNR (test) · F3 pesos frente a activaciones (validación) · F4 sensibilidad por capa (validación) · F5 memoria de los engines · F6 portabilidad (indicativa) y CPU frente a GPU.

## 6. Interpretación

**¿Cuánta calidad cuesta optimizar con TensorRT?** En FP32, TF32 y FP16, nada que se pueda medir: menos de 0,005 dB, frente a los 0,03 dB del efecto del KD en P3 [V]. FP16 es "gratis" en calidad en los 7 modelos y reduce la memoria del engine a la mitad. El coste en calidad aparece solo con INT8.

**¿Funciona INT8 sin reentrenar?** Depende de qué se llame INT8. La calibración automática (implícita) "funciona" en los students porque TensorRT casi no usa INT8 en ellos (4 capas en el w16, ninguna en el w4); en el teacher, el único con todo en INT8, pierde 0,46 dB [V]. Cuando se obliga a usar INT8 en todas las capas, los students pierden de 2 a 3 dB y la causa es el esquema (activaciones por tensor en las capas de resolución completa), no TensorRT [V]. Protegiendo 5 de 23 capas en FP16 (cuantización mixta) la pérdida baja a 0,15-0,21 dB sin reentrenar [V]. Es decir: PTQ basta, pero **mixta**, y hay que saber qué capas proteger.

**¿Dónde se pierde?** En las capas que trabajan a resolución completa, al principio y al final de la U-Net, y a SNR alta [V]. [I] Una lectura coherente: el error de redondeo de INT8 se comporta como un suelo de ruido casi fijo en la salida; cuando la señal de entrada ya está limpia (20 dB) ese suelo es comparable a lo que el modelo tenía que corregir. Por eso un resultado global aceptable (teacher 0,46 dB) esconde un grupo malo (1,84 dB a 20 dB): **la pérdida de INT8 debe darse por SNR, no solo en global**.

**¿Compensa cuantizar el modelo grande o usar uno pequeño?** El pequeño. El teacher en INT8 da una mejora de 5,59 dB, por debajo de los tres w16 en FP16 (5,99 a 6,03 dB) [V, de la tabla 5.7], y su engine INT8 ocupa 45 MB frente a 14 MB del w16 FP16 [V]. Reducir el tamaño (P3) comprime mejor que cuantizar el teacher, al menos en calidad y memoria; el coste en tiempo y energía lo medirá P5.

**¿Importa la CPU?** Como referencia, sí: en el w16 la GPU con TensorRT FP16 tiene 5 veces menos latencia y 11 veces menos energía por señal que la CPU con ONNX Runtime FP32 [V]. Y la CPU deja una lección útil: el "INT8" en CPU fue más lento que el FP32 porque ONNX Runtime no tenía kernels INT8 para ese formato [V]. **Cuantizar no acelera por sí solo: hace falta que el motor tenga kernels INT8 para esa forma del grafo**, y TensorRT en la GPU decide además, capa a capa, si le compensa usarlos.

## 7. Limitaciones y amenazas a la validez

1. **Una semilla por configuración en las comparaciones entre tipos de KD** (D97). Solo `unet16_resp_a0.3` y `unet4_no` tienen 3 semillas en INT8; las conclusiones sobre KD frente a cuantización no separan el efecto del KD del de la semilla.
2. **Reglas añadidas después de ver datos, declaradas:** el teacher en el explícito (D92), la regla mixta (D96, tras la sensibilidad por capa) y el alcance de R2 en test (D100, tras la validación y antes del test). Ninguna se fijó mirando el test.
3. **R2 sobre el global.** Con el criterio por grupo, el teacher en INT8 (implícito y mixto) no pasaría a 20 dB (1,84 dB). Se informa, no se oculta.
4. **Implícito obsoleto y no comparable entre modelos.** El calibrador implícito está marcado como obsoleto desde TensorRT 10.1, y TensorRT decide cuántas capas van en INT8 (23, 4 o 0). El INT8 implícito del w4 es FP16 en la práctica: P5 debe declararlo así.
5. **Entropía propia distinta de la de NVIDIA.** El cálculo de umbrales propio sigue el mismo principio que el de TensorRT, pero no es idéntico; ninguno domina en todos los modelos.
6. **Sensibilidad medida en 1000 señales de validación** (resolución ≈ ±0,03 dB) y con umbrales propios; el orden de la regla mixta podría cambiar con otro conjunto.
7. **La causa de A3** (por qué `unet4_no_s3` amplifica el redondeo de FP32) queda abierta; el candidato (activaciones grandes antes de la resta residual) no se ha comprobado.
8. **Paso 8 reducido** por el criterio de alcance: no se hizo el control del perfil de batch (D76: engines de batch fijo frente a 1/8/32), ni el contraste de tiempos con trtexec, ni la sonda de coste por precisión. Esos datos son de P5.
9. **Error propio en el Paso 8:** la medida con TensorRT se hizo en el stream por defecto, sin aplicar D87, y TensorRT avisó de sincronizaciones extra. No afecta al throughput ni a la energía de throughput [I], pero sí a la latencia de batch 1. P5 debe aplicar D87.
10. **Latencias del Paso 7 indicativas** (un solo engine por perfil, sin el instrumento de P2); el efecto de ~6 % con batch 8 no se separa del azar del builder.
11. **Aviso de TensorRT sin explicar:** "Using an engine plan file across different models of devices" aparece incluso con el engine oficial en el perfil en que se construyó. No cambia la salida.
12. **INT8 en CPU no medido:** con los ONNX de estilo TensorRT, ONNX Runtime no usa kernels INT8. Un ONNX con el formato de ONNX Runtime (quantize_static) queda como trabajo futuro.
13. **Sobrecorriente:** el contador `soctherm_oc` subió en varias sesiones durante inferencias del teacher en TF32 y FP16 con batch 32 (P4 Pasos 3 y 4), nunca durante una construcción. No afecta a la calidad; sí a cualquier medida de coste del teacher (D86).
14. **Sin QAT ni PTQ de PyTorch** (D98, D103): la comparación directa con el método de Unai es cualitativa.
15. **Temperatura ambiente estimada** (23,5 °C, sin termómetro).

### Declaraciones para la memoria

1. **Qué es INT8 aquí.** "Toda la cuantización es post-entrenamiento (PTQ) con TensorRT 10.3. En modo implícito, TensorRT decide qué capas calcula en INT8 y en estos modelos eligió 23 de 23 convoluciones en el teacher, 4 en los w16 y ninguna en los w4; el 'INT8 implícito' del w4 es, en la práctica, FP16. La cuantización explícita con nodos Q/DQ fuerza INT8 en las capas elegidas."
2. **Reglas a posteriori.** "El criterio de parada (R2) y el de calidad de FP16 se fijaron antes de construir ningún engine. La inclusión del teacher en el contraste explícito, la regla de cuantización mixta y la restricción de R2 a los engines candidatos se decidieron después de ver la validación y antes de usar el test, y se declaran como tales."
3. **Pérdida por SNR.** "La pérdida global del teacher en INT8 (0,46 dB) cumple el límite de 0,5 dB, pero a SNR de entrada de 20 dB llega a 1,84 dB. Las pérdidas de INT8 se presentan por grupo de SNR."
4. **Pérdidas negativas.** "Algunos engines INT8 de los w16 mejoran la referencia a 20 dB (hasta −0,11 dB). Se interpreta como un efecto sobre unos pocos ejemplos con error alto en la referencia, no como una mejora del modelo."
5. **Origen de la pérdida.** "La simulación ideal de la cuantización en ONNX Runtime reproduce la pérdida de TensorRT con una diferencia de 0,003 dB: la pérdida es del esquema de cuantización (activaciones por tensor), no de TensorRT."
6. **Portabilidad.** "Los engines se construyeron en MAXN y se usan sin reconstruir en todos los perfiles: la salida es idéntica bit a bit en MAXN y en 7W. Una construcción nativa en 7W no fue más rápida en general (17,5 % más lenta con batch 1, 7,3 % más rápida con batch 32, igual en ambos perfiles)."
7. **CPU.** "La ejecución en CPU se hizo con ONNX Runtime FP32. El ONNX con Q/DQ no se ejecuta en INT8 real en ONNX Runtime (no se fusionan las convoluciones), así que no se presenta un dato de INT8 en CPU."
8. **Alcance.** "No se hizo QAT ni cuantización con PyTorch: la cuantización mixta sin reentrenar cumplió el objetivo, QAT cambiaría los pesos que comparan P3 a P5, y la cuantización de PyTorch solo genera modelos para CPU. Quedan como trabajo futuro."

## 8. Preguntas probables del tribunal

1. **¿Por qué TensorRT y no la cuantización de PyTorch?** Porque el objetivo es la GPU de la Jetson y TensorRT es el motor de inferencia de NVIDIA para ella. La cuantización de PyTorch (torch.ao) genera modelos para CPU. Y la pérdida no depende de la herramienta, sino del esquema (D95, 0,003 dB).
2. **¿Por qué usaste el modo implícito si está obsoleto?** Porque funciona en la versión congelada (10.3), es lo que haría un usuario típico y Model Optimizer no era instalable sin romper el entorno. Precisamente por sus limitaciones se hizo también la cuantización explícita.
3. **¿Por qué el w4 "en INT8" pierde lo mismo que en FP16?** Porque TensorRT no puso ninguna capa en INT8 [V, inspector]; [I] con tan pocos canales, sus kernels INT8 no compensan.
4. **¿Por qué min-max es tan malo?** Por los valores atípicos de las activaciones del decodificador: min-max los usa como umbral y el escalón INT8 se vuelve hasta 14 veces más grueso. Entropía recorta esos picos.
5. **¿Cómo sabes que la pérdida no es un fallo de TensorRT?** Porque la misma red con la cuantización simulada en ONNX Runtime pierde lo mismo (0,003 dB de diferencia en 9 casos).
6. **¿Por qué la cuantización mixta y no QAT?** Con 5 de 23 capas en FP16 la pérdida ya baja a 0,15-0,21 dB, por debajo del objetivo; QAT cambiaría los pesos de P3 y no era instalable con las herramientas de NVIDIA. En el trabajo previo de Unai, QAT perdió más que PTQ.
7. **¿No es "hacer trampa" elegir qué capas proteger después de medir?** Se eligieron en validación, con una regla voraz escrita antes de ejecutarla, y el test se usó una sola vez. Se declara que la regla es posterior al diagnóstico.
8. **¿Por qué el teacher pierde más en test que en validación?** Porque el test tiene un grupo exacto de 20 dB, donde la pérdida se concentra (1,84 dB); en validación el tramo de 16-20 dB la diluye (0,84 dB).
9. **¿Cómo puede un engine INT8 ser mejor que el modelo original?** No lo es: a 20 dB la referencia tiene unos pocos ejemplos que fallan y el recorte de INT8 los corrige por casualidad; la desviación típica baja de 0,85 a 0,39 dB. El efecto global es de −0,017 dB.
10. **¿Hay que construir un engine para cada modo de energía?** No: la salida es idéntica y un engine construido en 7W no es más rápido en general. Se usa el mismo engine en todos los perfiles (D102).
11. **¿Por qué un engine reconstruido tiene otro SHA-256 si da lo mismo?** TensorRT elige tácticas cronometrando y los bytes cambian; el cálculo, no (salida idéntica bit a bit). Por eso cada engine se identifica por su SHA-256 en el manifiesto.
12. **¿Qué conviene más: cuantizar el teacher o usar un student?** El student: el teacher en INT8 (5,59 dB de mejora) queda por debajo de los w16 en FP16 (5,99 a 6,03 dB) y ocupa más memoria (45 frente a 14 MB).
13. **¿Por qué el INT8 fue más lento que el FP32 en CPU?** Porque ONNX Runtime no convirtió las convoluciones a INT8 (el formato Q/DQ estaba pensado para TensorRT) y además tiene que cuantizar y descuantizar. Cuantizar sin kernels INT8 no acelera.
14. **¿Cuánto más eficiente es la GPU que la CPU?** En el w16 con batch 1: 5,2 veces menos latencia y 10,9 veces menos energía neta por señal (TensorRT FP16 frente a ONNX Runtime FP32). La caracterización completa es de P5.

## 9. Glosario

- **TensorRT:** motor de inferencia de NVIDIA; convierte un ONNX en un **engine** (plan) optimizado para una GPU concreta.
- **Engine / plan:** el modelo compilado por TensorRT. **Táctica:** la implementación de una capa que el builder elige cronometrando. **Timing cache:** fichero con esos tiempos, para reutilizarlos.
- **Perfil de optimización (batch 1/8/32):** tamaños de lote mínimo, óptimo y máximo para los que se construye el engine.
- **FP32, TF32, FP16, INT8:** coma flotante de 32 bits; formato de 19 bits de los tensor cores; coma flotante de 16 bits; entero de 8 bits.
- **Cuantización:** representar pesos y activaciones con enteros (aquí INT8) y una **escala**; el **umbral** T fija el rango que se representa (escala = T/127).
- **PTQ / QAT:** cuantizar después de entrenar / entrenar simulando la cuantización.
- **Calibración:** pasar datos de entrenamiento por la red para elegir los umbrales. **Min-max:** el máximo observado. **Percentil:** un valor alto que descarta los extremos. **Entropía (KL):** el umbral que menos cambia la distribución.
- **Implícita / explícita:** TensorRT decide qué capas van en INT8 / el ONNX trae nodos **Q/DQ** (QuantizeLinear y DequantizeLinear) que lo imponen. **Mixta:** explícita con algunas capas en FP16.
- **Por tensor / por canal:** una escala para todo el tensor / una por canal de salida de los pesos.
- **Activaciones:** las salidas intermedias de cada capa. **Pesos:** los parámetros aprendidos.
- **Sensibilidad por capa:** pérdida al cuantizar solo esa capa.
- **Pérdida L:** mejora de SNR del modelo original menos la del engine, en dB (positiva = peor).
- **Inspector:** herramienta de TensorRT que lista las capas del engine y su tipo de dato.
- **Stream de CUDA:** cola de trabajo de la GPU; el de por defecto añade sincronizaciones.
- **GR3D:** porcentaje de tiempo con la GPU ocupada según tegrastats.
- **ONNX Runtime:** motor de inferencia de Microsoft; aquí, en CPU. **QLinearConv:** su convolución INT8.
- **soctherm_oc:** contadores de eventos de sobrecorriente de la placa.
- **MAXN / 7W:** perfiles de potencia de la Jetson (4 TPC / 2 TPC).

## 10. Ficheros generados y cómo los usan las fases siguientes

| Fichero | Contenido | Uso en P5 y siguientes |
|---|---|---|
| `engines/*.engine` (no versionados) y `engines/manifest.json` | 21 engines fp32/tf32/fp16, 22 int8 implícitos (con semillas D85), 9 explícitos y 3 mixtos; SHA-256, flags, tiempos, sobrecorriente | **engines a medir**; se identifican por SHA-256 |
| `engines/calib/calib_indices.json`, `*.cache`, `*_qdq_umbrales.json`, `*_mixto.json`, `seleccion_calibrador.json` | calibración, umbrales y reglas | reconstruir los INT8 de forma determinista |
| `modelos/calidad.csv` (filas `runtime=tensorrt`) | calidad oficial en test de los 7 modelos en fp32/tf32/fp16/int8 | cruzar con latencia y energía en P5 |
| `P4/resultados/P4_calidad_variantes.csv` | calidad de todos los engines (val y test), con método, calibrador y SHA-256 | mixtos, semillas, descartados |
| `P4/resultados/P4_paso5_*.csv`, `capas/` | precisión de cada convolución por engine, pesos y rangos | qué es INT8 de verdad en cada engine |
| `P4/resultados/P4_diag_*.csv`, `P4_mixto_*.csv` | diagnóstico D95 y pasos de la regla mixta | figuras F3 y F4 |
| `P4/resultados/P4_paso7_*` | portabilidad MAXN/7W | D102 |
| `P4/resultados/P4_paso8_memoria.csv` | pesos y activaciones de cada engine | **`cuda_extra_mb` en P5** |
| `P4/resultados/P4_paso8_*` (medir, cpu_calidad, ort_nodos) | instrumento con TensorRT y CPU | referencia de P5 |
| `P4/onnx_semillas/` | ONNX de las semillas de D85 | auditoría |
| `P4/*.py` | construir_engines, comprobar_r3, cuantizar_implicito, cuantizar_explicito, informe_capas, diagnostico_qdq, mixto_qdq, semillas_d85, evaluar_engines, portabilidad_7w, paso8_medicion, figuras_p4 | reproducir y auditar P4 |
| `P4/figuras/F1` a `F6` (PNG y PDF) | figuras | memoria y defensa |
| `P4/analisis/EXP-P4_bitacora.md`, `EXP-P4_informe.md` | bitácora y este informe | consulta y defensa |

**Convenciones que P5 debe respetar (D86, D87, D102, D105):**
- Los mismos engines del manifiesto en todos los perfiles; el INT8 oficial es el implícito con entropía; los mixtos van aparte (`metodo = mixta`) y son el único INT8 real de los students.
- TensorRT se mide dentro de `with torch.cuda.stream(torch.cuda.Stream()):`.
- `cuda_extra_mb` = plan + activaciones de `P4_paso8_memoria.csv`.
- El uso de CPU y GPU se calcula con las muestras del sampler en la ventana de throughput (`uso_en_ventana` de `paso8_medicion.py`); `mediciones.csv` no se modifica.
- `soctherm_oc` antes y después de cada medida; si sube, la medida se marca.
- CPU: ONNX Runtime FP32 con 6 hilos (sin INT8).
- `export PYTHONUTF8=1` antes del lanzador; tras un reinicio, el lanzador sin `--ya-aplicado`.
