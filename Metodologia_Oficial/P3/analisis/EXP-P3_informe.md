<!-- Marcador de versión: EXP-P3-informe-v1 -->
# EXP-P3 · Informe de resultados

**Experimento 3: Generación del conjunto de datos sintético, diseño de los modelos de denoising y entrenamiento de referencia con Knowledge Distillation en NVIDIA Jetson Orin Nano**

Identificador: **EXP-P3**. Fecha de cierre: 2026-12-10.

Leyenda de fiabilidad: **[V]** verificado con salida pegada · **[E]** estimación · **[I]** inferencia o hipótesis (no medida).
Todas las tablas de la sección 5 están construidas con los CSV y salidas de la Jetson entregados durante la fase. Lo que falta o es débil está en la sección 7.

---

## 1. Título e identificador

EXP-P3, fase 3 de la campaña experimental del TFG "Optimización de modelos de IA en NVIDIA Jetson Orin Nano". Las decisiones de diseño siguen la numeración global de la campaña (P2 cerró en D31): P3 usa D32 a D69. La bitácora completa está en `P3/analisis/EXP-P3_bitacora.md`.

## 2. Objetivo y papel dentro del TFG

**Objetivo.** Fabricar todo lo que las fases P4 a P8 van a medir:
1. un conjunto de datos de denoising sintético, reproducible y verificado;
2. una referencia clásica (filtro de Wiener) contra la que justificar el uso de una red;
3. los modelos: un teacher y dos students, estos con y sin Knowledge Distillation (KD), con su calidad medida en test y 3 semillas por configuración;
4. su exportación a ONNX, comprobada contra PyTorch;
5. una rebanada medida en MAXN del coste del entrenamiento de cada configuración y semilla (protocolo D20), como referencia para P8.

**Papel.** P2 construyó el instrumento de medida; P3 produce los objetos que se miden. La calidad de un modelo no depende del perfil de potencia, así que se entrena y evalúa una sola vez y P4 a P8 reutilizan los mismos pesos y los mismos `.onnx` bajo distintos perfiles, motores (PyTorch, TensorRT) y precisiones.

**Qué NO es esta fase.** No mide latencia ni energía de inferencia de los modelos entrenados (P4 a P8). La latencia de la sección 5.1 es del dimensionado, con pesos aleatorios.

## 3. Entorno exacto

| Elemento | Valor |
|---|---|
| Placa | NVIDIA Jetson Orin Nano (8 GB; 7619 MB de RAM visibles) [V] |
| Sistema | L4T R36.4.7, kernel 5.15.148-tegra [V] |
| Perfil de medida | MAXN (nombre real `MAXN_SUPER`, ID 2): 6 núcleos a 1728 MHz, GPU a 1020 MHz, 4 TPC, ventilador al máximo (pwm1 = 255) [V] |
| Estado de la sesión de medida | `multi-user.target`, `display-manager` inactivo, reposo propio 7,340592 W [V] |
| Python / PyTorch | Python 3.10.12; torch 2.5.0a0+872d972e41.nv24.08 con CUDA [V] |
| TensorRT | 10.3.0 (no usado en P3) [V] |
| Bibliotecas | numpy 1.26.4 (fijado en todas las instalaciones); scipy 1.8.0 (no usado, D41); onnx 1.23.2 y onnxruntime 1.23.2 (instalados en el Paso 8 con `--user`, que además modificó la versión de protobuf) [V] |
| Instrumento de medida | `medir.py` versión P2-4c-v1 (sin modificar); `sync_cada = 1` (D31) |
| Flags de PyTorch | `cudnn.allow_tf32=True`, `cudnn.benchmark=False`, `matmul.allow_tf32=False` [V]. "FP32" significa **FP32 con TF32 permitido en convoluciones**; que cuDNN use tensor cores es [I] (D53) |
| Temperatura ambiente | 23,5 °C **[E]**: estimación del usuario (23 a 24 °C), sin termómetro |
| Entrenamiento (2026-12-09) | 7 W y después 25 W sin `jetson_clocks` (sección 7). No afecta a la calidad, solo a los tiempos por época de esos runs |
| PC de análisis | Python 3.12, matplotlib 3.6.3 (figuras, Paso 9) [V] |

## 4. Metodología y decisiones justificadas

### 4.1 Diseño de los datos (D32 a D38)
- **Tarea (D32).** Regresión: la entrada es la señal tras el canal más AWGN y el objetivo es **la misma señal tras el canal, sin ruido**. No se piden los símbolos transmitidos, porque eso añadiría ecualización y el filtro clásico y la red ya no resolverían la misma tarea.
- **Señal (D33).** 16-QAM i.i.d., filtro de coseno alzado raíz (RRC) con roll-off 0,35, 4 muestras por símbolo, ventana de 1024 muestras (256 símbolos). [I] Con QPSK la tarea sería demasiado fácil y quedaría poco margen para ver efecto de KD; con multitono un filtro lineal ya sería casi óptimo. Ocupa el 33,75 % del ancho de banda muestreado: un filtro paso bajo ideal eliminaría ~66 % de la potencia del ruido, una cota aproximada de ~4,7 dB [E] para la ganancia de un filtro lineal.
- **Canal (D34).** Rayleigh selectivo en frecuencia: 8 caminos, perfil de retardo exponencial exp(-k/2), dispersión de retardo RMS de 1,64 muestras; canal constante dentro de la ventana y distinto en cada ejemplo. Fuera de alcance: desplazamiento de frecuencia, ruido de fase, Doppler, no linealidades.
- **SNR (D35).** Por ventana y en toda la banda muestreada. Train y val: SNR uniforme en [0, 20] dB. Test: 5 grupos de 1000 ejemplos a SNR fijo de 0, 5, 10, 15 y 20 dB. Equivalencia con la definición por símbolo: Es/N0 = SNR + 6,02 dB. La aceptación (±0,2 dB) se aplica a la media de cada grupo, no a cada ejemplo (el SNR de una ventana concreta fluctúa ~0,14 dB).
- **Normalización (D36).** Por muestra, dividiendo por la RMS de la entrada ruidosa (el objetivo, por el mismo factor). Es la única información disponible en inferencia y no usa estadísticas del train, así que no hay fuga de datos.
- **Particiones (D37).** Train 40 000, val 5 000, test 5 000. Semilla maestra 2026 con `SeedSequence.spawn`: flujos independientes por partición. Val se usa para parada temprana y barrido; test solo para la evaluación final.
- **Formato (D38).** float32 (N, 2, 1024), canal 0 = I y canal 1 = Q; 822,8 MB en total, generados solo en la Jetson y no versionados; se versiona `datos/hashes.txt`.

### 4.2 Referencia clásica (D45, D46)
Filtro de **Wiener ciego en frecuencia**: usa solo la entrada ruidosa, como la red. Estima el ruido con la potencia fuera de banda y suaviza el espectro con una ventana de W bins (W = 33, elegida en val). Se elige frente a un umbral en frecuencia porque el Wiener es el estimador lineal de mínimo MSE y el umbral es un caso particular. Se añaden dos filas de contexto: `identidad` (sin filtrar, comprobación de coherencia) y `clasico_oraculo` (con el SNR verdadero y el espectro medio de train).

**Métricas (D45).** Por ejemplo, en el dominio normalizado, y luego media y desviación típica. MSE por valor real. **Mejora de SNR = SNR de salida − SNR de entrada** (métrica principal, en dB). PSNR solo por completitud: es SNR de salida más el PAPR de la ventana, no aporta información independiente.

### 4.3 Arquitectura (D47 a D51)
UNet1D de profundidad 4 y kernel 5; bloques Conv1d sin bias, BatchNorm1d y ReLU, dos por bloque; canales ancho·2^i en los encoders y ancho·16 en el bottleneck; longitudes 1024, 512, 256, 128 y 64. **Salida residual (D48):** la cabeza estima el ruido y la salida es entrada − ruido estimado, así que la red parte de la identidad (comprobado: con la cabeza a cero la salida es la entrada). Solo cambia el ancho. Teacher y students comparten profundidad y kernel, por lo que los mapas de atención tienen la misma longitud y no hace falta interpolar. Nomenclatura de la columna `kd`: `no`, `resp`, `akd` (D50).

### 4.4 Criterio de dimensionado y elección de teacher y students (D52 a D56)
Se midió en MAXN la latencia p50 y p95 de la identidad y de los anchos 4, 8, 16, 32, 64 y 96, en batch 1 y 32, con pesos aleatorios (la latencia no depende de los valores). Elección, con visto bueno del usuario: **teacher = ancho 64, students = anchos 4 y 16.**
- El ancho 64 es la única opción con separación clara en batch 32 (8,9 veces el w4 y 6,3 veces el w16). El ancho 96 se descarta: ~17 h solo para el teacher con 3 semillas [E] y un `.pth` de 154 MB, por encima de los 100 MB de GitHub.
- Los anchos 4 y 8 tienen la misma latencia (suelo de lanzamiento de kernels de la CPU, [I]); se elige el 4 por barato y por dejar más hueco de calidad que KD pueda rellenar [I].
- Limitación declarada (D54): en batch 1 la separación teacher/student es solo de 1,4 a 1,5 veces; el criterio "teacher ≥ 5 × identidad" lo cumple cualquier ancho y no discrimina.

### 4.5 Entrenamiento y pérdidas de KD (D57 a D60)
- Datos completos en RAM; `DataLoader` con 2 workers; Adam (lr 1e-3), MSE, batch 64 (625 pasos por época), `ReduceLROnPlateau`, **parada temprana con paciencia 5 sobre el MSE de validación** (la misma métrica para todos los modelos, con y sin KD), tope de 60 épocas, FP32 sin AMP.
- **KD de respuesta:** (1 − α)·MSE(salida, objetivo) + α·MSE(salida, salida del teacher). **AKD:** MSE(salida, objetivo) + β·Σ de la distancia L2 al cuadrado entre los mapas de atención normalizados (4 encoders y bottleneck). El mapa es la media sobre canales de |F|², aplanada y normalizada en L2. El teacher va en `eval()` y congelado.
- **Caché del teacher (D60).** Como el teacher está congelado y el train es fijo, sus salidas se precalculan una vez (~650 MB en RAM): ahorra ~60 s por época. En CPU el resultado es idéntico al teacher en vivo (diferencia 0,0). El coste del KD reportado en 5.8 usa el teacher **en vivo**, sin el atajo.
- El estudiante de semilla k usa el teacher de semilla k, por lo que la std entre semillas incluye la varianza del teacher.

### 4.6 Barrido de hiperparámetros (D62, D64)
KD de respuesta α ∈ {0,3; 0,5; 0,7}; AKD β ∈ {0,03; 0,1; 0,3} (β < 1 porque el término de atención vale ~2 al inicio y con β = 10 dominaría ×100). Se hizo en el **ancho 4, con una semilla y con el teacher de esa semilla**, eligiendo el menor MSE de validación (regla fijada antes de ver resultados): α = 0,3 y β = 0,03, que se aplican también al ancho 16 sin reajustar. Los tres runs que llegaron al tope de 40 épocas se continuaron hasta 60 (D64).

### 4.7 Tres semillas (D37, D60)
Cada configuración final se entrena con 3 semillas: 21 modelos (teacher; w4 y w16 × sin KD, KD de respuesta y AKD). Con n = 3 la desviación típica es solo orientativa: se enseñan siempre las 3 diferencias por semilla y no se declara significativo ningún efecto.

### 4.8 Por qué todo en MAXN (apartado 1 del enunciado)
La calidad de un modelo (MSE, mejora de SNR) no depende del perfil de potencia, pero las medidas de tiempo y energía sí. Las rebanadas de entrenamiento se miden en MAXN (perfil sin limitar) para tener una referencia común que P8 comparará con perfiles limitados. El entrenamiento real no es una medida y por eso pudo hacerse en 25 W sin afectar a los resultados.

### 4.9 Rebanada medida (D61)
Para cada configuración y semilla (7 × 3 = 21), `medir_entrenamiento` ejecuta una ventana de ~15 s de pasos de entrenamiento reales sobre un modelo recién inicializado (teacher aleatorio de ancho 64 en vivo), tras esperar a ≤ 50 °C. Pasada 1 con desglose por etapas (`sync_cada = 1`) y pasada 2 con la ventana de energía. La energía total de un entrenamiento es una extrapolación: mJ por muestra × muestras vistas.

## 5. Resultados

### 5.1 Dimensionado en MAXN (pesos aleatorios, FP32 con TF32 permitido, batch 1 y 32; 14 medidas) [V]
| Modelo | Parámetros | MB fp32 | MACs batch 1 (M) | p50 batch 1 (ms) | p95 batch 1 (ms) | p50 batch 32 (ms) | p95 batch 32 (ms) |
|---|---|---|---|---|---|---|---|
| identidad | 0 | 0,00 | 0,0 | 0,093 | 0,098 | 0,093 | 0,098 |
| w4 | 67.566 | 0,27 | 8,0 | 6,211 | 6,316 | 6,233 | 6,351 |
| w8 | 268.570 | 1,07 | 31,9 | 6,355 | 6,462 | 6,407 | 6,809 |
| w16 | 1.070.898 | 4,28 | 127,3 | 6,608 | 6,732 | 8,867 | 8,931 |
| w32 | 4.276.834 | 17,11 | 509,0 | 6,837 | 6,960 | 18,590 | 18,649 |
| w64 | 17.093.826 | 68,38 | 2035,0 | 9,461 | 9,508 | 55,730 | 55,966 |
| w96 | 38.450.978 | 153,80 | 4578,2 | 17,835 | 17,885 | 131,935 | 132,798 |

**Condiciones:** `MAXN_SUPER`, `multi-user.target`, T inicial 42,1 a 49,3 °C (todas ≤ 50), T máxima 55,8 °C. Todas las filas salen con `AVISO:energia_en_modo_latencia`, estado esperado: la energía no se interpreta en el modo latencia.
- En batch 1 la latencia sube un 10 % del w4 al w32 con 63 veces más parámetros: el suelo de ~6,2 ms [I] es el lanzamiento de kernels desde la CPU.
- Del w64 al w96 las MACs se multiplican por 2,25 y la latencia en batch 32 por 2,37: régimen limitado por cálculo.
- [I] Tasa efectiva en batch 32: 2,34 TFLOP/s (w64) y 2,22 (w96), por encima del pico FP32 por núcleos CUDA (2,09 TFLOP/s, cálculo propio), consistente con TF32 o con algoritmos que hacen menos operaciones que la convolución directa.

### 5.2 Entrenamiento: calidad en validación (MSE por valor real) [V]
| Modelo | Semillas | MSE de validación (media) | Std entre semillas | Épocas hechas (semillas 1/2/3) |
|---|---|---|---|---|
| w4 sin KD | 3 | 0,018088 | 0,000268 | 32/39/36 |
| w4 KD respuesta | 3 | 0,018095 | 0,000571 | 55/42/42 |
| w4 AKD | 3 | 0,018211 | 0,000212 | 41/41/54 |
| w16 sin KD | 3 | 0,016604 | 0,000028 | 23/34/22 |
| w16 KD respuesta | 3 | 0,016511 | 0,000041 | 35/40/30 |
| w16 AKD | 3 | 0,016598 | 0,000047 | 29/30/27 |
| w64 (teacher) | 3 | 0,016527 | 0,000013 | 18/20/20 |

Todos los runs finales pararon por parada temprana.
- Brechas con el teacher: w16 sin KD +0,46 %; w4 sin KD +9,4 % (de MSE de validación).
- Con KD, el w16 de respuesta (0,016511) iguala al teacher (0,016527; diferencia menor que 1,3 veces la std del teacher). Las comparaciones por semilla de validación están en la bitácora (D64).

**Barrido de α y β (ancho 4, semilla 1, validación, hasta 60 épocas)** [V]
| Tipo | Valor | MSE de validación | Diferencia con sin KD | Épocas |
|---|---|---|---|---|
| sin KD | — | 0,017814 | 0,00 % | 32 |
| KD respuesta | alfa 0,3 | 0,017609 | -1,15 % | 55 |
| KD respuesta | alfa 0,5 | 0,017817 | +0,02 % | 39 |
| KD respuesta | alfa 0,7 | 0,017880 | +0,38 % | 39 |
| AKD | beta 0,03 | 0,018067 | +1,42 % | 41 |
| AKD | beta 0,1 | 0,018327 | +2,88 % | 45 |
| AKD | beta 0,3 | 0,018887 | +6,02 % | 32 |

[V] La tendencia es monótona: más peso del teacher, peor resultado. Solo α = 0,3 mejora al caso sin KD (−1,15 %) y queda en el borde de la rejilla; con una semilla y una std entre semillas del 1,5 % no es una mejora afirmable. La figura 3 lo muestra.

### 5.3 Calidad en test: mejora de SNR (dB), media ± std muestral entre 3 semillas [V]
| Modelo | Global | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB |
|---|---|---|---|---|---|---|
| Identidad | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| Wiener ciego | 5,135 | 6,580 | 5,612 | 5,016 | 4,535 | 3,933 |
| Wiener oráculo | 5,056 | 6,378 | 5,460 | 4,962 | 4,531 | 3,947 |
| w4 sin KD | 5,432 ± 0,105 | 6,771 ± 0,079 | 6,069 ± 0,052 | 5,552 ± 0,052 | 4,934 ± 0,085 | 3,833 ± 0,260 |
| w4 KD respuesta | 5,458 ± 0,154 | 6,784 ± 0,135 | 6,071 ± 0,112 | 5,547 ± 0,134 | 4,954 ± 0,169 | 3,934 ± 0,235 |
| w4 AKD | 5,411 ± 0,100 | 6,747 ± 0,048 | 6,034 ± 0,043 | 5,520 ± 0,048 | 4,931 ± 0,089 | 3,822 ± 0,273 |
| w16 sin KD | 6,000 ± 0,017 | 7,126 ± 0,008 | 6,378 ± 0,005 | 5,950 ± 0,013 | 5,595 ± 0,028 | 4,951 ± 0,051 |
| w16 KD respuesta | 6,030 ± 0,007 | 7,145 ± 0,030 | 6,406 ± 0,006 | 5,980 ± 0,005 | 5,628 ± 0,027 | 4,992 ± 0,021 |
| w16 AKD | 5,980 ± 0,053 | 7,135 ± 0,006 | 6,385 ± 0,007 | 5,951 ± 0,018 | 5,573 ± 0,038 | 4,855 ± 0,223 |
| w64 (teacher) | 6,044 ± 0,049 | 7,126 ± 0,027 | 6,403 ± 0,005 | 5,994 ± 0,011 | 5,647 ± 0,045 | 5,048 ± 0,220 |

Identidad, Wiener ciego y Wiener oráculo son deterministas (una sola evaluación). 5000 ejemplos de test (1000 por SNR). La identidad da 0,000000 dB: la tubería de evaluación es coherente.

**MSE global en test** [V]
| Modelo | MSE global en test (por valor real) | Std entre semillas |
|---|---|---|
| Identidad | 8,720e-02 | 0,0e+00 |
| Wiener ciego | 2,202e-02 | 0,0e+00 |
| Wiener oráculo | 2,279e-02 | 0,0e+00 |
| w4 sin KD | 2,046e-02 | 3,5e-04 |
| w4 KD respuesta | 2,045e-02 | 6,8e-04 |
| w4 AKD | 2,058e-02 | 2,8e-04 |
| w16 sin KD | 1,876e-02 | 3,4e-05 |
| w16 KD respuesta | 1,866e-02 | 6,8e-05 |
| w16 AKD | 1,874e-02 | 6,2e-05 |
| w64 (teacher) | 1,869e-02 | 2,5e-05 |

Figuras 1 y 4 (`P3/resultados/figuras/`): `P3_fig1_mejora_snr` y `P3_fig4_calidad_vs_parametros`.

### 5.4 Efecto del KD en test: mejora con KD menos sin KD, misma semilla [V]
| Configuración | Grupo de SNR | Diferencia por semilla 1, 2, 3 (dB) | Media (dB) | Semillas con mejora |
|---|---|---|---|---|
| w16 KD respuesta | global | +0,0397 +0,0167 +0,0340 | +0,0301 | 3/3 |
| w16 KD respuesta | 0 dB | -0,0063 +0,0370 +0,0265 | +0,0191 | 2/3 |
| w16 KD respuesta | 5 dB | +0,0270 +0,0300 +0,0243 | +0,0271 | 3/3 |
| w16 KD respuesta | 10 dB | +0,0429 +0,0220 +0,0244 | +0,0298 | 3/3 |
| w16 KD respuesta | 15 dB | +0,0784 +0,0176 +0,0051 | +0,0337 | 3/3 |
| w16 KD respuesta | 20 dB | +0,0566 -0,0229 +0,0900 | +0,0412 | 2/3 |
| w16 AKD | global | +0,0236 -0,1014 +0,0166 | -0,0204 | 2/3 |
| w16 AKD | 0 dB | +0,0200 -0,0056 +0,0123 | +0,0089 | 2/3 |
| w16 AKD | 5 dB | +0,0153 -0,0044 +0,0085 | +0,0065 | 2/3 |
| w16 AKD | 10 dB | +0,0317 -0,0286 -0,0006 | +0,0008 | 1/3 |
| w16 AKD | 15 dB | +0,0486 -0,0695 -0,0452 | -0,0220 | 1/3 |
| w16 AKD | 20 dB | +0,0024 -0,3987 +0,1082 | -0,0960 | 2/3 |
| w4 KD respuesta | global | +0,0616 -0,0366 +0,0530 | +0,0260 | 2/3 |
| w4 KD respuesta | 0 dB | +0,0536 -0,0571 +0,0426 | +0,0130 | 2/3 |
| w4 KD respuesta | 5 dB | +0,0483 -0,0682 +0,0239 | +0,0013 | 2/3 |
| w4 KD respuesta | 10 dB | +0,0484 -0,1050 +0,0403 | -0,0054 | 2/3 |
| w4 KD respuesta | 15 dB | +0,0698 -0,1004 +0,0902 | +0,0199 | 2/3 |
| w4 KD respuesta | 20 dB | +0,0877 +0,1473 +0,0679 | +0,1010 | 3/3 |
| w4 AKD | global | -0,0702 -0,0391 +0,0463 | -0,0210 | 1/3 |
| w4 AKD | 0 dB | -0,0687 -0,0043 +0,0017 | -0,0238 | 1/3 |
| w4 AKD | 5 dB | -0,0579 -0,0334 -0,0142 | -0,0352 | 0/3 |
| w4 AKD | 10 dB | -0,0621 -0,0365 +0,0026 | -0,0320 | 1/3 |
| w4 AKD | 15 dB | -0,0517 -0,0420 +0,0837 | -0,0033 | 1/3 |
| w4 AKD | 20 dB | -0,1106 -0,0794 +0,1580 | -0,0107 | 1/3 |

Figura 2: `P3_fig2_efecto_kd`. En validación el efecto coincide en signo y tamaño (w16 KD de respuesta: −0,50 %, −0,64 % y −0,52 % de MSE en las 3 semillas).

### 5.5 Exportación a ONNX (opset 17, entrada `entrada` (N, 2, 1024), batch dinámico, comparación con PyTorch en CPU fp32) [V]
| Configuración | Semilla | Archivo | KB | Dif. máx. batch 1 | Dif. máx. batch 7 | Dif. máx. batch 32 | Estado |
|---|---|---|---|---|---|---|---|
| w64 sin KD | 2 | unet64_no_s2.onnx | 66759 | 5,960e-07 | 2,772e-06 | 2,980e-06 | OK |
| w16 sin KD | 1 | unet16_no_s1.onnx | 4187 | 1,311e-06 | 1,431e-06 | 5,543e-06 | OK |
| w16 KD respuesta | 1 | unet16_resp_a0.3_s1.onnx | 4187 | 1,431e-06 | 2,056e-05 | 1,615e-05 | OK |
| w16 AKD | 3 | unet16_akd_b0.03_s3.onnx | 4187 | 1,013e-06 | 5,268e-06 | 7,629e-06 | OK |
| w4 sin KD | 3 | unet4_no_s3.onnx | 272 | 2,503e-06 | 1,013e-04 | 9,453e-05 | OK_FP32 |
| w4 KD respuesta | 3 | unet4_resp_a0.3_s3.onnx | 272 | 2,444e-06 | 2,444e-06 | 3,099e-06 | OK |
| w4 AKD | 3 | unet4_akd_b0.03_s3.onnx | 272 | 3,219e-06 | 3,219e-06 | 1,359e-05 | OK |

Una semilla por configuración: la de mejora de SNR en test más cercana a la media de sus 3 semillas. Criterio principal: diferencia máxima < 1e-4. 6 de los 7 modelos cumplen con holgura (máximo 2,1e-5). El w4 sin KD (semilla 3) da 1,01e-4 en lote 7; frente a una referencia en float64 el error de PyTorch es 4,60e-4 y el de ONNX Runtime 3,65e-4 (escala de la salida: 2,12), por lo que la diferencia es redondeo fp32 y no un fallo del formato. El criterio `OK_FP32` se añadió **después** de ver ese dato (D68). Los `.onnx` pequeños (w4 y w16) se versionan; el del teacher (~65 MB) no. El manifiesto con los sha256 es `modelos/modelos_onnx.json`.

### 5.6 Reproducibilidad de los datos [V]
15 ficheros, 822,8 MB, generación de 18,1 s; los 15 hashes son correctos y regenerar da hashes idénticos. SNR medido frente a nominal: desviación máxima de la media de un grupo de 0,0108 dB (límite ±0,2). El 99,982 % de la potencia limpia está dentro de la banda ocupada.

### 5.7 Referencia clásica en validación [V]
W = 33 (MSE de validación 1,98e-2; W = 65 da 1,99e-2, curva plana). En test: Wiener ciego 5,135 dB y oráculo 5,056 dB (tabla 5.3). El oráculo no es una cota superior: el ciego se adapta al espectro de cada ejemplo y el oráculo solo conoce el medio [I].

### 5.8 Coste del entrenamiento en MAXN (rebanadas de ~15 s; media de 3 semillas; las semillas difieren menos del 1 %) [V, salvo la última columna]
| Configuración | ms por paso (lote 64) | Muestras/s | mJ por muestra (bruta) | mJ por muestra (neta) | Potencia media (W) | Épocas medias hasta parar | Energía total extrapolada (Wh) [E] |
|---|---|---|---|---|---|---|---|
| w64 sin KD | 320,6 | 200 | 114,30 | 77,60 | 22,8 | 19 | 24,6 |
| w4 sin KD | 22,8 | 2807 | 5,39 | 2,76 | 15,1 | 36 | 2,1 |
| w4 KD respuesta | 120,2 | 532 | 40,70 | 26,90 | 21,7 | 46 | 21,0 |
| w4 AKD | 127,3 | 503 | 42,80 | 28,20 | 21,5 | 45 | 21,6 |
| w16 sin KD | 54,1 | 1183 | 17,50 | 11,30 | 20,7 | 26 | 5,1 |
| w16 KD respuesta | 156,6 | 409 | 53,40 | 35,50 | 21,8 | 35 | 20,8 |
| w16 AKD | 167,6 | 382 | 56,90 | 37,70 | 21,7 | 29 | 18,1 |

- La última columna es una **extrapolación [E]**: mJ por muestra (bruta) × 40 000 muestras × épocas medias hasta parar. Para los KD usa el coste con teacher **en vivo**, que es una cota superior: en los runs reales se usó la caché del teacher y su energía no se midió. Las épocas medias incluyen los runs hechos en 7 W y 25 W; no cambia el número de épocas, pero sí su duración en reloj.
- Con teacher en vivo, entrenar un w4 con KD cuesta ~7,5 veces más energía por muestra que sin KD (40,7 frente a 5,39 mJ) y un w16 ~3 veces (53,4 frente a 17,5 mJ).
- El w64 sin KD cuesta 114 mJ por muestra; a 22,8 W de media.
- Pico de memoria de GPU: 122 MB (w4 sin KD) a 1154 MB (w64).
- Control de las etapas: suma de etapas entre −0,1 y −1,6 % del total (límite ±5 %). Coste de medir (pasada 1 frente a pasada 2): ×1,01 a ×1,17.
- **Desglose por etapas** (pasada 1, `etapas.csv` oficial de las 21 rebanadas; media de 3 semillas, milisegundos por paso y % del total) [V]:

| Configuración | Carga de datos | Forward del teacher | Forward | Backward | Optimizador | Suma de etapas frente al total | Validación (5000 muestras) |
|---|---|---|---|---|---|---|---|
| w64 sin KD | 0,65 ms (0,2 %) | — | 103,01 ms (31,8 %) | 205,66 ms (63,5 %) | 14,06 ms (4,3 %) | -0,1 % | 7,60 s |
| w4 sin KD | 0,44 ms (1,7 %) | — | 10,01 ms (37,8 %) | 13,34 ms (50,4 %) | 2,26 ms (8,5 %) | -1,6 % | 0,43 s |
| w4 KD respuesta | 0,50 ms (0,4 %) | 102,42 ms (79,6 %) | 9,42 ms (7,3 %) | 13,59 ms (10,6 %) | 2,28 ms (1,8 %) | -0,4 % | 0,42 s |
| w4 AKD | 0,52 ms (0,4 %) | 102,61 ms (73,8 %) | 14,86 ms (10,7 %) | 18,33 ms (13,2 %) | 2,29 ms (1,6 %) | -0,4 % | 0,42 s |
| w16 sin KD | 0,46 ms (0,8 %) | — | 17,14 ms (29,8 %) | 37,14 ms (64,6 %) | 2,33 ms (4,0 %) | -0,8 % | 1,22 s |
| w16 KD respuesta | 0,53 ms (0,3 %) | 102,59 ms (63,9 %) | 17,03 ms (10,6 %) | 37,50 ms (23,4 %) | 2,35 ms (1,5 %) | -0,3 % | 1,22 s |
| w16 AKD | 0,54 ms (0,3 %) | 102,51 ms (59,5 %) | 23,25 ms (13,5 %) | 43,12 ms (25,0 %) | 2,33 ms (1,4 %) | -0,3 % | 1,22 s |

  En el w4 sin KD el forward y el backward suman el 88 % y el optimizador el 8,5 %. Con KD de respuesta o AKD, el forward del teacher en vivo ocupa del 60 % (w16 AKD) al 80 % (w4 KD de respuesta) del paso: es la causa del sobrecoste de energía de 5.8. Con AKD el forward y el backward del estudiante suben (hooks de los mapas de atención). La carga de datos es menor del 2 % en todos los casos, así que, en esta medida, los 2 workers del `DataLoader` no son el cuello de botella [I]. La validación de 5000 muestras cuesta 0,42 s (w4), 1,22 s (w16) y 7,6 s (w64) por época.
- Condiciones térmicas: T inicial 49,3 a 50,0 °C (el protocolo exige ≤ 50 °C: se cumple, pero en el límite) y T máxima 51,2 a 56,4 °C. En el dimensionado la T inicial era de 42,1 a 49,3 °C, así que no es la misma condición térmica de partida.

### 5.9 Tiempo real de los entrenamientos
Los 25 entrenamientos suman 10,31 h de reloj, en cola nocturna (15 trabajos, 5,72 h) y KD finales (el resto). El tiempo por época medido en MAXN: w4 sin KD 14,1 a 14,5 s, w16 sin KD 35,2 s, w64 208,6 a 209,0 s. Los tiempos de los runs del 9 de diciembre (7 W y 25 W) no son comparables.

### 5.10 Control de TF32 (adenda al Paso 7, `P3_control_tf32.csv`) [V]
Los 21 modelos se evaluaron en GPU sobre los 5000 ejemplos de test con TF32 permitido (el valor por defecto con el que se entrenó y evaluó) y con TF32 desactivado (`cudnn.allow_tf32=False`, `matmul.allow_tf32=False`). Para los 7 modelos exportados a ONNX se comparó además la GPU estricta con la CPU fp32 sobre 500 ejemplos (100 por SNR).
| Configuración (3 semillas) | Máx. de la diferencia absoluta de mejora de SNR global (dB) | Máx. de la diferencia absoluta por grupo de SNR (dB) | Dif. abs. máx. de la salida TF32 frente a estricto | Dif. abs. máx. CPU frente a GPU estricto (500 ej., semilla ONNX) |
|---|---|---|---|---|
| w64 sin KD | 0,000224 | 0,001138 | 1,05e-02 | 1,8e-05 (s2) |
| w16 sin KD | 0,000112 | 0,000408 | 2,18e-02 | 1,0e-05 (s1) |
| w16 KD respuesta | 0,000350 | 0,001636 | 2,26e-02 | 3,7e-05 (s1) |
| w16 AKD | 0,000166 | 0,001048 | 1,99e-02 | 1,9e-05 (s3) |
| w4 sin KD | 0,000029 | 0,000068 | 4,87e-02 | 5,7e-04 (s3) |
| w4 KD respuesta | 0,000016 | 0,000068 | 3,98e-02 | 8,8e-04 (s3) |
| w4 AKD | 0,000082 | 0,000417 | 2,09e-02 | 6,3e-05 (s3) |

- **Efecto sobre la calidad:** la diferencia máxima de mejora de SNR global entre TF32 y estricto es de 0,00035 dB (media 0,00007 dB entre los 21 modelos); por grupo de SNR, de 0,0016 dB como máximo. Es unas 100 veces menor que el efecto del KD de respuesta en el w16 (0,030 dB) y unas 300 veces menor que la brecha w16-w4 (0,57 dB). Las conclusiones de P3 no dependen de TF32.
- **Efecto sobre la salida:** la diferencia absoluta máxima de un elemento de la salida entre TF32 y estricto llega a 1,0e-2 (w64), 2,3e-2 (w16) y 4,9e-2 (w4), sobre una salida de escala ~2. TF32 sí cambia la salida de forma medible, lo que indica que las convoluciones usan el camino TF32 con la configuración por defecto [I a partir de la diferencia observada]. Estas diferencias afectan a la comparación elemento a elemento (como la de TensorRT frente a PyTorch en P4), no a la métrica agregada.
- **GPU estricta frente a CPU fp32:** coinciden hasta 1e-5 a 4e-5 (w64 y w16). En el w4 la diferencia sube a 5,7e-4 y 8,8e-4 (sin KD y con KD de respuesta, semilla 3) incluso sin TF32, de acuerdo con el error del ONNX del w4 sin KD (D68): el w4 es más sensible numéricamente en FP32 estricto, causa no comprobada [I].
- **Consecuencia para P4:** la referencia de calidad `calidad.csv` (PyTorch, TF32 permitido) es válida para la mejora de SNR con un error menor de 0,0004 dB; para comparar salidas elemento a elemento la referencia debe ser FP32 estricto.

## 6. Interpretación

**¿Qué aporta la red frente al filtro clásico?** Todas las redes superan al Wiener ciego en la mejora global de SNR (5,135 dB): el w4 por 0,28 a 0,32 dB, el w16 por 0,85 a 0,90 dB y el teacher por 0,91 dB [V]. El w16 gana al Wiener en los 5 grupos de SNR, con ventaja creciente hasta 15 dB (+1,06 dB) [V]. El w4 gana de 0 a 15 dB pero a 20 dB queda 0,10 dB por debajo (3,833 frente a 3,933 dB), dentro de su desviación entre semillas en ese grupo (0,26 dB) [V]. [I] Una explicación posible es que a SNR alto queda poco ruido que quitar y un filtro lineal bien ajustado ya está cerca del límite de lo que un modelo de poca capacidad puede aprender, pero no se ha probado.

**¿Qué pesa más, el tamaño o el KD?** El tamaño. Del w4 al w16 se ganan 0,57 dB y del w16 al w64 solo 0,044 dB, con 16 veces más parámetros [V]. Hay un codo de rendimiento: el w16 ya está a 0,04 dB del teacher.

**¿Compensa el KD?** Poco y solo en un caso. El KD de respuesta mejora al w16 en las 3 semillas (+0,030 dB en test; −0,56 % de MSE en validación) [V], un efecto pequeño pero consistente. En el w4 el efecto no se distingue del ruido entre semillas (+0,026 dB de media, mejora en 2 de 3) y AKD no mejora a ningún ancho (−0,021 y −0,020 dB de media) [V]. [I] Una lectura es que en regresión de denoising la señal limpia ya es la supervisión óptima y la salida del teacher aporta poca información adicional, y que el w4 está limitado por su capacidad, no por la supervisión. Es una hipótesis, no medida. Con un coste de entrenamiento de 3 a 7,5 veces la energía por muestra con teacher en vivo (5.8), el KD de respuesta en el w16 es una mejora real pero marginal: 0,03 dB.

**¿Cuánto cuesta entrenar en el dispositivo?** Los modelos pequeños son baratos y el teacher es el caso caro. Un w4 sin KD cuesta 5,39 mJ por muestra y ~2 Wh en total [E]; el w16 sin KD, 17,5 mJ y ~5 Wh [E]; el w64, 114 mJ y ~25 Wh [E], con ~1,1 h de reloj por entrenamiento (~209 s por época × ~19 épocas). Las cifras de energía total son extrapolaciones de rebanadas de 15 s. Entrenar es perfectamente viable en la placa: el cuello es la fuente de alimentación (sección 7), no el tiempo.

## 7. Limitaciones y amenazas a la validez

1. **Datos sintéticos y un único tipo de canal.** Rayleigh con perfil exponencial de 8 caminos, constante en la ventana, sin desplazamiento de frecuencia, ruido de fase, Doppler ni no linealidades. La generalización a señales reales no se ha probado.
2. **Una única modulación (16-QAM) y SNR de 0 a 20 dB.** Los resultados fuera de ese rango no están medidos.
3. **Barrido de hiperparámetros pequeño:** 3 valores de α y 3 de β, solo ancho 4, una semilla, y los valores elegidos (α = 0,3; β = 0,03) están en el borde de la rejilla. El α y el β del ancho 16 no se reajustaron. Otra combinación de profundidad, kernel o pérdida no se ha explorado.
4. **Tres semillas.** La desviación típica es orientativa y no se hace inferencia estadística formal. Los efectos de KD son del orden de 0,03 dB, comparables a la variación entre semillas del w4.
5. **Selección de semilla para ONNX sobre test.** Solo sirve para elegir un modelo típico; no cambia ninguna cifra reportada. El criterio `OK_FP32` (D68) se añadió tras ver el dato.
6. **"FP32" con TF32 permitido.** El control de la sección 5.10 muestra que el efecto sobre la mejora de SNR es menor de 0,0004 dB, pero TF32 sí cambia la salida elemento a elemento (hasta 4,9e-2); la etiqueta `precision=fp32` de `calidad.csv` significa FP32 con TF32 permitido (D53, D71).
7. **Suelo de latencia de la CPU.** El suelo de ~6,2 ms es [I] y depende de PyTorch eager y de la CPU de la Orin; en P8 (menos núcleos o MHz) cambiará.
8. **Energía del entrenamiento extrapolada.** La energía total sale de rebanadas de 15 s; el coste de los entrenamientos reales con caché del teacher no se midió. Las rebanadas usan un teacher de pesos aleatorios [I: el tiempo por paso no depende de los valores, la potencia podría depender algo].
9. **Condiciones térmicas.** Las rebanadas partieron de 49,3 a 50,0 °C (en el límite del protocolo); el dimensionado, de 42,1 a 49,3 °C. La temperatura ambiente (23,5 °C) es una estimación sin termómetro.
10. **Incidente de potencia del entrenamiento (2026-12-09).** La placa estaba en 7 W (épocas de 128 s en lugar de 38 s). Aplicar MAXN con `jetson_clocks` produjo avisos "System throttled due to Over-current"; se pasó a 25 W sin `jetson_clocks`. [I] El MAXN sostenido no es viable con esta fuente en un entrenamiento largo. No afecta a la calidad, pero esos tiempos por época no son comparables.
11. **Coste del KD sin atajos.** El coste reportado es con teacher en vivo; los entrenamientos reales usaron la caché (equivalente en CPU, ruido de ~1e-6 posible en la Jetson [I]).
12. **Dependencias.** Instalar onnx modificó la versión de protobuf (numpy y torch intactos, comprobado: `numpy 1.26.4`, torch sin cambios). Versión actual: protobuf 7.37.0 [V]. La versión anterior no quedó registrada: el fichero `P3_paso8_pip_antes.txt` se regeneró después de instalar y es idéntico a `P3_paso8_pip_despues.txt`, así que ya contiene onnx. El cambio (`65c71` en el `diff`) sí se vio. Revertir exactamente no es posible sin la versión anterior; no hace falta salvo que otro paquete la necesite.
13. **Datos que siguen faltando:** la temperatura ambiente (23,5 °C) es la estimación del usuario, no una medida (ya declarada arriba); y la versión de protobuf anterior (punto 12).

### Declaraciones para la memoria

Texto base que puede pasar casi literal a la memoria (adaptar el estilo):

1. **Entorno de precisión.** "Los cálculos 'FP32' de PyTorch se hicieron con los ajustes por defecto, que permiten TF32 en las convoluciones de cuDNN (`cudnn.allow_tf32=True`, `matmul.allow_tf32=False`). Un control con TF32 desactivado sobre los 21 modelos de test cambia la mejora de SNR en menos de 0,0004 dB, pero cambia la salida elemento a elemento hasta 4,9e-2 sobre una escala de ~2. Las conclusiones de calidad no dependen de TF32; las comparaciones de salida entre runtimes sí deben hacerse contra FP32 estricto."
2. **Temperatura ambiente.** "La temperatura ambiente (23,5 °C) es una estimación del autor, sin termómetro. Se anotó en `sesiones.csv`."
3. **Coste de entrenamiento.** "El tiempo y la energía de entrenamiento se midieron en rebanadas de unos 15 s en el perfil MAXN, con un teacher de pesos aleatorios en vivo. La energía total de un entrenamiento es una extrapolación (mJ por muestra × muestras vistas) y, para KD, una cota superior, porque los entrenamientos reales usaron las salidas del teacher precalculadas."
4. **Incidente de alimentación.** "El entrenamiento largo no pudo hacerse en MAXN sostenido: aparecían avisos de sobrecorriente de la fuente ('System throttled due to Over-current'). Los entrenamientos del 9 y 10 de diciembre se hicieron en 7 W y en 25 W sin `jetson_clocks`. Esto no afecta a la calidad de los modelos, pero sí a los tiempos por época de esos entrenamientos, que no se usan como medida."
5. **Suelo de latencia.** "En batch 1 la latencia de los modelos pequeños está dominada por el lanzamiento de kernels desde la CPU (~6,2 ms), no por las operaciones; es una interpretación, no una medida directa."
6. **Alcance de los datos y del KD.** "Los datos son sintéticos (16-QAM, Rayleigh de 8 caminos, AWGN). El barrido de α y β se hizo con una semilla y en el ancho 4, y los valores elegidos están en el borde de la rejilla. Con 3 semillas, las diferencias de KD (del orden de 0,03 dB) se presentan sin contraste estadístico formal."
7. **ONNX.** "Se exporta una semilla por configuración (la más cercana a la media de las tres en test). El modelo w4 sin KD supera 1e-4 frente a PyTorch con lote 7 (1,01e-4), diferencia atribuible a redondeo fp32 según una referencia en float64. El criterio `OK_FP32` se definió después de ver el dato. La instalación de onnx cambió la versión de protobuf."
8. **Modelos versionados.** "Se versionan los `.pth` de los estudiantes (w4 y w16) y los `.onnx` de w4 y w16. Los `.pth` y el `.onnx` del teacher (unos 68 MB cada uno) no se versionan: se regeneran con `entrenar.py` y `exportar_onnx.py`, y se conserva copia fuera del repositorio."

## 8. Preguntas probables del tribunal

1. **¿Por qué una tarea de regresión (señal limpia) y no recuperar los símbolos?** Porque así el Wiener y la red resuelven exactamente el mismo problema y la comparación es justa. Recuperar símbolos exigiría ecualizar y sería otra tarea.
2. **¿Por qué comparar con un Wiener ciego?** Es el estimador lineal de mínimo MSE y un listón clásico razonable (5,135 dB). Si la red no lo supera, su coste no se justifica. El ancho de ventana se eligió en validación, no en test.
3. **¿Por qué la salida es residual?** La red parte de la identidad (0 dB) y solo aprende la corrección: es más fácil de optimizar.
4. **¿Por qué teacher de ancho 64 y no de 96?** El 64 es la única opción con separación clara en batch 32 y el 96 costaría ~17 h por teacher [E] y su `.pth` (154 MB) no cabe en git.
5. **¿Por qué los anchos 4 y 8 tienen casi la misma latencia?** Suelo de lanzamiento de kernels de la CPU en PyTorch eager [I]; hasta el ancho 32 el cálculo cabe en ese suelo.
6. **¿Cómo garantizas que el dataset es reproducible?** Semilla maestra 2026 con `SeedSequence`, bloques de 2000, y hashes sha256 verificados; regenerar da hashes idénticos [V].
7. **¿Por qué el early stopping usa el MSE de validación y no la pérdida de entrenamiento?** La pérdida con KD incluye otros términos y no es comparable entre modelos.
8. **¿Por qué precalculas las salidas del teacher? ¿Cambia el resultado?** Está congelado y el train es fijo: es equivalente (diferencia 0,0 en CPU) y ahorra ~60 s por época. El coste real del KD se reporta con teacher en vivo.
9. **¿Qué concluyes del KD?** Solo el KD de respuesta mejora al w16, +0,030 dB en test en las 3 semillas [V]; no al w4 ni AKD. Es pequeño frente al efecto del tamaño (0,57 dB entre w16 y w4). El mecanismo es una hipótesis.
10. **¿Qué limitaciones tiene el barrido?** Una semilla, solo ancho 4, 6 valores y óptimo en el borde de la rejilla; no se reajustó para w16.
11. **¿Por qué el test se usa una sola vez?** Porque α, β, W y la parada se eligieron en validación; si se eligiera mirando el test, el resultado sería optimista.
12. **¿Cómo sabes que el ONNX es correcto si un modelo superó 1e-4?** Contra una referencia en float64, ONNX Runtime (3,65e-4) no se aleja más que PyTorch (4,60e-4): es redondeo fp32. El criterio extra se añadió tras ver el dato y está declarado (D68).
13. **¿Por qué se entrenó a 25 W y no en MAXN?** El MAXN sostenido provocaba avisos de sobrecorriente de la fuente. No altera la calidad (entrenar no es medir); las medidas oficiales de tiempo y energía son las rebanadas en MAXN.
14. **¿Qué significa "FP32" aquí? ¿Cambia el resultado si se desactiva TF32?** FP32 con TF32 permitido en convoluciones. Se comprobó con un control (sección 5.10): desactivar TF32 cambia la mejora de SNR en menos de 0,0004 dB por modelo [V], unas 100 veces menos que el efecto del KD, aunque la salida elemento a elemento sí cambia (hasta 4,9e-2 en el peor elemento). Por eso las conclusiones de P3 no dependen de TF32.
15. **¿Por qué mides una rebanada de 15 s y no el entrenamiento completo?** El coste por paso es constante; la ventana de 15 s lo caracteriza con energía y desglose bajo condiciones controladas. La energía total es extrapolación y se declara como tal.

## 9. Glosario

- **Regresión (frente a clasificación):** predecir un valor continuo (aquí, la señal limpia) en vez de una etiqueta.
- **Señal I/Q:** representación de una señal compleja con sus componentes en fase (I) y en cuadratura (Q). Aquí es un array (2, 1024).
- **16-QAM:** modulación con 16 símbolos que combinan amplitud y fase (4 bits por símbolo).
- **Filtro de coseno alzado raíz (RRC):** filtro de conformación de pulso que limita el ancho de banda; el roll-off (0,35) mide cuánto se ensancha.
- **Canal multitrayecto / desvanecimiento Rayleigh / perfil de retardo exponencial:** la señal llega por varios caminos con retardos y ganancias aleatorias; la amplitud sigue una ley Rayleigh y la potencia decae exponencialmente con el retardo.
- **AWGN:** ruido blanco gaussiano aditivo.
- **SNR (dB):** relación señal-ruido en decibelios. **Mejora de SNR:** SNR de salida menos SNR de entrada. **PSNR:** SNR referido al pico de la señal.
- **MSE:** error cuadrático medio, aquí por valor real (I o Q).
- **Normalización:** escalar cada ejemplo a potencia unidad (aquí por la RMS de la entrada ruidosa).
- **Train / val / test; fuga de datos:** entrenar, elegir hiperparámetros y evaluar por separado; fuga es que información de val o test influya en el entrenamiento.
- **Filtro de Wiener:** estimador lineal de mínimo error cuadrático medio. "Ciego" = sin conocer el SNR; "oráculo" = con SNR verdadero.
- **Convolución 1D, UNet:** red convolucional con codificador (reduce longitud y aumenta canales), bottleneck, decodificador y conexiones de salto (skip connections).
- **Aprendizaje residual:** la red estima la corrección (el ruido) en vez de la salida completa.
- **Parámetros, MACs, latencia:** número de pesos, operaciones de multiplicar-acumular, y tiempo de una inferencia; no son proporcionales entre sí.
- **Coste fijo de lanzar kernels:** tiempo mínimo por cada operación lanzada a la GPU desde la CPU; domina en modelos pequeños.
- **Adam, tasa de aprendizaje, batch, época:** optimizador, tamaño del paso de actualización, nº de ejemplos por actualización y una pasada completa por el train.
- **Sobreajuste, parada temprana (early stopping):** memorizar el train; parar cuando el MSE de validación no mejora durante 5 épocas.
- **Varianza entre semillas:** variación del resultado al cambiar la semilla aleatoria.
- **Knowledge Distillation (KD):** entrenar un modelo pequeño (student) imitando a uno grande (teacher). **KD de respuesta:** imitar la salida del teacher (α pondera el término del teacher). **AKD:** imitar los mapas de atención internos (β pondera ese término).
- **TF32:** formato de 19 bits que usan los tensor cores en convoluciones y multiplicaciones de matrices.
- **ONNX:** formato abierto de intercambio de modelos; se exporta para que otros motores (por ejemplo TensorRT) lo consuman.
- **MAXN:** perfil de potencia sin limitar de la Jetson (nombre real `MAXN_SUPER`).
- **Rebanada medida:** tramo corto de entrenamiento real medido con el instrumento de medida (protocolo D20).

## 10. Ficheros generados y cómo los usan las fases siguientes

| Fichero | Contenido | Uso en P4 a P8 |
|---|---|---|
| `datos/*.npy`, `datos/hashes.txt`, `datos/metadatos.json` | dataset (no versionado salvo hashes) | entradas de inferencia y calibración INT8 (con train) |
| `P3/generar_datos.py`, `verificar_datos.py` | generación y verificación | regenerar el dataset de forma reproducible |
| `P3/calidad.py` | métricas comunes | mismas métricas en todas las fases |
| `P3/referencia_clasica.py` | Wiener ciego, oráculo e identidad | referencia clásica |
| `P3/modelos.py` | UNet1D, identidad, mapas de atención | construcción de los modelos en P4 a P8 |
| `P3/entrenar.py`, `cola.py`, `rebanadas.py`, `evaluar.py`, `tabla_calidad.py`, `exportar_onnx.py`, `figuras.py` | entrenamiento, cola, rebanadas, evaluación, tablas, ONNX, figuras | reproducir y auditar P3 |
| `modelos/unet4_*.pth`, `modelos/unet16_*.pth` | mejores pesos de los estudiantes (versionados, ~43 MB en total). Los del teacher (`unet64_*.pth`, ~68 MB cada uno) **no se versionan** (D70); copia fuera del repo | pesos para PyTorch |
| `modelos/*.onnx`, `modelos/modelos_onnx.json` | 7 modelos exportados (uno por configuración) y manifiesto con sha256 | **entrada de TensorRT y onnxruntime** en P4 a P8; el del teacher no se versiona |
| `modelos/calidad.csv` | 126 filas de test (21 modelos × 6 grupos) más referencias | calidad de referencia que P4 a P8 cruzan con latencia y energía |
| `P3/resultados/P3_paso5_dimensionado.csv`, `P3_paso6_resumen.csv`, `P3_paso7_*.csv`, `P3_paso8_onnx.csv`, `P3_control_tf32.csv` | tablas de resultados | base de las figuras y de este informe |
| `P3/resultados/entrenamiento/*.csv y *.json` | curvas y resumen por run | auditoría del entrenamiento |
| `resultados/mediciones.csv`, `etapas.csv`, `sesiones.csv` | filas de dimensionado (seed = 0) y de las 21 rebanadas (`fase = train`, `repeticion` = semilla) | referencia de entrenamiento en MAXN para P8 |
| `P3/resultados/figuras/P3_fig1` a `P3_fig4` (PNG y PDF) | figuras | memoria y defensa |
| `P3/analisis/EXP-P3_bitacora.md`, `EXP-P3_informe.md` | bitácora y este informe | consulta y defensa |

Convenciones que P4 a P8 deben respetar: valores de `kd` = `no`, `resp`, `akd`; mismos flags de PyTorch (TF32 permitido en convoluciones); α = 0,3 y β = 0,03; semilla de las filas de dimensionado = 0 (pesos aleatorios) frente a las semillas 1 a 3 de los modelos entrenados.
