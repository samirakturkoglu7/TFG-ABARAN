<!-- Marcador de versión: EXP-P3-paso9-v1 -->
# EXP-P3 — Bitácora

**Experimento 3: Generación del conjunto de datos sintético, diseño de los modelos de denoising y entrenamiento de referencia con Knowledge Distillation en NVIDIA Jetson Orin Nano**

Identificador: EXP-P3. Perfil de trabajo: MAXN (perfil "MAXN" de set_profile.sh; nombre nvpmodel real `MAXN_SUPER`, ID 2 [V]).

Leyenda: [V] verificado con salida pegada · [E] estimación · [I] inferencia.
Numeración de decisiones: continúa la global de la campaña (P2 cerró en D31), así que P3 empieza en D32.

---

## Paso 1 de 9 — Decisiones de diseño de los datos

### D32. Qué aprende la red
- Entrada: señal tras el canal multitrayecto, más AWGN. Objetivo: la **misma señal tras el canal, sin ruido**.
- No se pide recuperar los símbolos transmitidos (eso sería ecualización + denoising, otro problema distinto). Así el filtro clásico (Wiener) y la red resuelven exactamente la misma tarea y la comparación es justa.

### D33. Señal de origen: 16-QAM con coseno alzado raíz (RRC)
- Símbolos 16-QAM i.i.d. uniformes, constelación normalizada a potencia media 1.
- Filtro RRC, roll-off beta = 0,35, 4 muestras por símbolo (sps = 4), duración 8 símbolos (33 coeficientes).
- Ventana de 1024 muestras = 256 símbolos. Se generan símbolos de sobra y se recorta el centro para evitar los transitorios del filtro y del canal.
- Por qué 16-QAM y no QPSK: [I] con QPSK la tarea es más fácil y la diferencia de calidad entre teacher y students se reduce, lo que deja poco margen para observar efecto de KD. Por qué no multitono: [I] sin alfabeto finito la señal es casi gaussiana en banda y un filtro lineal ya es casi óptimo; la red no tendría nada que aprender por encima del clásico.
- Por qué RRC y no RC: en un transmisor real el filtro de transmisión es RRC; el RC completo solo aparece después del filtro adaptado del receptor, que aquí no existe.
- Ancho de banda ocupado: (1 + 0,35)/4 = 0,3375 de la frecuencia de muestreo. [E] Un filtro paso bajo ideal eliminaría el 66 % de la potencia del ruido: ganancia máxima de un filtro lineal de unos 4,7 dB. Es la cota aproximada de la referencia clásica.

### D34. Canal: Rayleigh selectivo en frecuencia, perfil de retardo exponencial
- 8 caminos espaciados 1 muestra. Potencia del camino k: p_k proporcional a exp(-k/2), normalizada a suma 1 → p = [0,401 0,243 0,147 0,089 0,054 0,033 0,020 0,012].
- Cada coeficiente es complejo gaussiano CN(0, p_k): amplitud Rayleigh, fase uniforme.
- Desvanecimiento por bloques: el canal es constante dentro de la ventana y se sortea de nuevo en cada ejemplo.
- Dispersión de retardo RMS = 1,64 muestras (0,41 símbolos). [E] Ancho de banda de coherencia aproximado 1/(5·1,64) = 0,12·fs, menor que el ancho de la señal (0,34·fs): el canal es selectivo en frecuencia y deforma el espectro de forma distinta en cada ejemplo.
- Fuera de alcance (limitación declarada): desplazamiento de frecuencia, ruido de fase, Doppler dentro de la ventana, no linealidades.

### D35. SNR
- Definición por ventana y en toda la banda muestreada: SNR = P_limpia / sigma², con P_limpia la potencia media de esa ventana tras el canal. sigma² se calcula ejemplo a ejemplo a partir del SNR sorteado.
- Relación con la definición por símbolo: Es/N0 = SNR + 10·log10(4) = SNR + 6,02 dB. Se documenta para comparar con literatura.
- Train y val: SNR uniforme continuo en [0, 20] dB.
- Test: 5 grupos de 1000 ejemplos a SNR fijo {0, 5, 10, 15, 20} dB. El test global es la unión de los 5 grupos (un único dataset de test, con su SNR en un fichero aparte).
- Criterio de aceptación ±0,2 dB: se aplica a la **media de cada grupo** de SNR, no a cada ejemplo. [E] Con 1024 muestras complejas, la potencia de ruido de una ventana concreta fluctúa con desviación típica de unos 0,14 dB, así que una fracción de ejemplos sueltos supera 0,2 dB sin que haya ningún error.

### D36. Normalización por muestra, con la RMS de la entrada ruidosa
- Cada ejemplo se divide por la RMS de su señal ruidosa (I y Q juntos). El objetivo limpio se divide por el mismo factor. El factor se guarda.
- Motivo: es la única información disponible en inferencia (no se conoce la señal limpia), elimina la variación de potencia del desvanecimiento y no necesita estadísticas de train (no hay fuga de datos hacia val/test).
- Normalización global descartada: con Rayleigh la potencia por ventana varía mucho entre ejemplos y una escala global dejaría entradas de amplitud muy distinta.
- Consecuencia: la entrada normalizada tiene potencia 1; la limpia, 1/(1 + 10^(-SNR/10)) en media (0,50 a 0 dB; 0,99 a 20 dB).

### D37. Particiones y semillas
- train 40 000, val 5 000, test 5 000 (5 x 1000).
- Semilla maestra 2026. Con `numpy.random.SeedSequence(2026).spawn(...)` se derivan flujos independientes para train, val y cada grupo de test: no comparten números aleatorios.
- val: early stopping y barrido de hiperparámetros. test: solo evaluación final. Calibración INT8 (P5): con train.

### D38. Formato y tamaño
- Arrays float32 de forma (N, 2, 1024): canal 0 = I, canal 1 = Q.
- Ficheros por partición: `<p>_ruidosa.npy`, `<p>_limpia.npy`, `<p>_snr_db.npy`, `<p>_escala.npy`, `<p>_canal.npy` (coeficientes, complex64, N x 8).
- Los datos se generan solo en la Jetson (A7). No se versionan. Se versiona `datos/hashes.txt`.

| Partición | N | ruidosa | limpia | Total |
|---|---|---|---|---|
| train | 40 000 | 327,7 MB | 327,7 MB | 655,4 MB |
| val | 5 000 | 41,0 MB | 41,0 MB | 81,9 MB |
| test | 5 000 | 41,0 MB | 41,0 MB | 81,9 MB |
| metadatos (snr, escala, canal) | | | | ~3,6 MB |
| **Total** | | | | **~823 MB** (785 MiB) |

- [E] Memoria durante el entrenamiento: train + val en RAM de CPU ~737 MB, más contexto CUDA ~0,7-0,8 GB y modelo. Holgado en 8 GB.
- [E] Disco: hace falta ~1 GB libre más margen. Se comprueba en el reconocimiento.

### D39. Git
- `.npy`/`.npz` no se versionan: `.gitignore` propio en `Metodologia_Oficial/datos/`. Ídem `*.engine`, `*.plan`, `*.trt` en `Metodologia_Oficial/engines/`.
- `.pth` y `.onnx`: propuesta provisional, versionar solo los modelos finales si cada uno ocupa < 50 MB (P4-P8 no tienen que reentrenar). Se decide en el Paso 6 con tamaños reales.

### D40. Ubicación de scripts
- `generar_datos.py`, `modelos.py`, `entrenar.py` en `Metodologia_Oficial/P3/` (A1 prevalece sobre la ruta `datos/generar_datos.py` del enunciado). Los datos sí van en `Metodologia_Oficial/datos/`.

### Reconocimiento del entorno (salida `P3/resultados/P3_paso1_entorno.txt`, 2026-12-03 11:45)
- [V] L4T R36.4.7, kernel 5.15.148-tegra. Python 3.10.12. torch 2.5.0a0+872d972e41.nv24.08, CUDA disponible, dispositivo "Orin". TensorRT 10.3.0.
- [V] Modos en `/etc/nvpmodel.conf`: ID 0 = 15W, 1 = 25W, 2 = MAXN_SUPER, 3 = 7W. Modo en el momento del reconocimiento: 7W (ID 3), con 4 CPU en línea (0-3).
- [V] Objetivo de arranque por defecto: `graphical.target`. Hay que pasar a multi-user.target antes de cada sesión de medida (A3).
- [V] Script de perfiles: `P1/perfiles/set_profile.sh` (existe también `restore.sh`).
- [V] `medir.py` marca `P2-4c-v1`. Funciones disponibles: `iniciar_sesion`, `medir_inferencia`, `medir_entrenamiento`, `medir_etapas`, `esperar_enfriamiento`, `registrar_medicion`, `generar_run_id`, entre otras.
- [V] `Metodologia_Oficial/resultados/` existe y está vacía (solo `.gitkeep`): mediciones.csv, etapas.csv y sesiones.csv aún no existen.
- [V] Reposo propio de P2: 7W 5,568421 W; MAXN 7,340592 W.
- [V] numpy 1.26.4, scipy 1.8.0 (con aviso de incompatibilidad con numpy), matplotlib 3.5.1, pandas 1.3.5. onnx, onnxruntime y tmux NO instalados.
- [V] Disco: 75 GB libres. RAM: 7619 MB en total, 5771 MB disponibles.
- [V] git ignora `datos/*.npy` y `engines/*.engine|*.plan` (los `.gitignore` locales del Paso 1). NO ignora `*.pth`, `*.onnx` ni `*.log`.

### D41. Solo numpy para datos y referencia clásica
- scipy 1.8.0 avisa de que no es compatible con numpy 1.26.4 [V]. Los filtros y la FFT se hacen con numpy, que además se puede reproducir bit a bit en la misma plataforma. No se usa pandas: CSV con el módulo `csv`.

### D42. Lanzamientos desatendidos con nohup
- tmux no está instalado [V]. Instalarlo con apt modifica el sistema sin necesidad: se usa `nohup` + `setsid` con salida a un `.log`.

### D43. Logs crudos fuera de git
- Se añade `*.log` a `.gitignore` locales en `Metodologia_Oficial/resultados/` y `Metodologia_Oficial/P3/resultados/`. Las salidas que se versionan se guardan como `.txt` o `.csv`.

### D44. onnx / onnxruntime (aplazado al Paso 8)
- No están instalados [V]. Riesgo [I]: un `pip install` sin cuidado puede actualizar numpy y romper el torch de NVIDIA. En el Paso 8 se instalará fijando numpy==1.26.4 y comprobando torch antes y después.

---

## Paso 2 de 9 — Generación del dataset
- Scripts: `P3/generar_datos.py` (genera los .npy, `datos/hashes.txt` y `datos/metadatos.json`) y `P3/verificar_datos.py` (hashes, formas, SNR medido frente a nominal, potencias, banda ocupada, figuras).
- Detalle de implementación: generación en bloques de 2000 ejemplos con un único generador PCG64 por partición. El tamaño de bloque es una constante del diseño, porque cambiarlo cambia los datos.
- Prueba en el entorno de desarrollo (x86, numpy 2.5.3, N reducido; NO son los datos oficiales): verificación correcta, desviación típica del error de SNR por ejemplo ≈ 0,13-0,15 dB (coincide con la estimación de 0,14 dB de D35), 99,98 % de la potencia limpia dentro de la banda ocupada, dos ejecuciones con hashes idénticos.
- Resultados en la Jetson (`P3/resultados/P3_paso2_generacion.txt`, `P3_paso2_verificacion.txt`, `P3_paso2_verificacion_snr.csv`):
  - [V] 15 ficheros, 822,8 MB, generación 18,1 s (la placa estaba en 7W; el perfil no influye en los datos).
  - [V] Los 15 hashes son correctos con verificar_datos.py y con `sha256sum -c`. Regenerar en una carpeta temporal da hashes idénticos: REPRODUCIBLE.
  - [V] SNR medido frente a nominal: desviación máxima de la media de un grupo = 0,0108 dB (test 5 dB), muy por debajo de ±0,2 dB. Desviación típica por ejemplo 0,133-0,138 dB; un 13-15 % de ejemplos sueltos supera 0,2 dB, como se preveía en D35.
  - [V] Entrada normalizada con potencia 1,000000. Potencia limpia sin normalizar: media 0,99-1,01, p5 ≈ 0,19-0,20, p95 ≈ 2,46-2,52 (desvanecimiento Rayleigh).
  - [V] El 99,982 % de la potencia limpia está en |f| <= 0,16875·fs, que es el 33,7 % de la banda.
  - Criterio de aceptación "SNR medido = nominal (±0,2 dB)": CUMPLIDO.

---

## Paso 3 de 9 — Referencia clásica

### D45. Métricas de calidad (comunes a P3-P8, en `P3/calidad.py`)
- Todas se calculan por ejemplo, en el dominio normalizado, y después se resumen con media y desviación típica. Global = los 5000 ejemplos de test; además, una fila por grupo de SNR.
- MSE: por valor real (I o Q), sobre los 2048 valores de la ventana.
- SNR de salida = 10·log10(P_limpia / mean|salida − limpia|²). Mejora de SNR = SNR de salida − SNR de entrada.
- PSNR = 10·log10(max|limpia|² / mean|salida − limpia|²), con el pico del módulo complejo de la propia ventana. Es igual a SNR de salida + PAPR de la ventana: no aporta información independiente y se mantiene solo porque lo pide el enunciado y lo usa la literatura de referencia. La métrica principal es la mejora de SNR.
- `modelos/calidad.csv`: columnas fijas (`calidad.COLUMNAS_CALIDAD`). Reescribir un modelo sustituye sus filas en lugar de duplicarlas.

### D46. Referencia clásica: Wiener ciego en frecuencia
- Elegido frente al umbral en frecuencia porque el Wiener es el estimador lineal de mínimo MSE. El umbral (pasa-banda ideal) es un caso particular suyo: fuera de la banda, el Wiener ya anula la señal.
- "Ciego": por ejemplo y usando solo la entrada ruidosa, igual que la red. El ruido se estima con la potencia fuera de banda (|f| > 0,20·fs) y la señal restando ese ruido al espectro de la entrada suavizado con W bins. W se elige en val.
- Se añaden dos filas de contexto: `identidad` (sin filtrar) y `clasico_oraculo` (Wiener con el SNR verdadero y el espectro medio de train; usa información que la red no tiene).
- Prueba en x86 con datos reducidos (no oficiales, ya superada por los datos oficiales de abajo): W = 33; mejora de SNR del ciego 5,1 dB en conjunto (6,6 dB a 0 dB, 3,9 dB a 20 dB). El ciego empata o supera ligeramente al oráculo [I: el ciego se adapta al espectro del canal de cada ejemplo y el oráculo solo conoce el espectro medio].

### Resultados oficiales del Paso 3 (Jetson, `P3/resultados/P3_paso3_referencia_clasica.txt`)
- [V] W = 33 (mínimo MSE en val: 1,98e-2; W=65 da 1,99e-2, la curva es plana alrededor).
- [V] Test, mejora de SNR del `clasico` (Wiener ciego): global 5,135 dB; a 0 dB 6,580; 5 dB 5,612; 10 dB 5,016; 15 dB 4,535; 20 dB 3,933. MSE global 2,20e-2 (identidad 8,72e-2).
- [V] `clasico_oraculo`: global 5,056 dB, algo PEOR que el ciego en todos los grupos salvo 15 y 20 dB, donde es 0,01-0,02 dB mejor. [I] El ciego se adapta al espectro de cada ejemplo; el oráculo solo conoce el espectro medio del canal.
- [V] `identidad`: mejora 0,0000 en todos los grupos (comprobación de coherencia).
- Listón para la red: **5,14 dB de mejora global**; la red tiene que superarlo claramente (criterio de aceptación).

---

## Paso 4 de 9 — modelos.py

### D47. Arquitectura fija; solo varía el ancho
- Profundidad 4, kernel 5, Conv1d sin bias + BatchNorm1d + ReLU, dos capas por bloque. Canales: ancho·2^i en los encoders y ancho·16 en el bottleneck. Longitudes: 1024, 512, 256, 128 y 64 en el bottleneck.
- Teacher y students comparten profundidad y kernel: así los mapas de AKD tienen la misma longitud en los dos y no hace falta interpolar.
- Kernel 5 con profundidad 4: [E] el campo receptivo cubre bien la dispersión de retardo del canal (8 muestras) en todos los niveles. No se ha explorado otra combinación (limitación).
- BatchNorm y no GroupNorm/LayerNorm: [I] más rápida en TensorRT (se funde con la convolución). Consecuencia: en el entrenamiento, batch pequeño empeora BN; con batch 64-128 no es problema. Se fija el batch en el Paso 6.

### D48. Salida residual
- La cabeza (Conv1d 1x1) estima el RUIDO y la salida es entrada − ruido estimado. La red parte de la identidad, y solo tiene que aprender la corrección. Comprobado: con la cabeza a cero, la salida es exactamente la entrada.

### D49. Modelo identidad
- `x.clone()`: 1 kernel de copia en GPU. Es un suelo de coste fijo, no es "cero": incluye llamada a PyTorch, lanzamiento del kernel y sincronización. Se usa para el cociente del Paso 5.

### D50. Nomenclatura de kd (A9)
- Valores de la columna `kd`: `no` (sin KD), `resp` (KD de respuesta) y `akd` (KD por atención), en `modelos.KD_VALORES`. El teacher es `kd=no`. Los modelos de calidad.csv y mediciones.csv usan los mismos valores.
- Los modelos se llaman `unet<ancho>`; `tamano_bc` = ancho base.

### D51. AKD: mapa de atención
- Mapa de atención espacial: media sobre canales de |F|², aplanado en longitud y normalizado L2 (norma exactamente 1). Se toma en cada encoder y en el bottleneck: 5 mapas con profundidad 4. Con ReLU a la salida de cada bloque, los mapas no tienen valores negativos.
- Corregido durante la prueba: con eps=1e-8 sumado a la norma, los mapas del bottleneck salían con norma 0,98; ahora se usa `F.normalize` y la norma es 1,0.

### Prueba en x86 (CPU, torch 2.15; no es el entorno de medida)
- [V en x86] Parámetros por ancho: 4: 67 566 · 8: 268 570 · 16: 1 070 898 · 32: 4 276 834 · 64: 17 093 826 · 96: 38 450 978. MACs batch 1 (M): 8,0 · 31,9 · 127,3 · 509,0 · 2035 · 4578. Los parámetros y las MACs son independientes de la plataforma; crecen ≈ x4 al duplicar el ancho.
- [E] Tamaño en fp32: de 0,27 MB (ancho 4) a 153,8 MB (ancho 96). Con 153,8 MB el ancho 96 no se podría versionar en git como .pth (límite 100 MB por fichero).

### Resultados oficiales del Paso 4 (Jetson, `P3/resultados/P3_paso4_modelos.txt`)
- [V] torch 2.5.0a0+872d972e41.nv24.08 con CUDA: formas (b, 2, 1024) en batch 1 y 32, residual con cabeza a cero (diferencia 0), mapas de longitudes 1024/512/256/128/64 con norma de atención 1,0, sin hooks restantes, identidad en memoria distinta: todo OK.
- [V] Parámetros por ancho 4, 8, 16, 32, 64, 96: 67 566 · 268 570 · 1 070 898 · 4 276 834 · 17 093 826 · 38 450 978. MACs batch 1 (M): 8,0 · 31,9 · 127,3 · 509,0 · 2035,0 · 4578,2.

---

## Paso 5 de 9 — Dimensionado en MAXN

### Lectura de medir.py (P2-4c-v1), README e informe EXP-P2 (ficheros recibidos el 2026-12-03)
- [V] `ContextoMedida.kd` y `tamano_bc` están tipados como int, pero nada los valida: `kd="no"|"resp"|"akd"` se escribe tal cual en el CSV y entra en `generar_run_id` (json con default=str). No hace falta modificar medir.py.
- [V] `medir_inferencia(modo="latencia")` integra la energía sobre la pasada de latencia y añade el aviso `energia_en_modo_latencia`: las medidas del dimensionado salen `AVISO:energia_en_modo_latencia`. Es el estado esperado; los datos son válidos.
- [V] Para P4-P8: `medir_entrenamiento` ejecuta la pasada 1 (desglose) ANTES de la ventana y rellena solo `lat_media_ms` (tiempo medio por paso; sin p50/p95) y `n_iter` = n_pasos. La ventana exige >= 10 s. `calentar_fn` se ejecuta dentro de la ventana, antes de t0. Con `calentar_fn=None` sale `AVISO:sin_precalentamiento`.
- [V] El lanzador es `P2/scripts/p2_lanzar.sh <PERFIL> [--siguiente ...] [--restr ...] -- <comando>` (README §4). Cambiar de 7W a MAXN cambia el grupo de TPC y exige reinicio.

### D52. Qué se mide en el dimensionado
- Modo `latencia`, PyTorch FP32, batch 1 y 32, pesos aleatorios sin entrenar (la latencia no depende de los valores de los pesos), modelo en `eval()` y `torch.no_grad()`, entrada aleatoria fija (semilla 0).
- Filas de mediciones.csv: fase=infer, runtime=pytorch, precision=fp32, kd=no, **seed=0 (= pesos aleatorios sin entrenar; distingue estas filas de las de los modelos entrenados)**, tamano_bc=ancho (vacío en la identidad), repeticion=1.
- `min_iter` = 200 (en vez de 500) y 10 s de ventana: con ancho 96 y batch 32 una inferencia puede tardar [E] cientos de ms y 500 iteraciones serían minutos por medida. p50 y p95 salen de >= 200 muestras (de miles en los modelos rápidos). El p99 de estas filas no se interpreta.
- Orden: identidad, y anchos de menor a mayor; batch 1 antes que 32. Cada medida arranca a <= 50 °C (medir.py espera a enfriar).
- Parámetros y MACs de la tabla se calculan con modelos.py a partir de los datos de la medida; no se teclean.

### D53. Qué significa "fp32" en PyTorch (amenaza a la validez, a declarar)
- Por defecto PyTorch permite TF32 en las convoluciones (`cudnn.allow_tf32=True`) y no en matmul. Si la GPU de la Orin lo usa, el "FP32" de las convoluciones es en realidad TF32 (mantisa de 10 bits). TensorRT también usa TF32 por defecto en Ampere si no se desactiva.
- Decisión: NO se tocan los flags (comportamiento por defecto = el que tendría un usuario), y se registran en `sesiones.csv` (columna `notas`) y en la salida de cada ejecución. Hay que decir en la memoria "FP32 con TF32 permitido en convoluciones" y mantener los mismos flags en P4-P8. Estado [V] (consola del Paso 5): `cudnn.allow_tf32=True`, `cudnn.benchmark=False`, `matmul.allow_tf32=False`. Que cuDNN llegue a usar tensor cores sigue siendo [I].

### D54. El criterio "teacher >= 5 x identidad en batch 1" discrimina poco (aviso)
- La identidad lanza 1 kernel; la UNet lanza [E] del orden de 100 (conv, BatchNorm, ReLU, pool, concatenación...). Con PyTorch eager en la CPU de la Orin, en batch 1 la latencia de una red pequeña está dominada por lanzar esos kernels, no por las operaciones [I]. Si es así, el cociente a la identidad cuenta sobre todo kernels y lo cumplirá cualquier ancho, y los anchos pequeños darán latencias casi iguales en batch 1. La tabla lo confirma o lo desmiente. Si se confirma, la comparación teacher/students se apoya en batch 32, en MACs y en los parámetros, y se declara.

### D55. Sesión de medida en una sola pasada (decisión de procedimiento)
- Estado actual: 7W (ID 3) y `graphical.target`. MAXN_SUPER (ID 2) cambia el grupo de TPC y exige reinicio. En vez de seguir el flujo del README (primer reinicio al pasar a multi-user, segundo al cambiar el perfil), se fija todo ANTES de un único reinicio: `systemctl set-default multi-user.target` y `nvpmodel -m 2`. El lanzador aplica después jetson_clocks y el ventilador y verifica el perfil.
- Deshacer: `bash P1/perfiles/restore.sh && sudo systemctl set-default graphical.target && sudo reboot` (README §4).
- Sin SSH durante la medida (README §1): se trabaja en la consola de la placa y los resultados se suben con git push desde ahí.

### Resultados oficiales del Paso 5 (Jetson, 2026-12-03 ~13:10-13:20; `P3/resultados/P3_paso5_dimensionado.csv` y `P3_paso5_tabla.txt`)
- [V] Condiciones: `NV Power Mode: MAXN_SUPER` (ID 2), `multi-user.target`, `display-manager` inactivo. T inicial 42,1-49,3 °C (todas <= 50), T máx 55,8 °C. 14 medidas, todas `AVISO:energia_en_modo_latencia` (esperado). Temperatura ambiente [E]: 23-24 °C dicha por el usuario, sin termómetro; se pasó 23,5. Pendiente verificar en sesiones.csv.
- [V] Latencia p50 en ms, batch 1: identidad 0,0933 · ancho 4: 6,211 · 8: 6,355 · 16: 6,608 · 32: 6,837 · 64: 9,461 · 96: 17,835. Batch 32: identidad 0,0932 · 6,233 · 6,407 · 8,867 · 18,590 · 55,730 · 131,935. p95 a menos de ~1,5 % del p50 salvo ancho 8 batch 32 (6,81 frente a 6,41).
- [V] D54 confirmado: en batch 1 la latencia sube 10 % de ancho 4 a 32 con 63 veces más parámetros; el criterio "teacher >= 5 x identidad" lo cumplen todos (66,6-191,2 x en batch 1) y no discrimina. Régimen limitado por cálculo desde el ancho 64 (batch 1) y el 32 (batch 32): del 64 al 96, MACs x2,25 y latencia x2,37 (batch 32).
- [I] El suelo de ~6,2 ms depende de la CPU (lanzamiento de kernels desde PyTorch eager). En P8 (menos núcleos o MHz) los modelos pequeños cambiarán sobre todo por la CPU y los grandes por la GPU.
- [I] Tasa efectiva en batch 32 = 2 x MACs x 32 / latencia: ancho 64: 2,34 TFLOP/s; ancho 96: 2,22. El pico FP32 por núcleos CUDA es 2,09 TFLOP/s (1024 núcleos x 2 x 1,02 GHz; cálculo propio). Supera el pico: la convolución no es FP32 puro; consistente con TF32 (D53) o con algoritmos que hacen menos operaciones que la convolución directa. Flags confirmados en la consola real [V] (D53); el uso efectivo de tensor cores sigue siendo [I].
- Nota: el primer fichero entregado como P3_paso5_consola.txt era la salida de la tabla; la consola real se recibió después.
- [V] Condiciones de sesión (consola real + `sesiones.csv`): lanzador con perfil `MAXN_SUPER` (ID 2), 6 núcleos a 1728 MHz, GPU a 1020 MHz, 4 TPC, ventilador pwm1=255; resultado VÁLIDO; reposo propio 7,340592 W; `git_sucio=0`, commit `a637dd2`; `TFG_PERFIL=MAXN`.
- [E] Temperatura ambiente 23,5 °C en `sesiones.csv`: estimación del usuario (23-24 °C), sin termómetro. Declararlo en la memoria.

### D56. Teacher y students (visto bueno del usuario, A6a, 2026-12-03 13:26)
- **Teacher: ancho 64** (17 093 826 parámetros; .pth de ~68 MB, versionable). **Students: anchos 4 (67 566) y 16 (1 070 898).** Opción 1 de las 3 presentadas.
- Motivos: única opción con separación clara en batch 32 (el ancho 64 es 8,9 x el 4 y 6,3 x el 16); el ancho 96 queda descartado (17 h solo para el teacher con 3 semillas [E] y .pth de 154 MB > 100 MB de git). Los anchos 4 y 8 tienen la misma latencia (6,2 y 6,4 ms) en MAXN: se elige el 4 por barato y por tener más probabilidad de hueco de calidad que KD pueda rellenar [I].
- Limitación declarada: en batch 1 la separación teacher/student es de solo 1,4-1,5 x (suelo de lanzamiento de la CPU). La comparación se apoya en batch 32, MACs y parámetros.

---

## Paso 6a de 9 — entrenar.py y prueba de duración

### D57. Carga de datos (misma configuración en P8; A4)
- Dataset completo en RAM de CPU (train 655 MB + val 82 MB). `DataLoader` con `num_workers=2`, `pin_memory=True`, `prefetch_factor=2`, `persistent_workers=True`. El dataset devuelve el lote entero por lista de índices (un `index_select` por lote, no un bucle por muestra).
- Por qué 2 workers: el trabajo por lote es ligero (~1 MB) y el proceso principal ya ocupa un núcleo lanzando kernels (D54). Con 2 workers quedan núcleos libres en MAXN (6) y a la vez hay competencia real cuando P8 reduzca núcleos, que es lo que se quiere observar. No se ha medido el efecto de 1, 2 o 4 workers (amenaza a la validez).
- La validación no usa workers (trozos de 250 muestras leídos del tensor en RAM). Es una parte de la etapa `validacion`.

### D58. Pérdidas e hiperparámetros
- Adam (lr 1e-3, valores por defecto de PyTorch: sin `fused`), MSE, batch 64 (625 pasos por época con drop_last), `ReduceLROnPlateau` (factor 0,5, paciencia 2, mínimo 1e-5), early stopping con paciencia 5 y mejora relativa mínima 0,1 %, máximo 40 épocas. FP32 sin AMP. Mismos flags de PyTorch que en el dimensionado (D53).
- Métrica de early stopping: MSE por valor real en val, calculada igual para TODOS los modelos (con y sin KD), no la pérdida de entrenamiento: así es comparable.
- KD de respuesta (`resp`): (1-alfa) * MSE(salida, objetivo) + alfa * MSE(salida, salida del teacher). AKD (`akd`): MSE(salida, objetivo) + beta * suma, sobre los 4 encoders y el bottleneck, de la distancia L2 al cuadrado entre los mapas de atención normalizados (media por lote). El teacher va en `eval()` y congelado.
- [V en CPU, datos reducidos] El término de atención vale ~2 al inicio (suma de 5 niveles) frente a un MSE de ~0,2: con beta = 10 domina por un factor ~100. El barrido de beta debe ir por debajo de 1 (p. ej. 0,03, 0,1, 0,3), y se decide con un teacher real entrenado, no con valores de prueba.

### D59. Reanudación, nombres y ficheros
- Se guarda un checkpoint completo (`modelos/<run>.last.pt`: modelo, optimizador, scheduler, historial y contadores) al final de CADA época y los mejores pesos en `modelos/<run>.pth`. `--reanudar` continúa. [V en CPU] 4 épocas seguidas y 2 + reanudar a 4 dan el mismo MSE de val. Los `.last.pt` no se versionan (`modelos/.gitignore`).
- Run: `unet<ancho>_<kd>[_a<alfa>|_b<beta>]_s<semilla>`. Curvas y resumen en `P3/resultados/entrenamiento/<run>.csv` y `.json` (el enunciado dice `<run_id>.csv`: aquí `run` no es el `run_id` de medir.py, que se genera al medir la rodaja).
- Tiempo: se registra el tiempo de reloj real de cada época y el total (A4), no se mide con medir.py. La rodaja medida con el protocolo D20 se añadirá en el Paso 6b con la misma clase `Entrenador` (la época ya usa el patrón `with etapa(...)`).

### Resultados oficiales de la prueba de duración del Paso 6a (Jetson, 2026-12-03 ~13:41-13:55; `P3/resultados/P3_paso6_prueba.txt` y `P3_paso6_estado.txt`)
- [V] Estado: `MAXN_SUPER` (ID 2), `multi-user.target`, 6 núcleos, CPU 1728 MHz, GPU 1020 MHz, RAM disponible 6493 MB. Flags: `cudnn.allow_tf32=True`, `cudnn.benchmark=False`. Batch 64, 625 pasos por época, 40000 muestras de train, 5000 de val.
- [V] Segundos por época (1 época, con arranque en frío, `entrenar.py` v1, teacher aleatorio ancho 64 EN VIVO en los KD): ancho 4: sin KD 16,8 · resp 76,4 · akd 81,4. Ancho 16: sin KD 35,6 · resp 99,6 · akd 106,9. Ancho 64: sin KD 210,1.
- [V] El teacher en vivo cuesta ~60-64 s por época (resp menos sin KD: 59,6 s en ancho 4 y 64,0 s en ancho 16): el 78 % del tiempo de un ancho 4 con KD. AKD añade 5-7 s más (hooks).
- [V, solo 1 época] MSE de val tras la época 1 (sin KD): ancho 4: 0,02757 · ancho 16: 0,01983 · ancho 64: 0,01896. Entre ancho 16 y 64 solo hay un 4,5 % de diferencia. [I] Si se mantiene al converger, el KD en ancho 16 tendrá poco margen; el ancho 4 es donde más se debería notar.

---

## Paso 6b de 9 — Caché del teacher, rebanadas medidas y cola de entrenamientos (visto bueno A6b: 2026-12-03 14:03; el profesor autoriza dejar la Jetson encendida toda la noche)

### D60. Salidas del teacher precalculadas (entrenamiento), teacher en vivo (rebanada medida)
- El teacher está congelado y en `eval()`, y el conjunto de train es fijo (solo cambia el orden de los lotes): sus salidas (`resp`) o sus mapas de atención normalizados (`akd`, 5 niveles) se calculan UNA vez por teacher y se sirven desde RAM (~650 MB). Ahorra ~60 s por época en cada entrenamiento con KD: las 12 corridas finales bajan de ~12 h a ~4 h [E].
- [V en CPU] Con un teacher aleatorio ancho 16, la época completa da el MISMO loss, mse, término extra y mse de val con caché y en vivo (diferencia relativa máxima 0,0), tanto en `resp` como en `akd`. En la Jetson (TF32, lotes distintos al calcular) puede haber ruido numérico de ~1e-6 [I].
- Trade-off: el reloj de entrenamiento ya no incluye el coste del teacher. Por eso la rebanada medida (D61) usa el teacher EN VIVO: el coste de KD que se reporta es el real de un KD sin atajos. El tiempo y la energía del entrenamiento con caché no se miden: la energía total sería una extrapolación.
- `--teacher-vivo` desactiva la caché. El `.json` de cada run guarda `teacher_cache` y `teacher_precalculo_s`.
- Emparejado: el estudiante de semilla k usa el teacher de semilla k, de modo que la std entre semillas incluye la varianza del teacher.

### D61. Rebanada medida de entrenamiento (D20) — qué se mide y cómo se rellenan las columnas
- Script `P3/rebanadas.py`, dentro del lanzador (`p2_lanzar.sh MAXN`), exige temperatura ambiente. 7 configuraciones (w64 sin KD; w4 y w16 x no/resp/akd) x 3 semillas = 21 rebanadas. Reanudable.
- Una rebanada = `n` pasos de entrenamiento reales (misma clase `Entrenador`, mismo DataLoader: 2 workers, pin_memory, persistentes) sobre un modelo recién inicializado y desechable. No toca `modelos/` ni el entrenamiento real. `n` se calibra (20 pasos de calentamiento y 30 cronometrados) para que la ventana dure ~15 s (mínimo exigido: 10 s; margen del 50 %).
- Teacher de KD: pesos ALEATORIOS ancho 64, en vivo. [I] El tiempo por paso no depende de los valores; la potencia podría depender algo de ellos.
- `medir_entrenamiento`: calentamiento >= 3 s con la GPU cargada, pasada 1 con `Etapas` (`sync_cada=1`, fuera de la ventana de energía) y pasada 2 sin cronometrar dentro de la ventana, tras `esperar_enfriamiento` (<= 50 °C).
- `mediciones.csv`: `fase=train`, `runtime=pytorch`, `precision=fp32`, `modelo=unet<ancho>`, `tamano_bc=<ancho>`, `kd=no|resp|akd`, `batch=64`, `seed` y `repeticion` = semilla (el `run_id` no incluye la semilla; si no, las 3 semillas chocarían), `n_iter` = pasos, `lat_media_ms` = ms por PASO (no por muestra), `throughput_mps` = muestras/s, `energia_muestra_mj` y `energia_neta_muestra_mj` = mJ por muestra procesada, `cuda_max_alloc_mb` = pico de GPU.
- `etapas.csv`: `carga_datos`, `forward`, `forward_teacher` (solo con KD), `backward`, `optim_step`, `total_extremo_a_extremo` (pasada 1) y `validacion` (1 pasada de val de 5000 muestras, media de 3; `n=3`, `porcentaje_total` vacío). Control: suma de etapas frente al total (límite +-5 %; [V en CPU] -0,5 % y -0,03 %). La consola imprime también el coste de medir (tiempo pasada 1 / tiempo pasada 2).
- Límites: la validación y el guardado de checkpoints no están en la ventana de energía; energía total por entrenamiento = mJ/muestra x muestras vistas (épocas x 40000) [E]. Las rebanadas se miden ANTES de lanzar la cola, con el usuario presente y la temperatura ambiente conocida (23,5 °C [E]). No se miden de noche.

### D62. Cola de entrenamientos y barrido de alfa y beta
- `P3/cola.py` ejecuta secuencialmente procesos `entrenar.py --reanudar` (un fallo o la falta del teacher se anotan y se sigue). Orden de la noche: estudiantes sin KD (w4 y w16, 3 semillas), teacher w64 semilla 1, barrido (w4, semilla 1, teacher semilla 1), teacher w64 semillas 2 y 3. Tiempos máximos [E], con 40 épocas: 1,75 h + 2,3 h + 1,4 h + 4,7 h = 10,1 h (más ~0,7 h de rebanadas). Con early stopping probablemente menos [I].
- Barrido provisional: KD de respuesta alfa en {0,3, 0,5, 0,7}; AKD beta en {0,03, 0,1, 0,3} (beta < 1, D58). Selección: menor MSE de val, regla fijada antes de ver resultados. Limitaciones: una sola semilla y solo ancho 4; el alfa y el beta elegidos se aplican también al ancho 16 (suposición). Si las diferencias entre configuraciones son menores que la std entre semillas, no se presentará un ganador.
- Mañana: `cola.py --fase kd_final --alfa A --beta B` (12 KD: w4 y w16 x resp/akd x 3 semillas, ~4,2 h [E]) y Paso 7.
- Los `.pth` de los 3 teachers pesan ~68 MB cada uno (< 100 MB de GitHub, pero > 50 MB: aviso al subir). No se hace `git add` de `modelos/unet64_*` hasta decidirlo.

### D63. Operación desatendida
- Lanzar con `setsid nohup` (no hay tmux; D42). La cola no espera enfriamiento: el entrenamiento real no se mide en energía. La temperatura de la GPU/CPU queda registrada al inicio de cada trabajo cuando `medir.py` la puede leer. El .log de cada entrenamiento no se versiona (D43).
- Si el proceso se corta (apagón, reinicio), relanzar el mismo comando de la cola: salta lo terminado y reanuda el entrenamiento en curso desde el último checkpoint.

### Resultados oficiales del Paso 6b (Jetson, 2026-12-03; `P3/resultados/P3_paso6b_prueba_cache.txt`, `P3_paso6b_prueba_etapas.txt`, `P3_paso6b_rebanadas.txt`)
- [V] Caché del teacher (teacher aleatorio ancho 64): se calcula en 60,6 s (resp) y 63,3 s (akd). Época de un ancho 4 con caché: resp 15,6 s (con teacher en vivo eran 76,4 s) y akd 20,5 s (81,4 s).
- [V] Prueba de etapas (`--seco`): ancho 4 sin KD: carga 1,7 %, forward 37,9 %, backward 50,4 %, optim_step 8,4 %; suma de etapas -1,69 % frente al total. Ancho 4 akd: forward_teacher 73,9 %; suma -0,38 %.
- [V] Rebanadas: 21 de 21 OK, ninguna inválida. Sesión: perfil `MAXN` VÁLIDO (MAXN_SUPER ID 2), reposo propio 7,340592 W, T ambiente 23,5 °C [E] (estimación del usuario). Ventana 14,3-15,1 s en todas (mínimo 10 s). Duración total ~30 min (14:35-15:05). Suma de etapas entre -0,1 % y -1,6 % (límite ±5 %). Coste de medir (pasada 1 / pasada 2): x1,01 a x1,17.
- [V] ms por paso / muestras por s / mJ por muestra (neta) / potencia media (media de 3 semillas; las semillas difieren menos de un 1 %):
  - ancho 64 sin KD: 320,6 / 200 / 114,3 (77,6) / 22,8 W; CUDA max 1154 MB.
  - ancho 4: sin KD 22,8 / 2800 / 5,39 (2,76) / 15,1 W · resp 120,2 / 533 / 40,7 (26,9) / 21,7 W · akd 127,3 / 503 / 42,8 (28,2) / 21,5 W; CUDA max 122 / 246 / 267 MB.
  - ancho 16: sin KD 54,1 / 1182 / 17,5 (11,3) / 20,7 W · resp 156,6 / 409 / 53,4 (35,5) / 21,8 W · akd 167,6 / 382 / 56,9 (37,7) / 21,7 W; CUDA max 290 / 290 / 421 MB.
  - Validación (1 pasada de 5000 muestras): ancho 4 0,43 s · ancho 16 1,22 s · ancho 64 7,6 s.
- [V] Con teacher en vivo, entrenar un ancho 4 con KD cuesta ~7,5 x más energía por muestra que sin KD (resp 40,7 frente a 5,39 mJ). En ancho 16, ~3 x. Es el coste de KD sin el atajo de la caché (D60).
- [V] Consistencia: ancho 64: 320,6 ms x 625 pasos + 7,6 s de validación = ~208 s por época, igual que los 210 s de la prueba de duración del Paso 6a.
- [I] El ancho 4 sin KD (22,8 ms por paso) está limitado por lanzamiento de kernels de la CPU (como en D54), y por eso su potencia media es la más baja (15,1 W).
- Aviso: la temperatura inicial de las rebanadas fue 49,3-50,0 °C (el protocolo exige <= 50 °C): cumple, pero en el límite, y es similar entre configuraciones. Temperatura máxima 51,2-56,4 °C. En el dimensionado (Paso 5) la inicial era 42,1-49,3 °C: no es la misma condición térmica de partida.
- [V] Cola de la noche lanzada a las ~15:15 (`cola.py --fase noche`, 15 trabajos). El trabajo 1 empezó y el proceso estaba vivo (PID 15323); lecturas térmicas de algunas zonas no disponibles en B12, sin consecuencias; temperatura máxima leída ~51,7 °C.

### Resultados oficiales de la cola nocturna (Jetson, lanzada 2026-12-03 ~15:15; `P3/resultados/P3_paso6_resumen.csv` y `P3/resultados/entrenamiento/*.json`)
- [V] Los 15 trabajos terminaron (sin fallos). Reloj total 5,72 h (teachers 3,41 h, sweep 1,11 h, w16 0,77 h, w4 0,43 h) frente a las 10,1 h máximas estimadas: el early stopping paró mucho antes de las 40 épocas. Tiempo por época medido: w4 sin KD 14,1-14,5 s; w4 con KD (caché) 14,5-15,0 s resp y 19,7-20,8 s akd; w16 sin KD 35,2 s; w64 208,6-209,0 s.
- [V] Mejor MSE de val (media de 3 semillas ± std muestral) y épocas hasta parar: teacher w64 0,016527 ± 0,000013 (18, 20 y 20 épocas; mejor época 13-15) · student w16 sin KD 0,016604 ± 0,000028 (22-34 épocas) · student w4 sin KD 0,018088 ± 0,000268 (32-39 épocas).
- [V] Brechas: w16 frente a teacher +0,46 % (0,02 dB en MSE). w4 frente a teacher +9,4 % (0,39 dB); w4 frente a w16 +8,9 %. La std entre semillas del w4 sin KD es 1,5 % del valor.
- [V] Barrido (ancho 4, semilla 1, teacher semilla 1; mejor val y diferencia frente a w4 sin KD semilla 1 = 0,017814): resp alfa 0,3: 0,017667 (-0,82 %; 40 épocas, tope) · alfa 0,5: 0,017817 (+0,02 %; paró) · alfa 0,7: 0,017880 (+0,37 %; paró). AKD beta 0,03: 0,018067 (+1,42 %; 40 épocas, tope) · beta 0,1: 0,018327 (+2,88 %; 40 épocas, tope, mejor época 40) · beta 0,3: 0,018887 (+6,02 %; paró).
- [V] Tendencia monótona: más peso del teacher, peor resultado, tanto en resp como en akd. AKD empeora en todos los valores probados. El único valor mejor que sin KD es resp alfa 0,3 (-0,82 %), por debajo de la std entre semillas (1,5 %): no se puede afirmar que sea una mejora [I].
- [I] Interpretación (hipótesis, no medida): en regresión de denoising la señal limpia ya es la supervisión óptima; la salida del teacher es una aproximación de esa misma señal (sin la información adicional que dan las probabilidades en clasificación), y el teacher apenas mejora al w16 (0,46 %). Los valores de alfa y beta más bajos solo se acercan al caso sin KD.
- Límites: alfa 0,3 y beta 0,03 son los extremos de la rejilla (el óptimo podría estar fuera, aunque la tendencia monótona indica que sería el caso sin KD); una semilla; los runs que llegaron a 40 épocas (resp 0,3; akd 0,03 y 0,1) se pararon por el tope, no por early stopping, y pueden estar truncados (su mejor época era 36-40).

### D64. Extender el tope de épocas a 60 y elección automática de alfa y beta (propuesta 2026-12-04; visto bueno del usuario y ejecución el 2026-12-09)
- Los runs sin KD (los 9 estudiantes y teachers) pararon por early stopping antes de la época 40 (máximo 39): con un tope de 60 habrían dado exactamente lo mismo. Subir el tope a 60 solo afecta a los runs que llegarían a 40, y trata igual a todos los modelos. Los 3 runs del barrido que llegaron al tope se continúan hasta 60 épocas con `--reanudar` (`cola.py --fase barrido_ext --epocas-max 60`, <= ~17 min [E]).
- Regla de elección (fijada en D62, sin cambios): alfa y beta con menor MSE de val del barrido (`cola.py --fase kd_final --auto`). La salida imprime la tabla completa y la elección. Con los números actuales saldrían alfa 0,3 y beta 0,03, pero el barrido extendido puede cambiarlo.
- Los 12 KD finales: `cola.py --fase kd_final --auto --epocas-max 60`. Los runs de semilla 1 del ancho 4 que coinciden con la elección no se repiten (ya están hechos y extendidos). Estimación [E]: ~3,2 h realistas, ~6 h como máximo; más ~10 min de cálculo de caché del teacher.
- Resultado esperado [I] (antes de ejecutar): KD sin mejora en ancho 4 y poco margen en ancho 16. El resultado real está en D65.

### Resultados oficiales de los KD finales (Jetson, 2026-12-09 y 2026-12-10; `P3/resultados/P3_paso6_resumen.csv` y `.txt`)
- [V] 25 entrenamientos en total, 10,31 h de reloj. Barrido extendido a 60 épocas: la elección sigue siendo alfa 0,3 y beta 0,03 (mejor val de cada tipo; alfa 0,3 pasó de 0,017667 a 0,017609 en 55 épocas). Todos los runs finales pararon por early stopping (27-55 épocas).
- [V] Mejor MSE de validación, media ± std muestral entre las 3 semillas (semilla k del alumno con el teacher de semilla k): teacher w64 0,016527 ± 0,000013 · w16 sin KD 0,016604 ± 0,000028 · w16 KD respuesta (alfa 0,3) 0,016511 ± 0,000041 · w16 AKD (beta 0,03) 0,016598 ± 0,000047 · w4 sin KD 0,018088 ± 0,000268 · w4 KD respuesta 0,018095 ± 0,000571 · w4 AKD 0,018211 ± 0,000212.
- [V] Diferencia con KD menos sin KD, misma semilla (% de MSE de validación; semillas 1, 2, 3 y media):
  - w16 KD respuesta: -0,50 %, -0,64 %, -0,52 % (media -0,56 %, unos -0,024 dB). Mejora en 3 de 3 semillas; t pareado -12,6 con 2 g.l. (indicativo con n = 3). Su MSE medio (0,016511) iguala al del teacher (0,016527; diferencia menor que 1,3 veces la std del teacher).
  - w16 AKD: -0,44 %, +0,46 %, -0,12 % (media -0,03 %). Sin efecto.
  - w4 KD respuesta: -1,15 %, +2,05 %, -0,82 % (media +0,04 %). Sin efecto; la std entre semillas sube de 1,5 % (sin KD) a 3,2 %.
  - w4 AKD: +1,42 %, +0,58 %, +0,07 % (media +0,68 %). Ligeramente peor, no significativo (t = 1,76).
- [I] Lectura: el KD de respuesta ayuda de forma consistente al w16, que tiene capacidad para imitar a un teacher casi igual de bueno (brecha 0,46 %); no ayuda al w4, cuya brecha con el teacher es del 9,4 %. AKD no ayuda en ningún ancho. El mecanismo (por ejemplo, regularización por tener un objetivo más suave) es hipótesis, no medido. La ganancia absoluta es pequeña (0,56 % de MSE).
- Sesgo posible: alfa se eligió en el ancho 4 con validación; no se ajustó al w16, así que la mejora del w16 no viene de haberlo seleccionado en él. Todo esto es en VALIDACIÓN: el test (Paso 7) es la comprobación.
- [V] Incidente de potencia (2026-12-09): la placa estaba en modo 7 W (épocas del w16 a 128 s en vez de 38 s). Aplicar MAXN con `jetson_clocks` produjo avisos "System throttled due to Over-current" repetidos (fuente de alimentación). Se pasó a 25 W sin `jetson_clocks`; los avisos pararon y el w16 quedó a ~40-46 s por época. [I] El MAXN sostenido no es viable con esta fuente en entrenamiento largo; las rebanadas (tramos de 15 s en MAXN) no mostraron el problema.
- Los segundos por época de los runs hechos el 9 de diciembre (7 W, 25 W) no son comparables con los de MAXN (por ejemplo unet16_resp_a0.3_s1 68,7 s por época, unet4_resp s2/s3 ~31 s frente a 14,5 s en MAXN). Los datos oficiales de tiempo y energía son los de las rebanadas (MAXN, 2026-12-03).
- Revisión de D56 y D62: el resultado de que "KD no mejora" era válido solo para el ancho 4.

### D65. Conclusión del Paso 6
- Se mantienen los 21 modelos finales (teacher w64, w16 y w4 con tres variantes, 3 semillas), alfa = 0,3 y beta = 0,03. Los runs del barrido distintos de estos (alfa 0,5 y 0,7; beta 0,1 y 0,3) solo se usan para la figura del barrido y no se evalúan en test.

## Paso 7 de 9 — Evaluación en test (evaluar.py y tabla_calidad.py; marcador EXP-P3-paso7-v1; resultados oficiales más abajo)

### D66. Protocolo de evaluación
- El test se usa una sola vez y no interviene en ninguna elección: alfa, beta, W del Wiener y parada temprana se fijaron con validación.
- 21 modelos (teacher w64; w16 y w4 sin KD, KD de respuesta y AKD; 3 semillas) con los mejores pesos en validación (`modelos/<run>.pth`), fp32, mismo flag TF32 de cuDNN que en el entrenamiento.
- Métricas de D45 por grupo de SNR de entrada (0, 5, 10, 15, 20 dB) y global, en `modelos/calidad.csv`, `particion=test`, runtime pytorch (vuelve a ejecutarse sin duplicar filas).
- Comprobación interna: el modelo identidad por la misma tubería da 0,0000 dB. Si no, el script se detiene.
- Agregación: media ± std muestral entre semillas y diferencias con y sin KD de la misma semilla (`P3_paso7_calidad_agregada.csv`, `P3_paso7_diferencias_kd.csv`). Con 3 semillas la std es orientativa: se enseñan siempre las 3 diferencias.
- [V en sandbox] Con modelos de pesos aleatorios, `evaluar.py` y `tabla_calidad.py` funcionaban, la identidad daba 0 dB y reejecutar no duplicaba (126 filas). Los resultados oficiales de test están más abajo.

---

### Resultados oficiales del Paso 7 (Jetson, 2026-12-10; `P3/resultados/P3_paso7_evaluacion.txt`, `P3_paso7_tabla.txt`, `P3_paso7_calidad_agregada.csv`, `P3_paso7_diferencias_kd.csv`; `modelos/calidad.csv`)
- [V] La tubería de evaluación dio 0,000000 dB con el modelo identidad. 21 modelos evaluados sobre 5000 ejemplos de test (5 grupos de 1000: SNR de entrada 0, 5, 10, 15 y 20 dB); 126 filas en `calidad.csv`.
- [V] Mejora de SNR global en test (dB), media ± std muestral entre 3 semillas: identidad 0 · Wiener ciego 5,135 · Wiener oráculo 5,056 · teacher w64 6,044 ± 0,049 · w16 sin KD 6,000 ± 0,017 · w16 KD respuesta 6,030 ± 0,007 · w16 AKD 5,980 ± 0,053 · w4 sin KD 5,432 ± 0,105 · w4 KD respuesta 5,458 ± 0,154 · w4 AKD 5,411 ± 0,100.
- [V] Frente al Wiener ciego: teacher +0,91 dB; w16 +0,85 a +0,90 dB; w4 +0,28 a +0,32 dB. Por grupo de SNR (0, 5, 10, 15, 20 dB) el w16 sin KD gana al Wiener en todos (+0,55, +0,77, +0,93, +1,06 y +1,02 dB). El w4 sin KD gana en 0-15 dB (+0,19, +0,46, +0,54, +0,40 dB) y pierde 0,10 dB a 20 dB (3,833 frente a 3,933), diferencia menor que su std entre semillas (0,26 dB).
- [V] Diferencia con KD menos sin KD (dB, misma semilla; semillas 1, 2, 3; media; semillas con mejora): w16 respuesta +0,040 +0,017 +0,034 → +0,030 (3/3) · w16 AKD +0,024 -0,101 +0,017 → -0,020 (2/3) · w4 respuesta +0,062 -0,037 +0,053 → +0,026 (2/3) · w4 AKD -0,070 -0,039 +0,046 → -0,021 (1/3).
- [I] Lectura: el test confirma lo visto en validación. El KD de respuesta mejora de forma consistente solo al w16 (3 de 3 semillas, +0,03 dB; también en los grupos de 5, 10 y 15 dB), un efecto muy pequeño en términos absolutos. En el w4 y con AKD no hay efecto distinguible del ruido entre semillas. El efecto del tamaño es mucho mayor: del w64 al w16 se pierde 0,044 dB (con ~16 veces menos parámetros) y del w16 al w4 se pierden 0,57 dB.
- [I] El Wiener "oráculo" (conoce el SNR y la forma media del espectro) no es una cota superior de los clásicos: su media global (5,056) es menor que la del ciego (5,135), cuya ventana de suavizado se ajustó en validación.
- Decisión de reporte: con 3 semillas la std es orientativa; se muestran siempre las 3 diferencias. No se declara significativo nada con solo 3 semillas.

### D67. Exportación a ONNX (Paso 8; protocolo; sin resultados todavía)
- 7 configuraciones (teacher w64; w16 y w4 sin KD, respuesta y AKD). De cada una se exporta la semilla más representativa: la que tiene la mejora de SNR en test más cercana a la media de sus 3 semillas (no la mejor; ante un empate, la semilla menor). Es una elección sobre test que solo sirve para escoger un modelo típico; no cambia ninguna cifra reportada.
- opset 17, entrada `entrada` (N, 2, 1024) float32, salida `salida` (N, 2, 1024), batch dinámico (1 a 32). Exportador clásico (TorchScript), `dynamo=False` cuando el parámetro existe.
- Comprobación: `onnx.checker`, opset = 17, y ONNX Runtime (CPU) frente a PyTorch (CPU, fp32) con 160 ejemplos reales de test (32 por SNR) en lotes de 1, 7 y 32: diferencia absoluta máxima < 1e-4. Se compara en CPU en ambos lados porque en la GPU TF32 introduce diferencias de ~1e-3 que no vienen del ONNX [I].
- Salidas: `modelos/<run>.onnx`, `modelos/modelos_onnx.json` (manifiesto con sha256) y `P3/resultados/P3_paso8_onnx.csv`. El `.onnx` del teacher (~65 MB) no se versiona (`modelos/.gitignore`).
- Instalación de `onnx` y `onnxruntime` en la Jetson con `pip install --user` y la restricción `numpy==1.26.4`, guardando `pip freeze` antes y después (D44). Deshacer: `pip uninstall -y onnx onnxruntime` y los paquetes nuevos que muestre el `diff`.
- [V en sandbox, torch 2.15, numpy 2.5.3] Con pesos aleatorios, los 7 modelos se exportan y la diferencia máxima es ~2e-7.

### Resultados oficiales del Paso 8 (Jetson, 2026-12-10; `P3/resultados/P3_paso8_exportacion.txt`, `P3_paso8_onnx.csv`, `modelos/modelos_onnx.json`)
- [V] Entorno: torch 2.5.0a0+872d972e41.nv24.08, numpy 1.26.4 (sin cambios), onnx 1.23.2, onnxruntime 1.23.2, opset 17. La instalación añadió coloredlogs, flatbuffers, humanfriendly, ml_dtypes, onnx y onnxruntime, y cambió la versión de protobuf (`P3_paso8_pip_antes.txt` y `P3_paso8_pip_despues.txt`). [V] `import torch` y el script funcionan con el protobuf nuevo. El aviso "GPU device discovery failed" de onnxruntime es inocuo (se usa solo CPU).
- [V] Semillas exportadas (la más cercana a la media de 3 semillas): w64 sin KD s2; w16 sin KD s1, respuesta s1, AKD s3; w4 sin KD s3, respuesta s3, AKD s3. Las 7 pasan `onnx.checker` con opset 17.
- [V] Diferencia absoluta máxima ONNX Runtime frente a PyTorch (CPU, fp32, 160 ejemplos de test, lotes 1, 7 y 32): 6 de los 7 modelos quedan por debajo de 1e-4 (máximo 2,06e-5). El w4 sin KD (s3) da 2,5e-6 con lote 1 y 1,01e-4 y 9,45e-5 con lotes 7 y 32, por encima del umbral.
- [V] Diagnóstico con referencia en float64 para ese modelo: el error de PyTorch fp32 frente a fp64 es 4,60e-4 y el de ONNX Runtime fp32 es 3,65e-4 (escala de la salida: 2,12). ONNX Runtime no se aleja más que PyTorch de la referencia, así que la diferencia es redondeo fp32 y no un fallo de la exportación.

### D68. Criterio de aceptación del ONNX (decidido tras ver el dato)
- El umbral estricto de 1e-4 sigue siendo el criterio principal. Los modelos que lo superan se diagnostican contra fp64: se aceptan como `OK_FP32` si el error de ONNX Runtime no supera el doble del de PyTorch y ambos son < 1e-3. Es un criterio que se añadió después de ver que un modelo superaba 1e-4, por eso queda declarado aquí. El resultado de cada modelo está en el CSV (columnas `err_torch_vs_fp64`, `err_ort_vs_fp64`).
- [V] Un error de ~4e-4 sobre una salida de escala ~2 es de ~2e-4 en relación, sin efecto práctico sobre la mejora de SNR.
- [I] El w4 sin KD (s3) acumula en fp32 un error ~100 veces mayor que los otros 6 modelos (4,6e-4 frente a ≤ 2,1e-5), a pesar de ser el más pequeño. Una causa posible es la amplificación de BatchNorm con varianzas pequeñas, pero no se ha comprobado. Conviene vigilar su sensibilidad cuando se pruebe FP16 o INT8 en TensorRT (fase posterior).
- Los .onnx de unet4 y unet16 se versionan. El de unet64 (~65 MB) no.

## Paso 9 de 9 — Figuras (figuras.py; marcador EXP-P3-paso9-v1)

### D69. Figuras a partir de los CSV
- Las figuras se generan solo con los CSV ya versionados (`P3_paso7_calidad_agregada.csv`, `P3_paso7_diferencias_kd.csv`, `P3_paso6_resumen.csv`), sin la Jetson ni los datos. Salida en `P3/resultados/figuras/` (PNG a 200 dpi y PDF vectorial).
- Fig. 1: mejora de SNR en test según el SNR de entrada, absoluta y relativa al Wiener ciego (w4, w16 y w64 sin KD). Fig. 2: efecto del KD por semilla (test, global). Fig. 3: barrido de alfa y beta en validación (ancho 4, semilla 1). Fig. 4: mejora global en test frente al número de parámetros.
- Convenciones: color = ancho de la red (azul w64, naranja w16, turquesa w4) y gris discontinuo = Wiener; en las figuras 2 y 3 el color es el tipo de KD (violeta = respuesta, verde = AKD). Paleta validada (separación CVD y visión normal: PASS; el contraste de naranja y turquesa sobre blanco queda bajo 3:1, compensado con marcadores, etiquetas y leyenda).
- Cada figura lleva su advertencia en el propio gráfico (3 semillas, una sola semilla en el barrido).
- No hay figura de tiempo ni energía por muestra: las medidas de latencia y energía de inferencia corresponden a fases posteriores. Las de entrenamiento (rebanadas) están en tabla en el Paso 6b.

### D70. Cierre de P3: modelos versionados, etapas oficiales y dependencias (2026-12-11)
- Se versionan los `.pth` de los estudiantes (`unet4_*.pth`, `unet16_*.pth`, ~43 MB en total) y los `.onnx` de w4 y w16. El teacher (`unet64_*.pth`, ~68 MB cada uno, y su `.onnx`) no se versiona: ocuparía ~205 MB en el historial, no hace falta para P4-P8 (usan el `.onnx`) y se regenera con `entrenar.py` y `exportar_onnx.py`. Hay que conservar copia fuera del repo. `unet64_*.pth` se añade a `modelos/.gitignore`.
- [V] `etapas.csv` oficial de las 21 rebanadas recibido: el forward del teacher en vivo ocupa del 59,5 % (w16 AKD) al 79,6 % (w4 KD de respuesta) del paso; la carga de datos es < 2 %; la suma de etapas queda entre -0,1 y -1,6 % del total. Está integrado en la sección 5.8 del informe.
- [V] protobuf actual 7.37.0. La versión anterior no quedó registrada: `P3_paso8_pip_antes.txt` se regeneró tras instalar onnx y es idéntico a `P3_paso8_pip_despues.txt`.
- El informe final es `P3/analisis/EXP-P3_informe.md` (marcador EXP-P3-informe-v1); incluye el texto de las declaraciones para la memoria.

### D71. Control de TF32 (adenda al Paso 7, 2026-12-11; `P3/control_tf32.py`, `P3_control_tf32.txt` y `.csv`)
- Motivo: PyTorch usa TF32 en convoluciones por defecto (D53) y la GPU es Ampere, así que el "PyTorch FP32" de `calidad.csv` podía ser en parte TF32. Hay que saber si eso afecta a los resultados de P3 y a la referencia de P4.
- [V] Los 21 modelos, 5000 ejemplos de test, GPU con TF32 permitido frente a GPU con TF32 desactivado (`cudnn.allow_tf32=False`, `matmul.allow_tf32=False`): la diferencia máxima de mejora de SNR global es 0,00035 dB (media 0,00007 dB); por grupo de SNR, hasta 0,0016 dB. El efecto del KD de respuesta en el w16 es 0,030 dB: unas 100 veces mayor. Las conclusiones de P3 no dependen de TF32.
- [V] La salida sí cambia elemento a elemento: diferencia absoluta máxima de 1,0e-2 (w64), 2,3e-2 (w16) y 4,9e-2 (w4), con escala de la salida ~2. [I] Es la señal de que las convoluciones usan el camino TF32 con la configuración por defecto.
- [V] GPU estricta frente a CPU fp32 (500 ejemplos, los 7 modelos del ONNX): diferencia de 1e-5 a 4e-5 en w64 y w16; 5,7e-4 y 8,8e-4 en el w4 sin KD y con KD de respuesta (semilla 3), incluso sin TF32. El w4 es más sensible numéricamente aun en FP32 estricto; causa sin comprobar.
- Corrección de una afirmación de D67: la comprobación ONNX en CPU no medía TF32 y "diferencias de ~1e-3" en GPU era una suposición; lo medido es hasta 5e-2 en el peor elemento.
- Consecuencia: `calidad.csv` (precision = fp32, con TF32 permitido) sigue siendo válida como referencia de mejora de SNR en P4 con un error menor de 0,0004 dB. Para diferencias elemento a elemento entre runtimes, la referencia debe ser FP32 estricto. El prompt de P4 (A4) lo recoge.

## Preguntas de tribunal por paso (con respuesta breve)
Cifras marcadas [V] = medidas en la Jetson; [E] = estimadas; [I] = inferencias o hipótesis.

### Paso 1 — Reconocimiento del entorno
1. **¿Por qué empezar con un script de solo lectura?** Para conocer las versiones reales antes de decidir nada (torch 2.5.0a0 nv24.08, TensorRT 10.3.0, numpy 1.26.4, scipy 1.8.0, sin onnx, onnxruntime ni tmux) y no romper el entorno de la Jetson. De ahí salen D41-D44.
2. **¿Por qué no se usa scipy?** La versión de la Jetson (1.8.0) es incompatible con numpy 1.26.4, así que los datos y la referencia clásica usan solo numpy (D41).

### Paso 2 — Generación del conjunto de datos
1. **¿Cómo garantizas que el dataset es reproducible?** Semilla maestra 2026 con `SeedSequence` y una rama por partición, generación en bloques de 2000 (cambiar el bloque cambiaría los datos), y hashes sha256 en `hashes.txt` verificados en la Jetson [V]. Los `.npy` no se versionan: se generan solo en la Jetson.
2. **¿Por qué normalizas por el RMS de la entrada ruidosa y defines el SNR por ventana?** En despliegue el modelo solo ve la señal ruidosa, no la limpia. El SNR por ventana (potencia limpia entre varianza del ruido) da un SNR real por ejemplo, y el test en 5 grupos de 1000 ejemplos (SNR 0, 5, 10, 15 y 20 dB) permite curvas de calidad por SNR.

### Paso 3 — Referencia clásica y métricas
1. **¿Por qué comparar con un Wiener ciego y no solo con la identidad?** Es un listón clásico razonable: mejora el SNR 5,135 dB de media [V]. Si la red no lo supera, su coste no se justifica. El Wiener oráculo es una cota superior clásica y la identidad es el suelo. El ancho de ventana (W=33) se eligió en validación, no en test.
2. **¿Por qué la mejora de SNR es la métrica principal?** Es interpretable en dB y comparable entre SNR de entrada. El PSNR no es independiente (es el SNR de salida más el PAPR) y el MSE depende del nivel de la señal.

### Paso 4 — Arquitectura (modelos.py)
1. **¿Por qué la salida es residual?** La red estima el ruido y se resta de la entrada: parte de la identidad (mejora 0 dB) y solo aprende la corrección, lo que facilita la optimización (D48).
2. **¿Por qué los mapas de atención de teacher y student son comparables aunque tengan distinto ancho?** Son la media de |F|² sobre los canales, normalizada en L2, así que su forma solo depende de la longitud (1024, 512, 256, 128, 64), que es la misma al tener la misma profundidad (D51). La norma es exactamente 1 [V en CPU].

### Paso 5 — Dimensionado en MAXN
1. **¿Por qué teacher de ancho 64 y no de 96?** Es la única opción con separación clara en batch 32 (8,9 veces el w4 [V]). El w96 costaría ~17 h solo para el teacher con 3 semillas [E] y su `.pth` de 154 MB supera los 100 MB de git (D56).
2. **¿Por qué el ancho 4 y el 8 tienen casi la misma latencia (6,2 y 6,4 ms en batch 1 [V])?** Hay un suelo de ~6,2 ms por el lanzamiento de kernels desde la CPU en PyTorch eager [I]; hasta el ancho 32 el cálculo cabe en ese suelo. Por eso la latencia de los modelos pequeños depende de la CPU y la de los grandes de la GPU.
3. **¿Qué significa "FP32" aquí?** FP32 con TF32 permitido en convoluciones (`cudnn.allow_tf32=True` [V]); que cuDNN use realmente tensor cores es [I]. Se declara en la memoria y no se cambia (D53).

### Paso 6 — Entrenamiento, rebanadas y KD
1. **¿Por qué mides una rebanada de ~15 s y no el entrenamiento completo?** El coste por paso es constante (misma forma y lote). La ventana de 15 s caracteriza el paso con energía y desglose por etapas bajo condiciones controladas (T inicial <= 50 °C, ambiente conocido); la energía total del entrenamiento es una extrapolación (mJ por muestra por muestras vistas) y se declara como tal (D61).
2. **¿Por qué precalculas las salidas del teacher?** Está congelado y en eval, y el train es fijo: es equivalente y ahorra ~60 s por época (la época de un w4 con KD pasa de 76 a 15,6 s [V]). El coste real del KD se reporta con la rebanada con el teacher en vivo, no con el atajo (D60).
3. **¿Por qué el early stopping se decide con el MSE de validación y no con la pérdida de entrenamiento?** La pérdida de un modelo con KD incluye otros términos y no es comparable; el MSE de validación es la misma métrica para todos los modelos (D58).
4. **¿Qué concluyes del KD?** Con 3 semillas y validación [V]: el KD de respuesta mejora de forma consistente al w16 (-0,56 % de MSE, 3 de 3 semillas, unos 0,024 dB: pequeña pero constante) y lo deja a la altura del teacher; no mejora al w4 (+0,04 %, con mucha dispersión entre semillas) y AKD no mejora en ningún ancho. El mecanismo es una hipótesis [I]. Faltaría confirmarlo en test (Paso 7).
5. **¿Qué limitaciones tiene el barrido?** Una semilla, solo ancho 4, 6 configuraciones y óptimo en el borde de la rejilla (alfa 0,3 y beta 0,03 son los valores menores probados). Los tres runs que habían parado en el tope de 40 épocas se continuaron hasta 60 (D64). El alfa elegido en el ancho 4 se aplicó sin reajustar al ancho 16.
6. **¿Por qué se entrenó en 25 W y no en MAXN?** El MAXN sostenido disparaba avisos de sobrecorriente de la fuente. No altera los resultados de calidad (entrenar no es medir), pero hace que los tiempos por época de esos runs no sean comparables. Las medidas oficiales de tiempo y energía son las rebanadas, tomadas en MAXN con ventanas de 15 s.

### Paso 7 — Evaluación en test
1. **¿Por qué se evalúa en test una sola vez y al final?** Porque alfa, beta, la ventana del Wiener y la parada temprana se eligieron con validación. Si se eligiera algo mirando el test, el resultado sería optimista. Aquí el test no decide nada: solo informa.
2. **¿Qué garantiza que la tubería de evaluación está bien?** Pasar el modelo identidad por la misma tubería debe dar 0,0000 dB de mejora; si no, el script se detiene [V: dio 0,000000]. Además las referencias clásicas (Wiener, 5,135 dB) se calcularon con las mismas métricas sobre el mismo test.
3. **¿Qué aporta el KD según el test?** Solo el KD de respuesta en el w16: +0,030 dB de media, con mejora en las 3 semillas [V]. En el w4 y con AKD no hay efecto distinguible del ruido entre semillas. El efecto es mucho menor que el del tamaño del modelo (0,57 dB del w16 al w4).
4. **¿Es mejor la red que el método clásico?** Sí en todos los casos con margen en el w16 (+0,85 a +0,90 dB frente al Wiener ciego) y con menos margen en el w4 (+0,28 a +0,32 dB), que a 20 dB de SNR queda 0,10 dB por debajo, dentro de su ruido entre semillas [V].

### Paso 8 — Exportación a ONNX
1. **¿Por qué se exporta a ONNX y por qué se compara en CPU?** ONNX es un formato intercambiable que luego consumirán TensorRT y otros runtimes. Se comprueba que el modelo exportado da lo mismo que el original (diferencia máxima < 1e-4). Se compara en CPU en ambos lados porque en la GPU TF32 introduce diferencias que no son del formato (medidas después, D71: hasta 5e-2 en el peor elemento).
2. **¿Por qué una semilla "representativa" y no la mejor?** Elegir la mejor sobre test sobreestimaría el rendimiento típico; la semilla más cercana a la media representa el comportamiento esperado de esa configuración.
3. **Un modelo superó 1e-4. ¿Cómo sabes que el ONNX está bien?** Se midió el error de ambos frente a una referencia en float64: ONNX Runtime (3,65e-4) no se aleja más que PyTorch (4,60e-4), así que es redondeo fp32 y no fallo del formato [V]. El criterio extra se añadió tras ver el dato y está declarado (D68).

---

### Paso 9 — Figuras
1. **¿Por qué la figura 1 tiene un panel con la diferencia respecto al Wiener?** Porque en el panel absoluto las curvas de w16 y w64 casi se superponen; restando el Wiener se ve cuánto gana cada red y que el w4 pierde 0,10 dB a 20 dB (dentro de su desviación entre semillas).
2. **¿Por qué se dibuja cada semilla y no solo la media?** Con 3 semillas la desviación típica es poco fiable; ver los 3 puntos y cuántos mejoran evita sobreinterpretar un efecto de 0,03 dB.

---

## Pendientes
- [x] Rebanadas medidas (21), cola de la noche y KD finales (25 entrenamientos): hechos.
- [x] Paso 7 (evaluación en test): hecho.
- [x] Paso 8 (ONNX): hecho; 6 modelos OK y 1 OK_FP32 (D68).
- [x] protobuf: ver D70.
- [x] Paso 9 (figuras): script entregado; hay que ejecutarlo en el PC y versionar `P3/resultados/figuras/`.
- [x] Informe final: generado (`EXP-P3_informe.md`).
- [x] `.pth` del teacher: no se versionan (D70).
- [x] Control de TF32 hecho (D71).
- [ ] Declarar en la memoria: temperatura ambiente estimada [E], "FP32 con TF32 permitido en convoluciones", dependencia de la CPU del suelo de latencia, que la energía del entrenamiento es una extrapolación desde rebanadas, y el incidente de potencia (entrenamiento en 25 W).
