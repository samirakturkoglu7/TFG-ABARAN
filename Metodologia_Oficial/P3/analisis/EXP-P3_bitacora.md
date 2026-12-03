<!-- Marcador de versión: EXP-P3-paso1-v1 -->
# EXP-P3 — Bitácora

**Experimento 3: Generación del conjunto de datos sintético, diseño de los modelos de denoising y entrenamiento de referencia con Knowledge Distillation en NVIDIA Jetson Orin Nano**

Identificador: EXP-P3. Perfil de trabajo: MAXN (nombre real pendiente de `nvpmodel -q`).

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

---

## Pendientes
- [ ] Nombre real del modo máximo (MAXN o MAXN_SUPER) y su ID.
- [ ] Nombre real del script de perfiles en `P1/perfiles/`.
- [ ] Estado del `.gitignore` raíz (salida de `git check-ignore`).
- [ ] Versiones de numpy, scipy, matplotlib, onnx, onnxruntime en la Jetson.
- [ ] Espacio libre en disco y RAM libre.
- [ ] API real de `medir.py` (adjuntar medir.py y medicion/README.md antes del Paso 5).
- [ ] Temperatura ambiente: registrarla en cada sesión de medida (A3).
- [ ] Definición exacta de PSNR para señal compleja (Paso 3).
