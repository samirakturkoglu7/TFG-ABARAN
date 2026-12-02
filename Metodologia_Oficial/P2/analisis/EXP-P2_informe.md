# EXP-P2 · Diseño y validación de la instrumentación de medida de latencia, energía y memoria en la Jetson Orin Nano

TFG de la EHU: *Optimización de Modelos de IA en NVIDIA Jetson Orin Nano*.

Informe generado por `generar_informe_p2.py` P2-6-v1 el 2026-12-02 16:37, solo a partir de los ficheros de `P2/resultados/`. Convención: **[V]** verificado con datos de este experimento, **[E]** estimación, **[I]** inferencia no comprobada.

## 1. Objetivo

Construir y validar un único módulo de medida, `Metodologia_Oficial/medicion/medir.py`, que usarán todos los experimentos posteriores (P3 a P8). Cada medición de un modelo debe dar, con la misma metodología: **latencia** (tiempo de una inferencia), **throughput** (muestras por segundo), **energía** (por muestra, bruta y neta de reposo), **memoria** (RAM y GPU) y las **condiciones** en que se midió (perfil de potencia, temperatura, throttling), y escribirlo en `mediciones.csv` y `etapas.csv` con un esquema fijo.

Relación con P1: P1 definió los perfiles de potencia (MAXN, 25W, 15W, 7W, NANO_EMU), cómo aplicarlos y cómo comprobarlos, y midió el consumo en reposo de cada uno. P2 usa esas piezas y responde a otra pregunta: **¿se puede confiar en los números que produce el instrumento?** Sin esta validación, una diferencia entre dos modelos podría ser un artefacto de medir y no un efecto real.

Criterios de aceptación: las 7 validaciones del enunciado (a-g) pasan o su fallo está explicado y corregido; los CSV tienen el esquema exacto; el efecto observador en la latencia es inferior al 5 % con la configuración por defecto.

## 2. Entorno

- **Placa**: NVIDIA Jetson Orin Nano Super (8 GB de memoria unificada), L4T R36.4.7, CUDA 12.6, TensorRT 10.3, PyTorch 2.5 (build NVIDIA), Python 3.10 [V, paso 1 de P2].
- **Sensor de potencia**: INA3221 de la placa. Se lee con `tegrastats` (valor instantáneo de VDD_IN, cada ~0,11 s) y, para contrastar, directamente por sysfs. No hay medidor externo.
- **Condiciones de medida** (obligatorias para toda medida válida): sin escritorio gráfico (`multi-user.target`), relojes fijados con `jetson_clocks`, ventilador fijo al máximo, perfil verificado antes y después de cada medida, temperatura de partida de 50 °C o menos.
- **Perfiles usados en la validación**: 7W (4 CPU a 960 MHz, GPU 408 MHz, 2 TPC) y MAXN (6 CPU a 1728 MHz, GPU 1020 MHz, 4 TPC). Cambiar entre ellos exige reiniciar (distinto grupo de TPC), por eso la validación se hizo en dos bloques.

- **Versión de software en las sesiones**: kernel 5.15.148-tegra, L4T # R36 (release), REVISION: 4.7, GCID: 42132812, BOARD: gener, torch 2.5.0a0+872d972e41.nv24.08, TensorRT 10.3.0.
- **Sesiones**: 5 (git: 2f577fe, 3e25ac9, 64057f1, f374913).

**La temperatura ambiente no se registró en ninguna sesión de validación** (ver limitaciones).

Reposo de referencia medido con el propio instrumento (`P2/resultados/reposo_medir.csv`):

| perfil | reposo (W) | muestras | fecha |
|---|---|---|---|
| 7W | 5,568 | 1140 | 2026-12-02T15:41 |
| MAXN | 7,341 | 1147 | 2026-12-02T16:04 |

## 3. Metodología

### 3.1 El instrumento

- **Muestreo de potencia**: un proceso `tegrastats` en segundo plano; cada línea se marca con `time.monotonic()` al leerla. La energía de una ventana [t0, t1] es la integral de la potencia VDD_IN por la regla del trapecio, con interpolación en los bordes y detección de huecos.
- **Latencia**: se cronometra cada iteración con eventos CUDA y se sincroniza al acabarla (modo latencia). Se resumen media, p50, p95 y p99.
- **Throughput**: iteraciones seguidas sincronizando solo al final de cada bloque (modo throughput). La energía se integra sobre esta pasada.
- **Memoria**: RAM usada (tegrastats), pico de memoria de PyTorch en GPU y RSS del proceso.
- **Condiciones**: antes de medir se comprueba el perfil, que no hay escritorio y la temperatura (y se espera a enfriar); durante la medida un vigilante detecta throttling y para a 95 °C; al acabar se vuelve a comprobar el perfil. Si algo falla, la medida queda marcada `INVALIDA` o `ABORTADA` y nunca como dato.
- **Energía neta**: energía bruta menos (potencia de reposo x duración), dividida por el número de muestras procesadas.
- **Etapas**: un cronómetro por etapa (`carga_datos`, `forward`, `backward`, `optim_step`, `validacion`) que sincroniza la GPU al entrar y salir de cada una.
- **Protocolo de entrenamiento (D20)**: dos pasadas. La primera, con el cronómetro de etapas, da el desglose; la segunda, sin cronometrar y dentro de la ventana de energía, da el tiempo, la energía y la memoria reales. Así el coste de cronometrar no contamina lo medido.

### 3.2 Las validaciones

Cada una es una función de `medicion/validar_p2.py` con criterio explícito, que escribe un JSON en `P2/resultados/validacion_p2/`. La carga sintética es una multiplicación de matrices fp32 de 1024x1024 (dos por llamada), de coste fijo y limitada por cálculo; el entrenamiento de juguete es una Conv1d pequeña con datos aleatorios.

| prueba | qué comprueba | criterio |
|---|---|---|
| a | Repetibilidad de la latencia con una carga sintética fija | Coeficiente de variación de la latencia media entre 5 repeticiones < 5 % |
| b | Sensibilidad: 7W debe ser más lento y consumir menos potencia que MAXN | La misma carga en 7W: latencia mayor y potencia media menor que en MAXN |
| c | Coherencia de la energía: dos duraciones de ventana | Energía por muestra de 10 s y de 30 s coincide (+-5 %) y la energía neta es positiva en todas las medidas |
| d | Contraste del sensor: VDD_IN de tegrastats frente a lectura directa del INA3221 | Diferencia de la potencia media en la misma ventana <= 2 % en VDD_IN, en reposo y en carga |
| d2 | Respuesta del sensor a un escalón de carga (retardo y ritmo de actualización) | Mide el retardo del sensor. PASA si hay >= 4 escalones válidos y existe un pre-calentamiento <= 3 s con el que la energía de la ventana tiene error <= 1 % |
| e1 | Efecto observador del muestreador: latencia con y sin TegrastatsSampler activo | Aumento de la latencia (p50 y media) con muestreador + vigilante < 5 % |
| e2 | Efecto observador de la sincronización por etapa: N = 1, 2, 5, 10, 20, 50 | Se elige el menor N cuyo coste sobre el tiempo real (pasada sin cronometrar) sea < 5 % |
| f | Modo latencia frente a modo throughput con batch 1 y batch 32 | El throughput medido sin sincronizar por iteración no es peor que 1000·batch/latencia_media (tolerancia 5 %) |
| g | Etapas: la suma de etapas cuadra con el tiempo total | Con sync_cada = 1, abs(suma de etapas - total) <= 5 % del total, en las 3 repeticiones |
| g2 | medir_entrenamiento: desglose por etapa + tiempo, energía y memoria reales | Estado OK/AVISO sin `sin_precalentamiento`, energía neta > 0, suma de etapas dentro de +-5 % del total (N=1) y throughput = muestras / tiempo de la pasada |
| h | Reposo medido con medir.py frente al reposo de P1 | abs(P_reposo(medir.py, sin hilos extra) - P_reposo(P1)) <= 1 % de P1 (media de dos ventanas de 60 s, sin carga) |

Se ejecutan en dos bloques para minimizar reinicios: 7W (todas salvo a) y MAXN (a, b, h). Todas, sin escritorio y con las condiciones de P1.

## 4. Resultados de las validaciones

### a) Repetibilidad (MAXN)

Cinco repeticiones de la misma carga: latencia media entre 3,307 y 3,320 ms. Coeficiente de variación: latencia 0,195 %, throughput 0,170 %, potencia 0,163 %, energía por muestra 0,120 %. Criterio < 5 %: **PASA**.

### b) Sensibilidad (7W frente a MAXN)

| magnitud | 7W | MAXN | razón 7W/MAXN |
|---|---|---|---|
| latencia p50 (ms) | 16,141 | 3,320 | 4,86 |
| potencia media (W) | 8,02 | 22,29 | 0,36 |
| energía por muestra (mJ) | 129,0 | 73,2 | 1,76 |

7W es más lento y consume menos potencia que MAXN: **PASA**.

### c) Coherencia de la energía (7W)

Energía por muestra con ventanas de 10 s y de 30 s (media de 3 repeticiones): 129,02 y 129,88 mJ, diferencia -0,67 %. La energía neta difiere -2,17 % y es positiva en todas las medidas (sí). Criterio ±5 %: **PASA**.

### d) Contraste del sensor (7W)

| estado | raíl | tegrastats (mW) | sysfs V x I (mW) | diferencia (%) |
|---|---|---|---|---|
| reposo | VDD_IN | 5647,0 | 5646,8 | 0,004 |
| reposo | VDD_CPU_GPU_CV | 439,3 | 439,7 | -0,101 |
| reposo | VDD_SOC | 3044,2 | 3044,3 | -0,004 |
| carga | VDD_IN | 7942,9 | 7942,9 | -0,000 |
| carga | VDD_CPU_GPU_CV | 2094,4 | 2094,7 | -0,013 |
| carga | VDD_SOC | 3362,4 | 3363,1 | -0,020 |

La mayor diferencia en VDD_IN es 0,004 %. Criterio ≤ 2 %: **PASA**. Ambas lecturas salen del mismo INA3221: se valida la cadena de lectura y la alineación temporal, no la exactitud absoluta.

### e) Efecto observador (7W)

- **Muestreador de potencia + vigilante** (e1): la latencia sube 0,005 % (p50) y 0,005 % (media). Criterio < 5 %: **PASA**.
- **Sincronización por etapa** (e2), sobre un entrenamiento de juguete, frente a una pasada sin cronometrar:

| N (se cronometra 1 de cada N) | coste sobre el tiempo real | suma de etapas frente al total |
|---|---|---|
| 1 | 53,4 % | -1,8 % |
| 2 | 41,3 % | 7,0 % |
| 5 | 15,0 % | 28,1 % |
| 10 | 8,2 % | 36,8 % |
| 20 | 3,7 % | 41,8 % |
| 50 | 1,4 % | 45,1 % |

  Con N >= 5 la media de `forward` queda entre -9,9 % y -12,7 % respecto a N = 1 (las llamadas no sincronizadas se solapan con la GPU). 

### f) Latencia frente a throughput (7W)

| batch | latencia media (ms) | throughput (muestras/s) | 1000·batch/latencia | razón |
|---|---|---|---|---|
| 1 | 2,406 | 432,9 | 415,6 | 1,042 |
| 32 | 6,147 | 5287,6 | 5205,4 | 1,016 |

El throughput es mayor que el implícito en la latencia en ambos casos (razón ≥ 0,95 exigida): **PASA**. El modo throughput solapa CPU y GPU; el de latencia incluye el coste de lanzar y esperar cada iteración.

### g) Etapas (7W)

Suma de etapas frente al tiempo total, con N = 1, en 3 repeticiones: -1,80 %, -1,78 %, -1,78 %. Criterio ±5 %: **PASA**.

### Pruebas añadidas

**d2 · Respuesta del sensor a un escalón de carga (7W).** Retardo al 50 %: 0,293 s (tegrastats) y 0,293 s (sysfs), 10 escalones válidos. El valor en sysfs cambia cada 18,8 ms (mediana). Error de la energía de una ventana que empieza `pre` segundos después de encender la carga:

| pre (s) | error (%) |
|---|---|
| 0,0 | -6,69 |
| 0,5 | -2,02 |
| 1,0 | -0,50 |
| 1,5 | 0,04 |
| 2,0 | 0,18 |
| 2,5 | 0,17 |
| 3,0 | 0,17 |

Desplazar la ventana (`desfase_s`) solo mejora de -6,69 % a -4,52 %. Veredicto: **PASA**.

**h · Reposo medido con el instrumento frente al de P1.**

| perfil | reposo medido (W) | reposo P1 (W) | diferencia | con hilo lector sysfs frente a P1 | coste del hilo lector (mW) |
|---|---|---|---|---|---|
| 7W | 5,568 | 5,650 | -1,44 % | -0,22 % | 69 |
| MAXN | 7,341 | 7,454 | -1,52 % | -0,43 % | 81 |

Veredicto: **FALLA_EXPLICADA** en ambos perfiles (supera el ±1 %, pero la diferencia es estable y se explica; ver interpretación).

**g2 · `medir_entrenamiento` con el protocolo completo (7W).** Pasada sin cronometrar de 14,7 s; energía neta 0,432 mJ por muestra; suma de etapas frente al total -1,78 %; coste de cronometrar con N = 1: 56 % (no afecta a lo medido). Estado `OK`. Veredicto: **PASA**.

### Resumen

| prueba | perfil | veredicto |
|---|---|---|
| a | MAXN | PASA |
| b | 7W y MAXN | PASA |
| c | 7W | PASA |
| d | 7W | PASA |
| d2 | 7W | PASA |
| e1 | 7W | PASA |
| e2 | 7W | PASA |
| f | 7W | PASA |
| g | 7W | PASA |
| g2 | 7W | PASA |
| h | 7W | FALLA_EXPLICADA |
| h | MAXN | FALLA_EXPLICADA |

## 5. Interpretación

1. **La repetibilidad es muy alta** (CV de la latencia 0,20 %). Con relojes y ventilador fijos y sin escritorio, la variación entre repeticiones es una fracción de cualquier diferencia entre modelos que se vaya a medir [V, solo con una carga sintética].
2. **El instrumento distingue perfiles**: 7W es x4,86 más lento que MAXN con x0,36 de la potencia. [I] La razón de latencia cuadra con la razón de cómputo (GPU 1020/408 MHz x 4/2 TPC = 5,0), como corresponde a una carga limitada por cálculo.
3. **Menos potencia no es menos energía.** En esta carga 7W gasta x1,76 más energía por muestra que MAXN: la potencia de reposo (5,6 W en 7W) se reparte entre menos muestras por segundo. Conviene recordarlo al comparar perfiles en P3-P8.
4. **El sensor tiene un retardo de ~0,29 s** (es del INA3221: tegrastats y sysfs coinciden). Si la ventana de energía empieza al encender la carga se pierde parte del escalón (error -6,7 % en un pulso de 6 s, proporcional a 1/duración). Calentar al menos 1,5 s antes de integrar lo reduce a 0,04 %. Por eso `medir.py` calienta 3 s por defecto (D30) y no desplaza la ventana (`desfase_s` = 0): desplazarla no corrige el sesgo.
5. **Efecto observador despreciable**: el muestreador y el vigilante cambian la latencia 0,005 % (solo medido en 7W). Cronometrar etapas sí perturba, y mucho (N = 1 cuesta 53 %), y reducirlo con N > 1 sesga las medias de `forward` y el total extrapolado (42 % con N = 20). Decisión (D31): el desglose se hace siempre con N = 1 y el tiempo/energía reales en una pasada sin cronometrar (D20); así el coste de N = 1 no afecta a ningún dato medido.
6. **El reposo medido con el instrumento es ~1,5 % menor que el de P1** en ambos perfiles (-1,44 % en 7W, -1,52 % en MAXN), de forma estable (A1 y A2 coinciden a 0,8 mW en 7W). Con un hilo que lee sysfs cada 5 ms el reposo sube 69 mW y queda a -0,22 % de P1. [I] La explicación más probable es que el reposo de P1 se midió con más actividad de CPU; no se ha podido comprobar directamente. Corrección (D33): la energía neta resta el reposo medido con el propio instrumento (`reposo_medir.csv`), de modo que la referencia y la medida comparten la misma instrumentación.
7. **La energía total es coherente entre duraciones** (-0,67 % entre 10 s y 30 s). La energía neta difiere -2,17 %: [I] el resto es térmico (la potencia sube con la temperatura durante la medida).
8. **La lectura es fiable como cadena** (tegrastats y sysfs coinciden a menos del 0,1 %), pero eso no valida la exactitud absoluta del INA3221.

## 6. Limitaciones

- **Temperatura ambiente no registrada** en las sesiones de validación [V]. El enunciado pedía anotarla. No se puede reconstruir. En P3-P8 debe registrarse.

- **Resolución del sensor ~40 mW** (valor instantáneo de VDD_IN). La energía neta de cargas muy pequeñas (batch 1, modelos diminutos) puede quedar dentro del ruido [V, P1 y h].
- **Un solo sensor**: no hay medidor externo, así que la exactitud absoluta de la energía no está validada, solo su coherencia interna [V].
- **La energía neta incluye la fuga térmica**: el reposo se midió a ~38-41 °C y las cargas calientan hasta ~57 °C en MAXN. En la validación (prueba a) la neta varió 0,39 % con Tmax de 51 a 57 °C [V], pero no se ha cuantificado a más temperatura.
- **El reposo de P1 y el propio difieren ~1,5 %** y la causa es una inferencia [I].
- **Efecto observador del muestreador medido solo en 7W** y con una carga de 16 ms por iteración; no en MAXN ni con iteraciones muy cortas [I: bajo].
- **Cargas sintéticas**: la validación usa matmul fp32 y una Conv1d de juguete, no modelos reales ni TensorRT. Los números absolutos (ms, mJ) no se extrapolan a P3-P8.
- **`ram_pico_mb`** (tegrastats, ~9 Hz) incluye el contexto CUDA del proceso (~0,7-0,8 GB) y es un mínimo del pico real; para el modelo se usa `cuda_max_alloc_mb`.
- **7W no acota la potencia**: la etiqueta del modo no es un tope de VDD_IN (la carga de b midió 8,0 W de media en 7W) [V].
- **El entrenamiento exige >= 10 s**; la parada de seguridad por temperatura no interrumpe una llamada CUDA bloqueada.
- **Trazabilidad por commit**: en 4 de 5 sesiones el código de `medicion/` figura como modificado respecto a git al empezar; la versión de `medir.py` de cada prueba sí consta en su JSON.
- **Pruebas medidas con versiones distintas de `medir.py`** (consta en cada JSON). Los cambios posteriores a d, e1, e2 y g no las afectan [I].

## 7. Preguntas del tribunal

**1. ¿Por qué confías en una energía medida con la propia placa y sin medidor externo?**

Porque la comprobación que sí es posible la superó: dos lecturas independientes del mismo INA3221 (tegrastats y sysfs) difieren 0,004 % en VDD_IN y, en el peor raíl, 0,10 %. Eso valida la cadena de medida; la exactitud absoluta del sensor no está validada y lo declaro. Para comparar modelos entre sí, que es lo que necesita el TFG, importa la coherencia y la repetibilidad.

**2. ¿Qué es la energía neta y por qué resta un reposo?**

Es la energía bruta de la ventana menos la potencia de reposo por la duración, por muestra. Aísla lo que cuesta ejecutar el modelo frente a tener la placa encendida. Resto el reposo medido con el mismo instrumento y no el de P1 porque ambos miden con la misma instrumentación (D33).

**3. ¿Por qué falla la validación h y la das por buena?**

No la doy por buena sin más: el criterio (±1 % frente a P1) no se cumple (-1,44 %). Es estable y reproducible, y con un hilo lector queda a -0,22 % de P1, por lo que la causa probable es la actividad de CPU con que P1 midió el reposo. Es una inferencia, no una comprobación; la corrección es usar el reposo propio.

**4. ¿Cómo sabes que medir no altera lo medido?**

Con el muestreador de potencia la latencia cambia 0,005 % (7W). Con el cronómetro de etapas el coste es alto (53 % con N = 1), y por eso el tiempo y la energía de un entrenamiento se miden en una pasada aparte sin cronometrar.

**5. ¿Qué es el retardo del sensor y cómo afecta a la energía?**

El INA3221 promedia y tarda ~0,29 s en reflejar un cambio de carga. Una ventana que empieza con la carga recién encendida pierde parte del escalón. Se evita calentando 3 s antes de integrar; desplazar la ventana no lo corrige.

**6. ¿Por qué latencia y throughput son medidas distintas?**

La latencia sincroniza y cronometra cada iteración (lo que tarda una inferencia aislada); el throughput deja que la CPU encole trabajo sin esperar y mide el ritmo sostenido. Con batch pequeño domina el coste de lanzar y esperar; con batch grande coinciden.

**7. ¿Por qué 7W gasta más energía por muestra que MAXN si consume menos potencia?**

Porque tarda x4,9 más y el reposo (5,6 W) se mantiene durante todo ese tiempo: la energía es potencia por tiempo. Hasta ahora solo lo he visto en una carga limitada por cálculo.

**8. ¿Es repetible la medida?**

Sí en las condiciones controladas: CV de la latencia 0,20 % en 5 repeticiones. Fuera de ellas (con escritorio, sin relojes fijos) la dispersión de la latencia fue unas 80 veces mayor (bitácora, pasos 3b y 4a) [V, fuera de estos resultados].

**9. ¿Por qué se mide sin escritorio y con los relojes fijos?**

Para eliminar variabilidad ajena al modelo: el escritorio añade procesos y consumo, y el DVFS cambia las frecuencias durante la medida.

**10. ¿Qué no has validado?**

Exactitud absoluta del sensor, efecto observador en MAXN, modelos reales y TensorRT, la temperatura ambiente (no se registró) y el efecto de la fuga térmica a temperaturas mayores. Están en limitaciones.

## 8. Glosario

| término | significado |
|---|---|
| Latencia | Tiempo que tarda una sola inferencia, de principio a fin. |
| Throughput | Muestras procesadas por segundo con la GPU trabajando de forma continua. |
| p50, p95, p99 | Percentiles de la latencia: el valor por debajo del cual queda el 50 %, 95 % y 99 % de las iteraciones. |
| CV (coeficiente de variación) | Desviación típica dividida por la media, en %. Mide la dispersión relativa entre repeticiones. |
| INA3221 | Chip de la placa que mide tensión y corriente de varios raíles; de él sale la potencia. |
| VDD_IN | Raíl de entrada: potencia total que recibe el módulo (sin el ventilador). |
| tegrastats | Herramienta de NVIDIA que imprime estado de la placa (memoria, temperaturas, potencias) cada ~0,1 s. |
| Energía neta | Energía de la medida menos la que habría gastado la placa en reposo durante el mismo tiempo, por muestra. |
| tau50 (retardo al 50 %) | Tiempo que tarda la lectura del sensor en alcanzar la mitad del salto tras un cambio brusco de carga. |
| Efecto observador | Cambio que introduce el propio acto de medir en lo que se mide. |
| Evento CUDA | Marca de tiempo tomada por la GPU; permite cronometrar trabajo asíncrono sin esperar a la CPU. |
| Sincronización | Esperar a que la GPU termine el trabajo pendiente (`torch.cuda.synchronize()`). |
| Perfil (nvpmodel) | Configuración de potencia: núcleos de CPU activos, frecuencias, TPC de la GPU y memoria. MAXN, 25W, 15W, 7W. |
| TPC | Grupo de multiprocesadores de la GPU. 7W usa 2 y MAXN 4. |
| EMC | Controlador de la memoria externa; su frecuencia limita el ancho de banda. |
| jetson_clocks | Comando que fija las frecuencias en su valor máximo del perfil, desactivando el escalado dinámico (DVFS). |
| DVFS | Escalado dinámico de tensión y frecuencia: la placa cambia de frecuencia según la carga. |
| Throttling | Reducción automática de frecuencia por temperatura o límite de potencia. |
| Etapa | Fase de un entrenamiento (carga de datos, forward, backward, paso del optimizador, validación) cronometrada por separado. |
| Regla del trapecio | Método de integración que une las muestras de potencia con segmentos rectos para calcular la energía. |
| run_id | Identificador determinista de una medición (perfil, fase, modelo, batch, repetición...) que evita duplicados en los CSV. |
| [V] / [E] / [I] | Verificado con datos / estimación / inferencia no comprobada. |
