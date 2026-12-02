# EXP-P2 · Bitácora

**Experimento 2: Diseño y validación de la instrumentación de medida de latencia, energía y memoria en la NVIDIA Jetson Orin Nano**
Identificador: **EXP-P2**. Inicio: 2026-12-02.

Leyenda: [V] verificado (salida o fichero real) · [V-P1] verificado en EXP-P1 · [E] estimación · [I] inferencia · [P] pendiente de medir.

## Datos de partida (de P1)
- [V-P1] Entorno, perfiles y condiciones de medida: los del contexto común y de `EXP-P1_informe.md`.
- [V-P1] Reposo VDD_IN (media de 3 rep.): MAXN 7453,9 · 25W 7171,3 · 15W 6129,2 · 7W 5649,9 · NANO_EMU 5098,7 mW (`reposo_resumen.csv`).
- [V-P1] VDD_IN mide el módulo; el ventilador no entra (prueba pwm 255/0: +14,9 mW con el ventilador parado).

## Paso 1 · Datos del entorno (2026-12-02, placa en estado original: 7W, con escritorio)

### Logs de tegrastats de P1 (con sudo, sin escritorio)
- [V] Formato de línea: `MM-DD-YYYY HH:MM:SS RAM u/tMB (lfb nxMB) SWAP u/tMB (cached xMB) CPU [%@MHz,...,off,off] EMC_FREQ %@MHz GR3D_FREQ %@[MHz] NVDEC off NVJPG off NVJPG1 off VIC off OFA off APE MHz cpu@T soc2@T soc0@T gpu@T tj@T soc1@T VDD_IN i/m VDD_CPU_GPU_CV i/m VDD_SOC i/m`. Fecha en mes-día-año; núcleos apagados = `off`; temperaturas con 0-3 decimales; las líneas `#` son metadatos de P1.
- [V] 636 (7W) y 641 (MAXN) líneas en ~71 s: ~9,0 muestras/s. Entre 1 y 10 líneas por segundo del reloj de tegrastats.
- [V] Escalones de 40 mW en los raíles (7W reposo: solo 3 valores de VDD_IN distintos).

### Paso 1 · salida de `p2_paso1_entorno.sh` (P2-1-v2)
- [V] tegrastats **sin sudo** da VDD_IN, VDD_CPU_GPU_CV, VDD_SOC, RAM, CPU (uso y MHz), temperaturas y GR3D_FREQ en %. **Faltan** sin sudo: `EMC_FREQ`, `@[MHz]` de GR3D, NVDEC, NVJPG, NVJPG1, VIC, OFA y APE.
- [V] Entrega por pipe (5 s, intervalo pedido 100 ms): sin sudo 9,37 muestras/s (mediana 106,5 ms, p95 108,4, máx 108,9); con sudo 8,71 muestras/s (113,7 / 118,2 / 120,8 ms); con sudo y `stdbuf -oL` 8,72. Las líneas llegan una a una en los tres casos.
- [V] Segundo valor de cada raíl = media acumulada desde el arranque de tegrastats [I la interpretación]: en el log `nosudo` empieza igual al primero (3611/3611) y se desliza despacio.
- [V] INA3221: `/sys/class/hwmon/hwmon1` (`name=ina3221`; el número puede cambiar), dispositivo `1-0040`. `in1/in2/in3_label` = VDD_IN / VDD_CPU_GPU_CV / VDD_SOC; `in*_input` en mV (VDD_IN 5072); `curr1/2/3_input` en mA; `shunt*_resistor = 5000` (5 mΩ); `samples = 512`; `update_interval = 1`; sin `power*_input`.
- [V] Resolución: pasos de `in7` = 40 (LSB de 40 µV del shunt); pasos de `curr4` = 8 mA; 8 mA × 5,072 V = 40,6 mW; los VDD_IN del log `nosudo` equivalen a 656,0 · 663,8 · 671,9 · 679,8 · 687,9 · 696,0 · 703,9 · 711,9 mA (múltiplos de 8). [I] La resolución de ≈ 40 mW viene del LSB del shunt.
- [V] El ritmo de actualización del sensor **no se puede deducir** de esta salida: en reposo estable `in1`, `curr1`, `curr2` y `curr3` no cambian en 1,7 s (misma casilla de 8 mA). `in7` y `curr4` fluctúan ±20 % con los canales quietos: no se usan. [P] Respuesta a escalón → prueba d2.
- [V] Exigen sudo: `/sys/kernel/debug` (`drwx------`) y el EMC (`rate` = 665600000, `min_rate`, `max_rate`, `mrq_rate_locked` = 0), `jetson_clocks --show`, `cpuinfo_cur_freq`. **No** exigen sudo: `nvpmodel -q`, tegrastats (raíles), cpufreq `scaling_*`, devfreq de la GPU (`17000000.gpu`), `tpc_pg_mask` (252), `nvpmodel_clk_cap/emc`, zonas térmicas (`temp`, `mode`), `pwm1`, `rpm`, `systemctl is-active`.
- [V] sudo: solo `(ALL : ALL) ALL` con contraseña; `/etc/sudoers.d/` solo contiene README.
- [V] Pila: Python 3.10.12, numpy 1.26.4, psutil 7.2.2, torch 2.5.0a0+872d972e41.nv24.08 (CUDA 12.6, cuDNN 9.3.0 → `90300`), GPU `Orin` CC 8.7 con `multi_processor_count = 4` en 7W, `mem_get_info` = 5397/7620 MB, TensorRT 10.3.0 (`fast_fp16` y `fast_int8` True), `trtexec` en `/usr/src/tensorrt/bin/`. **No** hay pycuda, cuda-python ni polygraphy.
- [V] Ejecución asíncrona: 20 matmul de 2048 → eventos CUDA 1279,11 ms; `perf_counter` sin sync 3,41 ms; con sync 1279,54 ms. **No es un rendimiento válido** (relojes sin fijar, escritorio activo).
- [V] Estado de la placa en ese momento: modo 7W (ID 3), `graphical.target`, `display-manager` activo, `nvfancontrol` activo (pwm1 = 47, 840 rpm), tj-thermal `enabled`, `mrq_rate_locked` = 0, CPU 729,6–960 MHz sin fijar, EMC dinámico (665,6 MHz en reposo), RAM 1567 MB, temperaturas 42-44 °C. Coherente con `restore.sh` ejecutado a las 10:57.
- [V] `git status P1` no salió vacío: `estado_RESTAURADO.json` modificado y `historial_estados/estado_RESTAURADO_20261202_105701.json` nuevo. Los genera `restore.sh` (paso 0, B.2, a las 10:57:01), no el script del paso 1 (empezó a las 10:58:04). Mi comprobación esperaba "vacío" y era demasiado estricta. [P] confirmar la línea `RESULTADO` de ese restore.
- Aviso inocuo: `warning: ignored null byte` al leer `/proc/device-tree/model` (el fichero termina en `\0`).

## Decisiones
- D1 (2026-12-02). Título e identificador: los de la cabecera.
- D2 (2026-12-02). El paso 1 se hace con un script de solo lectura (`P2/scripts/p2_paso1_entorno.sh`).
- D3 (2026-12-02). Scripts propios de la fase en `P2/scripts/`; `medir.py` y sus tests en `medicion/` (compartido).
- D4 (2026-12-02). `medir.py` IMPORTA `leer_estado()` y `comparar_perfil()` de `P1/perfiles/estado_perfil.py` por ruta y nunca llama a su `main()` (que sobrescribe `estado_<PERFIL>.json`).
- D5 (2026-12-02). La energía usa el valor instantáneo de VDD_IN, nunca la media acumulada.
- D6 (2026-12-02). Paso 1 pasa a `P2-1-v2` (prueba de entrega por pipe).

**Decisiones del paso 2 (detalle en `EXP-P2_diseno_api.md`, `P2-2-v1`). 2026-12-02 11:17: el alumno delega las decisiones en Claude; D7-D19 quedan ADOPTADAS tal como están en el diseño:**
- D7. Sin pycuda ni cuda-python: TensorRT con buffers y stream de PyTorch.
- D8. tegrastats sin sudo; frecuencias de CPU/GPU por sysfs cada 0,5 s (Vigilante).
- D9. Regla sudoers NOPASSWD limitada a 4 lecturas (opción A) · alternativa: caché viva desde el lanzador (opción B) · si ninguna: `AVISO:sin_sudo`.
- D10. Perfil base = el de `perfiles.json` cuyas comprobaciones salen OK contra el estado efectivo (mejora sobre "el JSON más reciente").
- D11. `medir_inferencia(modo="ambos")`: dos pasadas, una fila; energía de la pasada de throughput.
- D12. `run_id` incluye `tamano_bc` y `kd`; política de duplicados.
- D13. `sesiones.csv` con esquema propio y temperatura ambiente.
- D14. Latencia = eventos CUDA; `perf_counter` con sync como control.
- D15. Throttling = AVISO + columna; INVALIDA para escritorio, perfil no válido, tegrastats caído.
- D16. Validación extra: d2 (respuesta del sensor) y h (reposo frente a P1).
- D17. `cpu_cores` = núcleos online del perfil (perfiles.json).
- D18. Etapas: estadística con las observaciones sincronizadas; `total_s` extrapolado [E]; N provisional 10.
- D19. `desfase_s` en la integración, por defecto 0, se fija con d2.

## Paso 3a · TegrastatsSampler y parser (`medicion/medir.py`, `P2-3a-v1`)
- Contenido: `parsear_linea`, `leer_log` (logs de P1 y logs propios con prefijo `<t_mono>\t`), `integrar_trapecio`, `TegrastatsSampler`, CLI `version` y `probar-sampler`. Solo librería estándar.
- Pruebas en el entorno de desarrollo de Claude (NO en tu placa): 25 pruebas, 24 OK y 1 saltada (la que usa el tegrastats real). Usaron tus 4 logs reales y un tegrastats falso en bash. [P] Ejecutarlas en PC y Jetson.
- Decisiones de implementación: una marca `monotonic` por lectura (una línea por lectura, H3); `p_media_acum_mw` se guarda pero no se usa; `integrar_trapecio` exige muestras a ambos lados de la ventana y devuelve una cobertura que avisa de huecos; si ya hay otro tegrastats en marcha, el sampler no arranca (dos a la vez falsean la medida).
- Esperado en la Jetson sin sudo: ~9,4 muestras/s, intervalo mediana ~106 ms, sin huecos.
- [V] Resultado en la Jetson (2026-12-02 11:27, con escritorio): 25/25 pruebas OK (10,9 s) incluida la del tegrastats real. `probar-sampler` 12 s: 113 muestras, 9,39 muestras/s, intervalo mediana 106,5 ms, p95 107,5, máx 108,6, 0 huecos; VDD_IN media aritmética 3496,2 mW frente a ponderada por tiempo 3491,8 mW; 38,165 J en 10,93 s; log releído = 113 muestras. Coincide con el paso 1 (9,37/s, 106,5 ms).

## Paso 3b · medir_inferencia (`medir.py`, `P2-3b-v1`)
- Contenido: `ContextoMedida`, `ResultadoMedicion` (sin energía/memoria todavía), `medir_inferencia(modo="ambos")`, CLI `demo-inferencia`.
- Pasada de latencia: por iteración, `e0.record(); infer_fn(); e1.record(); e1.synchronize()`; `lat_*` de los eventos; control con `perf_counter` (`sobrecoste_wall_ms` = mediana wall - mediana eventos). Sigue hasta ≥ `min_iter` y ≥ `min_seg` (o `max_seg` = 600 s por defecto, con aviso).
- Pasada de throughput: piloto de 20 iteraciones para dimensionar el bloque; sincroniza solo al final de cada bloque; throughput = n x batch / duración.
- `std` = desviación típica muestral (ddof = 1); percentiles con interpolación lineal (igual que numpy).
- Error encontrado por las pruebas y corregido antes de entregar: con `max_seg`, el primer bloque de throughput respetaba el tope pero los siguientes no (una medida podía durar 25 s en lugar de 0,6 s). Ahora cada bloque se limita a lo que queda hasta `max_seg`.
- Pruebas en el entorno de desarrollo de Claude con un torch falso (lógica de los bucles): 16 pruebas, 13 OK y 3 saltadas (las de GPU real). [P] Ejecutar las 3 de GPU en la Jetson.
- Limitación conocida: con la GPU a relojes sin fijar y escritorio activo, estas medidas son de prueba, no válidas para el TFG. La comprobación del perfil llega en 3d.
- [V] Resultado en la Jetson (2026-12-02 11:40, 7W, escritorio, relojes sin fijar): 16/16 pruebas OK (32,1 s).
  - Asincronía: 20 matmul de 2048 -> sin sync 2,67 ms · con sync 1513,00 ms.
  - Prueba completa (MLP batch 8, d 1024, 4 capas): latencia 8343 it en 10,0 s, media 1,118 ms, p50 1,112, p99 1,393; throughput 9655 it en 12,3 s -> 6286 muestras/s (1,27 ms por iteración, 17 % MÁS lento que la latencia medida con sync por iteración) [I: relojes sin fijar / límite de potencia de 7W en carga sostenida; se aclarará con los relojes fijos].
  - Eventos frente a perf_counter: p50 1,607 ms frente a 1,665 ms (+0,058 ms).
  - Demo batch 1 (d 2048, 8 capas): lat media 4,751 ms, std 1,197, p50 4,174, p95 7,930, p99 9,125, máx 11,912; throughput 240,7 muestras/s (1000·batch/lat_media = 210,5).
  - Demo batch 32: lat media 11,804 ms, std 0,714, p50 11,683, p95 11,714, p99 16,306, máx 18,141; throughput 2717,6 muestras/s (1000·batch/lat_media = 2710,9).
  - Batch 1 -> 32: throughput x11,3; latencia x2,5.
- [V] El sobrecoste de `perf_counter` frente a eventos es estable: +0,057, +0,058, +0,067 y +0,070 ms en cuatro medidas. [I] Es el coste de la API de eventos y del despertar de la CPU tras sincronizar. Relevante para modelos de ~1 ms (≈ 6 %).
- [V] Con relojes sin fijar, la dispersión es grande con batch 1 (p95 = 1,9 x p50) y pequeña con batch 32 salvo la cola (p99 = 1,4 x p50). [I] Efecto del gobernador DVFS y del escritorio; es la razón de fijar relojes con `set_profile.sh`. [P] Se comprueba en la validación a).

## Paso 3c · Etapas (`medir.py`, `P2-3c-v1`)
- Contenido: `Etapas(fase, sync_cada=10)`, `etapa(nombre)`, `resumen()`, `filas_etapas(run_id)`, `cuadre()`, `medir_etapas(...)`, `COLUMNAS_ETAPAS`, CLI `demo-etapas` (bucle de entrenamiento de juguete).
- Regla: la llamada k-ésima (k % N == 0) de cada etapa se cronometra con `synchronize()` al entrar y al salir; las demás solo se cuentan. Tiempo de principio a fin con sync al entrar y al salir.
- `n` = observaciones cronometradas; `total_s` = media x nº total de llamadas (exacto con N = 1, extrapolado [E] con N > 1); `porcentaje_total` = total_s / tiempo de principio a fin. Fila extra `total_extremo_a_extremo`.
- Sin anidar etapas; una llamada con excepción no cuenta como medida; nombres no canónicos se aceptan con aviso.
- Pruebas en el entorno de Claude con torch falso que cuenta los `synchronize()`: 13 pruebas, 12 OK y 1 saltada (GPU). [P] Ejecutar la de GPU y `demo-etapas` en la Jetson.

### Resultados de 3c en la Jetson (2026-12-02 12:38)
- [V] `test_etapas`: 13 pruebas OK, ninguna saltada. Prueba de GPU real: 5 matmul 2048, eventos 323,35 ms frente a etapa (sync_cada=1) 320,88 ms.
- [V] Demo N=1 (2 épocas x 300 pasos, batch 32): suma de etapas 10,189 s frente a 10,367 s de principio a fin, desviación -1,72 % (exacto). Reparto: carga_datos 32,0 %, forward 21,3 %, backward 34,7 %, optim_step 9,2 %, validacion 1,0 %.
- [V] Demo N=10: suma de etapas extrapolada 8,296 s frente a 6,059 s reales, desviación +36,93 %.
- [V] El tiempo real de la ejecución con N=10 es 6,06 s y con N=1 es 10,37 s: instrumentar con N=1 alarga la ejecución un 71 % (en este modelo de juguete, de pasos de ~10 ms).
- [V] Incluso las llamadas sincronizadas son más rápidas con N=10 (forward 2,73 ms) que con N=1 (3,68 ms).
- [I] Dos causas mezcladas: (1) pérdida del solapamiento CPU-GPU al sincronizar en cada llamada; (2) DVFS: con N=1 la GPU espera a la CPU entre llamadas y sube menos de frecuencia. Con relojes sin fijar y escritorio no se pueden separar. [P] La validación e) con relojes fijos lo separa.
- **D20 (2026-12-02).** La extrapolación de D18 está sesgada al alza con N > 1 (+37 % medido), porque las llamadas sincronizadas pierden el solapamiento y las demás no. Un fallo de mi diseño, no del código. Protocolo oficial: (1) desglose por etapa con `sync_cada = 1` (distribución exacta de la ejecución instrumentada); (2) tiempo total REAL en una pasada aparte sin instrumentar; la razón total(1) / total(2) es el coste de medir. `cuadre()` devuelve `comparable = (sync_cada == 1)` y solo se exige con N = 1 (validación g). El valor de N por defecto deja de ser "provisional 10": para el desglose, N = 1; para la validación e), se mide el coste con relojes fijos.

## Paso 3d · Perfil, condiciones, enfriamiento, vigilante y ventana (`medir.py`, `P2-3d-v1`)
- Contenido: `resolver_perfil`, `Perfil`, `comprobar_condiciones`, `esperar_enfriamiento`, `Vigilante`, `Ventana`, `iniciar_sesion`/`fila_sesion`, `ResultadoMedicion` ampliado (energía, memoria, condiciones, `estado`, `error`, `fila_mediciones`), `COLUMNAS_MEDICIONES` (36) y `COLUMNAS_SESIONES` (13). `medir_inferencia` pasa a medir todo dentro de una `Ventana`. CLI nuevos: `estado`, `enfriar`; `demo-inferencia` y `demo-etapas --protocolo` miden de verdad.
- Reutiliza `estado_perfil.leer_estado()` y `comparar_perfil()` por ruta (D4). `leer_estado()` devuelve la tupla `(estado, texto_show)`.
- **D21.** Condiciones malas al empezar (perfil no válido, escritorio activo): `Ventana` lanza `CondicionInvalida` ANTES de arrancar el sampler; `medir_inferencia` no lanza: devuelve el resultado con `estado = INVALIDA:...` sin ejecutar la carga, para que un lanzador en bucle registre la fila y siga. Las excepciones de la carga dan `ABORTADA:<tipo>`. `ParadaSeguridad` y Ctrl-C sí se propagan.
- **D22 (corrige una frase del diseño).** Sin sudo, 7W sí se distingue de NANO_EMU: NANO_EMU exige `emc.cap_hz` = 665,6 MHz y esa lectura es de sysfs, sin sudo. Lo ambiguo es lo inverso: el estado de NANO_EMU sin sudo también cumple 7W (no se puede leer el EMC real). Ahí se exige `TFG_PERFIL`. Con sudo no hay ambigüedad.
- **D23.** `git_sucio` solo mira cambios en archivos versionados de `medicion/` (los resultados cambian siempre durante una campaña). No se implementa el "contraste con el último estado_<BASE>.json" del diseño: es redundante, ambos se comparan con `perfiles.json`.
- Umbrales (constantes en `medir.py`): throttling si frecuencia actual < 98 % de la esperada (CPU o GPU) o T > 85 °C; parada de seguridad a T > 95 °C; ventana de energía < 5 s = INVALIDA; cobertura de la integral < 95 % o hueco del sensor = AVISO. Son criterios míos [I]; la validación mostrará si dan falsos positivos.
- `ram_pico_mb`, temperatura y throttling se calculan sobre toda la ventana (calentamiento incluido). Energía, solo sobre la pasada de throughput.
- Pruebas en el entorno de Claude: 49 (test_ventana) + 25 + 16 + 14, todas OK (con torch, sampler y sysfs falsos; el perfil se prueba con los `estado_*.json` REALES de P1). Una prueba con hardware real (`TFG_TEST_REAL=1`) pendiente en la Jetson.
- Fallo propio cazado antes de entregar: si `Ventana.__enter__` fallaba por una excepción que no era `CondicionInvalida`, `medir_inferencia` devolvía `estado = OK` con todo vacío (fallo silencioso). Lo detectaron las pruebas de 3b. Ahora devuelve `ABORTADA:<tipo>`.
- Sudoers (P-7): `P2/scripts/p2_sudoers_instalar.sh` (`instalar` / `comprobar` / `quitar`). Cambia un único fichero, `/etc/sudoers.d/tfg-medicion`. `comprobar` hace `sudo -k` antes para que la caché de contraseña no falsee las pruebas negativas.

### Resultados de 3d en la Jetson (2026-12-02 13:05)
- [V] sudoers: instalado; `comprobar` -> `RESULTADO: OK`. Las 4 lecturas funcionan sin contraseña y `cat /etc/shadow`, `nvpmodel -m 0`, `jetson_clocks` y `true` siguen pidiéndola. `emc/rate` = 665 600 000 Hz y `mrq_rate_locked` = 0 con la placa en el estado de `restore.sh`.
- [I] El EMC a 665,6 MHz sin `jetson_clocks` es el escalado dinámico en reposo (`mrq_rate_locked = 0`), no necesariamente un tope de NANO_EMU. Lo aclarará `estado.txt` (campo `emc.cap_hz`).
- [V] `test_ventana`: 49 pruebas OK en la Jetson, incluida la real. `resolver_perfil` con sudo real: `perfil detectado: None, valido=False, sudo=True` (esperado: la placa no está en ningún perfil de P1). Zonas térmicas: máx. 44,4 °C.
- [V] Demo inferencia, batch 8 (d 2048, 8 capas, relojes sin fijar, escritorio activo): latencia media 10,103 ms, p50 10,004, p95 10,025, p99 14,752, máx 16,051 (982 it en 10,0 s). Throughput 798,5 muestras/s frente a 791,9 por 1000·batch/lat_media: coherentes (+0,8 %). Energía: ventana 10,2 s, cobertura 1,000, E = 75,70 J, P media = 7,401 W, 9,268 mJ por muestra. RAM pico 2494 MB (2486 antes de la ventana), CUDA máx. 136,3 MB, RSS del proceso 710,8 MB. Sin throttling, sin huecos del sensor. Estado `INVALIDA:perfil_no_verificado` (esperado).
- [V] Aclara el hallazgo de 3b (throughput más lento que la latencia con batch 8): aquí no ocurre, así que era variabilidad del estado de la placa con relojes sin fijar, no un fallo del método. [I]
- [V] Protocolo D20 (entrenamiento de juguete, batch 32): N=1 suma de etapas 10,216 s frente a 10,392 s (-1,69 %, exacto); pasada sin cronometrar 5,367 s -> coste de medir con N=1 = x1,94 (+93,6 %). Con N=10 en 3c el total era 6,06 s (+13 % sobre la pasada libre). Energía de la pasada libre: 27,09 J, P media 5,048 W.
- [V] Consecuencia de D20: el desglose con N=1 reparte un tiempo serializado (17,0 ms por paso) que casi duplica el real (8,9 ms por paso). Los porcentajes por etapa describen la ejecución instrumentada, no la natural. [P] La validación e) con relojes fijos separa pérdida de solapamiento y DVFS.
- [V] El pico de RAM incluye al propio proceso (RSS 710-850 MB con solo 7-136 MB en CUDA): el contexto CUDA de PyTorch pesa ~0,7 GB. `ram_pico_mb` es memoria del sistema, no del modelo; para el modelo, `cuda_max_alloc_mb`.
- [E] Avisos de interpretación: con escritorio la RAM base es ~2,5 GB, no ~475 MB; las medidas válidas se hacen sin escritorio.
- Pendiente: `estado.txt` no llegó (el fichero no existe en `P2/resultados/paso3d/`). Se repite en el paso 3e.
- Ajuste (D24): `MIN_VENTANA_ENERGIA_S` pasa de 5 a 10 s, como exige el enunciado (energía >= 10 s). Una ventana más corta es `INVALIDA:ventana_corta`.

## Paso 3e · Escritura de los CSV (`medir.py`, `P2-3e-v1`)
- Contenido: `generar_run_id`, `escribir_medicion`, `escribir_etapas`, `escribir_sesion`, `registrar_medicion` (atajo de los lanzadores), `CsvError`, `RUTA_RESULTADOS` (= `Metodologia_Oficial/resultados/`), CLI `probar-csv` (N procesos escribiendo a la vez) y `escritor-csv` (interno).
- Garantías: `flock` exclusivo sobre el propio fichero; cabecera creada dentro del bloqueo; una sola `write()` + `fsync`; cabecera ajena, clave desconocida, fichero truncado (sin salto de línea final), `estado` fuera de vocabulario o `fase` distinta de train/infer -> `CsvError` sin tocar nada; `None`/NaN/inf -> celda vacía; floats con `repr` (ida y vuelta exacta).
- D12 aplicado: un `run_id` con fila OK/AVISO no se puede repetir; tras INVALIDA o ABORTADA sí. `etapas.csv`: un `(run_id, etapa)` repetido es error, por eso `registrar_medicion` solo escribe etapas de medidas OK/AVISO.
- Pruebas en el entorno de Claude: 24 (`test_csv`), incluida la escritura de 6 procesos x 60 filas (360 filas íntegras, 1 cabecera) y el CLI `probar-csv`. [P] Repetir en la Jetson (sistema de ficheros real).
- Pendiente P-8: falta el atajo para MEDIR un entrenamiento completo (Ventana + Etapas + `lat_*` por paso). Se define antes de la validación g, que lo necesita.

### Resultados de 3e en la Jetson (2026-12-02 13:14)
- [V] `test_csv`: 24 pruebas OK. `probar-csv` (6 procesos x 100 filas): 600 filas leídas de 600, 600 `run_id` únicos, 1 cabecera, todos los procesos con código 0. El CSV resultante (601 líneas) tiene las filas de los 6 procesos entremezcladas y ninguna cortada.
- [V] Tiempo de la prueba: 5,49 s en la Jetson frente a 1,1 s en el entorno de Claude. [I] Cada escritura relee el fichero entero bajo el bloqueo (O(n^2)) y hace `fsync` en la microSD. Con miles de filas sigue siendo del orden de milisegundos por fila: irrelevante frente a medidas de decenas de segundos.
- [V] `estado.txt` (placa tal como la dejó `restore.sh`, con escritorio): `perfil base: None`, `sudo: True`, condiciones inválidas = `escritorio_activo`, temperatura máx. 44,25 °C. La salida solo decía "ninguno cuadra": poco útil para diagnosticar.
- Mejora (4a): cuando ningún perfil cuadra, `estado` nombra el perfil MÁS CERCANO y lista sus fallos con el prefijo `[PERFIL]`.

## Paso 4a · Entorno sin escritorio y primera medida válida (`medir.py`, `P2-4a-v1`)
- Nuevo: `P2/scripts/p2_lanzar.sh` (lanzador genérico; será la plantilla de P3-P8): comprueba que no hay escritorio, pide la temperatura ambiente, aplica el perfil (`set_profile.sh`), espera 60 s (como el reposo de P1), exige `medir.py estado` VÁLIDO y ejecuta el comando con `TFG_PERFIL` y `TFG_TEMP_AMBIENTE`. Imprime el siguiente comando.
- `iniciar_sesion` lee `TFG_TEMP_AMBIENTE` (cierra P-4: la temperatura ambiente se pregunta en cada sesión; hace falta un termómetro, si no se deja vacía).
- `demo-inferencia` ahora llama a `iniciar_sesion`, mide con verificación y puede escribir en CSV propios (`--csv`, `--csv-sesion`, `--repeticion`). Es la primera prueba real de `escribir_medicion`/`escribir_sesion` y `registrar_medicion` en la placa.
- Sistema: `set-default multi-user.target` + reinicio; 7W por `set_profile.sh`. Deshacer: `graphical.target` + reinicio y `restore.sh`.
- Objetivo del paso: ver con relojes fijos (a) un `estado` VÁLIDO, (b) una medida OK/AVISO con energía neta positiva y (c) el coste de medir (N=1 frente a N=10) sin el DVFS que contaminó el resultado de 3c.

## Cuestiones metodológicas abiertas
- M1. Energía en modo latencia inflada por las pausas de sincronización → resuelta por D11.
- M2. `run_id` duplicado → D12.
- M3. Resolución de 40 mW frente a ΔP de modelos pequeños con batch 1 [P: la validación d y h lo cuantifican].
- M4. Efecto observador también en 7W.
- M5. Retardo del sensor: sesgo ≈ τ/T en la energía [P: d2].
- M6. d) contrasta dos lecturas del mismo sensor: no valida exactitud absoluta (no hay medidor externo).

## Pasos
| Paso | Estado | Nota |
|---|---|---|
| 0 Preparación | hecho | falta `cat .gitignore` |
| 1 Entorno | **hecho** | |
| 2 Diseño API | **hecho** (decisiones delegadas) | |
| 3a Sampler + parser | **hecho** (Jetson: 25/25 OK) | `P2-3a-v1` |
| 3b medir_inferencia | **hecho** (Jetson: 16/16 OK) | `P2-3b-v1` |
| 3c Etapas | **hecho** (Jetson: 13/13 OK; hallazgo D20) | `P2-3c-v1` |
| 3d Perfil, energía, memoria, estado | **hecho** (Jetson: 49/49 OK, sudoers OK; falta `estado.txt`) | `P2-3d-v1` |
| 3e CSV | **hecho** (Jetson: 24/24 OK, concurrencia 600/600) | `P2-3e-v1` |
| 4a Entorno sin escritorio, primera medida válida | **hecho** (estado VÁLIDO, medida OK) | `P2-4a-v1` |
| 4b/4b-bis Validación bloque 7W | ejecutado: d2, d, c, e1, e2, f, g PASAN; h FALLA (explicada) | `P2-4b-v2` |
| 4c Reposo propio + medir_entrenamiento | **hecho** (h FALLA_EXPLICADA, g2/c/f PASAN) | `P2-4c-v1` |
| 4d Bloque MAXN (a, b, h) | **hecho** (a PASA, b PASA, h FALLA_EXPLICADA) | `P2-4c-v1` |
| 4e Restore | **hecho** (estado RESTAURADO VÁLIDO: modo 7W original, ventilador auto) | - |
| 5 README + validacion_p2.md | **hecho** (validacion_p2.md v2 recibido) | `P2-5b-v2` |
| 6 Informe final | `generar_informe_p2.py` entregado; pendiente de ejecutar en el PC | `P2-6-v1` |
| 4 Validación (a-g + d2, h) | pendiente | |
| 5 Documentación | pendiente | |

## Pendientes
- P-2. Resultado de `cat .gitignore` del paso 0 (¿excluye `*.engine`, `*.plan` y datos regenerables? ¿se suben los logs crudos de tegrastats?).
- P-4. Temperatura ambiente: el lanzador la pregunta en cada sesión (ENTER = vacía). ¿Hay termómetro? Sin él, el dato queda vacío.
- P-5. Línea `RESULTADO` del `restore.sh` del paso 0.
- P-7. D9 (sudoers): se instala en el paso 3d con `p2_sudoers_instalar.sh`. Cambia: un fichero nuevo `/etc/sudoers.d/tfg-medicion`. Se deshace con `sudo rm /etc/sudoers.d/tfg-medicion`.

## Resultados 4a [V] (Jetson, 7W, sin escritorio)
- [V] `estado` VÁLIDO en 7W. Primera medida OK: std de latencia 0,008 ms (CV 0,08 %), energía neta 4,81 mJ/muestra (batch 8).
- [V] Coste de medir el entrenamiento de juguete: N=1 x1,55; N=10 +6,8 %. La extrapolación del total con N=10 sale +38 % (D20).
- [V] Con N=10 la media de `forward` sale -11 % respecto a N=1.
- [I] Con relojes fijos la dispersión cae ~80x respecto a 3b: la validación a) (CV < 5 %) debería pasar con holgura.
- [V] `ventana_corta` en un entrenamiento de 5 s: comportamiento esperado (D24, mínimo 10 s).

## 4b (diseño)
- D25. `validar_p2.py` por bloques de grupo de TPC; salidas solo en `P2/resultados/validacion_p2/` (CSV propios, un JSON por prueba); `validacion_p2.md` generado solo desde esos JSON.
- D26. Carga sintética: matmul fp32 1024x1024 (2 por llamada); latencia/throughput con MLP de 16 capas batch 1 y 32.
- D27. d2: 5 pulsos de carga de 4 s con reposos de 4 s; retardo al 50 % por tegrastats y por sysfs (lectura cada 5 ms); `desfase_s` recomendado = el que minimiza el error de la energía neta de un pulso. No se cambia `DESFASE_S_DEFECTO` hasta ver el dato.
- D28. e2 elige el menor N con coste < 5 % sobre la pasada sin cronometrar; orden aleatorio por repetición para que la deriva térmica no se confunda con N.
- D29. `medir.py` gana `crear_bucle_juguete()` (refactor de `demo-etapas`, mismo comportamiento) y `registrar_medicion(..., duplicados=)`.
- Pendiente P-8: atajo para medir un entrenamiento completo (Ventana + Etapas) antes de dar g por cerrada para P3-P8.

## Resultados 4b [V] (Jetson, 7W, consola de texto, 2026-12-02 ~14:00)
- [V] d PASA: tegrastats frente a sysfs, VDD_IN dif 0,004 % (reposo) y 0,000 % (carga). Valida la cadena de lectura, no la exactitud (mismo sensor).
- [V] c PASA: energía total 10 s frente a 30 s -0,82 %; neta -2,77 %; neta positiva en las 6.
- [V] e1 PASA: efecto observador del muestreador +0,005 % en latencia (16,140 frente a 16,141 ms).
- [V] e2: coste sobre el tiempo real N=1 +53 %, N=2 +41 %, N=5 +15 %, N=10 +8,2 %, N=20 +3,7 %, N=50 +1,4 %. Suma de etapas frente a total: -1,8 % (N=1), +37 % (N=10), +42 % (N=20). Media de `forward` -10 a -13 % con N>=5.
- [V] f PASA: throughput/implícito 1,041 (batch 1) y 1,016 (batch 32).
- [V] g PASA: suma de etapas -1,8 % del total (3 repeticiones, N=1).
- [V] h FALLA: reposo con medir.py 5,569 W frente a 5,650 W de P1 (-1,43 %), desv. 6 mW, 570 muestras, T 38 °C. En d el reposo con un hilo lector de sysfs dio 5,647 W (+0,04 % sobre P1).
- [V] d2: tau50 = 0,299 s (tegrastats) y 0,293 s (sysfs); intervalo entre cambios del valor en sysfs, mediana 18,8 ms. El retardo es del sensor, no de tegrastats. `desfase_s` = 0,3 s solo reduce el error de energía de un pulso de 4 s de -10,2 % a -6,8 %: FALLA el criterio que yo había definido.
- [I] El error de energía por borde ~ -10 % x 4 s / T: para T = 10 s da -4 %, para 30 s -1,4 %; la diferencia (-2,7 %) coincide con la de c (-2,77 %). El calentamiento de 50 iteraciones (~0,8 s) no deja el sensor en régimen al empezar la ventana.
- [I] h: la diferencia de 81 mW puede ser el coste del hilo lector (d) o la temperatura (38 °C frente a mayor en d); 4b-bis lo separa con 3 ventanas.

## Decisiones 4b-bis
- D30. `medir_inferencia(min_calent_s=3.0)`: calentamiento por tiempo para que la ventana de energía empiece con el sensor en régimen. `DESFASE_S_DEFECTO` se queda en 0 (el desfase no corrige el sesgo).
- D31. Valor por defecto de `Etapas(sync_cada=1)` (antes 10). Razón: con el protocolo D20 el tiempo/energía reales se miden en una pasada sin cronometrar, así que el coste de N=1 (+53 %) no contamina nada; lo que importa es la exactitud del desglose (N=1: -1,8 %; N>=5 sesga forward -10/-13 % y el total +28/+45 %). N=20 (coste 3,7 %) queda como opción sin desglose fiable.
- D32. h: tres ventanas (A1, B con hilo lector sysfs, A2); veredicto con la media de A1 y A2. d2: criterio nuevo = existe pre-calentamiento <= 3 s con error de energía <= 1 %.

## Resultados 4b-bis [V] (Jetson, 7W, 15:13-15:22)
- [V] d2 PASA: tau50 = 0,293 s (tegrastats y sysfs, 10 escalones válidos). Ventana de energía que empieza `pre` s después de encender la carga: error -6,7 % (pre 0), -2,0 % (0,5), -0,5 % (1,0), +0,04 % (1,5), +0,17 % (3,0). Con `desfase_s` = 0,3 s el mejor error sigue en -4,5 %. [I] Energía perdida con pre=0 ~ 0,41 s x ΔP (6,7 % x 6 s = 0,40; 10,2 % x 4 s = 0,41 en 4b): error ~ 0,4 s / T. D30 (3 s de calentamiento) queda validada: margen de 2x sobre el mínimo (1,5 s).
- [V] Intervalo entre cambios del valor en sysfs: mediana 18,8 ms (p10 9,4; p90 76).
- [V] c PASA: energía total 10 s frente a 30 s -0,63 % (antes -0,82 %); neta -2,12 % (antes -2,77 %). [I] El resto es térmico: la potencia media sube 8,03 -> 8,08 W en la ventana larga.
- [V] f PASA: razón thr/implícito 1,042 (batch 1) y 1,016 (batch 32). b (7W): p50 16,142 ms, 8,03 W; falta MAXN.
- [V] h: A1 = A2 = 5,568 W (deriva 0,07 mW; desv. 0 en A1: VDD_IN cuantizado ~40 mW), B (con hilo lector sysfs) = 5,633 W (+65 mW). P1 = 5,650 W. Temperaturas iguales (37,3-37,4 °C): no es térmico. [I] El reposo de P1 se midió con más actividad de CPU; la referencia de P1 equivale a "reposo + un lector".

## Decisiones 4c
- D33. Reposo propio: h guarda `P2/resultados/reposo_medir.csv`; `resolver_perfil` lo prefiere al de P1 (`Perfil.reposo_fuente`). Razón: la energía neta debe restar el reposo medido con la MISMA instrumentación (sesgo si no: 81 mW = 3,4 % de la potencia neta de la carga de prueba en 7W). h pasa a `FALLA_EXPLICADA` si falla +-1 % pero con un hilo lector queda a +-1 % de P1 y A1/A2 coinciden.
- D34 (P-8). `medir_entrenamiento(bucle, ctx, n_muestras, n_pasos, calentar_fn)` devuelve (ResultadoMedicion, Etapas): pasada 1 con Etapas (N=1) fuera de la ventana; pasada 2 sin cronometrar dentro de Ventana con calentamiento por tiempo. `lat_media_ms` = tiempo medio por paso (no hay p50/p95). Sin `calentar_fn`: aviso `sin_precalentamiento`. Ventana >= 10 s.
- Nueva prueba g2 (7W) valida D34. test_entrenamiento.py: 8 tests (sandbox OK).

## Resultados 4c [V] (Jetson, 7W, 15:36-15:46)
- [V] h repetido: A1 5,569 / A2 5,568 / B 5,637 W; P1 5,650 W. Dif. A frente a P1 -1,44 %; B frente a P1 -0,22 %. Reposo propio 7W = 5,5684 W guardado en `reposo_medir.csv`. Veredicto FALLA_EXPLICADA (el resultado coincide con 4b-bis: reproducible a 1 mW).
- [V] g2 PASA (medir_entrenamiento): 57600 muestras en 14,669 s (3927 muestras/s, 8,149 ms/paso), P 7,264 W, E 1,850 mJ/muestra, neta 0,432 mJ/muestra, estado OK sin avisos. Pasada con etapas N=1: suma/total -1,78 %; coste de medir +56,1 %. La pasada sin cronometrar (2,445 s/época) coincide con e2 (4,88 s en 2 épocas): el calentamiento no distorsiona.
- [V] Con el reposo propio la energía neta de b sube a 39,42 mJ/muestra (antes 38,28): +1,1 mJ, como se esperaba por los 81 mW menos de reposo. c: neta 10 s frente a 30 s -2,17 % (sin cambio: el reposo propio desplaza ambas por igual); total -0,67 %.
- [V] f PASA (1,042 / 1,016). b (7W): p50 16,141 ms, 8,02 W.
- [P] 4d: en MAXN h puede no cumplir la regla FALLA_EXPLICADA (el desfase con P1 podría ser distinto); se diagnosticaría con los datos.

## Resultados 4d [V] (Jetson, MAXN, sin escritorio, 15:59-16:07)
- [V] Cambio a MAXN con reinicio y `estado` VÁLIDO (6 cores 1728 MHz, GPU 1020 MHz, EMC 3199, mask 240, 4 TPC).
- [V] h MAXN FALLA_EXPLICADA: A1 7,347 / A2 7,334 / B 7,422 W; P1 7,4539 W. A frente a P1 -1,52 %, B frente a P1 -0,43 %. Mismo patrón que 7W (-1,44 % / -0,22 %): [I] el reposo de P1 incluía ~80-110 mW de actividad extra. Reposo propio MAXN = 7,3406 W.
- [V] a PASA: 5 repeticiones, CV de la latencia 0,195 % (3,307-3,320 ms); throughput 0,17 %, potencia 0,16 %, energía por muestra 0,12 %. La latencia sube +0,4 % mientras Tmax pasa de 50,6 a 57,0 °C; la energía neta se mantiene en 48,75-48,94 mJ/muestra.
- [V] b PASA: p50 16,141 ms (7W) frente a 3,320 ms (MAXN), x4,86; potencia 8,02 W frente a 22,29 W, x0,36; energía por muestra 128,97 frente a 73,20 mJ (7W cuesta x1,76 más energía por muestra en esta carga).
- [I] x4,86 ~ razón de cómputo GPU x TPC = (1020/408) x (4/2) = 5,0: carga limitada por cálculo.
- [P] Efecto observador en MAXN: se mide en 4e (e1 y e3 con iteraciones muy cortas).

## Cierre de la fase de medidas (2026-12-02 16:19)
- [V] `restore.sh`: RESTAURADO VÁLIDO (nvpmodel 3 = 7W, 4 cores, tj-thermal enabled, nvfancontrol active). El estado original de P1 era 7W: no hizo falta reinicio extra.
- Decisión D35: se cancelan e3 y las medidas MAXN de e1/f/g2 (la validación del enunciado ya estaba completa). Limitación declarada: efecto observador medido solo en 7W (+0,005 %). `validar_p2.py` conserva e3 por si se quiere usar.
- D36: `validacion_p2.md` incluye una sección "Valores por defecto" calculada desde los JSON (min_calent_s, desfase_s, sync_cada, reposo propio, observador).
- Resumen de las 7+2 validaciones: a PASA (MAXN), b PASA, c PASA, d PASA, e1 PASA, e2 PASA (default N=1 por D31), f PASA, g PASA, d2 PASA (criterio corregido), h FALLA_EXPLICADA en 7W y MAXN. Extra g2 PASA.
- Pendiente: informe final (solo si el alumno lo pide), P-2 (.gitignore), P-4 (termómetro), P-5 (RESULTADO de restore.sh de P1).

## Revisión de validacion_p2.md (16:27)
- [V] Las 5 sesiones de validación tienen la temperatura ambiente VACÍA: el lanzador pidió el dato y se aceptó ENTER. No se puede reconstruir; se declara como limitación (criterio del enunciado "anotando la temperatura ambiente" NO cumplido en P2). Para P3-P8: no pulsar ENTER vacío.
- [I] `git_sucio` = * en 4 de 5 sesiones: probable `__pycache__`/`.pyc` versionados dentro de `medicion/` (P-2). Comprobar con `git ls-files | grep -c pycache`.
- [V] e1, e2, g, d se midieron con medir.py P2-4b-v1; h, c, f, g2, a, b con P2-4c-v1. Los cambios posteriores (calentamiento por tiempo, reposo propio, sync_cada por defecto) no afectan a e1/e2/g/d [I]: e1 mide latencia, e2 y g fijan N explícito, d no usa energía neta. Informe v2 lista las versiones.
- Informe v2: b en una sola fila del resumen; criterios sin barras verticales; valores por defecto leídos del código (inspect), no escritos a mano; aviso si falta la temperatura ambiente.

## Cierre (2026-12-02 16:35)
- [V] `git ls-files | grep -c pycache` = 0 y `git status --porcelain --untracked-files=no -- medicion` vacío: el `*` de git en 4 sesiones queda sin explicar (hipótesis de pycache descartada); hoy el código está limpio.
- Informe final: `P2/analisis/generar_informe_p2.py` (9 secciones, números solo desde los JSON/CSV de `P2/resultados/`). Probado en el sandbox con los JSON recibidos y 4 reconstruidos desde las tablas de validacion_p2.md (b_7W, e1_7W, f_7W, g_7W); el informe definitivo se genera en el PC con los JSON reales.
- Pendientes: P-4 termómetro (temperatura ambiente de P2 no registrada, declarada como limitación), P-5 RESULTADO de restore.sh de P1.
