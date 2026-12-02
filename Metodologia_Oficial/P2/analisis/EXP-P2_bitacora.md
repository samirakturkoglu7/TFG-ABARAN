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
| 3b medir_inferencia | código y tests entregados; pendiente de ejecutar en Jetson | `P2-3b-v1` |
| 3c-3e Implementación | pendiente | |
| 4 Validación (a-g + d2, h) | pendiente | |
| 5 Documentación | pendiente | |

## Pendientes
- P-2. Resultado de `cat .gitignore` del paso 0 (¿excluye `*.engine`, `*.plan` y datos regenerables? ¿se suben los logs crudos de tegrastats?).
- P-4. Temperatura ambiente en cada sesión: ¿hay termómetro?
- P-5. Línea `RESULTADO` del `restore.sh` del paso 0.
- P-7. D9 (sudoers): se instala en el paso 3d. Cambia: un fichero nuevo `/etc/sudoers.d/tfg-medicion`. Se deshace con `sudo rm /etc/sudoers.d/tfg-medicion`.
