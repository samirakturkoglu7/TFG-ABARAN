# EXP-P1 — Bitácora del experimento

**Título:** Experimento 1: Caracterización y validación de perfiles de potencia y consumo en reposo de la Jetson Orin Nano
**Identificador:** EXP-P1
**Inicio:** 2026-12-01

Fichero vivo: se actualiza en cada paso. Es la fuente para el informe final.
Convención: [V] = dato verificado (salida pegada), [E] = estimación, [I] = inferencia pendiente o no verificable.

---

## 1. Entorno (paso 1, inventario_EXP-P1_20261201_135828.txt, commit ea54152)

- [V] Placa: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super. Hostname eneko-desktop.
- [V] nvpmodel: /etc/nvpmodel.conf -> /etc/nvpmodel/nvpmodel_p3767_0003_super.conf
- [V] Ubuntu 22.04.5 LTS, kernel 5.15.148-tegra, L4T R36.4.7 (nvidia-l4t-core 36.4.7-20250918154033). Metapaquete nvidia-jetpack no instalado.
- [V] R36.4.7 es una actualización de seguridad sobre R36.4.4 (rama JetPack 6.2.1). Fuente: foro NVIDIA, "JetPack releases with Security Fixes: CVE-2025-33182 & CVE-2025-33177".
- [V] Problema conocido de R36.4.7: "unable to allocate CUDA0 buffer" tras actualizar paquetes de Ubuntu (foro NVIDIA, hilo "Jetson Orin Nano 8GB Developer Kit L4T upgrade to 36.4.7"). Motiva la congelación de paquetes (D3).
- [V] CUDA 12.6 (nvcc V12.6.68; cuda-toolkit-12-6 12.6.11-1), cuDNN 9.3.0.75, TensorRT 10.3.0.30 (+cuda12.5), trtexec disponible.
- [V] PyTorch 2.5.0a0+872d972e41.nv24.08 (NO 2.8 como decía el contexto inicial), CUDA disponible, cuDNN 90300. GPU "Orin", CC 8.7, mem total 7619 MB.
- [V] Python 3.10.12, NumPy 1.26.4. onnx y onnxruntime NO instalados.
- [V] CPU: 6x Cortex-A78AE, dos policies cpufreq: policy0 = cpu0-3, policy4 = cpu4-5. Tabla de frecuencias (kHz): 115200 ... 1728000 (22 valores, incluye 729600, 960000, 1190400, 1344000, 1497600, 1728000). Gobernador schedutil.
- [V] GPU: devfreq /sys/class/devfreq/17000000.gpu, gobernador nvhost_podgov. Frecuencias: 306, 408, 510, 612, 714, 816, 918, 1020 MHz.
- [V] EMC: frecuencias posibles 204000 / 665600 / 2133000 / 3199000 kHz (debugfs bpmp emc/possible_rates). Límite escribible en /sys/kernel/nvpmodel_clk_cap/emc. Frecuencia real en /sys/kernel/debug/bpmp/debug/clk/emc/rate.
- [V] Memoria: 7619 MB. Swap zram 4 x 952,5 MB (3809 MB).
- [V] cgroups v2 (cgroup2fs), controladores cpuset cpu io memory hugetlb pids; subtree_control cpuset cpu io memory pids. systemd 249. Docker 29.9.3.
- [V] Ventilador: nvfancontrol activo y habilitado, perfil por defecto "quiet", control close_loop. hwmon "pwmfan" (pwm1=49 en el inventario), tacómetro "pwm_tach" (878 rpm).
- [V] Sensor INA3221 (i2c 1-0040): in1 = VDD_IN, in2 = VDD_CPU_GPU_CV, in3 = VDD_SOC.
- [V] Formato tegrastats: "VDD_IN 3408mW/3408mW" = instantáneo/media acumulada. Temperaturas: cpu, soc0, soc1, soc2, gpu, tj. Zonas cv0-cv2 no legibles (motores CV apagados).
- [V] Almacenamiento: raíz en /dev/mmcblk0p1 (119 GB). [I] Es la microSD (el kit no tiene eMMC).
- [V] Escritorio gráfico activo (graphical.target, gdm3). Procesos de fondo: nautilus, gnome-shell, packagekitd, snapd.
- [V] Referencia informal (no es medida): reposo en 7W sin jetson_clocks y con escritorio, VDD_IN ≈ 3,3-3,4 W (2 muestras).

## 2. Modos nvpmodel reales (paso 1, [V] salvo indicación)

| ID | Nombre | Núcleos | CPU máx (kHz) | GPU máx (Hz) | TPC_PG_MASK | EMC máx (Hz) |
|---|---|---|---|---|---|---|
| 0 | 15W | 6 | 1497600 | 612000000 | 240 | 2133000000 |
| 1 | 25W (por defecto, PM_CONFIG DEFAULT=1) | 6 | 1344000 | 918000000 | 240 | 3199000000 |
| 2 | MAXN_SUPER | 6 | -1 (máx. hw 1728000) | -1 (máx. hw 1020000000) | 240 | -1 (máx. hw 3199000000) |
| 3 | 7W | 4 | 960000 | 408000000 | 252 | 2133000000 |

- [V] 7W: TPC_PG_MASK 252 -> "Active GPU TPCs: 2"; PyTorch ve 4 SM.
- [I] Máscara 240 -> 4 TPC. Verificar en paso 5.
- [V] Todos los modos: FBP_PG_MASK 2, CPU MIN_FREQ 729600, GPU MIN_FREQ 0.
- Observación: 25W tiene CPU MÁS BAJA que 15W (1344 vs 1497,6 MHz), pero GPU y EMC más altos.

## 3. Discrepancias con el informe de Saida

1. Valores de 25W: el informe dice CPU 1728 "free" y GPU 1020 "free"; la placa dice 1344 MHz y 918 MHz.
2. Modo por defecto: el informe sugiere MAXN_SUPER; la placa dice 25W (DEFAULT=1).
3. NANO_EMU: el informe se contradice (960 MHz en sección 1.2 frente a 1190400 kHz en device.sh).
4. device.sh: errores de sintaxis (`"--restore"]`, `nvpmodel-m`), parte de 25W, no usa jetson_clocks.
5. El informe no menciona que 7W apaga 2 de los 4 TPC.
6. Cifras de IPC del informe ("~3.5 vs ~5.0") sin fuente; no se usan.

## 4. Decisiones

- **D1 — NANO_EMU = opción B (2026-12-01).** NANO_EMU = modo 7W (ID 3) + jetson_clocks + límite EMC 665,6 MHz por sysfs. Resultado esperado: 4 núcleos a 960 MHz, GPU 2 TPC a 408 MHz, EMC 665,6 MHz.
  - Justificación: difiere de 7W en UNA sola variable (ancho de banda de memoria), así 7W vs NANO_EMU aísla el efecto de la memoria. Es la variable en la que la emulación se acerca más a la Nano.
  - [E] FP32 pico GPU (núcleos x frecuencia x 2): Nano 128x921 MHz ≈ 236 GFLOPS; NANO_EMU 512x408 MHz ≈ 418 GFLOPS (≈1,8x). Opción A (4 TPC) ≈ 836 GFLOPS; opción C (1 TPC) ≈ 209 GFLOPS.
  - [E] Ancho de banda: suponiendo escala lineal desde ~102 GB/s a 3199 MHz (especificación Orin Nano Super, citar fuente), 665,6 MHz ≈ 21 GB/s frente a 25,6 GB/s de la Jetson Nano.
  - Descartadas: A (4 TPC, CPU 1190 MHz: lejos de la Nano y cambia varias variables a la vez); C (1 TPC escribiendo tpc_pg_mask: no documentado, requeriría prueba de viabilidad; posible perfil extra futuro).
  - Cambia el contexto común: NANO_EMU deja de ser "4 núcleos, 1190 MHz, 408 MHz, 665,6 MHz sobre base completa".
  - Presentación en la memoria: "7W con ancho de banda de memoria limitado al nivel de la Jetson Nano", NO "emulación de la Jetson Nano".
- **D2 — Ventilador fijo a pwm1=255** en todos los perfiles. Revisada en paso 4c: además de parar nvfancontrol hay que DESACTIVAR la zona térmica tj-thermal (mode=disabled), porque el kernel mueve el ventilador desde esa zona. Seguridad: las otras 7 zonas (cpu, gpu, cv0-2, soc0-2) siguen activas con apagado crítico a 104,5 °C; el ventilador al máximo baja la temperatura. restore.sh reactiva la zona. jetson_clocks --fan no sirve (usa el mismo método que falló). Motivo: reproducibilidad y evitar throttling térmico en cargas largas. [I] Su consumo probablemente NO entra en VDD_IN (alimentado desde la placa portadora); se verificará en paso 6 (reposo con pwm 0 vs 255).
- **D3 — Congelar paquetes durante la campaña** (paso 2): temporizadores apt desactivados + apt-mark hold de paquetes NVIDIA/CUDA/cuDNN/TensorRT. Motivo: reproducibilidad y problema conocido de R36.4.7.
- **D4 — Criterio "desviación < 5 %"** se aplica a la variación entre las medias de las 3 repeticiones; la desviación intra-ventana (muestras de 100 ms) se registra como información. (Propuesto en paso 0, sin objeción.)
- **D5 — Orden en set_profile.sh (v2, paso 4c):** 0) jetson_clocks --restore del estado original para DESBLOQUEAR relojes y EMC; 1) nvpmodel -m; 2) ventilador (nvfancontrol parado, zona tj desactivada, pwm 255); 3) límite EMC (NANO_EMU); 4) jetson_clocks; 5) verificación. restore.sh v2: desbloquear -> nvpmodel -m original -> jetson_clocks --restore -> zona tj activada -> nvfancontrol. Versión anterior (paso 4, sustituida): nvpmodel -m <ID> -> ventilador fijo -> límite EMC por sysfs (solo NANO_EMU) -> jetson_clocks -> se reescribe el límite EMC -> verificación de valores efectivos (EMC real leído en debugfs). El límite se escribe ANTES de jetson_clocks [I] para que jetson_clocks lo tome como máximo, y DESPUÉS por si jetson_clocks lo cambiara; la verificación decide si funciona. Con la opción B no existe el problema de mínimo > máximo en CPU/GPU, porque los límites de CPU y GPU los pone nvpmodel y jetson_clocks solo sube el mínimo hasta ese máximo.
- **D7 — nvpmodel -m se aplica siempre**, aunque el modo ya sea el activo, para partir de un estado limpio (repone núcleos, límites, TPC y límite EMC). Evita, por ejemplo, que al pasar de NANO_EMU a 7W quede el EMC limitado.
- **D9 — Grupos de perfiles por TPC (paso 5):** cambiar entre 7W/NANO_EMU (2 TPC, máscara 252) y MAXN/25W/15W (máscara 240) exige reiniciar cuando la GPU ya tiene contexto creado ("Golden image context"). Procedimiento: sudo nvpmodel -m <ID> y responder YES (un 'sudo reboot' sin más no cambia el modo). Consecuencia para TODA la campaña: las mediciones se agrupan por TPC y el orden se aleatoriza solo dentro de cada grupo; el orden de los grupos se alterna entre repeticiones. [I] Dentro de cada grupo no hace falta reiniciar (7W<->NANO_EMU verificado; MAXN/25W/15W por verificar).
- **D10 — Diseño de la medida de reposo (paso 6):** plan_reposo.json con semilla 20261201. 6 bloques: 2TPC r1 (7W, NANO_EMU) | 4TPC r1 (MAXN, 15W, 25W) | 4TPC r2 (15W, 25W, MAXN) | 2TPC r2 (NANO_EMU, 7W) | 2TPC r3 (7W, NANO_EMU) | 4TPC r3 (MAXN, 25W, 15W). Orden de grupos alternado (A,B / B,A / A,B) y orden aleatorio dentro del grupo; en 2TPC solo hay 2 órdenes posibles, así que r3 repite uno de ellos. 4 reinicios en total. Cada medida: set_profile -> 60 s de estabilización -> tegrastats 70 s a 100 ms -> se descartan los 10 primeros s -> fila en resultados/reposo.csv -> se re-verifica el perfil al terminar (valido_fin). tegrastats informa también la frecuencia del EMC y de la GPU: se guarda como comprobación cruzada.
- **D11 — Sin escritorio gráfico durante el paso 6:** systemctl set-default multi-user.target (persistente entre los reinicios del plan); se deshace con set-default graphical.target. medir_reposo.sh se niega a medir con el escritorio activo salvo PERMITIR_ESCRITORIO=1 (queda registrado en el CSV).
- **D12 — Prueba del ventilador en VDD_IN (bloque 0):** en 7W, 4 fases de 40 s con pwm 255/0/255/0; resultados/prueba_ventilador.csv.
- **D13 — El reposo se mide en las MISMAS condiciones que las medidas de las fases siguientes** (jetson_clocks + ventilador fijo a 255). No es el reposo "real" de la placa, sino la línea base para restar en la energía neta.
- **D8 — Validación automática:** set_profile.sh termina con estado_perfil.py, que lee los valores efectivos y los compara con perfiles.json (CPU máx/mín/actual de cada núcleo online, GPU máx/mín/actual, EMC real, máscara y nº de TPC, ventilador). Guarda perfiles/estado_<PERFIL>.json y una copia con fecha en perfiles/historial_estados/. Si algo no coincide, sale con código 1 y lista los campos.
- **D6 — Estado original = 7W sin jetson_clocks** (así estaba la placa al empezar). restore.sh debe restaurar el modo nvpmodel además de los relojes (jetson_clocks --store no guarda el modo).

## 5. Pendientes de verificar

- [x] Máscara 240 -> 4 TPC en 15W, 25W y MAXN (paso 5).
- [x] ¿Cambiar entre 7W (252) y el resto (240) exige reiniciar? SÍ, de 7W a MAXN (paso 5). Ver D9.
- [x] ¿jetson_clocks sin opciones cambia el ventilador? NO (paso 4: pwm1 igual antes y después).
- [x] ¿Qué mecanismo cambia pwm1 con nvfancontrol parado? La zona térmica tj-thermal del kernel (paso 4b).
- [x] ¿Se mantiene pwm1=255 desactivando la zona tj-thermal? SÍ (paso 4c, 20 s).
- [x] ¿Con jetson_clocks el EMC sube al límite del modo? SÍ: 2133 MHz en 15W y 7W, 3199 MHz en 25W y MAXN (paso 5).
- [ ] Desviación real de scaling_cur_freq respecto a la frecuencia fijada (tolerancia supuesta 2 %; tegrastats mostró 958-959 MHz con 960 MHz fijados).
- [x] ¿El límite EMC se respeta con set_profile v2? SÍ (paso 5, NANO_EMU tras 7W con jetson_clocks).
- [x] ¿El consumo del ventilador entra en VDD_IN? NO (paso 6, bloque 0: +14,9 mW con el ventilador parado).
- [x] Medida sin escritorio: hecha desde consola de texto (multi-user.target).
- [x] restore.sh VÁLIDO al final del paso 6 y vuelta a graphical.target (confirmado por el usuario, 2026-12-01 16:47). Análisis del paso 7 regenerado en el PC y subido (confirmado por el usuario).

## 6. Registro de pasos

| Paso | Fecha | Resultado |
|---|---|---|
| 1 Inventario | 2026-12-01 13:58 | Completado. Ver secciones 1-3. |
| 2 Preparación | 2026-12-01 14:23 | Completado. [V] Estado original guardado en P1/perfiles/estado_original/: nvpmodel ID 3 (7W), cpus online 0-3, emc_cap 2133000000 Hz, tpc_pg_mask 252, nvfancontrol activo/habilitado, pwm1 49, 875 rpm. [V] SHA-256 de nvpmodel_p3767_0003_super.conf = 3a9348cbf66c7d9fc6e26b2bc7d322c113cc48ad839cdd3868df621e86628560. [V] 108 paquetes en hold; apt-daily.timer y apt-daily-upgrade.timer desactivados. [V] jetson_clocks ofrece --fan aparte; [I] sin opciones no toca el ventilador (verificar en paso 4). |
| 3 perfiles.json | 2026-12-01 | Completado. Valores esperados de los 5 perfiles definidos a partir de nvpmodel.conf (paso 1) y D1; JSON validado en la Jetson. Incidencia: los ficheros se subieron primero a una carpeta con minúscula (metodologia_oficial) y se movieron con git mv a Metodologia_Oficial. |
| 4 set_profile / restore | 2026-12-01 14:53 | Prueba 7W -> NANO_EMU -> restore. [V] 7W: CPU (4 núcleos, mín=máx=actual=960000 kHz), GPU (mín=máx=actual=408 MHz), EMC real 2133 MHz, TPC 2 (máscara 252): todo correcto. [V] jetson_clocks NO toca el ventilador (pwm1=255 justo antes y justo después). [V] FALLO 1: 5 s después pwm1=88 (≈1790 rpm) con nvfancontrol parado: otro mecanismo controla el ventilador [I: control térmico del kernel]. [V] FALLO 2 (NANO_EMU): el límite EMC escrito (665600000) se lee como 2133000000 a los 5 s y la frecuencia real del EMC es 2133 MHz: el método sysfs del informe de Saida no funciona tal cual. [V] restore.sh: VÁLIDO (36 comprobaciones; nvfancontrol activo, pwm1=43, 759 rpm). Temperaturas en reposo 7W con jetson_clocks: 41-44 °C. |
| 4b Diagnóstico | 2026-12-01 15:13 | [V] VENTILADOR: la zona térmica del kernel tj-thermal (policy user_space, trips activos 35/74/95 °C, crítico 104,5 °C) está enlazada al cooling device pwm-fan (max_state 3; niveles pwm 88/187/255). Con nvfancontrol parado y pwm1=255, el kernel baja el estado 3->2->1 en ~2,5 s (pwm 255->187->88; 4753->1779 rpm) porque tj≈43 °C > 35 °C. [V] jetson_clocks --fan usa el mismo método (para nvfancontrol y escribe 255 en pwm1) -> [I] tampoco se mantendría. [V] EMC: jetson_clocks (do_emc) lee el límite /sys/kernel/nvpmodel_clk_cap/emc, pone mrq_rate_locked=1 y escribe ese valor en debugfs clk/emc/rate; no escribe el límite. [V] Sin jetson_clocks, el límite 665600000 escrito se mantiene 4 s (rate ya estaba en 665,6 MHz por reposo). [V] dmesg: errores de nvidia-modeset ("Failed to allocate ... Iso", "failed to set bandwidth") -> [I] el driver de pantalla pide ancho de banda de memoria garantizado. Causa de que el límite vuelva a 2133 MHz en set_profile: sin determinar. |
| 4c Diagnóstico dirigido | 2026-12-01 15:19 | [V] Código de jetson_clocks: do_emc pone mrq_rate_locked=1 y bwmgr_halt=1 y escribe el límite (nvpmodel_clk_cap/emc) en el reloj; do_fan --fan pone la zona tj en user_space y pwm=255 (la zona ya estaba en user_space y aun así el kernel baja el ventilador). [V] Partiendo desbloqueado (locked=0), la secuencia de set_profile deja cap=665,6 MHz y rate=665,6 MHz bloqueado durante 10 s. [V] restore a mitad del diagnóstico: con el EMC bloqueado a 665,6 MHz, nvpmodel -m 3 NO repuso el límite (quedó 665,6 en vez de 2133) -> NO VÁLIDO; el restore final (partiendo desbloqueado) fue VÁLIDO. [I] Explicación coherente con las 5 observaciones (paso 4, restore del paso 4, 4b, 4c-A, 4c-restore): con mrq_rate_locked=1 se ignoran las escrituras del límite del EMC, incluidas las de nvpmodel. [V] Ventilador: con tj-thermal mode=disabled y pwm1=255, se mantiene 20 s (cur_state=3, 5056->5524 rpm, tj 44->41 °C); al reactivar la zona vuelve a 88 en 3 s. [V] validacion_p5 no se generó en esta sesión (probablemente el script no llegó a la Jetson). |
| 4d Corrección | 2026-12-01 | set_profile.sh v2 y restore.sh v2 (ver D2 y D5 revisadas); perfiles.json v2 (zona_tj_mode); estado_perfil.py comprueba la zona tj-thermal. Validado en el paso 5 (7W y NANO_EMU). Instrucciones de reinicio corregidas tras el paso 5 (D9). |
| 5 Validación (1ª parte) | 2026-12-01 15:26 | [V] 7W VÁLIDO (24/24; pwm 255, 5245 rpm, tj 44 °C). [V] NANO_EMU VÁLIDO (25/25): EMC real 665600000 Hz, límite 665600000 Hz -> set_profile v2 corrige el fallo del paso 4 (confirma la inferencia del 4c en un caso más: venía de 7W con jetson_clocks activo). [V] MAXN desde 7W: "NVPM WARN: Golden image context is already created / Reboot required for changing to this power mode: 2"; al responder "no": "no request for power mode" (el modo NO cambia). |
| 5 Validación (2ª parte) | 2026-12-01 15:32 | Tras sudo nvpmodel -m 2 (YES, reinicio): [V] MAXN VÁLIDO (29/29: 6 núcleos 1728000 kHz, GPU 1020 MHz, EMC 3199 MHz, máscara 240 = 4 TPC; tj 46,4 °C). [V] 25W VÁLIDO (CPU 1344000, GPU 918 MHz, EMC 3199 MHz, 4 TPC). [V] 15W VÁLIDO (CPU 1497600, GPU 612 MHz, EMC 2133 MHz, 4 TPC). [V] MAXN->25W->15W sin reinicio. [V] restore desde 15W pide reinicio (mismo aviso Golden image); tras sudo nvpmodel -m 3 (YES) restore.sh VÁLIDO (nvfancontrol pwm1=51, 933 rpm, tj 44,9 °C). PASO 5 COMPLETADO: los 5 perfiles se aplican y verifican; criterio de aceptación 1 cumplido. |
| 6 Reposo | 2026-12-01 15:46-16:37 | Completado sin escritorio (multi-user.target). [V] Bloques 0-6 con rc=0 (reposo_bloques.log). [V] 15 medidas con valido_inicio=valido_fin=1; carga 1 min ≤ 0,25; 541-558 muestras por medida (≈9,2 muestras/s efectivas frente a 10 nominales [I] por la sobrecarga de tegrastats). [V] EMC y GPU informados por tegrastats coinciden con cada perfil. [V] Prueba del ventilador (7W): pwm 255 = 5670,8 mW, pwm 0 = 5685,6 mW (diferencia +14,9 mW con el ventilador PARADO, de signo contrario al esperado si se midiera) -> el consumo del ventilador NO entra en VDD_IN; la pequeña subida coincide con la subida de tj (39,6 -> 42,2 °C). RAM usada sin escritorio ≈ 470-490 MB. |
| 7 Revisión | 2026-12-01 16:40 | Completado con analisis/analizar_reposo.py (todo calculado desde los CSV). [V] VDD_IN en reposo (media ± desv. entre 3 rep.): MAXN 7453,9 ± 22,5; 25W 7171,3 ± 0,5; 15W 6129,2 ± 0,3; 7W 5649,9 ± 1,8; NANO_EMU 5098,7 ± 25,1 mW. C1 CUMPLE; C2 CUMPLE (CV máx 0,49 %); C3 CUMPLE. [V] 7W − NANO_EMU = 551 mW con VDD_CPU_GPU_CV idéntico (+0,5 mW): la diferencia está solo en SOC (+360) y en el resto (+191) -> el perfil NANO_EMU aísla la memoria como se diseñó (D1). [V] 15W − 7W = 479 mW, todo en CPU_GPU_CV (SOC igual: mismo EMC). [V] 25W − 15W = 1042 mW (SOC +561 por EMC 3199 vs 2133; CPU_GPU_CV +401). [V] MAXN − 25W = 283 mW, todo en CPU_GPU_CV. |

Nota de estructura: <repo>/Metodologia_Oficial/P1/{perfiles, resultados, analisis}. No existe tfg_jetson/ (la convención de carpetas del contexto común queda sustituida por esta). Los scripts calculan sus rutas relativas a P1.

## 7. Notas para fases siguientes (no afectan a EXP-P1)

- Medir las fases siguientes en las mismas condiciones que el reposo (jetson_clocks, ventilador fijo con zona tj desactivada, SIN escritorio): la línea base de reposo solo es restable si las condiciones coinciden. Además el escritorio ocupa ≈1,1 GB de RAM (1614 MB con escritorio en paso 1 frente a ≈475 MB sin él), lo que afectaría a las medidas de memoria.
- VDD_IN mide el módulo, no el kit completo: no incluye el ventilador ni la placa portadora.

- La construcción del engine TensorRT y la calibración INT8 no encajan en fase=train ni fase=infer: proponer registrarlas como etapas propias (p. ej. "build_engine", "calibracion_int8") y decidirlo en la fase correspondiente.
- TensorRT elige los kernels según el hardware disponible al construir el engine (TPC activos, relojes). Un engine construido en MAXN (4 TPC) puede no ser óptimo en 7W/NANO_EMU (2 TPC). Decidir y justificar: un engine por perfil o uno único.
- zram: en los experimentos con límite de memoria (cgroups) poner el swap del cgroup a 0 (MemorySwapMax=0) para que el límite no se convierta en swap comprimido.
- Almacenamiento en microSD: precargar los datos en RAM para que la E/S no contamine las medidas de entrenamiento.

## 8. Cierre

EXP-P1 cerrado el 2026-12-01 16:47: pasos 1-7 completados, criterios C1-C3 cumplidos, placa restaurada al estado original con escritorio. Informe final generado con analisis/generar_informe_p1.py -> analisis/EXP-P1_informe.md (2026-12-01).
