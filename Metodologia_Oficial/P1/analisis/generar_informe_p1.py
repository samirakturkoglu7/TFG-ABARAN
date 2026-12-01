#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P1 · Genera el informe final (analisis/EXP-P1_informe.md).

Todos los números de resultados salen de:
  resultados/reposo_resumen.csv     (lo genera analizar_reposo.py)
  resultados/reposo.csv
  resultados/prueba_ventilador.csv
  perfiles/perfiles.json
Los datos de entorno y las incidencias proceden de las salidas registradas en la bitácora
(analisis/EXP-P1_bitacora.md). Ejecutar antes: python3 analisis/analizar_reposo.py

Uso: python3 analisis/generar_informe_p1.py [--raiz CARPETA_P1]
"""
import argparse
import csv
import json
import statistics
from pathlib import Path


def leer(ruta):
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def n(x, d=1):
    """Número con coma decimal (formato español)."""
    return f"{float(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    ap = argparse.ArgumentParser(description="Genera el informe de EXP-P1")
    ap.add_argument("--raiz", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args()
    raiz = Path(a.raiz)

    res = {r["perfil"]: r for r in leer(raiz / "resultados" / "reposo_resumen.csv")}
    medidas = leer(raiz / "resultados" / "reposo.csv")
    vent = leer(raiz / "resultados" / "prueba_ventilador.csv")
    perf = json.load(open(raiz / "perfiles" / "perfiles.json"))
    ORDEN = ["MAXN", "25W", "15W", "7W", "NANO_EMU"]
    R = lambda p, c: float(res[p][c])

    # Derivados (todos desde los CSV)
    cv_max = max(R(p, "VDD_IN_cv_entre_rep_pct") for p in ORDEN)
    v255 = statistics.mean(float(r["vdd_in_media_mw"]) for r in vent if r["pwm1"] == "255")
    v0 = statistics.mean(float(r["vdd_in_media_mw"]) for r in vent if r["pwm1"] == "0")
    tj_vent = [float(r["temp_tj_media_c"]) for r in vent]
    d = lambda x, y, c="VDD_IN_media_mw": R(x, c) - R(y, c)
    n_med = len(medidas)
    n_validas = sum(1 for r in medidas if r["valido_inicio"] == "1" and r["valido_fin"] == "1")
    muestras = [int(r["n_muestras"]) for r in medidas]
    carga_max = max(float(r["carga_1min"]) for r in medidas)
    tmax = max(float(r["temp_max_c"]) for r in medidas)
    ram = [float(r["ram_usada_media_mb"]) for r in medidas]
    seq = [R(p, "VDD_IN_media_mw") for p in ["MAXN", "25W", "15W", "7W"]]
    c3 = all(x >= y for x, y in zip(seq, seq[1:]))
    orden5 = [R(p, "VDD_IN_media_mw") for p in ORDEN]
    dif_min = min(abs(x - y) for x, y in zip(orden5, orden5[1:]))
    sd_max = max(R(p, "VDD_IN_std_mw") for p in ORDEN)

    # ---------- Tablas ----------
    t_perfiles = ["| Perfil | Aplicación | Núcleos online | CPU (MHz) | GPU (MHz) | TPC activos | EMC (MHz) |",
                  "|---|---|---|---|---|---|---|"]
    for p in ORDEN:
        v = perf["perfiles"][p]
        apl = f"nvpmodel -m {v['nvpmodel_id']} ({v['nvpmodel_nombre']}) + jetson_clocks"
        if v["limites_sysfs"]:
            apl += " + límite EMC por sysfs"
        t_perfiles.append(f"| {p} | {apl} | {v['cpus_online']} | {n(v['cpu_khz'] / 1000)} | "
                          f"{v['gpu_hz'] // 10**6} | {v['tpc_activos']} | {n(v['emc_hz'] / 1e6)} |")

    t_reposo = ["| Perfil | VDD_IN (mW) | VDD_CPU_GPU_CV (mW) | VDD_SOC (mW) | Resto (mW) | CV entre rep. (%) |",
                "|---|---|---|---|---|---|"]
    for p in ORDEN:
        t_reposo.append(f"| {p} | {n(R(p,'VDD_IN_media_mw'))} ± {n(R(p,'VDD_IN_std_mw'))} | "
                        f"{n(R(p,'VDD_CPU_GPU_CV_media_mw'))} ± {n(R(p,'VDD_CPU_GPU_CV_std_mw'))} | "
                        f"{n(R(p,'VDD_SOC_media_mw'))} ± {n(R(p,'VDD_SOC_std_mw'))} | {n(R(p,'resto_mw'))} | "
                        f"{n(R(p,'VDD_IN_cv_entre_rep_pct'), 2)} |")

    t_cond = ["| Perfil | Tj media (°C) | Tj máx. (°C) | RAM usada (MB) | EMC según tegrastats (MHz) | GPU según tegrastats (MHz) | Muestras mín. | Medidas válidas |",
              "|---|---|---|---|---|---|---|---|"]
    for p in ORDEN:
        r = res[p]
        t_cond.append(f"| {p} | {n(r['tj_media_c'])} | {n(r['tj_max_c'])} | {r['ram_media_mb']} | {r['emc_mhz']} | "
                      f"{r['gpu_mhz']} | {r['n_muestras_min']} | {r['validas']}/{r['n_repeticiones']} |")

    t_rep = ["| Perfil | Rep. 1 | Rep. 2 | Rep. 3 |", "|---|---|---|---|"]
    for p in ORDEN:
        vals = {r["repeticion"]: r["vdd_in_media_mw"] for r in medidas if r["perfil"] == p}
        t_rep.append(f"| {p} | " + " | ".join(n(vals[k]) for k in ("1", "2", "3")) + " |")

    t_vent = ["| Fase | pwm1 | VDD_IN (mW) | Tj media (°C) |", "|---|---|---|---|"]
    for r in vent:
        t_vent.append(f"| {r['repeticion']} | {r['pwm1']} | {n(r['vdd_in_media_mw'])} ± {n(r['vdd_in_std_mw'])} | {n(r['temp_tj_media_c'])} |")

    t_dif = ["| Paso entre perfiles | Δ VDD_IN (mW) | Δ VDD_CPU_GPU_CV (mW) | Δ VDD_SOC (mW) | Δ Resto (mW) | Qué cambia en la configuración |",
             "|---|---|---|---|---|---|"]
    cambios = {("MAXN", "25W"): "CPU 1728→1344 MHz, GPU 1020→918 MHz; EMC igual",
               ("25W", "15W"): "CPU 1344→1497,6 MHz, GPU 918→612 MHz, EMC 3199→2133 MHz",
               ("15W", "7W"): "6→4 núcleos, CPU 1497,6→960 MHz, 4→2 TPC, GPU 612→408 MHz; EMC igual",
               ("7W", "NANO_EMU"): "solo EMC 2133→665,6 MHz"}
    for (x, y), txt in cambios.items():
        t_dif.append(f"| {x} → {y} | {n(-d(x, y))} | {n(-d(x, y, 'VDD_CPU_GPU_CV_media_mw'))} | "
                     f"{n(-d(x, y, 'VDD_SOC_media_mw'))} | {n(-d(x, y, 'resto_mw'))} | {txt} |")

    T = lambda t: "\n".join(t)
    cumple = lambda b: "CUMPLE" if b else "NO CUMPLE"

    texto = f"""# Experimento 1 (EXP-P1): Caracterización y validación de perfiles de potencia y consumo en reposo de la Jetson Orin Nano

**TFG:** Optimización de Modelos de Inteligencia Artificial en NVIDIA Jetson Orin Nano
**Identificador:** EXP-P1 · **Fecha de ejecución:** 1 de diciembre de 2026
**Fuentes de datos:** `resultados/reposo.csv`, `resultados/reposo_resumen.csv`, `resultados/prueba_ventilador.csv`, `perfiles/perfiles.json`, `perfiles/estado_*.json`, `resultados/inventario/`, `resultados/diagnostico/`, `resultados/validacion/` y `analisis/EXP-P1_bitacora.md`.
Este informe lo genera `analisis/generar_informe_p1.py`. Los números de resultados no se han escrito a mano.

Convención: **[V]** dato verificado en la placa · **[E]** estimación · **[I]** inferencia.

---

## 1. Título e identificador

Experimento 1: Caracterización y validación de perfiles de potencia y consumo en reposo de la Jetson Orin Nano (**EXP-P1**).

## 2. Objetivo y papel dentro del TFG

El TFG estudia cómo cambian la latencia, la energía, la memoria y la calidad de un modelo de denoising, y de sus versiones optimizadas (Knowledge Distillation, TensorRT FP16/INT8), cuando la Jetson trabaja con perfiles de hardware más bajos. Se mide tanto el entrenamiento como la inferencia.

EXP-P1 construye la base de esa comparación y tiene dos objetivos:

1. **Definir, aplicar y verificar 5 perfiles de potencia**: MAXN, 25W, 15W, 7W y NANO_EMU. Verificar significa comprobar que la placa está realmente en la configuración que dice el perfil, leyendo los valores efectivos y no los solicitados. Sin esa garantía, ninguna comparación entre perfiles es defendible.
2. **Medir la potencia en reposo de cada perfil.** Es la línea base que se restará en las fases siguientes para calcular la **energía neta** de cada inferencia y de cada entrenamiento.

## 3. Entorno exacto

| Elemento | Valor |
|---|---|
| Placa | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super [V] |
| Configuración nvpmodel | `/etc/nvpmodel/nvpmodel_p3767_0003_super.conf` (SHA-256 `3a9348cb…86628560`, sin modificar) [V] |
| CPU | 6 × Arm Cortex-A78AE, dos grupos de frecuencia (cpu0-3 y cpu4-5), 115,2–1728 MHz [V] |
| GPU | Ampere (ga10b), compute capability 8.7, 4 TPC / 8 SM / 1024 núcleos CUDA; 306–1020 MHz en pasos de 102 MHz [V] |
| Memoria | 8 GB LPDDR5 compartida CPU/GPU (7619 MB visibles); EMC a 204 / 665,6 / 2133 / 3199 MHz [V] |
| Sensor de potencia | INA3221: VDD_IN, VDD_CPU_GPU_CV, VDD_SOC [V] |
| Almacenamiento | microSD de 119 GB (`mmcblk0`) [V/I] |
| Sistema | Ubuntu 22.04.5 LTS, kernel 5.15.148-tegra, Jetson Linux (L4T) R36.4.7, rama JetPack 6.2.1 [V] |
| Pila de IA | CUDA 12.6 (nvcc V12.6.68), cuDNN 9.3.0.75, TensorRT 10.3.0.30, PyTorch 2.5.0a0+872d972e41.nv24.08, Python 3.10.12, NumPy 1.26.4 [V] |
| Otros | cgroups v2 (systemd 249), Docker 29.9.3, swap zram 4 × 952,5 MB [V] |
| Congelación | 108 paquetes NVIDIA/CUDA/cuDNN/TensorRT en *hold*; actualizaciones automáticas desactivadas; `pip freeze` guardado [V] |

L4T R36.4.7 es una actualización de seguridad sobre R36.4.4. NVIDIA documenta para esta versión un fallo conocido ("unable to allocate CUDA0 buffer") que aparece tras actualizar paquetes de Ubuntu. Es una razón más para congelar los paquetes durante toda la campaña.

## 4. Metodología

### 4.1 Definición de los perfiles

Los valores de MAXN, 25W, 15W y 7W se tomaron del `nvpmodel.conf` real de la placa, no del informe previo de referencia, que contenía errores (apartado 4.5).

{T(t_perfiles)}

**NANO_EMU (decisión D1).** Es el modo 7W con una sola diferencia: el controlador de memoria (EMC) limitado a 665,6 MHz por sysfs. Se descartaron dos alternativas:

- **Opción A, la del informe previo:** 4 TPC y CPU a 1190 MHz. Su GPU queda unas 3,5 veces por encima de la Jetson Nano en FP32 [E], y cambia varias variables a la vez respecto a 7W.
- **Opción C:** apagar más TPC escribiendo `tpc_pg_mask` a mano. Es un procedimiento no documentado por NVIDIA.

Ventaja de la opción elegida: **7W y NANO_EMU se diferencian en una sola variable, el ancho de banda de memoria**, que es justo donde la emulación más se parece a la Nano. Suponiendo escala lineal desde unos 102 GB/s a 3199 MHz, 665,6 MHz equivale a unos 21 GB/s [E], frente a los 25,6 GB/s de la Jetson Nano.

NANO_EMU debe presentarse como **"7W con ancho de banda de memoria limitado al nivel de la Jetson Nano"**, no como una emulación de la Nano.

### 4.2 Aplicación y verificación (`set_profile.sh`, versión 2)

Cada perfil se aplica siempre en el mismo orden:

0. `jetson_clocks --restore` con el estado original, para **desbloquear** los relojes y el EMC (ver I1).
1. `nvpmodel -m <ID>`. Se aplica siempre, aunque el modo ya esté activo, para partir de un estado limpio.
2. Ventilador fijo: se para `nvfancontrol`, se desactiva la zona térmica `tj-thermal` y se fija `pwm1 = {perf['comun']['ventilador']['pwm1']}` (ver I2).
3. Límite del EMC por sysfs, solo en NANO_EMU.
4. `jetson_clocks`: fija CPU, GPU y EMC en el máximo del modo, con mínimo igual a máximo.
5. Verificación con `estado_perfil.py`. Lee unos 25 valores **efectivos** y los compara con `perfiles.json`:
   - núcleos online;
   - mínimo, máximo y actual de cada núcleo (tolerancia de ±{n(perf['comun']['tolerancias']['cpu_cur_pct'])} % en el actual);
   - mínimo, máximo y actual de la GPU;
   - frecuencia **real** del EMC, leída en debugfs;
   - máscara y número de TPC;
   - estado del ventilador.

   Se guarda `estado_<PERFIL>.json` con fecha. Si algo no coincide, el script termina con error.

`restore.sh` desbloquea, repone el modo original (7W), los relojes guardados en el paso 2, la zona `tj-thermal` y `nvfancontrol`, y después verifica más de 35 valores contra el estado original.

**Decisiones justificadas:**

- **Por qué `jetson_clocks`.** Elimina la variabilidad del gobernador DVFS. Así el tiempo y la energía dependen del perfil y del modelo, no de cuándo decide el sistema subir la frecuencia.
- **Por qué sysfs y no editar `nvpmodel.conf`.** Es reversible al instante, no toca ningún fichero del sistema (el SHA-256 de `nvpmodel.conf` lo demuestra) y se verifica en cada aplicación.
- **Por qué ventilador fijo.** Elimina la temperatura como variable: la temperatura cambia la corriente de fuga del chip y, por tanto, el consumo. También evita el *throttling* térmico en cargas largas.

### 4.3 Incidencias detectadas por la verificación y su resolución

La verificación automática detectó tres problemas que habrían invalidado las medidas sin que nadie lo notara:

- **I1. El límite del EMC no se aplicaba** (paso 4). Escribir 665,6 MHz en `/sys/kernel/nvpmodel_clk_cap/emc`, como hacía el método del informe previo, dejaba la memoria a 2133 MHz.
  - El diagnóstico leyó el propio código de `jetson_clocks`: este bloquea la frecuencia del EMC (`mrq_rate_locked=1`).
  - Con 5 observaciones se llegó a una explicación coherente: **con la frecuencia bloqueada se ignoran las escrituras del límite, incluidas las de nvpmodel** [I].
  - Solución: desbloquear antes de aplicar el modo. Resultado: NANO_EMU válido, con el EMC real a 665,6 MHz [V].
- **I2. El ventilador no se mantenía fijo.** Con `nvfancontrol` parado, el kernel bajaba `pwm1` de 255 a 88 en unos 2,5 s.
  - Causa [V]: la zona térmica `tj-thermal` está enlazada al ventilador (niveles 88/187/255, umbral activo a 35 °C).
  - `jetson_clocks --fan` usa el mismo método y tampoco lo resolvería.
  - Solución: desactivar esa zona durante las medidas. Con eso el ventilador se mantuvo a 255 [V]. Las otras 7 zonas conservan el apagado crítico a 104,5 °C.
- **I3. Cambiar de grupo de TPC exige reiniciar** [V]. Pasar de 7W/NANO_EMU (2 TPC, máscara 252) a MAXN/25W/15W (4 TPC, máscara 240), y al revés, muestra el aviso "Golden image context is already created · Reboot required". Si se responde "no", el modo no cambia.
  - Procedimiento correcto: `sudo nvpmodel -m <ID>` respondiendo YES.
  - Dentro de cada grupo no hace falta reiniciar [V].
  - Consecuencia para toda la campaña (D9): **las medidas se agrupan por número de TPC.**

### 4.4 Medida del consumo en reposo

- **Por qué se mide el reposo.** Es la línea base para la energía neta: E_neta = (P_media − P_reposo) × t. Se mide **en las mismas condiciones** que las fases posteriores (D13): `jetson_clocks`, ventilador fijo y sin escritorio. Por eso no es el reposo "natural" de la placa, sino el que se puede restar después.
- **Condiciones:**
  - escritorio gráfico desactivado (`multi-user.target`): sin él, la RAM usada baja a unos {n(min(ram), 0)}–{n(max(ram), 0)} MB;
  - nada más en ejecución: carga máxima a 1 minuto de {n(carga_max, 2)};
  - mismo almacenamiento y mismo ventilador en todas las medidas.
- **Procedimiento por medida:**
  1. `set_profile.sh`;
  2. 60 s de estabilización;
  3. 70 s de `tegrastats` cada 100 ms;
  4. se descartan los 10 primeros segundos, que son el transitorio tras aplicar el perfil;
  5. se calculan media y desviación de VDD_IN, VDD_CPU_GPU_CV y VDD_SOC, temperaturas y RAM;
  6. **se vuelve a verificar el perfil al terminar** (`valido_fin`).
- **Repeticiones y orden:** 3 repeticiones por perfil, para estimar la estabilidad de la medida. El plan usa la semilla 20261201 y tiene 6 bloques agrupados por TPC. El orden de los grupos se alterna (A-B, B-A, A-B) y dentro de cada grupo es aleatorio. Así el orden no se confunde con el efecto del perfil, con solo 4 reinicios.
- **Prueba de control (bloque 0):** en 7W se midieron 4 fases de 40 s con el ventilador a 255 y a 0, para saber si su consumo entra en VDD_IN.
- **Análisis:** `analizar_reposo.py` calcula todo desde los CSV. El criterio de estabilidad se aplica al coeficiente de variación (CV) de VDD_IN **entre las medias de las 3 repeticiones** (D4). La desviación dentro de cada ventana se registra como información.

### 4.5 Discrepancias con el informe de referencia (throttling de una compañera)

| Aspecto | Informe de referencia | Placa real |
|---|---|---|
| CPU y GPU en 25W | 1728 MHz y 1020 MHz "free" | 1344 MHz y 918 MHz |
| Modo por defecto | MAXN_SUPER | 25W |
| Frecuencia de CPU en NANO_EMU | Incoherente: 960 MHz en un apartado, 1190,4 MHz en el script | — |
| Scripts `device.sh` | Con errores de sintaxis | — |
| TPC en 7W | No menciona que apaga 2 de 4 | 2 TPC [V] |
| Método de limitación del EMC | Se da como válido, sin verificar la frecuencia real | No funciona tal cual (I1) |

## 5. Resultados

### 5.1 Validación de perfiles (pasos 4-5)

Los 5 perfiles se aplicaron y todas las comprobaciones salieron correctas [V]: 7W 24/24, NANO_EMU 25/25, MAXN, 25W y 15W 29/29. Los valores efectivos coinciden exactamente con la tabla del apartado 4.1. En la CPU coincide también la frecuencia actual, sin necesidad de usar la tolerancia. `restore.sh` devolvió la placa al estado original (VÁLIDO).

Además, durante las {n_med} medidas de reposo:
- el perfil fue válido al empezar y al terminar en **{n_validas}/{n_med}** medidas;
- las frecuencias de EMC y GPU que informa `tegrastats` coinciden con cada perfil (Tabla 3).

### 5.2 Potencia en reposo

**Tabla 1.** Potencia en reposo por perfil: media ± desviación típica entre 3 repeticiones, en mW. Resto = VDD_IN − VDD_CPU_GPU_CV − VDD_SOC.

{T(t_reposo)}

**Tabla 2.** VDD_IN medio de cada repetición (mW).

{T(t_rep)}

**Tabla 3.** Condiciones durante la medida.

{T(t_cond)}

![Potencia en reposo por perfil](EXP-P1_reposo.png)

*Figura 1. Potencia en reposo (VDD_IN) por perfil, descompuesta en raíles; media de 3 repeticiones, con barra de error de ± 1 desviación típica. Fichero: `analisis/EXP-P1_reposo.png`.*

### 5.3 Prueba del ventilador en VDD_IN

**Tabla 4.** Perfil 7W, fases de 40 s en orden 255, 0, 255, 0.

{T(t_vent)}

- Media con pwm 255: **{n(v255)} mW**.
- Media con pwm 0: **{n(v0)} mW**.
- Diferencia (0 − 255): **{'+' if v0 - v255 >= 0 else ''}{n(v0 - v255)} mW**.

### 5.4 Criterios de aceptación

| Criterio | Resultado |
|---|---|
| C1 · Los 5 perfiles se aplican sin error y los valores efectivos coinciden con los esperados | **{cumple(n_validas == n_med)}** |
| C2 · La variación de la potencia en reposo es < 5 % de la media (CV entre repeticiones) | **{cumple(cv_max < 5)}** (máximo {n(cv_max, 2)} %) |
| C3 · Orden MAXN ≥ 25W ≥ 15W ≥ 7W en reposo | **{cumple(c3)}** ({' ≥ '.join(n(v) for v in seq)} mW) |

## 6. Interpretación

**Tabla 5.** Cambios de potencia en reposo entre perfiles consecutivos.

{T(t_dif)}

1. **Los perfiles son reproducibles.** La mayor variación entre repeticiones es del {n(cv_max, 2)} %, unas {n(5 / cv_max, 0)} veces por debajo del umbral del 5 %. La menor diferencia entre perfiles consecutivos ({n(dif_min)} mW) es unas {n(dif_min / sd_max, 0)} veces la mayor desviación entre repeticiones ({n(sd_max)} mW): las diferencias entre perfiles no se explican por el ruido de la medida.
2. **NANO_EMU aísla la memoria, tal como se diseñó.** Respecto a 7W, VDD_IN baja {n(d('7W','NANO_EMU'))} mW, pero VDD_CPU_GPU_CV no cambia (Δ = {n(d('7W','NANO_EMU','VDD_CPU_GPU_CV_media_mw'))} mW). Toda la diferencia está en VDD_SOC ({n(d('7W','NANO_EMU','VDD_SOC_media_mw'))} mW) y en el resto ({n(d('7W','NANO_EMU','resto_mw'))} mW). Esto respalda con datos la decisión D1: en las fases siguientes, comparar 7W con NANO_EMU mide el efecto del ancho de banda de memoria y nada más.
3. **Cada raíl responde a lo que cambia.**
   - De 7W a 15W suben los núcleos, la frecuencia y los TPC. Todo el aumento ({n(-d('15W','7W') * -1)} mW) cae en VDD_CPU_GPU_CV, y VDD_SOC no cambia porque los dos modos tienen el EMC a 2133 MHz.
   - De 25W a MAXN solo cambian CPU y GPU, y el aumento ({n(d('MAXN','25W'))} mW) vuelve a estar en VDD_CPU_GPU_CV.
4. **La memoria pesa mucho en reposo.** El salto mayor (15W → 25W, +{n(d('25W','15W'))} mW) se debe sobre todo a subir el EMC de 2133 a 3199 MHz: VDD_SOC sube {n(d('25W','15W','VDD_SOC_media_mw'))} mW. Esto ocurre **aunque 25W tenga la CPU más lenta que 15W** (1344 frente a 1497,6 MHz). Un perfil con más vatios nominales no es más rápido en todo.
5. **La línea base varía de unos 5 a unos 7,5 W** entre perfiles ({n(R('NANO_EMU','VDD_IN_media_mw') / 1000, 2)}–{n(R('MAXN','VDD_IN_media_mw') / 1000, 2)} W). En modelos pequeños, la potencia en reposo puede ser una fracción grande del total, así que la energía neta y la bruta pueden llevar a conclusiones distintas. Por eso hay que informar de las dos.
6. **El ventilador no entra en VDD_IN.** Con el ventilador parado el consumo subió ligeramente ({'+' if v0 - v255 >= 0 else ''}{n(v0 - v255)} mW), justo lo contrario de lo esperable si se midiera. Esa subida coincide con el aumento de Tj ({n(min(tj_vent))}–{n(max(tj_vent))} °C) [I: más temperatura implica más corriente de fuga]. Por tanto, VDD_IN mide el módulo, no el kit completo.
7. **Térmicamente, el reposo es holgado:** la temperatura máxima registrada fue {n(tmax)} °C. Con la zona `tj-thermal` desactivada, en las fases con carga habrá que vigilar `temp_max_c`.

**Implicaciones para las fases siguientes:**
- Usar `set_profile.sh` antes de cada medida y registrar el `estado_<PERFIL>.json`.
- Medir **en las mismas condiciones que el reposo** (jetson_clocks, ventilador fijo, sin escritorio). Si no, restar el reposo no es válido.
- Tomar `p_reposo_w` de `reposo_resumen.csv`.
- Agrupar las medidas por TPC (D9).
- Decidir si se construye un engine de TensorRT por perfil, porque los kernels que elige TensorRT dependen del hardware disponible al construirlo.

## 7. Limitaciones y amenazas a la validez

- **NANO_EMU no emula la arquitectura de la Jetson Nano.** La CPU sigue siendo Cortex-A78AE (no A57), la GPU Ampere CC 8.7 con 16 Tensor Cores (no Maxwell CC 5.3 sin Tensor Cores), la memoria LPDDR5 (no LPDDR4) y la RAM no se limita a 4 GB. En FP32 pico, la GPU de NANO_EMU es unas 1,8 veces la de la Nano [E]. Las conclusiones sobre NANO_EMU hablan de *menos recursos*, no de *la Nano*.
- **Las cifras de capacidad son estimaciones:** el ancho de banda (~21 GB/s) y los GFLOPS de la apartado 4.1 [E].
- **Alcance del sensor.** VDD_IN mide el módulo: no incluye el ventilador ni la placa portadora [V]. No hay medidor externo para contrastar la precisión del INA3221. `tegrastats` entrega unas {n(statistics.mean(muestras) / 60, 1)} muestras/s efectivas, frente a 10 nominales. Algunas ventanas tienen desviación 0, lo que sugiere cuantización o promediado interno del sensor [I]: por eso la estabilidad se juzga entre repeticiones.
- **El reposo es "con jetson_clocks"**, más alto que el reposo natural de la placa. Es correcto como línea base para restar, pero no sirve como dato de consumo en uso real.
- **Seguridad térmica.** La zona `tj-thermal` desactivada se compensa con el ventilador al máximo y con las otras 7 zonas activas. Aun así, conviene vigilarlo en cargas largas.
- **Validez externa.** Una sola placa, un solo día y unos 70 s por medida. **No se registró la temperatura ambiente**, y no se caracterizó la deriva a largo plazo: en la prueba del ventilador VDD_IN derivó del orden de decenas de mW en 3 minutos.
- **Orden.** En el grupo de 2 TPC solo hay 2 órdenes posibles, así que la tercera repetición repite uno.
- **La explicación de I1 es una inferencia** coherente con todas las observaciones, no un mecanismo documentado por NVIDIA. La solución sí está verificada.
- **Software.** L4T R36.4.7 tiene un problema conocido tras actualizar paquetes. Se ha mitigado congelando los paquetes, y PyTorch queda fijado por `pip freeze`.

## 8. Preguntas probables del tribunal

1. **"¿Cómo sabe que en el perfil X la placa estaba realmente en esa configuración?"**
   Porque no me fío del valor solicitado. Tras aplicar cada perfil, y otra vez al terminar cada medida, un script lee los valores efectivos (frecuencia real del EMC en debugfs, TPC activos, frecuencia actual de cada núcleo, ventilador) y los compara con la especificación. {n_validas}/{n_med} medidas fueron válidas al empezar y al terminar.
2. **"¿Por qué NANO_EMU no se parece más a la Jetson Nano?"**
   Porque la arquitectura no se puede emular cambiando frecuencias. Elegí una configuración que se diferencia de 7W en una sola variable, la memoria, y los datos lo confirman: VDD_CPU_GPU_CV es idéntico entre 7W y NANO_EMU. Lo presento como un perfil de recursos reducidos, no como una Nano.
3. **"¿Por qué usa jetson_clocks si en producción la placa ajusta la frecuencia sola?"**
   Por control experimental: así el tiempo y la energía dependen del modelo y del perfil, no de las decisiones del gobernador. El coste es un reposo más alto, que resto con una línea base medida en las mismas condiciones.
4. **"¿Por qué mide el reposo?"**
   Para separar lo que consume el modelo de lo que consume la placa por estar encendida en ese perfil. La línea base va de unos 5 a unos 7,5 W según el perfil; sin restarla, compararía también el coste fijo del perfil.
5. **"El método de su referencia limitaba la memoria. ¿Por qué no lo usó directamente?"**
   Lo probé y la verificación mostró que la memoria seguía a 2133 MHz. Diagnostiqué la causa (jetson_clocks bloquea la frecuencia y se ignoran las escrituras del límite) y corregí el orden de aplicación. Sin verificar, habría medido NANO_EMU creyendo que estaba limitado.
6. **"¿Por qué 3 repeticiones y no más?"**
   Porque bastan para estimar la estabilidad, y la variación máxima fue del {n(cv_max, 2)} %, muy por debajo del 5 %. Más repeticiones no cambiarían las conclusiones y costarían reinicios. Si la variación hubiera sido alta, el criterio C2 habría obligado a repetir.
7. **"¿Por qué descarta los 10 primeros segundos?"**
   Porque tras aplicar un perfil hay un transitorio (relojes, temperatura, procesos del propio script) que no representa el estado estable. Además, ya había 60 s de estabilización antes.
8. **"¿El ventilador al máximo no falsea el consumo?"**
   No. Lo comprobé: con el ventilador parado, VDD_IN no baja, así que su consumo no se mide en VDD_IN. Fijarlo sirve para mantener constante la temperatura, que sí afecta al consumo.
9. **"¿Por qué 25W consume más que 15W en reposo si su CPU va más lenta?"**
   Por la memoria: 25W lleva el EMC a 3199 MHz frente a 2133 MHz, y VDD_SOC sube {n(d('25W','15W','VDD_SOC_media_mw'))} mW. Los modos de NVIDIA reparten el presupuesto entre CPU, GPU y memoria de forma distinta.

## 9. Glosario

- **DVFS** (escalado dinámico de tensión y frecuencia): el sistema sube o baja la frecuencia, y con ella la tensión y el consumo, según la carga.
- **nvpmodel:** herramienta de NVIDIA que aplica modos de potencia predefinidos (núcleos activos, límites de frecuencia, TPC, límite del EMC).
- **jetson_clocks:** fija las frecuencias de CPU, GPU y EMC en el máximo permitido por el modo (mínimo = máximo) y bloquea la del EMC.
- **sysfs / debugfs:** ficheros virtuales del kernel (`/sys`, `/sys/kernel/debug`). Al leerlos se consulta el hardware y al escribirlos se cambia.
- **EMC:** controlador de memoria externa. Su frecuencia determina el ancho de banda entre la RAM y la CPU/GPU.
- **TPC / SM:** bloques de la GPU. En esta placa cada TPC tiene 2 SM, cada uno con 128 núcleos CUDA y 4 Tensor Cores. La máscara `tpc_pg_mask` indica cuáles se apagan.
- **Núcleo online/offline:** núcleo de CPU encendido o apagado por el sistema.
- **INA3221:** sensor de corriente y tensión del módulo. Mide los raíles VDD_IN (entrada total del módulo), VDD_CPU_GPU_CV (CPU, GPU y aceleradores de visión) y VDD_SOC (resto del SoC, incluido el EMC).
- **tegrastats:** utilidad de NVIDIA que informa periódicamente de la potencia, frecuencias, temperaturas y RAM.
- **Potencia frente a energía:** la potencia (W) es el consumo instantáneo; la energía (J) es la potencia acumulada en el tiempo.
- **Energía neta:** energía de una tarea menos la que la placa consumiría en reposo durante el mismo tiempo.
- **Coeficiente de variación (CV):** desviación típica dividida por la media, en %.
- **Zona térmica / cooling device:** sensor de temperatura del kernel con umbrales que activan dispositivos de refrigeración (ventilador) o limitación de frecuencia.
- **Golden image context:** contexto de la GPU ya inicializado. Mientras existe, cambiar los TPC activos exige reiniciar.
- **cgroups v2:** mecanismo del kernel para limitar CPU y RAM a un grupo de procesos (se usará en fases posteriores).
- **zram:** swap comprimido en RAM.
- **Semilla:** número que fija una secuencia "aleatoria" para que sea reproducible.

## 10. Ficheros generados y qué recibe la fase P2

**Scripts** (`P1/perfiles/`):

| Fichero | Función |
|---|---|
| `set_profile.sh <PERFIL>` | Aplica y verifica un perfil (versión 2) |
| `restore.sh` | Devuelve la placa al estado original y lo verifica |
| `estado_perfil.py` | Lee los valores efectivos y los compara |
| `validar_perfiles.sh` | Aplica y verifica varios perfiles seguidos |
| `medir_reposo.sh`, `procesar_reposo.py`, `ejecutar_plan_reposo.sh`, `prueba_ventilador_vdd.sh` | Medida del reposo |
| `congelar_actualizaciones.sh` | Congela y descongela los paquetes |
| `inventario_p1.sh`, `paso2_preparar.sh`, `diagnostico_p4.sh`, `diagnostico_p4c.sh` | Inventario, preparación y diagnósticos |

**Datos y configuración:**

| Fichero | Contenido |
|---|---|
| `perfiles/perfiles.json` | Especificación de los 5 perfiles |
| `perfiles/plan_reposo.json` | Plan de medida con su semilla |
| `perfiles/estado_original/` | Estado original de la placa, copia de `nvpmodel.conf`, `pip freeze` y lista de paquetes congelados |
| `perfiles/estado_<PERFIL>.json`, `perfiles/historial_estados/` | Estados verificados |
| `resultados/reposo.csv` | Una fila por medida |
| `resultados/reposo_resumen.csv` | Media ± desviación por perfil |
| `resultados/prueba_ventilador.csv`, `resultados/tegrastats/*.log`, `resultados/reposo_bloques.log` | Prueba del ventilador, logs crudos y registro de bloques |
| `resultados/inventario/`, `resultados/diagnostico/`, `resultados/validacion/` | Salidas de los pasos 1, 4 y 5 |

**Análisis** (`P1/analisis/`): `analizar_reposo.py`, `generar_informe_p1.py`, `EXP-P1_resultados.md`, `EXP-P1_reposo.png`, `EXP-P1_bitacora.md` y este informe.

**Qué recibe P2:**

1. Ejecutar `bash <ruta>/P1/perfiles/set_profile.sh <PERFIL>` antes de cada medida, y `restore.sh` al terminar. Los cambios entre grupos de TPC requieren `sudo nvpmodel -m <ID>` + YES.
2. Línea base de reposo: `VDD_IN_media_mw` de `resultados/reposo_resumen.csv`, que se convierte en la columna `p_reposo_w` de `mediciones.csv`.
3. Las columnas `cpu_cores`, `cpu_mhz`, `gpu_mhz`, `emc_mhz` y `nvpmodel_id` de `mediciones.csv` salen de `perfiles.json` y se comprueban con `estado_<PERFIL>.json`.
4. Condiciones obligatorias para que la resta sea válida: jetson_clocks, ventilador fijo (zona tj desactivada), **sin escritorio** y paquetes congelados.

### Corrección del contexto común

**Sección HARDWARE Y SOFTWARE** (sustituye a la anterior):

```
HARDWARE Y SOFTWARE (verificado en EXP-P1, 2026-12-01)
- Jetson Orin Nano Engineering Reference Developer Kit Super (nvpmodel_p3767_0003_super.conf), arranque desde microSD.
- 8 GB LPDDR5 compartida (7619 MB visibles); EMC 204/665,6/2133/3199 MHz; zram 4 x 952,5 MB.
- CPU 6x Cortex-A78AE (policies cpu0-3 y cpu4-5), 115,2-1728 MHz.
- GPU Ampere ga10b CC 8.7, 4 TPC/8 SM/1024 núcleos CUDA/32 Tensor Cores (7W y NANO_EMU: 2 TPC); 306-1020 MHz.
- Sensor INA3221: VDD_IN (módulo, no incluye ventilador), VDD_CPU_GPU_CV, VDD_SOC.
- Ubuntu 22.04.5, kernel 5.15.148-tegra, L4T R36.4.7 (rama JetPack 6.2.1), CUDA 12.6 (V12.6.68), cuDNN 9.3.0.75,
  TensorRT 10.3.0.30, PyTorch 2.5.0a0+872d972e41.nv24.08, Python 3.10.12, NumPy 1.26.4. cgroups v2, Docker 29.9.3.
- Paquetes NVIDIA congelados (108 en hold) durante toda la campaña.
```

**Línea de PERFILES:**

```
Menos potencia: MAXN (ID 2), 25W (ID 1), 15W (ID 0), 7W (ID 3) con jetson_clocks, y NANO_EMU = 7W + EMC limitado
a 665,6 MHz por sysfs. Aplicación y verificación con P1/perfiles/set_profile.sh. Grupos por TPC: {{7W, NANO_EMU}} y
{{MAXN, 25W, 15W}}; cambiar de grupo exige reiniciar. Medir sin escritorio, ventilador fijo (pwm 255, zona tj desactivada).
```

**Carpetas:** cada fase vive en `Metodologia_Oficial/P<N>/`, en lugar de `tfg_jetson/`.
"""
    salida = raiz / "analisis" / "EXP-P1_informe.md"
    salida.write_text(texto)
    print(f"Informe generado: {salida}")


if __name__ == "__main__":
    main()
