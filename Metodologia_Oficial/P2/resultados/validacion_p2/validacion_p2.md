# EXP-P2 · Validación del instrumento de medida

Generado por `validar_p2.py` P2-5b-v2 el 2026-12-02 16:29, solo a partir de los ficheros de `P2/resultados/validacion_p2/`. Ningún número está escrito a mano.

## Sesiones

| sesión | perfil | temp. ambiente °C | escritorio | git | kernel | torch | notas |
|---|---|---|---|---|---|---|---|
| 20261202_135715_7W | 7W | - | inactive | 64057f1* | 5.15.148-tegra | 2.5.0a0+872d972e41.nv24.08 | validacion P2 bloque 7W |
| 20261202_135853_7W | 7W | - | inactive | 64057f1* | 5.15.148-tegra | 2.5.0a0+872d972e41.nv24.08 | validacion P2 bloque 7W |
| 20261202_151351_7W | 7W | - | inactive | 3e25ac9* | 5.15.148-tegra | 2.5.0a0+872d972e41.nv24.08 | validacion P2 bloque 7W |
| 20261202_153722_7W | 7W | - | inactive | f374913* | 5.15.148-tegra | 2.5.0a0+872d972e41.nv24.08 | validacion P2 bloque 7W |
| 20261202_160100_MAXN | MAXN | - | inactive | 2f577fe | 5.15.148-tegra | 2.5.0a0+872d972e41.nv24.08 | validacion P2 bloque MAXN |

`*` = había cambios sin subir en `medicion/` al empezar.

**AVISO: la temperatura ambiente no se registró en ninguna sesión.**

Versiones de `medir.py` con las que se midieron las pruebas: P2-4b-v1, P2-4b-v2, P2-4c-v1.

## Resumen

| prueba | perfil | veredicto | criterio |
|---|---|---|---|
| h · Reposo medido con medir.py frente al reposo de P1 | 7W | **FALLA_EXPLICADA** | abs(P_reposo(medir.py, sin hilos extra) - P_reposo(P1)) <= 1 % de P1 (media de dos ventanas de 60 s, sin carga) |
| h · Reposo medido con medir.py frente al reposo de P1 | MAXN | **FALLA_EXPLICADA** | abs(P_reposo(medir.py, sin hilos extra) - P_reposo(P1)) <= 1 % de P1 (media de dos ventanas de 60 s, sin carga) |
| a · Repetibilidad de la latencia con una carga sintética fija | MAXN | **PASA** | Coeficiente de variación de la latencia media entre 5 repeticiones < 5 % |
| b · Sensibilidad: 7W debe ser más lento y consumir menos potencia que MAXN | 7W y MAXN | **PASA** | La misma carga en 7W: latencia mayor y potencia media menor que en MAXN |
| c · Coherencia de la energía: dos duraciones de ventana | 7W | **PASA** | Energía por muestra de 10 s y de 30 s coincide (+-5 %) y la energía neta es positiva en todas las medidas |
| d · Contraste del sensor: VDD_IN de tegrastats frente a lectura directa del INA3221 | 7W | **PASA** | Diferencia de la potencia media en la misma ventana <= 2 % en VDD_IN, en reposo y en carga |
| d2 · Respuesta del sensor a un escalón de carga (retardo y ritmo de actualización) | 7W | **PASA** | Mide el retardo del sensor. PASA si hay >= 4 escalones válidos y existe un pre-calentamiento <= 3 s con el que la energía de la ventana tiene error <= 1 % |
| e1 · Efecto observador del muestreador: latencia con y sin TegrastatsSampler activo | 7W | **PASA** | Aumento de la latencia (p50 y media) con muestreador + vigilante < 5 % |
| e2 · Efecto observador de la sincronización por etapa: N = 1, 2, 5, 10, 20, 50 | 7W | **PASA** | Se elige el menor N cuyo coste sobre el tiempo real (pasada sin cronometrar) sea < 5 % |
| f · Modo latencia frente a modo throughput con batch 1 y batch 32 | 7W | **PASA** | El throughput medido sin sincronizar por iteración no es peor que 1000·batch/latencia_media (tolerancia 5 %) |
| g · Etapas: la suma de etapas cuadra con el tiempo total | 7W | **PASA** | Con sync_cada = 1, abs(suma de etapas - total) <= 5 % del total, en las 3 repeticiones |
| g2 · medir_entrenamiento: desglose por etapa + tiempo, energía y memoria reales | 7W | **PASA** | Estado OK/AVISO sin `sin_precalentamiento`, energía neta > 0, suma de etapas dentro de +-5 % del total (N=1) y throughput = muestras / tiempo de la pasada |

**b) Comparación 7W frente a MAXN**

| magnitud | 7W | MAXN | razón 7W/MAXN |
|---|---|---|---|
| latencia p50 (ms) | 16.141 | 3.320 | 4.861 |
| potencia media (W) | 8.020 | 22.289 | 0.360 |
| energía por muestra (mJ) | 128.968 | 73.203 | 1.762 |

## Valores por defecto fijados por la validación

| parámetro | valor | evidencia (de los resultados) |
|---|---|---|
| `min_calent_s` | 3.0 s | retardo del sensor tau50 = 0.293 s; error de energía de una ventana que empieza al encender la carga -6.69 %, tras 1,5 s de carga 0.04 %, tras 3 s 0.17 % |
| `desfase_s` | 0.0 | el mejor desfase (0.30 s) solo reduce el error de -6.69 % a -4.52 %: no corrige; lo corrige el calentamiento |
| `Etapas(sync_cada)` | 1 | N=1: coste 53.4 % y suma de etapas -1.8 % del total; N=20: coste 3.7 % pero suma 41.8 % (sesgada). El coste de N=1 no contamina porque el tiempo y la energía reales se miden en otra pasada (D20). e2 propone N=20 solo por coste; se descarta por el sesgo |
| reposo de referencia | el propio (`reposo_medir.csv`) | 7W: 5.568 W frente a 5.650 W de P1 (-1.44 %); MAXN: 7.341 W frente a 7.454 W de P1 (-1.52 %) |
| muestreador + vigilante | activos por defecto | efecto observador en la latencia: 0.005 % (p50) en 7W; no medido en MAXN |

## h) Reposo medido con medir.py frente al reposo de P1 — 7W

- Criterio: |P_reposo(medir.py, sin hilos extra) - P_reposo(P1)| <= 1 % de P1 (media de dos ventanas de 60 s, sin carga)
- Veredicto: **FALLA_EXPLICADA**
- Fecha: 2026-12-02T15:37:22+01:00 · medir.py P2-4c-v1

**Reposo (referencia P1: 5.6499 W)**

| ventana | P media W | dif. con P1 % | desv. VDD_IN mW | muestras | T media °C | T max °C | RAM pico MB |
|---|---|---|---|---|---|---|---|
| A1 | 5.569 | -1.435 | 5.747 | 570 | 37.405 | 37.750 | 989.000 |
| B_con_lector_sysfs | 5.637 | -0.224 | 18.533 | 564 | 37.459 | 37.812 | 1002.000 |
| A2 | 5.568 | -1.450 | 0.000 | 570 | 37.445 | 37.781 | 1007.000 |

**Resumen**

| magnitud | valor |
|---|---|
| P reposo A (media A1, A2) W | 5.568 |
| diferencia con P1 % | -1.442 |
| A2 - A1 (mW): deriva | -0.843 |
| B - A (mW): coste del hilo lector sysfs | 68.842 |

> P1 midió el reposo con tegrastats lanzado con sudo; aquí tegrastats va sin sudo, dentro de un proceso Python con contexto CUDA. B mide cuánto sube el consumo solo por tener un hilo que lee sysfs (como hacen d2 y d).
> FALLA_EXPLICADA: sin hilos extra el reposo es 1.44 % menor que el de P1 y estable (A1 y A2 coinciden), y con un hilo que lee sysfs cada 5 ms queda a -0.22 % de P1 [I]: el reposo de P1 se midió con más actividad de CPU. VDD_IN se cuantiza en pasos de ~40 mW (desv. 0 en A1): la diferencia son ~2 pasos. CORRECCIÓN: se registra el reposo propio en P2/resultados/reposo_medir.csv y medir.py lo usa (en lugar del de P1) como referencia de la energía neta (D33).
> Reposo propio registrado para 7W: 5.5684 W (reposo_medir.csv).

## h) Reposo medido con medir.py frente al reposo de P1 — MAXN

- Criterio: |P_reposo(medir.py, sin hilos extra) - P_reposo(P1)| <= 1 % de P1 (media de dos ventanas de 60 s, sin carga)
- Veredicto: **FALLA_EXPLICADA**
- Fecha: 2026-12-02T16:01:00+01:00 · medir.py P2-4c-v1

**Reposo (referencia P1: 7.4539 W)**

| ventana | P media W | dif. con P1 % | desv. VDD_IN mW | muestras | T media °C | T max °C | RAM pico MB |
|---|---|---|---|---|---|---|---|
| A1 | 7.347 | -1.438 | 23.113 | 573 | 41.539 | 42.718 | 828.000 |
| B_con_lector_sysfs | 7.422 | -0.428 | 7.831 | 566 | 40.760 | 41.312 | 838.000 |
| A2 | 7.334 | -1.602 | 16.155 | 574 | 40.453 | 40.875 | 840.000 |

**Resumen**

| magnitud | valor |
|---|---|
| P reposo A (media A1, A2) W | 7.341 |
| diferencia con P1 % | -1.520 |
| A2 - A1 (mW): deriva | -12.235 |
| B - A (mW): coste del hilo lector sysfs | 81.421 |

> P1 midió el reposo con tegrastats lanzado con sudo; aquí tegrastats va sin sudo, dentro de un proceso Python con contexto CUDA. B mide cuánto sube el consumo solo por tener un hilo que lee sysfs (como hacen d2 y d).
> FALLA_EXPLICADA: sin hilos extra el reposo es 1.52 % menor que el de P1 y estable (A1 y A2 coinciden), y con un hilo que lee sysfs cada 5 ms queda a -0.43 % de P1 [I]: el reposo de P1 se midió con más actividad de CPU. VDD_IN se cuantiza en pasos de ~40 mW (desv. 0 en A1): la diferencia son ~2 pasos. CORRECCIÓN: se registra el reposo propio en P2/resultados/reposo_medir.csv y medir.py lo usa (en lugar del de P1) como referencia de la energía neta (D33).
> Reposo propio registrado para MAXN: 7.3406 W (reposo_medir.csv).

## a) Repetibilidad de la latencia con una carga sintética fija — MAXN

- Criterio: Coeficiente de variación de la latencia media entre 5 repeticiones < 5 %
- Veredicto: **PASA**
- Fecha: 2026-12-02T16:04:38+01:00 · medir.py P2-4c-v1

**5 repeticiones en MAXN**

| rep | n_iter | lat media ms | p50 ms | p95 ms | p99 ms | thr muestras/s | P media W | E/muestra mJ | E neta/muestra mJ | Tmax °C | estado |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2986 | 3.307 | 3.307 | 3.310 | 3.316 | 305.688 | 22.297 | 72.941 | 48.928 | 50.593 | OK |
| 2 | 2985 | 3.307 | 3.307 | 3.310 | 3.316 | 304.772 | 22.198 | 72.835 | 48.749 | 54.093 | OK |
| 3 | 2976 | 3.318 | 3.318 | 3.321 | 3.323 | 304.572 | 22.226 | 72.975 | 48.874 | 56.125 | OK |
| 4 | 2972 | 3.320 | 3.320 | 3.323 | 3.334 | 304.514 | 22.239 | 73.032 | 48.926 | 56.875 | OK |
| 5 | 2976 | 3.319 | 3.319 | 3.321 | 3.323 | 304.404 | 22.239 | 73.057 | 48.942 | 57.031 | OK |

**Coeficiente de variación entre repeticiones (%)**

| magnitud | CV % |
|---|---|
| lat_media | 0.195 |
| lat_p50 | 0.195 |
| throughput | 0.170 |
| p_media | 0.163 |
| energia_muestra | 0.120 |


## b) Sensibilidad: 7W debe ser más lento y consumir menos potencia que MAXN — 7W

- Criterio: La misma carga en 7W: latencia mayor y potencia media menor que en MAXN
- Veredicto: **PASA**
- Fecha: 2026-12-02T15:41:47+01:00 · medir.py P2-4c-v1

**Carga sintética en 7W**

| rep | n_iter | lat media ms | p50 ms | p95 ms | p99 ms | thr muestras/s | P media W | E/muestra mJ | E neta/muestra mJ | Tmax °C | estado |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 617 | 16.142 | 16.141 | 16.148 | 16.163 | 62.186 | 8.020 | 128.968 | 39.424 | 39.500 | OK |

> El veredicto se calcula con los resultados de los dos perfiles (ver comparación en el informe).

## b) Sensibilidad: 7W debe ser más lento y consumir menos potencia que MAXN — MAXN

- Criterio: La misma carga en 7W: latencia mayor y potencia media menor que en MAXN
- Veredicto: **PASA**
- Fecha: 2026-12-02T16:07:11+01:00 · medir.py P2-4c-v1

**Carga sintética en MAXN**

| rep | n_iter | lat media ms | p50 ms | p95 ms | p99 ms | thr muestras/s | P media W | E/muestra mJ | E neta/muestra mJ | Tmax °C | estado |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2974 | 3.320 | 3.320 | 3.323 | 3.327 | 304.480 | 22.289 | 73.203 | 49.094 | 57.343 | OK |

> El veredicto se calcula con los resultados de los dos perfiles (ver comparación en el informe).

## c) Coherencia de la energía: dos duraciones de ventana — 7W

- Criterio: Energía por muestra de 10 s y de 30 s coincide (+-5 %) y la energía neta es positiva en todas las medidas
- Veredicto: **PASA**
- Fecha: 2026-12-02T15:42:14+01:00 · medir.py P2-4c-v1

**Medidas**

| ventana | rep | duración s | iteraciones | P media W | E/muestra mJ | E neta/muestra mJ | Tmax °C |
|---|---|---|---|---|---|---|---|
| 10 s | 1 | 10.501 | 653 | 8.021 | 128.980 | 39.434 | 39.718 |
| 10 s | 2 | 10.501 | 653 | 8.024 | 129.038 | 39.492 | 40.250 |
| 10 s | 3 | 10.501 | 653 | 8.024 | 129.032 | 39.486 | 40.500 |
| 30 s | 1 | 31.483 | 1958 | 8.077 | 129.871 | 40.336 | 40.250 |
| 30 s | 2 | 31.483 | 1958 | 8.078 | 129.891 | 40.355 | 40.531 |
| 30 s | 3 | 31.483 | 1958 | 8.078 | 129.889 | 40.353 | 40.562 |

**Comparación (medias de 3 repeticiones)**

| magnitud | 10 s | 30 s | diferencia % |
|---|---|---|---|
| E total por muestra (mJ) | 129.017 | 129.884 | -0.668 |
| E neta por muestra (mJ) | 39.471 | 40.348 | -2.174 |


## d) Contraste del sensor: VDD_IN de tegrastats frente a lectura directa del INA3221 — 7W

- Criterio: Diferencia de la potencia media en la misma ventana <= 2 % en VDD_IN, en reposo y en carga
- Veredicto: **PASA**
- Fecha: 2026-12-02T14:00:54+01:00 · medir.py P2-4b-v1

**Potencia media por raíl (mW) en la misma ventana de 15 s**

| estado | raíl | tegrastats | sysfs (V x I) | diferencia mW | diferencia % |
|---|---|---|---|---|---|
| reposo | VDD_IN | 5647.039 | 5646.810 | 0.230 | 0.004 |
| reposo | VDD_CPU_GPU_CV | 439.256 | 439.701 | -0.445 | -0.101 |
| reposo | VDD_SOC | 3044.186 | 3044.311 | -0.125 | -0.004 |
| carga | VDD_IN | 7942.895 | 7942.902 | -0.007 | -0.000 |
| carga | VDD_CPU_GPU_CV | 2094.442 | 2094.709 | -0.267 | -0.013 |
| carga | VDD_SOC | 3362.398 | 3363.057 | -0.659 | -0.020 |

> tegrastats y el nodo sysfs leen el MISMO sensor (INA3221): esta prueba valida la cadena de lectura y la alineación temporal, no la exactitud absoluta (no hay medidor externo).
> VDD_IN: potencia que entra al módulo (excluye el ventilador). VDD_CPU_GPU_CV: raíl de CPU, GPU y CV. VDD_SOC: raíl del SoC (incluye el controlador de memoria). La diferencia VDD_IN - (CPU_GPU_CV + SOC) es el 'resto' del módulo (memoria, pérdidas del regulador, E/S): en P1 fue ~2,1-2,2 W en reposo. [I] Descripción de los raíles según la documentación de NVIDIA, no medida aquí.

## d2) Respuesta del sensor a un escalón de carga (retardo y ritmo de actualización) — 7W

- Criterio: Mide el retardo del sensor. PASA si hay >= 4 escalones válidos y existe un pre-calentamiento <= 3 s con el que la energía de la ventana tiene error <= 1 %
- Veredicto: **PASA**
- Fecha: 2026-12-02T15:17:31+01:00 · medir.py P2-4b-v2

**Retardo al 50 % del escalón (s) y tamaño del escalón**

| pulso | tegrastats subida | tegrastats bajada | sysfs subida | sysfs bajada | escalón mW | duración carga s |
|---|---|---|---|---|---|---|
| 1 | 0.390 | 0.287 | 0.377 | 0.290 | 2336.000 | 6.069 |
| 2 | 0.304 | 0.290 | 0.297 | 0.293 | 2336.000 | 6.119 |
| 3 | 0.294 | 0.294 | 0.291 | 0.298 | 2336.000 | 6.119 |
| 4 | 0.298 | 0.289 | 0.288 | 0.294 | 2336 | 6.119 |
| 5 | 0.290 | 0.292 | 0.293 | 0.292 | 2336 | 6.119 |

**Error de la energía neta de un pulso frente a la referencia (mediana de los pulsos)**

| desfase_s | error % |
|---|---|
| 0.000 | -6.686 |
| 0.050 | -5.990 |
| 0.100 | -5.393 |
| 0.150 | -4.977 |
| 0.200 | -4.705 |
| 0.250 | -4.557 |
| 0.300 | -4.518 |
| 0.350 | -4.577 |
| 0.400 | -4.723 |
| 0.450 | -4.942 |
| 0.500 | -5.227 |
| 0.550 | -5.577 |
| 0.600 | -5.985 |
| 0.650 | -6.440 |
| 0.700 | -6.936 |
| 0.750 | -7.470 |
| 0.800 | -8.039 |

**Error de la energía de una ventana que empieza `pre` s después de encender la carga (mediana)**

| pre s | error % |
|---|---|
| 0.000 | -6.686 |
| 0.500 | -2.019 |
| 1.000 | -0.497 |
| 1.500 | 0.040 |
| 2.000 | 0.179 |
| 2.500 | 0.173 |
| 3.000 | 0.166 |

**Resumen**

| magnitud | valor |
|---|---|
| tau50 tegrastats, mediana (s) | 0.293 |
| tau50 sysfs, mediana (s) | 0.293 |
| escalones válidos (de 10) | 10 |
| desfase recomendado (s) | 0.300 |
| error de energía neta sin desfase (%) | -6.686 |
| error con el desfase recomendado (%) | -4.518 |
| intervalo entre cambios del valor en sysfs, mediana (ms) | 18.838 |
| lecturas sysfs en la prueba | 5723 |
| pre-calentamiento mínimo para error <= 1 % (s) | 1.000 |

> El retardo mezcla el promediado interno del INA3221 (samples=512, update_interval=1) y el retraso de lectura de tegrastats. Si la carga ya lleva encendida un tiempo antes de empezar a integrar, el retardo no sesga la energía; si la ventana empieza con la carga recién encendida, se pierde parte del escalón (error ~ retardo / duración). `desfase_s` no corrige esto del todo: la solución es el pre-calentamiento (`min_calent_s` en medir_inferencia).

## e1) Efecto observador del muestreador: latencia con y sin TegrastatsSampler activo — 7W

- Criterio: Aumento de la latencia (p50 y media) con muestreador + vigilante < 5 %
- Veredicto: **PASA**
- Fecha: 2026-12-02T14:04:25+01:00 · medir.py P2-4b-v1

**Latencia por repetición (ms)**

| rep | sin muestreador p50 | sin media | con muestreador p50 | con media |
|---|---|---|---|---|
| 1 | 16.140 | 16.141 | 16.140 | 16.141 |
| 2 | 16.142 | 16.142 | 16.141 | 16.141 |
| 3 | 16.140 | 16.141 | 16.143 | 16.143 |
| 4 | 16.140 | 16.140 | 16.140 | 16.140 |
| 5 | 16.140 | 16.141 | 16.143 | 16.144 |
| 6 | 16.140 | 16.141 | 16.141 | 16.141 |

**Efecto observador**

| magnitud | sin | con | aumento % |
|---|---|---|---|
| p50 (ms) | 16.140 | 16.141 | 0.005 |
| media (ms) | 16.141 | 16.142 | 0.005 |

> 'Con muestreador' = configuración por defecto de medir.py: tegrastats cada 100 ms + Vigilante (frecuencias, temperatura) cada 0,5 s. Se alternan sin/con (6 pares) para que la deriva térmica no se confunda con el efecto.

## e2) Efecto observador de la sincronización por etapa: N = 1, 2, 5, 10, 20, 50 — 7W

- Criterio: Se elige el menor N cuyo coste sobre el tiempo real (pasada sin cronometrar) sea < 5 %
- Veredicto: **PASA**
- Fecha: 2026-12-02T14:06:52+01:00 · medir.py P2-4b-v1

**Tiempo total del entrenamiento de juguete (mediana de 3 repeticiones; sin cronometrar: 4.880 s)**

| N | total con etapas s | coste sobre el real % | desviación de la suma de etapas % |
|---|---|---|---|
| 1 | 7.488 | 53.450 | -1.808 |
| 2 | 6.893 | 41.254 | 6.989 |
| 5 | 5.611 | 14.979 | 28.083 |
| 10 | 5.282 | 8.242 | 36.788 |
| 20 | 5.061 | 3.710 | 41.790 |
| 50 | 4.949 | 1.416 | 45.144 |

**Sesgo de la media por etapa respecto a N = 1 (%)**

| etapa | N=2 | N=5 | N=10 | N=20 | N=50 |
|---|---|---|---|---|---|
| carga_datos | 0.349 | 0.139 | 0.189 | 0.213 | 0.353 |
| forward | -0.235 | -12.487 | -9.949 | -12.400 | -12.718 |
| backward | 0.006 | -0.025 | -0.009 | -0.113 | -0.123 |
| optim_step | 0.548 | 0.664 | 0.921 | -0.179 | 0.661 |
| validacion | 0.065 | 0.022 | 0.076 | 0.084 | 0.032 |

> Protocolo D20: el desglose por etapa se hace con N = 1 (suma de etapas = total medido) y el tiempo real se mide en una pasada aparte sin cronometrar. N > 1 reduce el coste de instrumentar pero la suma de etapas extrapolada queda sesgada al alza. Estos resultados son del modelo de juguete (pasos de ~9 ms); con pasos más largos el coste de sincronizar pesa menos.

## f) Modo latencia frente a modo throughput con batch 1 y batch 32 — 7W

- Criterio: El throughput medido sin sincronizar por iteración no es peor que 1000·batch/latencia_media (tolerancia 5 %)
- Veredicto: **PASA**
- Fecha: 2026-12-02T15:44:58+01:00 · medir.py P2-4c-v1

**Latencia y throughput**

| batch | lat media ms | p50 ms | p99 ms | throughput muestras/s | 1000·batch/lat media | razón thr/implícito | sobrecoste perf_counter ms | P media W | E/muestra mJ |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.406 | 2.405 | 2.428 | 432.939 | 415.622 | 1.042 | 0.059 | 11.016 | 25.445 |
| 32 | 6.147 | 6.147 | 6.164 | 5287.553 | 5205.403 | 1.016 | 0.063 | 9.085 | 1.718 |

> Modo latencia: se sincroniza y se cronometra CADA iteración (eventos CUDA): mide el tiempo de una inferencia aislada, con el coste de lanzar y esperar. Modo throughput: la CPU encola iteraciones sin esperar y solo sincroniza al final del bloque: mide el ritmo sostenido, con el solapamiento CPU-GPU. Con batch pequeño domina el coste de lanzamiento y la diferencia se nota más; con batch grande la GPU está siempre ocupada y ambos coinciden.

## g) Etapas: la suma de etapas cuadra con el tiempo total — 7W

- Criterio: Con sync_cada = 1, |suma de etapas - total| <= 5 % del total, en las 3 repeticiones
- Veredicto: **PASA**
- Fecha: 2026-12-02T14:09:43+01:00 · medir.py P2-4b-v1

**Cuadre por repetición**

| rep | suma de etapas s | total s | desviación % |
|---|---|---|---|
| 1 | 7.421 | 7.557 | -1.797 |
| 2 | 7.456 | 7.591 | -1.779 |
| 3 | 7.447 | 7.582 | -1.780 |

**Desglose de la repetición 1**

| etapa | n | media ms | p50 ms | p95 ms | total s | % del total |
|---|---|---|---|---|---|---|
| carga_datos | 600 | 4.185 | 4.183 | 4.214 | 2.511 | 33.233 |
| forward | 600 | 2.589 | 2.638 | 2.659 | 1.553 | 20.557 |
| backward | 600 | 4.287 | 4.283 | 4.335 | 2.572 | 34.043 |
| optim_step | 600 | 1.177 | 1.171 | 1.218 | 0.706 | 9.343 |
| validacion | 2 | 38.823 | 38.823 | 38.831 | 0.078 | 1.028 |
| total_extremo_a_extremo | 1 | 7556.659 | 7556.659 | 7556.659 | 7.557 | 100.000 |


## g2) medir_entrenamiento: desglose por etapa + tiempo, energía y memoria reales — 7W

- Criterio: Estado OK/AVISO sin `sin_precalentamiento`, energía neta > 0, suma de etapas dentro de +-5 % del total (N=1) y throughput = muestras / tiempo de la pasada
- Veredicto: **PASA**
- Fecha: 2026-12-02T15:41:01+01:00 · medir.py P2-4c-v1

**Medida del entrenamiento (pasada sin cronometrar)**

| muestras | duración s | throughput muestras/s | tiempo medio por paso ms | P media W | E/muestra mJ | E neta/muestra mJ | RAM pico MB | CUDA max alloc MB | Tmax °C | estado |
|---|---|---|---|---|---|---|---|---|---|---|
| 57600 | 14.669 | 3926.630 | 8.149 | 7.264 | 1.850 | 0.432 | 1272.000 | 6.780 | 38.750 | OK |

**Pasada de desglose (N = 1)**

| etapa | n | media ms | total s | % del total |
|---|---|---|---|---|
| carga_datos | 1800 | 4.197 | 7.554 | 32.991 |
| forward | 1800 | 2.646 | 4.762 | 20.796 |
| backward | 1800 | 4.344 | 7.820 | 34.150 |
| optim_step | 1800 | 1.178 | 2.121 | 9.264 |
| validacion | 6 | 38.730 | 0.232 | 1.015 |
| total_extremo_a_extremo | 1 | 22898.048 | 22.898 | 100.000 |

**Cuadre y coste de medir**

| magnitud | valor |
|---|---|
| suma de etapas s | 22.490 |
| total de la pasada con etapas s | 22.898 |
| desviación suma/total % | -1.784 |
| pasada sin cronometrar s | 14.669 |
| coste de medir con N=1 % | 56.097 |

