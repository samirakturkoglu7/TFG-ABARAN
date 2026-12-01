# EXP-P1 — Resultados del consumo en reposo (generado por analizar_reposo.py)

Condiciones: jetson_clocks activo, ventilador fijo (pwm1=255, zona tj-thermal desactivada), sin escritorio gráfico, 60 s de estabilización, 70 s de tegrastats a 100 ms, 10 s iniciales descartados. Media ± desviación típica ENTRE las 3 repeticiones.

## Tabla 1. Potencia en reposo por perfil (mW)

| Perfil | n | VDD_IN | VDD_CPU_GPU_CV | VDD_SOC | Resto (IN−CPU_GPU_CV−SOC) | CV entre rep. VDD_IN (%) |
|---|---|---|---|---|---|---|
| MAXN | 3 | 7453.9 ± 22.5 | 1643.2 ± 1.5 | 3605.6 ± 0.8 | 2205.1 | 0.30 |
| 25W | 3 | 7171.3 ± 0.5 | 1361.8 ± 0.3 | 3605.0 ± 0.1 | 2204.5 | 0.01 |
| 15W | 3 | 6129.2 ± 0.3 | 960.5 ± 0.3 | 3043.6 ± 0.5 | 2125.1 | 0.00 |
| 7W | 3 | 5649.9 ± 1.8 | 480.5 ± 0.9 | 3040.0 ± 0.1 | 2129.4 | 0.03 |
| NANO_EMU | 3 | 5098.7 ± 25.1 | 480.0 ± 0.0 | 2680.0 ± 0.0 | 1938.7 | 0.49 |

## Tabla 2. Condiciones durante la medida

| Perfil | tj media (°C) | tj máx (°C) | RAM usada (MB) | EMC tegrastats (MHz) | GPU tegrastats (MHz) | muestras mín. | carga 1 min máx. | válidas inicio y fin |
|---|---|---|---|---|---|---|---|---|
| MAXN | 40.5 | 42.062 | 479 | 3199 | 1019 | 549 | 0.1 | 3/3 |
| 25W | 39.1 | 39.75 | 473 | 3199 | 917 | 551 | 0.03 | 3/3 |
| 15W | 38.0 | 38.781 | 475 | 2133 | 611 | 550 | 0.02 | 3/3 |
| 7W | 37.3 | 38.968 | 481 | 2133 | 407 | 547 | 0.07 | 3/3 |
| NANO_EMU | 36.9 | 38.781 | 476 | 665 | 407 | 541 | 0.25 | 3/3 |

## Tabla 3. Prueba del ventilador en VDD_IN (perfil 7W, fases de 40 s en orden 255, 0, 255, 0)

| Fase | pwm1 | VDD_IN (mW) | tj media (°C) |
|---|---|---|---|
| 1 | 255 | 5651.2 ± 9.1 | 39.59 |
| 2 | 0 | 5680.7 ± 7.1 | 41.34 |
| 3 | 255 | 5690.3 ± 29.8 | 41.0 |
| 4 | 0 | 5690.5 ± 17.6 | 42.21 |

Media pwm 255: 5670.8 mW · media pwm 0: 5685.6 mW · diferencia (0 − 255): +14.9 mW

## Diferencias entre perfiles (VDD_IN medio, mW)

- MAXN − 25W: VDD_IN +282.6 | CPU_GPU_CV +281.4 | SOC +0.6
- 25W − 15W: VDD_IN +1042.1 | CPU_GPU_CV +401.3 | SOC +561.4
- 15W − 7W: VDD_IN +479.3 | CPU_GPU_CV +480.0 | SOC +3.6
- 7W − NANO_EMU: VDD_IN +551.2 | CPU_GPU_CV +0.5 | SOC +360.0

## Criterios de aceptación

- C1 · 5 perfiles aplicados y verificados en todas las medidas: CUMPLE
- C2 · CV de VDD_IN entre repeticiones < 5 % en todos los perfiles (máximo 0.49 %): CUMPLE
- C3 · Orden MAXN ≥ 25W ≥ 15W ≥ 7W en reposo (7453.9 ≥ 7171.3 ≥ 6129.2 ≥ 5649.9 mW): CUMPLE
