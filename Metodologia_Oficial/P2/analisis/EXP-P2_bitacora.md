# EXP-P2 · Bitácora

**Experimento 2: Diseño y validación de la instrumentación de medida de latencia, energía y memoria en la NVIDIA Jetson Orin Nano**
Identificador: **EXP-P2**. Inicio: 2026-12-02.

Leyenda: [V] verificado (salida o fichero real) · [V-P1] verificado en EXP-P1 · [E] estimación · [I] inferencia.

## Datos de partida (de P1)
- [V-P1] Entorno, perfiles y condiciones de medida: los del contexto común y de `EXP-P1_informe.md`.
- [V-P1] Reposo VDD_IN (media de 3 rep.): MAXN 7453,9 · 25W 7171,3 · 15W 6129,2 · 7W 5649,9 · NANO_EMU 5098,7 mW (`reposo_resumen.csv`).
- [V-P1] VDD_IN mide el módulo; el ventilador no entra (prueba pwm 255/0: +14,9 mW con el ventilador parado).

## Paso 1 · Análisis de los logs de tegrastats de P1 (2026-12-02)
Ficheros: `reposo_MAXN_r1_20261201_160027.log`, `reposo_7W_r1_20261201_155104.log` (tomados con sudo, sin escritorio).
- [V] Cabecera con líneas que empiezan por `#` (metadatos de P1); el parser debe ignorarlas.
- [V] Formato de cada línea de datos:
  `MM-DD-YYYY HH:MM:SS RAM <usada>/<total>MB (lfb <n>x<t>MB) SWAP <usada>/<total>MB (cached <x>MB) CPU [<%>@<MHz>,...,off,off] EMC_FREQ <%>@<MHz> GR3D_FREQ <%>@[<MHz>] NVDEC off NVJPG off NVJPG1 off VIC off OFA off APE <MHz> cpu@<T>C soc2@<T>C soc0@<T>C gpu@<T>C tj@<T>C soc1@<T>C VDD_IN <inst>mW/<media>mW VDD_CPU_GPU_CV <inst>mW/<media>mW VDD_SOC <inst>mW/<media>mW`
  - Fecha en formato mes-día-año.
  - Núcleos apagados aparecen como `off` (7W: 4 valores + 2 `off`).
  - GR3D_FREQ lleva la frecuencia entre corchetes.
  - Temperaturas con número variable de decimales (`cpu@37C`, `cpu@37.031C`).
  - Raíles: dos valores. [V] La primera línea tiene ambos iguales y luego se separan → el segundo es la **media acumulada desde que arrancó tegrastats** [I fuerte]. Para energía se usa SOLO el primero (instantáneo).
- [V] Muestreo: 636 (7W) y 641 (MAXN) líneas en ~71 s de reloj → ~9,0 muestras/s. Por cada segundo del reloj de tegrastats aparecen entre 1 y 10 líneas (primer y último segundo parciales): el reloj de tegrastats no sirve para alinear.
- [V] Resolución aparente de VDD_IN: los valores cambian en saltos de 40 mW (7W reposo: solo 3 valores distintos, 5649–5729 mW; MAXN: 8 valores, saltos 40/41/80 mW). Igual en VDD_CPU_GPU_CV (480/520 mW). Pendiente contrastar con sysfs (paso 1, script v2).
- [V] Bajo carga pueden aparecer campos que en reposo están `off` (NVDEC, VIC…) [I]: el parser no debe depender de un orden fijo; extrae por nombre.

## Paso 1 · Lo que dice `estado_perfil.py` (código de P1)
- [V] Exigen sudo (`sudo -n`): `nvpmodel -q`, `cat /sys/kernel/debug/bpmp/debug/clk/emc/{rate,mrq_rate_locked}`, `jetson_clocks --show`.
- [V] Sin sudo (P1 lo ejecutaba como usuario normal y los JSON tienen valores no nulos): cpufreq, `/sys/class/devfreq/17000000.gpu`, `/sys/kernel/nvpmodel_clk_cap/emc`, `/sys/devices/platform/gpu.0/tpc_pg_mask`, zona tj-thermal (`mode`), `pwm1`, `rpm`, temperaturas, `systemctl is-active`.
- [V] `main()` ESCRIBE `P1/perfiles/estado_<PERFIL>.json` y una copia en `historial_estados/`. Ejecutar `--help` o sin argumentos no escribe nada (argparse sale antes).

## Decisiones
- D1 (2026-12-02). Título e identificador: los de la cabecera.
- D2 (2026-12-02). El paso 1 se hace con un script de solo lectura (`P2/scripts/p2_paso1_entorno.sh`) para que toda la salida quede en un único fichero trazable. sudo solo para leer.
- D3 (2026-12-02). Scripts propios de la fase en `P2/scripts/`; `medir.py` y sus tests en `medicion/` (compartido).
- D4 (2026-12-02). `medir.py` IMPORTA `leer_estado()` y `comparar_perfil()` de `P1/perfiles/estado_perfil.py` (mismo método que P1) y nunca llama a `main()`, para no sobrescribir los estados verificados de P1.
- D5 (2026-12-02). La energía se calcula con el valor instantáneo de VDD_IN, nunca con la media acumulada que imprime tegrastats.
- D6 (2026-12-02). Script del paso 1 pasa a `P2-1-v2`: añade la prueba de llegada de líneas por pipe (si tegrastats entrega a bloques, la marca monotónica al leer no sería válida).

## Cuestiones metodológicas a decidir en el paso 2
- M1. Energía en modo latencia: la sincronización por iteración deja huecos con la GPU parada; propuesta: la energía de referencia se toma en modo throughput.
- M2. run_id determinista: si se repite una medida con los mismos parámetros, el id se repite; definir política (error o sufijo de intento).
- M3. Resolución de 40 mW frente a ΔP de modelos pequeños con batch 1 (posible sesgo de cuantización en la energía neta).
- M4. Efecto observador: medirlo también en 7W (solo 4 núcleos), no solo en MAXN.

## Pasos
| Paso | Estado | Nota |
|---|---|---|
| 0 Preparación | hecho en PC; falta confirmar .gitignore | |
| 1 Entorno | logs de P1 analizados; script v2 pendiente de ejecutar | |
| 2 Diseño API | pendiente | |
| 3a-3e Implementación | pendiente | |
| 4 Validación (a-g) | pendiente | |
| 5 Documentación | pendiente | |

## Pendientes
- P-2. Resultado de `cat .gitignore` del paso 0.
- P-3. Salida de `entorno_paso1_<fecha>.txt` (script v2).
- P-4. Temperatura ambiente en cada sesión de medida (¿hay termómetro?).
