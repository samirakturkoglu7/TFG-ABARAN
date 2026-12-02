# EXP-P2 · Paso 2 · Diseño de la API de `medicion/medir.py`

VERSION: P2-2-v1 · 2026-12-02 · Estado: **PROPUESTA, pendiente de visto bueno**

Leyenda: [V] verificado en la salida del paso 1 · [I] inferencia · [E] estimación · [P] pendiente de medir.

---

## 1. Lo que sabemos tras el paso 1 y cómo condiciona el diseño

| # | Hallazgo | Fuente | Consecuencia en el diseño |
|---|---|---|---|
| H1 | tegrastats **sin sudo** da VDD_IN, VDD_CPU_GPU_CV, VDD_SOC, RAM, CPU (uso y MHz por núcleo), temperaturas y GR3D_FREQ en %. Sin sudo **faltan** `EMC_FREQ`, la frecuencia de GPU (`GR3D_FREQ 0%@[305]`), NVDEC, NVJPG, VIC, OFA y APE | [V] logs `nosudo` y `sudo` | Parser con campos opcionales. tegrastats se lanza sin sudo. Frecuencias de CPU/GPU por sysfs |
| H2 | Intervalo real entre líneas (lectura por pipe, 5 s): sin sudo mediana 106,5 ms (p95 108,4; máx 108,9; 9,37 muestras/s); con sudo mediana 113,7 ms (p95 118,2; máx 120,8; 8,71 muestras/s) | [V] | El periodo real **no** es 100 ms y depende del modo: se integra con las marcas de tiempo reales, no con Δt fijo |
| H3 | Las líneas llegan **una a una** por la tubería, con y sin `stdbuf` | [V] | La marca monotónica tomada al leer cada línea es válida. No hace falta `stdbuf` |
| H4 | Cada raíl trae dos valores (`3367mW/3371mW`). El segundo es la **media acumulada** desde que arrancó tegrastats: en el log `nosudo` empieza igual (3611/3611) y se mueve despacio (3571, 3543, 3520…) mientras el primero salta | [V] el comportamiento, [I] la interpretación | Solo se usa el primero (instantáneo) |
| H5 | INA3221: `hwmon1` (el número puede cambiar: se busca por `name=ina3221`). `in1/in2/in3` = tensión de VDD_IN / VDD_CPU_GPU_CV / VDD_SOC (VDD_IN ≈ 5072 mV); `curr1/2/3` = corriente en mA; resistencia de shunt 5 mΩ; `samples=512`; `update_interval=1`. **No hay `power*_input`**: P = V × I | [V] | El contraste con sysfs (validación d) calcula P = V × I |
| H6 | **Resolución**: el LSB del shunt es 40 µV (`in7`, mcd de pasos = 40) y con 5 mΩ son 8 mA (`curr4`, mcd = 8). 8 mA × 5,072 V = 40,6 mW. Coincide con los saltos de 40–41 mW de tegrastats y con que cada VDD_IN de `nosudo` equivale a un múltiplo de 8 mA (656,0 · 663,8 · 671,9 · 679,8… mA) | [V] los datos, [I] la causa | La resolución del instrumento es ≈ 40 mW (0,7 % de 5,6 W; 1,2 % de 3,3 W) |
| H7 | **Ritmo de actualización del sensor: no determinado.** `in1/curr1/curr2/curr3` no cambian en 1,7 s porque en reposo estable la corriente cae dentro del mismo escalón de 8 mA, no porque se actualicen despacio. `samples=512` sugiere promediado interno [I], quizá de cientos de ms | [V] el dato, [I] la hipótesis | Prueba nueva **d2** (respuesta a escalón, apartado 6). Si hay retardo τ, la energía de una ventana T se subestima ≈ τ/T |
| H8 | `in7` y `curr4` fluctúan ±20 % mientras los canales 1–3 están quietos | [V] | No se usan |
| H9 | Exigen sudo: debugfs del EMC (`/sys/kernel/debug` es `drwx------`), `jetson_clocks --show` ("Run as root") y `cpuinfo_cur_freq`. **No** exigen sudo: tegrastats (raíles), `nvpmodel -q`, cpufreq `scaling_*`, devfreq de la GPU, `tpc_pg_mask`, `nvpmodel_clk_cap/emc`, zonas térmicas, `pwm1`, `rpm`, `systemctl is-active` | [V] | Lo único que de verdad necesita root son 3 lecturas. Pero `estado_perfil.py` llama con `sudo -n` también a `nvpmodel -q` |
| H10 | Reglas sudo actuales: solo `(ALL : ALL) ALL` con contraseña (grupo sudo); `/etc/sudoers.d/` solo tiene README | [V] | Sin caché de sudo, `estado_perfil.leer_estado()` falla. Hay que decidir D9 |
| H11 | PyTorch 2.5.0a0 con CUDA, cuDNN 9.3.0, CC 8.7, TensorRT 10.3.0 (`fast_fp16` y `fast_int8` = True). **No** hay pycuda, cuda-python ni polygraphy. psutil 7.2.2 sí | [V] | D7: TensorRT con buffers y stream de PyTorch, sin instalar nada |
| H12 | Memoria unificada: `torch.cuda.mem_get_info` da 7620 MB de total, igual que la RAM del sistema | [V] | La RAM del sistema y la de la GPU son la misma bolsa |
| H13 | 20 matmul de 2048: eventos CUDA = 1279,11 ms; `perf_counter` **sin** sync = 3,41 ms; **con** sync = 1279,54 ms | [V] | Evidencia propia de la ejecución asíncrona. Esta cifra NO es un rendimiento válido: relojes sin fijar y escritorio activo |
| H14 | Estado actual de la placa = original: 7W (ID 3), `graphical.target`, `nvfancontrol` activo (pwm1 = 47), zona tj-thermal `enabled`, `mrq_rate_locked = 0`, CPU 729,6–960 MHz sin fijar | [V] | Coherente con `restore.sh` ejecutado a las 10:57 |

---

## 2. Decisiones de diseño

| ID | Decisión | Por qué | Necesita tu OK |
|---|---|---|---|
| D7 | No instalar pycuda ni cuda-python. TensorRT usa tensores de PyTorch como buffers y `torch.cuda.current_stream().cuda_stream` como stream | Mismo stream para eventos y TRT; no se toca la pila congelada | No |
| D8 | tegrastats **sin sudo**. Frecuencias de CPU (`scaling_cur_freq`) y GPU (`devfreq/17000000.gpu/cur_freq`) por sysfs, cada 0,5 s, en un hilo "Vigilante" | H1, H2: más muestras/s y menos coste | No |
| D9 | Regla sudoers limitada a 4 comandos de **solo lectura** (apartado 5) | H9, H10: un entrenamiento dura más que los 15 min de caché de sudo | **Sí** |
| D10 | Perfil base = el perfil de `perfiles.json` cuyas comprobaciones (`comparar_perfil`) salen todas OK contra el estado efectivo. El último `estado_<PERFIL>.json` solo sirve de contraste | Más estricto que "el JSON más reciente": 7W y NANO_EMU se distinguen por la frecuencia real del EMC | No (es una mejora sobre lo pedido) |
| D11 | `medir_inferencia(modo="ambos")` por defecto: dos pasadas y **una fila**. Pasada de latencia (eventos por iteración) → columnas `lat_*` y `n_iter`. Pasada de throughput (sync solo al final) → `throughput_mps`, `p_media_w` y energías | La energía medida con sync por iteración se infla: la GPU queda parada en cada sincronización (M1) | **Sí** |
| D12 | `run_id` incluye también `tamano_bc` y `kd` además de los 7 campos pedidos. Duplicado exacto de una fila OK/AVISO → error; tras INVALIDA/ABORTADA se permite repetir (el análisis toma la última fila) | Si `modelo` no codifica tamaño y KD, dos students distintos tendrían el mismo `run_id` (M2) | **Sí** |
| D13 | `sesiones.csv` con esquema propio (apartado 4.3) y función `iniciar_sesion()` que guarda la temperatura ambiente | El contexto común nombra `sesiones.csv` pero no define sus columnas | **Sí** |
| D14 | Latencia = eventos CUDA. Además se mide `perf_counter` con sync por iteración como control (no va al CSV) | Si el trabajo incluye CPU (TensorRT desde Python, postproceso), los eventos podrían quedarse cortos: el control lo detecta | No |
| D15 | Throttling = `AVISO`, y además columna `throttling = 1`. Se marcan `INVALIDA`: escritorio activo, perfil no válido al inicio o al final, tegrastats caído | El throttling no rompe la resta del reposo, pero el análisis puede filtrarlo | No |
| D16 | Dos pruebas más en la validación, sin tocar las 7 pedidas: **d2** (respuesta del sensor a un escalón de carga) y **h** (reposo medido con `medir.py` frente a `reposo_resumen.csv`, ±1 %) | H7; y h conecta P2 con P1 | No |
| D17 | `cpu_cores` = núcleos online del perfil (de `perfiles.json`). Las restricciones de `taskset` van en la cadena `perfil` | Es lo que dice el contexto común | No |
| D18 | Etapas: estadísticas solo de las observaciones con sync (1 de cada N). `total_s` de cada etapa = `media_ms × nº total de llamadas` [E]. `n` = observaciones medidas. Fila extra `total_extremo_a_extremo` con el tiempo real. N por defecto provisional = 10, se fija con la validación e/g | Con N = 1 todo es exacto; con N > 1 es una extrapolación y debe decirse | No |
| D19 | La integración admite un `desfase_s` (por defecto 0). Se fija tras la prueba d2 | H7 | No |

---

## 3. API pública

Un solo fichero, `medicion/medir.py`. Rutas relativas a su ubicación (`RAIZ = Path(__file__).resolve().parents[1]`). `import torch` perezoso (el parser debe funcionar en el PC sin GPU).

```python
# ---------- constantes ----------
VERSION: str
COLUMNAS_MEDICIONES: list[str]   # esquema exacto del contexto común
COLUMNAS_ETAPAS: list[str]       # run_id,fase,etapa,n,media_ms,p50_ms,p95_ms,total_s,porcentaje_total
COLUMNAS_SESIONES: list[str]     # ver 4.3

# ---------- 3.1 tegrastats ----------
@dataclass
class Muestra:
    t: float                       # time.monotonic() al leer la línea (s)
    fecha_txt: str                 # "12-02-2026 10:58:04", solo informativa (resolución 1 s)
    ram_usada_mb: int; ram_total_mb: int; swap_usada_mb: int
    cpu: list[tuple[float, int] | None]   # (uso %, MHz) por núcleo; None si "off"
    emc_pct: float | None; emc_mhz: int | None          # solo con sudo
    gr3d_pct: float; gr3d_mhz: int | None               # mhz solo con sudo
    temp_c: dict[str, float]       # cpu, gpu, tj, soc0, soc1, soc2
    p_mw: dict[str, int]           # VDD_IN, VDD_CPU_GPU_CV, VDD_SOC  (valor INSTANTÁNEO)
    p_media_acum_mw: dict[str, int]  # el segundo valor; se guarda pero NO se usa

def parsear_linea(texto: str) -> Muestra | None
    # Extrae por NOMBRE, no por posición. Tolera campos ausentes y temperaturas con 0-3 decimales.
def leer_log(ruta: str) -> list[Muestra]
    # Acepta logs de P1 (con cabecera '#') y logs propios (prefijo "<t_mono>\t").
    # En logs sin prefijo, t = None -> las funciones de energía exigen t.

class TegrastatsSampler:
    def __init__(self, intervalo_ms=100, ruta_log=None, usar_sudo=False, hueco_factor=3.0)
    def start(self) -> None          # error si ya hay otro tegrastats en marcha (pgrep)
    def stop(self) -> None           # SIGTERM, espera, sin zombis; también vía context manager y atexit
    muestras: list[Muestra]          # crece mientras corre
    def tasa_efectiva(self) -> float # muestras/s
    def huecos(self) -> list[tuple[float, float]]   # intervalos > hueco_factor x mediana
    def ultima(self) -> Muestra | None
    def vivo(self) -> bool           # False si tegrastats murió
    # Log: "<t_mono>\t<línea cruda>" por línea. El prefijo permite reproducir la alineación.

def integrar_trapecio(t, p_mw, t0, t1, desfase_s=0.0) -> tuple[float, float]
    # Devuelve (energía en mJ, cobertura 0-1). Interpola linealmente en los bordes.
    # Exige una muestra <= t0 y otra >= t1 (+desfase); si no, ValueError.

# ---------- 3.2 perfil y condiciones ----------
@dataclass
class Perfil:
    base: str; cadena: str; restricciones: dict    # {"cores": 4, "mem": "2g", "gpufrac": 0.5}
    esperado: dict                                 # fila de perfiles.json
    efectivo: dict                                 # salida de estado_perfil.leer_estado()
    comprobaciones: list[dict]; valido: bool
    p_reposo_w: float                              # de reposo_resumen.csv, por perfil base
    avisos: list[str]

def resolver_perfil(estricto=True) -> Perfil
    # 1) estado efectivo (importa estado_perfil.py por ruta; NUNCA llama a su main())
    # 2) comparar_perfil() contra cada perfil de perfiles.json -> base (D10)
    # 3) TFG_PERFIL: su primer campo debe ser el base, o ValueError. Sin TFG_PERFIL, cadena = base
    # 4) restricciones: "cores=N" contra os.sched_getaffinity; "mem=" contra memory.max del cgroup;
    #    "gpufrac=" contra TFG_GPU_FRAC. Lo que no se pueda comprobar se anota en avisos
    # 5) contraste con el estado_<BASE>.json más reciente (fecha) -> aviso si no cuadra

def comprobar_condiciones(perfil) -> list[str]
    # Escritorio inactivo (systemctl is-active display-manager), ventilador/jetson_clocks/tj
    # (ya incluidos en comparar_perfil) y sudo disponible. Devuelve banderas.

def iniciar_sesion(temp_ambiente_c=None, notas="", csv=None, aplicar_gpu_frac=True) -> Perfil
    # resolver_perfil + comprobar_condiciones + torch.cuda.set_per_process_memory_fraction(TFG_GPU_FRAC)
    # + una fila en sesiones.csv. Imprime avisos. Se llama una vez por proceso.

def esperar_enfriamiento(umbral_c=50.0, timeout_s=600, sampler=None) -> dict
    # {"temp_ini_c": float, "espera_s": float, "ok": bool}. Máximo de las zonas legibles
    # (cpu, gpu, soc0-2, tj). Usa el sampler si existe; si no, lee /sys/class/thermal.

class Vigilante:        # hilo interno, 2 Hz
    # Lee cur_freq de GPU y CPU (policy0/policy4), RSS (psutil) y la temperatura del sampler.
    # throttling = cpu_cur < 0.98 x esperado, gpu_cur < esperado, o T > 85 C
    # parada de seguridad: T > 95 C -> evento + _thread.interrupt_main() -> ParadaSeguridad

# ---------- 3.3 medición ----------
@dataclass
class ContextoMedida:
    fase: str                      # "train" | "infer"
    modelo: str; tamano_bc: int | None; kd: int | None
    runtime: str                   # "pytorch" | "tensorrt"
    precision: str                 # "fp32" | "fp16" | "int8"
    batch: int; repeticion: int; seed: int
    engine_mb: float | None = None
    cuda_extra_mb: float = 0.0     # memoria de GPU que PyTorch no ve (contexto de TensorRT)

class Ventana:                     # núcleo común de inferencia y entrenamiento
    def __init__(self, ctx, sampler=None, enfriar=True, umbral_c=50, desfase_s=0.0)
    # __enter__: estado inicial -> enfriamiento -> sampler (>= 2 s de colchón) -> Vigilante
    #            -> reset_peak_memory_stats -> synchronize -> t0
    # __exit__:  synchronize -> t1 -> espera 1 muestra posterior -> estado final -> métricas
    resultado: ResultadoMedicion   # disponible tras salir
    n_muestras: int                # lo fija quien usa la ventana (n_iter x batch)

@dataclass
class ResultadoMedicion:
    ...                            # todos los campos de las 36 columnas + extras no CSV
                                   # (rss_pico_mb, lat_wall_*, huecos, cobertura, comprobaciones)
    def fila_mediciones(self) -> dict
    def filas_etapas(self) -> list[dict]

def medir_inferencia(infer_fn, ctx, modo="ambos", calentamiento=50, min_iter=500, min_seg=10.0,
                     sampler=None, enfriar=True, csv=None) -> ResultadoMedicion
    # infer_fn(): sin argumentos, ejecuta UNA inferencia de un batch ya preparado.
    # "latencia":  e0.record(); infer_fn(); e1.record(); e1.synchronize() en cada iteración
    # "throughput": piloto de 20 iteraciones -> n = max(500, ceil(10.5 s / t_iter));
    #               bloque de n iteraciones, synchronize solo al final; se amplía si T < 10 s
    # "ambos": calentamiento -> pasada de latencia -> pasada de throughput; un solo sampler

class Etapas:
    def __init__(self, fase, sync_cada=10)
    def etapa(self, nombre)        # context manager. Sin anidar. Nombre libre; canónicos:
                                   # train: carga_datos, forward, forward_teacher, backward,
                                   #        optim_step, validacion · infer: preproceso, inferencia, postproceso
    # la llamada k-ésima (k % N == 0) se cronometra: synchronize al entrar y al salir + perf_counter
    # el resto solo se cuenta (sin sync, sin cronómetro)
    def __enter__/__exit__         # tiempo de principio a fin (con synchronize al salir)
    def resumen(self) -> list[dict]

def medir_etapas(fase, sync_cada=10) -> Etapas     # atajo del requisito del enunciado

# ---------- 3.4 CSV ----------
def generar_run_id(perfil, fase, modelo, tamano_bc, kd, runtime, precision, batch, repeticion) -> str
    # f"{fase}_{modelo}_{runtime}_{precision}_b{batch}_r{rep}_{sha1(todos los campos)[:8]}"
def escribir_medicion(fila: dict, ruta=None, duplicados="error") -> None
def escribir_etapas(filas: list[dict], ruta=None) -> None
def escribir_sesion(fila: dict, ruta=None) -> None
    # Las tres: fcntl.flock exclusivo sobre el propio fichero; cabecera creada DENTRO del bloqueo;
    # una sola write() por fila + fsync; si la cabecera existente no coincide -> error (no se toca);
    # claves desconocidas -> error; NaN/None -> celda vacía. ruta por defecto = RAIZ/resultados/<fichero>.csv
```

Excepciones propias: `CondicionInvalida`, `ParadaSeguridad`, `SamplerError`.

---

## 4. Valores que se escriben

### 4.1 Mapa de columnas de `mediciones.csv`

| Columna | Origen |
|---|---|
| `run_id` | `generar_run_id` |
| `timestamp` | ISO 8601 con zona, inicio de la ventana |
| `perfil` | cadena completa (`7W|cores=4|...`) |
| `nvpmodel_id`, `cpu_cores`, `cpu_mhz`, `gpu_mhz`, `emc_mhz` | `perfiles.json` (perfil base), comprobados con el estado efectivo (D17) |
| `modelo`, `tamano_bc`, `kd`, `runtime`, `precision`, `batch`, `repeticion`, `seed` | `ContextoMedida` |
| `n_iter` | iteraciones de la pasada de latencia (inferencia) · pasos cronometrados (entrenamiento) |
| `lat_*_ms` | eventos CUDA, percentiles con `numpy.percentile` (interpolación lineal). Entrenamiento: tiempo por paso en los pasos con sync |
| `throughput_mps` | `n × batch / T` de la pasada de throughput (muestras/s) |
| `p_media_w` | energía de la ventana / duración, en la pasada de throughput |
| `p_reposo_w` | `reposo_resumen.csv`, `VDD_IN_media_mw / 1000`, perfil base |
| `energia_muestra_mj` | `E_mJ / (n × batch)` |
| `energia_neta_muestra_mj` | `(E_mJ − p_reposo × T × 1000) / (n × batch)` |
| `ram_pico_mb` | máximo de `RAM usada` de tegrastats en la ventana (bruto, incluye ~475 MB base) |
| `cuda_max_alloc_mb` | `torch.cuda.max_memory_allocated` (con reset al inicio) + `cuda_extra_mb` |
| `engine_mb` | `ContextoMedida.engine_mb` |
| `temp_ini_c` | `esperar_enfriamiento` |
| `temp_max_c` | máximo de todas las zonas en la ventana |
| `throttling` | 0/1 |
| `estado`, `error` | 4.2 |

El RSS del proceso va en el objeto resultado y en la validación; el esquema no tiene columna para él.

### 4.2 Vocabulario de `estado`

- `OK`
- `AVISO:<c1>;<c2>`: medida utilizable con una condición dudosa. Banderas: `throttling`, `huecos_tegrastats`, `sin_sudo`, `temp_ini_alta`, `energia_en_modo_latencia`, `restriccion_no_verificada`
- `INVALIDA:<c1>;<c2>`: no usar. Banderas: `escritorio_activo`, `perfil_no_valido_ini`, `perfil_no_valido_fin`, `tegrastats_caido`, `ventana_corta`
- `ABORTADA:<causa>`: excepción o parada de seguridad; el texto va en `error`

### 4.3 `sesiones.csv`

`sesion_id,timestamp,host,perfil,temp_ambiente_c,escritorio,kernel,l4t,torch,tensorrt,git_commit,git_sucio,notas`

`git_sucio` = 1 si hay cambios sin subir en el repo al empezar (reproducibilidad).

---

## 5. Acceso a lo que exige sudo (D9)

**Qué hace falta:** `estado_perfil.leer_estado()` ejecuta `sudo -n` con 4 comandos de lectura. Sin caché de sudo fallan y el estado sale vacío.

**Opción A (recomendada): regla sudoers limitada.** Fichero `/etc/sudoers.d/tfg-medicion`, modo 0440:

```
eneko ALL=(root) NOPASSWD: /usr/sbin/nvpmodel -q, /usr/bin/jetson_clocks --show, /usr/bin/cat /sys/kernel/debug/bpmp/debug/clk/emc/rate, /usr/bin/cat /sys/kernel/debug/bpmp/debug/clk/emc/mrq_rate_locked
```

- Las rutas exactas se comprueban con `command -v` antes de escribir nada.
- Con argumentos fijados, sudo solo acepta esa línea exacta: `sudo cat /etc/shadow` sigue pidiendo contraseña.
- Se valida con `visudo -cf` antes de instalarla. Un error de sintaxis en sudoers puede dejarte sin sudo: por eso se valida primero y se deja una terminal con `sudo -s` abierta durante la instalación.
- Riesgo residual: cualquier proceso de `eneko` puede leer esas 4 cosas como root sin contraseña. Revelan relojes y modo de potencia, nada más.
- **Cómo deshacerlo:** `sudo rm /etc/sudoers.d/tfg-medicion`.

**Opción B: mantener la caché viva** desde el lanzador (`sudo -v` y un bucle `sudo -n true` cada 60 s en segundo plano hasta que termine la medida). No toca `/etc`, pero depende de que el lanzador lo haga bien y deja un proceso en segundo plano.

**Si no hay ninguna de las dos:** `medir.py` lo detecta al empezar (`sudo -n true`), marca `AVISO:sin_sudo` y verifica solo lo que se lee sin sudo (cpufreq, GPU, TPC, ventilador). Sin EMC real ni `jetson_clocks --show`, no se puede distinguir 7W de NANO_EMU, así que en ese caso el perfil exige `TFG_PERFIL` y no se valida el EMC.

Python **nunca** se ejecuta como root en ninguna opción.

---

## 6. Plan de pruebas

**Implementación (paso 3):**

| Parte | Prueba | Dónde |
|---|---|---|
| 3a | `tests/test_parser.py`: 4 formatos reales (P1 con sudo y cabecera `#`; paso 1 con sudo; paso 1 sin sudo; log propio con prefijo), valor instantáneo frente a media acumulada, núcleos `off`, huecos, trapecio con potencia constante (E = P·T exacta) y con rampa lineal | PC y Jetson |
| 3b | `medir_inferencia` con matmul: ≥ 500 iteraciones y ≥ 10 s, eventos frente a `perf_counter` | Jetson |
| 3c | `Etapas` con un bucle de juguete | Jetson |
| 3d | Energía, memoria, estado, enfriamiento, throttling (se fuerza con un umbral artificial bajo), parada de seguridad (umbral bajo) | Jetson |
| 3e | CSV: dos procesos escribiendo a la vez, cabecera, duplicados, esquema exacto | PC y Jetson |

**Validación (paso 4):** las 7 del enunciado más d2 y h.

- **d) Contraste del sensor.** Aviso de alcance: tegrastats y sysfs leen **el mismo** INA3221. d) valida la lectura, el parseo y la integración. No valida la exactitud absoluta del sensor: no hay medidor externo.
- **d2) Respuesta del sensor (nueva).** 5 s en reposo, 10 s de carga, 5 s en reposo, con sysfs a ~100 Hz y tegrastats a la vez. Resultado: retardo y tiempo de subida del sensor. Si el retardo τ es relevante, se fija `desfase_s`.
- **h) Coherencia con P1 (nueva).** 70 s en reposo medidos con `medir.py` en 7W y MAXN: VDD_IN medio frente a `reposo_resumen.csv` (5649,9 y 7453,9 mW), diferencia < 1 %.

Reparto por bloques de TPC, sin cambio respecto a lo pedido: bloque 7W (b-7W, e en 7W, d2, h-7W) → un reinicio → bloque MAXN (a, b-MAXN, c, d, e, f, g, h-MAXN).

---

## 7. Riesgos que ya conocemos

1. **Retardo del sensor (H7):** si es τ, la energía de una ventana T sale ≈ τ/T más baja (con τ = 0,4 s y T = 10 s, un 4 %). Las ventanas de 10 s y de 30 s de la prueba c) lo mostrarían solo en parte. La d2 lo mide.
2. **Resolución de 40 mW (H6):** en reposo de 5,6 W es un 0,7 %. Para un modelo pequeño con batch 1, la potencia neta puede ser de pocos escalones.
3. **Pico de RAM:** a ~9 muestras/s no se ve un pico que dure menos de ~110 ms. `ram_pico_mb` es un mínimo del pico real.
4. **TensorRT y `cuda_max_alloc_mb`:** PyTorch no ve la memoria del contexto de TensorRT. Se suma con `cuda_extra_mb`.
5. **Energía neta y temperatura:** el reposo de P1 se midió a 37–42 °C. Con carga la temperatura sube y la corriente de fuga con ella; esa diferencia queda dentro de la energía neta.
6. **p99 con pocas iteraciones:** con 500 iteraciones el p99 se apoya en 5 observaciones. Con modelos de milisegundos habrá miles; con modelos lentos, no.
7. **Parada de seguridad:** `interrupt_main()` no interrumpe una llamada CUDA bloqueada hasta que vuelve. Basta para un bucle de Python, no para un kernel colgado.
8. **Reposo de P1 medido con tegrastats con sudo** y aquí sin sudo (8,71 frente a 9,37 muestras/s). La diferencia de consumo del propio tegrastats debe ser mínima; la prueba h lo comprueba.
