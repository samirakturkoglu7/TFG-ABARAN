#!/usr/bin/env bash
# =============================================================================
# EXP-P2 · Paso 1 · Inventario del entorno de medida (SOLO LECTURA)
# Ubicación: Metodologia_Oficial/P2/scripts/p2_paso1_entorno.sh
#
# Qué hace: comprueba qué puede leer un usuario normal y qué exige sudo
# (tegrastats, INA3221 en sysfs, estado efectivo del perfil), mide la
# resolución y el ritmo de actualización del INA3221 y comprueba PyTorch,
# TensorRT, pycuda y cuda-python. NO modifica nada del sistema: sudo se usa
# solo para LEER (cat, tegrastats, nvpmodel -q, jetson_clocks --show).
#
# Uso:   bash P2/scripts/p2_paso1_entorno.sh      (desde Metodologia_Oficial)
# Salida: P2/resultados/entorno/entorno_paso1_<fecha>.txt (+ 2 logs de tegrastats)
# =============================================================================
VERSION="P2-1-v2"
set -u

# --- Rutas relativas a la ubicación del script (nunca absolutas) -------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M="$(cd "$SCRIPT_DIR/../.." && pwd)"          # .../Metodologia_Oficial
P1="$M/P1"
OUTDIR="$M/P2/resultados/entorno"
mkdir -p "$OUTDIR"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$OUTDIR/entorno_paso1_${TS}.txt"
LOG_NOSUDO="$OUTDIR/tegrastats_nosudo_${TS}.log"
LOG_SUDO="$OUTDIR/tegrastats_sudo_${TS}.log"

# Todo lo que se imprime va también al fichero de salida
exec > >(tee -a "$OUT") 2>&1

sec() { echo; echo "==================== $* ===================="; }
# runsh "<comando>": muestra el comando, su salida y su código de retorno
runsh() { echo "\$ $1"; bash -c "$1"; echo "[rc=$?]"; }

# Lee un fichero: primero sin sudo, si falla con sudo -n. Imprime permisos.
leer() {
  local f="$1" v
  local perm; perm="$(stat -c '%A %U:%G' "$f" 2>/dev/null || echo '?')"
  if v="$(timeout 2 cat "$f" 2>&1 | head -c 200 | tr '\n' ' ')" && \
     timeout 2 cat "$f" >/dev/null 2>&1; then
    echo "  [SIN_SUDO_OK] $f ($perm) = $v"
  else
    if [ "$SUDO_OK" = 1 ] && v="$(sudo -n timeout 2 cat "$f" 2>&1 | head -c 200 | tr '\n' ' ')" && \
       sudo -n timeout 2 cat "$f" >/dev/null 2>&1; then
      echo "  [EXIGE_SUDO]  $f ($perm) = $v"
    else
      echo "  [ILEGIBLE]    $f ($perm) : $v"
    fi
  fi
}

sec "EXP-P2 Paso 1 · $VERSION · $(date '+%Y-%m-%d %H:%M:%S')"
runsh "hostname; uname -r; whoami; id"
runsh "head -n 1 /etc/nv_tegra_release"
runsh "systemctl get-default; systemctl is-active display-manager 2>&1; uptime"

echo
echo "Se pide la contraseña de sudo UNA vez. Solo se usa para LEER, no para cambiar nada."
if sudo -v; then SUDO_OK=1; else SUDO_OK=0; echo "AVISO: sin sudo; se omiten las lecturas con sudo"; fi

# -----------------------------------------------------------------------------
sec "1. TEGRASTATS: ¿da los raíles VDD_* sin sudo?"
runsh "command -v tegrastats; ls -l \"\$(command -v tegrastats)\""
runsh "pgrep -a tegrastats || echo 'ninguna instancia previa de tegrastats en marcha'"
runsh "tegrastats --help 2>&1 | head -n 30"

echo "--- 5 s SIN sudo, intervalo 100 ms -> $LOG_NOSUDO"
timeout 5 tegrastats --interval 100 > "$LOG_NOSUDO" 2>&1; echo "[rc=$?] (124 = cortado por timeout, normal)"
echo "lineas=$(wc -l < "$LOG_NOSUDO")  lineas_con_VDD_IN=$(grep -c VDD_IN "$LOG_NOSUDO")"
head -n 2 "$LOG_NOSUDO"

if [ "$SUDO_OK" = 1 ]; then
  echo "--- 5 s CON sudo, intervalo 100 ms -> $LOG_SUDO"
  sudo -n timeout 5 tegrastats --interval 100 > "$LOG_SUDO" 2>&1; echo "[rc=$?] (124 = normal)"
  echo "lineas=$(wc -l < "$LOG_SUDO")  lineas_con_VDD_IN=$(grep -c VDD_IN "$LOG_SUDO")"
  head -n 2 "$LOG_SUDO"
  echo "--- Diferencia de campos (tokens) entre ambos logs"
  python3 - "$LOG_NOSUDO" "$LOG_SUDO" <<'PY'
import re, sys
def tokens(ruta):
    s = set()
    with open(ruta, errors="replace") as fh:
        for linea in fh:
            s |= set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", linea))
    return s
a, b = tokens(sys.argv[1]), tokens(sys.argv[2])
print("solo CON sudo:", sorted(b - a))
print("solo SIN sudo:", sorted(a - b))
print("comunes      :", sorted(a & b))
PY
fi

echo "--- ¿Llegan las líneas de tegrastats una a una por una tubería (pipe) o a bloques?"
echo "    (decide si la marca de tiempo monotónica al leer cada línea es fiable)"
python3 - "$SUDO_OK" <<'PY'
import os, select, shutil, statistics, subprocess, sys, time

def prueba(nombre, cmd, dur=6.0):
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    except Exception as e:
        print(f"{nombre}: ERROR {e}"); return
    fd = p.stdout.fileno(); buf = b""; llegadas = []; lecturas = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < dur:
        r, _, _ = select.select([fd], [], [], 0.5)
        if not r:
            continue
        trozo = os.read(fd, 65536)
        if not trozo:
            break
        ahora = time.monotonic(); buf += trozo; n = 0
        while b"\n" in buf:
            linea, buf = buf.split(b"\n", 1)
            llegadas.append((ahora, linea)); n += 1
        lecturas.append(n)
    p.terminate()
    try:
        p.wait(3)
    except subprocess.TimeoutExpired:
        p.kill()
    datos = [(t, l) for t, l in llegadas if b"VDD_IN" in l]
    if len(datos) < 3:
        print(f"{nombre}: {len(llegadas)} líneas, {len(datos)} con VDD_IN -> sin datos suficientes")
        for _, l in llegadas[:3]:
            print("   ", l.decode(errors="replace")[:160])
        return
    dt = [(b[0] - a[0]) * 1000 for a, b in zip(datos, datos[1:])]
    dur_real = datos[-1][0] - datos[0][0]
    print(f"{nombre}: lineas_VDD={len(datos)} muestras/s={(len(datos)-1)/dur_real:.2f} "
          f"intervalo_ms mediana={statistics.median(dt):.1f} min={min(dt):.1f} "
          f"p95={sorted(dt)[int(0.95*(len(dt)-1))]:.1f} max={max(dt):.1f} "
          f"lineas_por_lectura_max={max(lecturas)}  (1 = llegan una a una)")

sudo_ok = sys.argv[1] == "1"
prueba("pipe SIN sudo", ["tegrastats", "--interval", "100"])
if sudo_ok:
    prueba("pipe CON sudo", ["sudo", "-n", "tegrastats", "--interval", "100"])
    if shutil.which("stdbuf"):
        prueba("pipe CON sudo + stdbuf -oL", ["sudo", "-n", "stdbuf", "-oL", "tegrastats", "--interval", "100"])
PY
runsh "pgrep -a tegrastats || echo 'OK: no queda ningún tegrastats en marcha'"

# -----------------------------------------------------------------------------
sec "2. SENSOR INA3221 en sysfs (hwmon)"
for h in /sys/class/hwmon/hwmon*; do
  echo "$h -> $(realpath "$h") : name=$(cat "$h/name" 2>/dev/null)"
done
runsh "ls -d /sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon* 2>&1"

INA_INPUTS=()
for h in /sys/class/hwmon/hwmon*; do
  [ "$(cat "$h/name" 2>/dev/null)" = "ina3221" ] || continue
  echo "--- $h (ina3221): ficheros, permisos y valor"
  ls -l "$h/" 2>&1 | grep -vE '^total'
  for f in "$h"/in*_label "$h"/in*_input "$h"/curr*_input "$h"/power*_input \
           "$h"/*crit* "$h"/*max* "$h"/update_interval "$h"/samples "$h"/shunt*; do
    [ -f "$f" ] && leer "$f"
  done
  for f in "$h"/in[0-9]_input "$h"/curr[0-9]_input "$h"/power[0-9]_input; do
    [ -r "$f" ] && INA_INPUTS+=("$f")
  done
done

if [ "${#INA_INPUTS[@]}" -gt 0 ]; then
  echo "--- Resolución y ritmo de actualización (300 lecturas cada 5 ms por fichero, sin sudo)"
  python3 - "${INA_INPUTS[@]}" <<'PY'
import sys, time, statistics, math
from functools import reduce
for f in sys.argv[1:]:
    vals, ts = [], []
    try:
        for _ in range(300):
            with open(f) as fh:
                vals.append(int(fh.read().strip()))
            ts.append(time.monotonic())
            time.sleep(0.005)
    except Exception as e:
        print(f"{f}: ERROR {type(e).__name__}: {e}")
        continue
    u = sorted(set(vals))
    pasos = [b - a for a, b in zip(u, u[1:])]
    mcd = reduce(math.gcd, pasos) if pasos else None
    cambios = [ts[i] for i in range(1, len(vals)) if vals[i] != vals[i - 1]]
    huecos = [b - a for a, b in zip(cambios, cambios[1:])]
    med = statistics.median(huecos) * 1000 if huecos else float("nan")
    print(f"{f}: n={len(vals)} dur={ts[-1]-ts[0]:.2f}s min={min(vals)} max={max(vals)} "
          f"media={statistics.mean(vals):.1f} distintos={len(u)} paso_min={min(pasos) if pasos else 'NA'} "
          f"mcd_pasos={mcd} cambios={len(cambios)} intervalo_entre_cambios_mediana_ms={med:.1f}")
PY
else
  echo "AVISO: no se ha encontrado ningún ina3221 legible en /sys/class/hwmon"
fi

# -----------------------------------------------------------------------------
sec "3. ESTADO EFECTIVO: qué lecturas exigen sudo"
echo "--- Rutas que usan los scripts de P1 (perfiles/*.py, perfiles/*.sh)"
mapfile -t RUTAS < <(grep -ohE '/(sys|proc|etc|var)/[A-Za-z0-9_./*:@+-]+' \
                     "$P1"/perfiles/*.py "$P1"/perfiles/*.sh 2>/dev/null | sed 's#/*$##' | sort -u)
printf '  %s\n' "${RUTAS[@]}"
echo "--- Prueba de lectura de cada ruta (globs expandidos, máx. 12 por patrón)"
shopt -s nullglob
for p in "${RUTAS[@]}"; do
  case "$p" in *trigger*|*sysrq*) echo "  [OMITIDA] $p"; continue;; esac
  n=0
  for f in $p; do
    [ -f "$f" ] || continue
    leer "$f"; n=$((n+1)); [ $n -ge 12 ] && break
  done
  [ $n -eq 0 ] && echo "  [NO_ES_FICHERO o NO_EXISTE sin sudo] $p"
done
shopt -u nullglob

echo "--- debugfs (EMC)"
runsh "ls -ld /sys/kernel/debug"
runsh "ls /sys/kernel/debug/bpmp/debug/clk/emc/ 2>&1 | head"
if [ "$SUDO_OK" = 1 ]; then
  runsh "sudo -n ls /sys/kernel/debug/bpmp/debug/clk/emc/ 2>&1 | head -n 20"
  for f in rate min_rate max_rate mrq_rate_locked; do
    runsh "sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/$f 2>&1"
  done
fi

echo "--- nvpmodel -q y jetson_clocks --show (ambos solo leen)"
runsh "nvpmodel -q 2>&1 | tail -n 5"
[ "$SUDO_OK" = 1 ] && runsh "sudo -n nvpmodel -q 2>&1 | tail -n 5"
runsh "jetson_clocks --show 2>&1 | head -n 40"
[ "$SUDO_OK" = 1 ] && runsh "sudo -n jetson_clocks --show 2>&1 | head -n 40"

echo "--- devfreq (GPU y otros), CPU, zonas térmicas, ventilador"
for d in /sys/class/devfreq/*; do
  echo "  $d -> $(realpath "$d")"
  for f in cur_freq min_freq max_freq governor available_frequencies; do [ -f "$d/$f" ] && leer "$d/$f"; done
done
for c in /sys/devices/system/cpu/cpufreq/policy*; do
  for f in affected_cpus scaling_cur_freq cpuinfo_cur_freq scaling_min_freq scaling_max_freq scaling_governor; do
    [ -f "$c/$f" ] && leer "$c/$f"
  done
done
leer /sys/devices/system/cpu/online
for z in /sys/class/thermal/thermal_zone*; do
  echo "  $z type=$(cat "$z/type" 2>/dev/null) temp=$(cat "$z/temp" 2>/dev/null) mode=$(cat "$z/mode" 2>&1)"
done
for h in /sys/class/hwmon/hwmon*; do
  n="$(cat "$h/name" 2>/dev/null)"
  case "$n" in *fan*|*pwm*) echo "  ventilador $h name=$n"; for f in "$h"/pwm* "$h"/rpm "$h"/fan*_input; do [ -f "$f" ] && leer "$f"; done;; esac
done
runsh "systemctl is-active nvfancontrol 2>&1; systemctl is-enabled nvfancontrol 2>&1"

echo "--- estado_perfil.py de P1 (sin sudo; se ejecuta en un directorio temporal)"
runsh "grep -nE 'add_argument|argv|open\\(.*[\"\\x27]w' \"$P1/perfiles/estado_perfil.py\" | head -n 30"
TMPD="$(mktemp -d)"
runsh "cd \"$TMPD\" && timeout 30 python3 \"$P1/perfiles/estado_perfil.py\" --help 2>&1 | head -n 30"
runsh "cd \"$TMPD\" && timeout 30 python3 \"$P1/perfiles/estado_perfil.py\" 2>&1 | head -n 80"
runsh "ls -la \"$TMPD\""
rm -rf "$TMPD"
echo "--- ¿Ha cambiado algo en P1? (debe salir vacío)"
runsh "cd \"$M\" && git status --porcelain P1"

echo "--- Reglas sudo actuales del usuario"
[ "$SUDO_OK" = 1 ] && runsh "sudo -n -l 2>&1"
runsh "ls -l /etc/sudoers.d/ 2>&1"

# -----------------------------------------------------------------------------
sec "4. PYTHON: PyTorch, TensorRT, pycuda, cuda-python, psutil"
runsh "python3 --version; pip3 list 2>/dev/null | grep -iE 'torch|tensorrt|cuda|pycuda|psutil|numpy|onnx|polygraphy|filelock'"
runsh "ls -l /usr/src/tensorrt/bin/trtexec 2>&1"
python3 - <<'PY'
import sys, time
print("python", sys.version.split()[0], sys.executable)

def chk(nombre, fn):
    try:
        print(f"{nombre:28s} -> {fn()}")
    except Exception as e:
        print(f"{nombre:28s} -> ERROR {type(e).__name__}: {e}")

chk("numpy", lambda: __import__("numpy").__version__)
chk("psutil", lambda: __import__("psutil").__version__)

try:
    import torch
    print("torch", torch.__version__, "| torch.version.cuda", torch.version.cuda)
    chk("cuda.is_available", torch.cuda.is_available)
    chk("cudnn.version", torch.backends.cudnn.version)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} CC {p.major}.{p.minor} SM={p.multi_processor_count} total_memory_MB={p.total_memory/2**20:.0f}")
        chk("mem_get_info (libre,total) MB", lambda: tuple(round(x/2**20) for x in torch.cuda.mem_get_info()))
        # Prueba de CUDA events frente a perf_counter con sincronización
        a = torch.randn(2048, 2048, device="cuda"); b = torch.randn(2048, 2048, device="cuda")
        for _ in range(10): a @ b
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter(); e0.record()
        for _ in range(20): a @ b
        e1.record(); t_sin_sync = time.perf_counter() - t0
        torch.cuda.synchronize(); t_con_sync = time.perf_counter() - t0
        print(f"20 matmul 2048: CUDA events={e0.elapsed_time(e1):.2f} ms | perf_counter SIN sync={t_sin_sync*1000:.2f} ms | CON sync={t_con_sync*1000:.2f} ms")
        chk("max_memory_allocated MB", lambda: round(torch.cuda.max_memory_allocated()/2**20, 1))
        chk("max_memory_reserved MB", lambda: round(torch.cuda.max_memory_reserved()/2**20, 1))
        chk("set_per_process_memory_fraction", lambda: (torch.cuda.set_per_process_memory_fraction(1.0), "existe")[1])
except Exception as e:
    print("torch -> ERROR", type(e).__name__, e)

try:
    import tensorrt as trt
    print("tensorrt", trt.__version__)
    lg = trt.Logger(trt.Logger.WARNING)
    bld = trt.Builder(lg)
    chk("trt fast_fp16 / fast_int8", lambda: (bld.platform_has_fast_fp16, bld.platform_has_fast_int8))
except Exception as e:
    print("tensorrt -> ERROR", type(e).__name__, e)

def _pycuda():
    import pycuda, pycuda.driver as drv
    drv.init()
    return f"{pycuda.VERSION_TEXT}, dispositivos={drv.Device.count()}"
chk("pycuda", _pycuda)

def _cudapython():
    from cuda import cudart
    err, v = cudart.cudaRuntimeGetVersion()
    return f"cudart runtime={v} err={err}"
chk("cuda-python (cuda.cudart)", _cudapython)
chk("cuda.bindings", lambda: __import__("cuda.bindings", fromlist=["x"]).__version__)
chk("polygraphy", lambda: __import__("polygraphy").__version__)
PY

# -----------------------------------------------------------------------------
sec "5. MEMORIA DEL SISTEMA"
runsh "free -m; swapon --show; grep -E 'MemTotal|MemAvailable|CmaTotal|CmaFree' /proc/meminfo"

sec "FIN · $VERSION · $(date '+%Y-%m-%d %H:%M:%S')"
echo "Salida guardada en: $OUT"
echo "Logs de tegrastats: $LOG_NOSUDO  y  $LOG_SUDO"
echo "SIGUIENTE: cd \"$M\" && git add P2/resultados/entorno && git commit -m 'EXP-P2 paso 1: entorno' && git push"
sleep 1
