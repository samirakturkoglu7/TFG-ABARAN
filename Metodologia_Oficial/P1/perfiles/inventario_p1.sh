#!/bin/bash
# EXP-P1 · Paso 1 · Inventario del entorno — SOLO LECTURA, no modifica el sistema.
# Uso (desde cualquier directorio):  bash perfiles/inventario_p1.sh
# Salida: resultados/inventario/inventario_EXP-P1_<fecha>.txt (ruta relativa a la raíz del repo)

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"          # raíz del repo, sin rutas absolutas fijas
mkdir -p "$RAIZ/resultados/inventario"
SALIDA="$RAIZ/resultados/inventario/inventario_EXP-P1_$(date +%Y%m%d_%H%M%S).txt"
sudo -v || exit 1                                  # pide la contraseña una sola vez
sec() { echo; echo "===== $1 ====="; }             # separador de sección

{
sec "0. FECHA Y SISTEMA"
date -Iseconds
tr -d '\0' < /proc/device-tree/model; echo
uname -a
grep PRETTY_NAME /etc/os-release
echo "commit del repo: $(git -C "$RAIZ" rev-parse --short HEAD 2>&1)"

sec "1. L4T / JETPACK"
cat /etc/nv_tegra_release
dpkg-query -W -f='${Package} ${Version}\n' nvidia-jetpack nvidia-l4t-core 2>&1

sec "2. CUDA / cuDNN / TensorRT (paquetes)"
/usr/local/cuda/bin/nvcc --version 2>&1 | tail -n 2
ls -ld /usr/local/cuda*
dpkg-query -W -f='${Package} ${Version}\n' | grep -Ei '^(libcudnn|cudnn|tensorrt|libnvinfer[0-9]|libnvinfer-bin|python3-libnvinfer|cuda-toolkit|cuda-runtime)'
ls /usr/src/tensorrt/bin/ 2>&1

sec "3. PYTHON / PYTORCH / TENSORRT (Python)"
which python3; python3 --version
python3 - << 'PY'
# Versiones vistas desde Python (las que usarán los scripts de las fases siguientes)
try:
    import torch
    print("torch", torch.__version__, "| CUDA", torch.version.cuda,
          "| disponible", torch.cuda.is_available(), "| cuDNN", torch.backends.cudnn.version())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("GPU", p.name, "| CC", f"{p.major}.{p.minor}", "| SMs", p.multi_processor_count,
              "| mem_total_MB", p.total_memory // 2**20)
except Exception as e:
    print("ERROR torch:", e)
for mod in ("tensorrt", "numpy", "onnx", "onnxruntime"):
    try:
        m = __import__(mod); print(mod, m.__version__)
    except Exception as e:
        print(f"ERROR {mod}:", e)
PY

sec "4. nvpmodel.conf — modos definidos"
ls -l /etc/nvpmodel.conf
grep -nE '< *POWER_MODEL|PM_CONFIG' /etc/nvpmodel.conf
sec "4b. nvpmodel.conf completo (sin comentarios ni líneas vacías)"
grep -vE '^\s*(#|$)' /etc/nvpmodel.conf

sec "5. Modo actual y estado de relojes (jetson_clocks --show es solo lectura)"
sudo nvpmodel -q --verbose
sudo jetson_clocks --show
echo "-- ¿Existe un --store previo de jetson_clocks?"
ls -l "$HOME/l4t_dfs.conf" 2>&1
sudo ls -l /root/l4t_dfs.conf 2>&1

sec "6. CPU"
lscpu
echo "online:  $(cat /sys/devices/system/cpu/online)"
echo "offline: $(cat /sys/devices/system/cpu/offline)"
echo "present: $(cat /sys/devices/system/cpu/present)"
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  echo "--- $p"
  for f in related_cpus affected_cpus scaling_driver scaling_governor scaling_available_governors \
           cpuinfo_min_freq cpuinfo_max_freq scaling_min_freq scaling_max_freq scaling_cur_freq \
           scaling_available_frequencies; do
    printf '%-30s %s\n' "$f" "$(cat "$p/$f" 2>&1)"
  done
done

sec "7. GPU (devfreq)"
ls /sys/class/devfreq/
for d in /sys/class/devfreq/*gpu*; do
  echo "--- $d -> $(readlink -f "$d")"
  for f in governor available_governors min_freq max_freq cur_freq available_frequencies; do
    printf '%-25s %s\n' "$f" "$(cat "$d/$f" 2>&1)"
  done
done
echo "-- Nodos relacionados con TPC:"
sudo find /sys/devices -maxdepth 6 -iname '*tpc*' 2>/dev/null | head -20

sec "8. EMC (controlador de memoria)"
ls -l /sys/kernel/nvpmodel_clk_cap/ 2>&1
for f in /sys/kernel/nvpmodel_clk_cap/*; do echo "$f = $(sudo cat "$f" 2>&1)"; done
sudo ls /sys/kernel/debug/bpmp/debug/clk/emc/ 2>&1
for f in rate min_rate max_rate mrq_rate_locked; do
  echo "clk/emc/$f = $(sudo cat /sys/kernel/debug/bpmp/debug/clk/emc/$f 2>&1)"
done
echo "possible_rates: $(sudo cat /sys/kernel/debug/bpmp/debug/emc/possible_rates 2>&1)"

sec "9. cgroups"
echo "tipo /sys/fs/cgroup: $(stat -fc %T /sys/fs/cgroup/)   (cgroup2fs = v2)"
echo "controllers: $(cat /sys/fs/cgroup/cgroup.controllers 2>&1)"
echo "subtree_control: $(cat /sys/fs/cgroup/cgroup.subtree_control 2>&1)"
systemctl --version | head -1
docker --version 2>&1

sec "10. Memoria y swap"
free -m
swapon --show
echo "nvzramconfig: $(systemctl is-enabled nvzramconfig 2>&1) / $(systemctl is-active nvzramconfig 2>&1)"

sec "11. Ventilador"
echo "nvfancontrol: $(systemctl is-active nvfancontrol 2>&1) / $(systemctl is-enabled nvfancontrol 2>&1)"
grep -vE '^\s*(#|$)' /etc/nvfancontrol.conf 2>&1 | head -60
for h in /sys/class/hwmon/hwmon*; do
  echo "$h name=$(cat "$h/name" 2>/dev/null) :: $(ls "$h" | grep -E '^(pwm|fan|rpm)' | tr '\n' ' ')"
  [ -e "$h/pwm1" ] && echo "   pwm1 = $(cat "$h/pwm1")"
  [ -e "$h/rpm" ]  && echo "   rpm  = $(cat "$h/rpm")"
done

sec "12. Sensores de potencia (INA3221) y tegrastats"
for h in /sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*; do
  echo "--- $h"
  for l in "$h"/in*_label; do echo "$(basename "$l") = $(cat "$l")"; done
done
sudo timeout 3 tegrastats --interval 1000
tegrastats --help 2>&1 | head -30

sec "13. Temperaturas (miligrados)"
for z in /sys/class/thermal/thermal_zone*; do echo "$(cat "$z/type") $(cat "$z/temp")"; done

sec "14. Almacenamiento"
df -h / "$HOME"
lsblk -o NAME,SIZE,TYPE,TRAN,MOUNTPOINT,MODEL
echo "raíz montada desde: $(findmnt -n -o SOURCE /)"

sec "15. Entorno gráfico y carga actual"
echo "target: $(systemctl get-default)"
echo "gdm3: $(systemctl is-active gdm3 2>&1)  display-manager: $(systemctl is-active display-manager 2>&1)"
uptime
ps -eo pid,comm,%cpu,%mem --sort=-%cpu | head -15
} 2>&1 | tee "$SALIDA"

echo; echo "Inventario guardado en: $SALIDA"
