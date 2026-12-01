#!/bin/bash
# EXP-P1 · Paso 2 · Guardar el ESTADO ORIGINAL de la placa (punto de retorno de toda la campaña)
# No modifica la configuración del sistema: solo lee y escribe ficheros dentro del repo.
# Uso:   bash perfiles/paso2_preparar.sh [--forzar]
#   --forzar  sobrescribe un estado original ya guardado (no usar salvo que sepas por qué)
# Salida: perfiles/estado_original/{estado_original.json, l4t_dfs.conf, nvpmodel.conf.bak, ...}

set -u
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$RAIZ/perfiles/estado_original"
FORZAR=0; [ "${1:-}" = "--forzar" ] && FORZAR=1

# 1) Estructura de carpetas de la fase P1 (RAIZ = carpeta P1; si ya existen, no pasa nada)
mkdir -p "$RAIZ"/{perfiles,resultados/tegrastats,resultados/inventario,analisis}

# 2) Protección: el estado original se guarda UNA vez. Si se repitiera tras aplicar un perfil,
#    se guardaría el perfil como si fuera el original y se perdería el punto de retorno.
if [ -f "$DEST/l4t_dfs.conf" ] && [ $FORZAR -eq 0 ]; then
  echo "ERROR: ya existe $DEST/l4t_dfs.conf. No se sobrescribe (usa --forzar solo si sabes por qué)."
  exit 1
fi
mkdir -p "$DEST"
sudo -v || exit 1

# 3) Modo nvpmodel actual. jetson_clocks --store NO lo guarda, por eso se guarda aparte.
#    "nvpmodel -q" imprime "NV Power Mode: <nombre>" y en la línea siguiente el ID.
Q=$(sudo nvpmodel -q 2>&1)
MODO_ID=$(echo "$Q" | tail -n 1 | tr -d '[:space:]')
MODO_NOMBRE=$(echo "$Q" | grep -o 'NV Power Mode: .*' | sed 's/NV Power Mode: //' | tr -d '[:space:]')
if ! [[ "$MODO_ID" =~ ^[0-9]+$ ]]; then
  echo "ERROR: no se pudo leer el ID del modo nvpmodel. Salida:"; echo "$Q"; exit 1
fi

# 4) Relojes: jetson_clocks --store guarda en un fichero los límites y gobernadores actuales
#    de CPU, GPU y EMC. Más tarde, "jetson_clocks --restore <fichero>" los repone.
sudo jetson_clocks --store "$DEST/l4t_dfs.conf"
if [ ! -s "$DEST/l4t_dfs.conf" ]; then
  echo "ERROR: jetson_clocks --store no creó $DEST/l4t_dfs.conf. Mira 'jetson_clocks --help'."; exit 1
fi
sudo chown "$(id -u):$(id -g)" "$DEST/l4t_dfs.conf"     # que el fichero sea tuyo, no de root
jetson_clocks --help > "$DEST/jetson_clocks_help.txt" 2>&1 || sudo jetson_clocks --help > "$DEST/jetson_clocks_help.txt" 2>&1

# 5) Fotos completas del estado (texto) para el informe
sudo jetson_clocks --show      > "$DEST/jetson_clocks_show.txt" 2>&1
sudo nvpmodel -q --verbose     > "$DEST/nvpmodel_q_verbose.txt" 2>&1

# 6) Copia de seguridad de /etc/nvpmodel.conf (es un enlace: se copia el fichero real)
#    y su hash SHA-256, para poder demostrar más adelante que no se ha modificado.
NVP_REAL=$(readlink -f /etc/nvpmodel.conf)
cp -L /etc/nvpmodel.conf "$DEST/nvpmodel.conf.bak"
NVP_SHA=$(sha256sum "$NVP_REAL" | cut -d' ' -f1)

# 7) Ventilador. El número hwmonN puede cambiar entre arranques: se busca por nombre ("pwmfan").
PWM_DIR=$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")
PWM_VAL=$(cat "$PWM_DIR/pwm1")
TACH_DIR=$(dirname "$(grep -l '^pwm_tach$' /sys/class/hwmon/hwmon*/name | head -n 1)")
RPM_VAL=$(cat "$TACH_DIR/rpm" 2>/dev/null || echo "")
FAN_ACTIVO=$(systemctl is-active nvfancontrol 2>&1)
FAN_HABILITADO=$(systemctl is-enabled nvfancontrol 2>&1)

# 8) Otros valores que nvpmodel repone al cambiar de modo (se guardan para comprobar el restore)
EMC_CAP=$(cat /sys/kernel/nvpmodel_clk_cap/emc)
TPC_MASK=$(cat /sys/devices/platform/gpu.0/tpc_pg_mask 2>/dev/null || cat /sys/devices/platform/bus@0/17000000.gpu/tpc_pg_mask)
CPUS_ONLINE=$(cat /sys/devices/system/cpu/online)

# 9) Paquetes Python (pip) para reproducibilidad: PyTorch no viene de apt, la congelación de apt no lo cubre
python3 -m pip freeze > "$DEST/pip_freeze.txt" 2>&1

# 10) Resumen en JSON (se genera con Python para que el formato sea siempre válido)
python3 - "$DEST/estado_original.json" << PY
import json, sys, datetime
d = {
  "experimento": "EXP-P1",
  "fecha": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
  "nvpmodel": {"id": int("$MODO_ID"), "nombre": "$MODO_NOMBRE",
               "conf_real": "$NVP_REAL", "conf_sha256": "$NVP_SHA"},
  "cpus_online": "$CPUS_ONLINE",
  "emc_cap_hz": int("$EMC_CAP"),
  "tpc_pg_mask": "$TPC_MASK",
  "ventilador": {"nvfancontrol_activo": "$FAN_ACTIVO", "nvfancontrol_habilitado": "$FAN_HABILITADO",
                 "pwm1": int("$PWM_VAL"), "rpm": "$RPM_VAL"},
  "ficheros": ["l4t_dfs.conf", "jetson_clocks_show.txt", "nvpmodel_q_verbose.txt",
               "nvpmodel.conf.bak", "jetson_clocks_help.txt", "pip_freeze.txt"]
}
json.dump(d, open(sys.argv[1], "w"), indent=2, ensure_ascii=False)
PY

echo "=== Estado original guardado en $DEST ==="
cat "$DEST/estado_original.json"
echo
echo "=== Opciones de jetson_clocks (para decidir el ventilador en el paso 4) ==="
cat "$DEST/jetson_clocks_help.txt"
