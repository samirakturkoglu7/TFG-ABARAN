#!/bin/bash
# EXP-P1 · Devuelve la placa al estado ORIGINAL guardado en el paso 2 y lo verifica.   (versión 2, paso 4c)
#
# Uso:    bash perfiles/restore.sh
# Salida: 0 = restaurado y verificado | 1 = discrepancias | 2 = error | 3 = hace falta reiniciar
#
# MODIFICA EL SISTEMA (lo devuelve a como estaba):
#   - desbloquea relojes y EMC (jetson_clocks --restore)
#   - modo nvpmodel original (repone núcleos, límites, TPC y límite del EMC)
#   - relojes originales (jetson_clocks --restore de nuevo, ya con el modo correcto)
#   - zona térmica tj-thermal activada y ventilador como estaba (nvfancontrol o pwm1 original)
#
# Por qué se desbloquea antes de nvpmodel (paso 4c): con la frecuencia del EMC bloqueada,
# nvpmodel no consigue reponer el límite del EMC.

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
ORIG="$DIR/estado_original"
if [ ! -f "$ORIG/estado_original.json" ] || [ ! -f "$ORIG/l4t_dfs.conf" ]; then
  echo "ERROR: falta el estado original en $ORIG (paso 2)."; exit 2
fi
sudo -v || exit 2

eval "$(python3 - "$ORIG/estado_original.json" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f'MODO_ID={d["nvpmodel"]["id"]}')
print(f'FAN_ACTIVO={d["ventilador"]["nvfancontrol_activo"]}')
print(f'PWM_ORIG={d["ventilador"]["pwm1"]}')
PY
)"
PWM_DIR=$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")
TZ_TJ=$(for z in /sys/class/thermal/thermal_zone*; do [ "$(cat "$z/type")" = "tj-thermal" ] && echo "$z"; done)

echo "[1/4] Desbloqueando relojes y EMC (jetson_clocks --restore)"
sudo jetson_clocks --restore "$ORIG/l4t_dfs.conf" > /dev/null

echo "[2/4] nvpmodel -m $MODO_ID"
SAL=$(echo "no" | sudo nvpmodel -m "$MODO_ID" 2>&1)
[ -n "$SAL" ] && echo "$SAL"
if echo "$SAL" | grep -qi "reboot"; then
  echo "AVISO: volver al modo $MODO_ID requiere REINICIAR (el modo NO se ha cambiado)."
  echo "  1) sudo nvpmodel -m $MODO_ID     -> escribe YES: la placa se reinicia sola"
  echo "  2) tras reiniciar: bash perfiles/restore.sh"
  exit 3
fi
sleep 1

echo "[3/4] Relojes originales (jetson_clocks --restore)"
sudo jetson_clocks --restore "$ORIG/l4t_dfs.conf"

echo "[4/4] Zona tj-thermal activada y ventilador como estaba"
echo enabled | sudo tee "$TZ_TJ/mode" > /dev/null
if [ "$FAN_ACTIVO" = "active" ]; then
  sudo systemctl start nvfancontrol
else
  sudo systemctl stop nvfancontrol
  echo "$PWM_ORIG" | sudo tee "$PWM_DIR/pwm1" > /dev/null
fi

sleep 5
python3 "$DIR/estado_perfil.py" --original
exit $?
