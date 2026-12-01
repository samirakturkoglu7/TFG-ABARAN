#!/bin/bash
# EXP-P1 · Paso 4 · Devuelve la placa al estado ORIGINAL guardado en el paso 2 y lo verifica.
#
# Uso:    bash perfiles/restore.sh
# Salida: 0 = restaurado y verificado | 1 = discrepancias | 2 = error | 3 = hace falta reiniciar
#
# MODIFICA EL SISTEMA (lo devuelve a como estaba):
#   - modo nvpmodel original
#   - relojes originales (jetson_clocks --restore con el fichero guardado en el paso 2)
#   - ventilador: vuelve a arrancar nvfancontrol si estaba activo (o repone su pwm1 si no)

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

# 1) Modo nvpmodel original (repone núcleos, límites, TPC y límite EMC)
echo "[1/3] nvpmodel -m $MODO_ID"
SAL=$(echo "no" | sudo nvpmodel -m "$MODO_ID" 2>&1)
[ -n "$SAL" ] && echo "$SAL"
if echo "$SAL" | grep -qi "reboot"; then
  echo "AVISO: volver al modo $MODO_ID requiere REINICIAR. Ejecuta 'sudo reboot' y después 'bash perfiles/restore.sh'."
  exit 3
fi
sleep 1

# 2) Relojes originales: deshace el efecto de jetson_clocks
echo "[2/3] jetson_clocks --restore"
sudo jetson_clocks --restore "$ORIG/l4t_dfs.conf"

# 3) Ventilador como estaba
if [ "$FAN_ACTIVO" = "active" ]; then
  echo "[3/3] Ventilador: arrancando nvfancontrol (control automático)"
  sudo systemctl start nvfancontrol
else
  echo "[3/3] Ventilador: nvfancontrol parado, pwm1=$PWM_ORIG"
  sudo systemctl stop nvfancontrol
  echo "$PWM_ORIG" | sudo tee "$PWM_DIR/pwm1" > /dev/null
fi

sleep 5
python3 "$DIR/estado_perfil.py" --original
exit $?
