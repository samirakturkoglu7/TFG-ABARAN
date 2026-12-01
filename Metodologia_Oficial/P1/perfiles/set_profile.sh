#!/bin/bash
# EXP-P1 · Aplica un perfil de hardware y verifica sus valores EFECTIVOS.   (versión 2, paso 4c)
#
# Uso:    bash perfiles/set_profile.sh <MAXN|25W|15W|7W|NANO_EMU>
# Salida: 0 = aplicado y verificado | 1 = discrepancias | 2 = error de uso | 3 = hace falta reiniciar
#
# MODIFICA EL SISTEMA:
#   - relojes: primero se desbloquean (jetson_clocks --restore del estado original)
#   - modo nvpmodel                       (persiste tras reiniciar)
#   - ventilador fijo: nvfancontrol parado + zona térmica tj-thermal desactivada + pwm1 fijo
#   - límite EMC por sysfs                (solo NANO_EMU)
#   - jetson_clocks                       (frecuencias fijas al máximo permitido)
#   Todo salvo el modo nvpmodel se pierde al reiniciar. Deshacer: bash perfiles/restore.sh
#
# Por qué este orden (paso 4c): mientras jetson_clocks tiene bloqueada la frecuencia del EMC
# (mrq_rate_locked=1), las escrituras del límite del EMC se ignoran, incluso las de nvpmodel.
# Por eso se desbloquea lo primero. Y el kernel mueve el ventilador desde la zona tj-thermal,
# por eso se desactiva esa zona (las demás zonas térmicas mantienen su protección).
#
# Antes de ejecutarlo: cerrar cualquier programa que use la GPU.

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
PERFIL="${1:-}"
if [ -z "$PERFIL" ]; then
  echo "Uso: bash $0 <MAXN|25W|15W|7W|NANO_EMU>"; exit 2
fi
if [ ! -f "$DIR/estado_original/l4t_dfs.conf" ]; then
  echo "ERROR: falta perfiles/estado_original/l4t_dfs.conf (paso 2)."; exit 2
fi
sudo -v || exit 2

# --- Valores del perfil (el resto lo comprueba estado_perfil.py)
eval "$(python3 - "$DIR/perfiles.json" "$PERFIL" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
p = d["perfiles"].get(sys.argv[2])
if p is None:
    print(f'echo "ERROR: el perfil {sys.argv[2]} no existe. Opciones: {" ".join(d["perfiles"])}"; exit 2')
else:
    v = d["comun"]["ventilador"]
    print(f'MODO_ID={p["nvpmodel_id"]}')
    print(f'EMC_LIMITE={p["limites_sysfs"].get("emc_cap_hz", "")}')
    print(f'PWM={v["pwm1"]}')
    print(f'ZONA_TJ_MODO={v["zona_tj_mode"]}')
PY
)"

PWM_DIR=$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")
TZ_TJ=$(for z in /sys/class/thermal/thermal_zone*; do [ "$(cat "$z/type")" = "tj-thermal" ] && echo "$z"; done)
EMC_CAP_FILE=/sys/kernel/nvpmodel_clk_cap/emc

# --- 0) Partir de un estado limpio: desbloquear relojes y EMC (deshace un jetson_clocks anterior)
echo "[0/5] Desbloqueando relojes (jetson_clocks --restore del estado original)"
sudo jetson_clocks --restore "$DIR/estado_original/l4t_dfs.conf" > /dev/null

# --- 1) Modo nvpmodel (siempre, aunque ya sea el activo). "echo no" evita quedarse esperando
#        si nvpmodel pregunta por un reinicio.
echo "[1/5] nvpmodel -m $MODO_ID"
SAL=$(echo "no" | sudo nvpmodel -m "$MODO_ID" 2>&1)
[ -n "$SAL" ] && echo "$SAL"
if echo "$SAL" | grep -qi "reboot"; then
  echo
  echo "AVISO: este cambio de modo requiere REINICIAR la placa (el modo NO se ha cambiado)."
  echo "  1) sudo nvpmodel -m $MODO_ID     -> escribe YES: la placa se reinicia sola y arranca en ese modo"
  echo "  2) tras reiniciar: bash perfiles/set_profile.sh $PERFIL"
  exit 3
fi
ACTUAL=$(sudo nvpmodel -q | tail -n 1 | tr -d '[:space:]')
if [ "$ACTUAL" != "$MODO_ID" ]; then
  echo "ERROR: tras nvpmodel -m $MODO_ID el modo activo es '$ACTUAL'."; exit 1
fi
sleep 1

# --- 2) Ventilador fijo
echo "[2/5] Ventilador: nvfancontrol parado, zona tj-thermal=$ZONA_TJ_MODO, pwm1=$PWM"
sudo systemctl stop nvfancontrol
echo "$ZONA_TJ_MODO" | sudo tee "$TZ_TJ/mode" > /dev/null
echo "$PWM" | sudo tee "$PWM_DIR/pwm1" > /dev/null

# --- 3) Límite EMC (solo NANO_EMU), con la frecuencia ya desbloqueada
if [ -n "$EMC_LIMITE" ]; then
  echo "[3/5] Límite EMC por sysfs: $EMC_LIMITE Hz"
  echo "$EMC_LIMITE" | sudo tee "$EMC_CAP_FILE" > /dev/null
else
  echo "[3/5] Sin límites sysfs adicionales"
fi

# --- 4) jetson_clocks: lee el límite del EMC y fija CPU, GPU y EMC en su máximo permitido
echo "[4/5] jetson_clocks"
PWM_ANTES=$(cat "$PWM_DIR/pwm1")
sudo jetson_clocks
PWM_DESPUES=$(cat "$PWM_DIR/pwm1")
FAN_CAMBIADO=0
if [ "$PWM_ANTES" != "$PWM_DESPUES" ]; then
  FAN_CAMBIADO=1
  echo "$PWM" | sudo tee "$PWM_DIR/pwm1" > /dev/null
fi

# --- 5) Verificación (5 s para que se asienten ventilador y relojes)
echo "[5/5] Esperando 5 s y verificando valores efectivos..."
sleep 5
python3 "$DIR/estado_perfil.py" --perfil "$PERFIL" \
  --extra "pwm_antes_jetson_clocks=$PWM_ANTES" \
  --extra "pwm_despues_jetson_clocks=$PWM_DESPUES" \
  --extra "jetson_clocks_cambio_ventilador=$FAN_CAMBIADO" \
  --extra "version_set_profile=2"
exit $?
