#!/bin/bash
# EXP-P1 · Paso 4 · Aplica un perfil de hardware y verifica sus valores EFECTIVOS.
#
# Uso:    bash perfiles/set_profile.sh <MAXN|25W|15W|7W|NANO_EMU>
# Salida: 0 = aplicado y verificado | 1 = discrepancias | 2 = error de uso | 3 = hace falta reiniciar
#
# MODIFICA EL SISTEMA:
#   - modo nvpmodel            (persiste tras reiniciar)
#   - jetson_clocks            (frecuencias fijas al máximo del modo; se pierde al reiniciar)
#   - ventilador fijo          (para nvfancontrol y fija pwm1; al reiniciar vuelve nvfancontrol)
#   - límite EMC por sysfs     (solo NANO_EMU; se pierde al reiniciar o con nvpmodel -m)
# Deshacer: bash perfiles/restore.sh
#
# Antes de ejecutarlo: cerrar cualquier programa que use la GPU (cambiar los TPC exige la GPU libre).

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
PERFIL="${1:-}"
if [ -z "$PERFIL" ]; then
  echo "Uso: bash $0 <MAXN|25W|15W|7W|NANO_EMU>"; exit 2
fi
sudo -v || exit 2

# --- Leer de perfiles.json lo que necesita la parte bash (el resto lo comprueba estado_perfil.py)
eval "$(python3 - "$DIR/perfiles.json" "$PERFIL" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
p = d["perfiles"].get(sys.argv[2])
if p is None:
    print(f'echo "ERROR: el perfil {sys.argv[2]} no existe. Opciones: {" ".join(d["perfiles"])}"; exit 2')
else:
    print(f'MODO_ID={p["nvpmodel_id"]}')
    print(f'EMC_LIMITE={p["limites_sysfs"].get("emc_cap_hz", "")}')
    print(f'PWM={d["comun"]["ventilador"]["pwm1"]}')
PY
)"

PWM_DIR=$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")
EMC_CAP_FILE=/sys/kernel/nvpmodel_clk_cap/emc

# --- 1) Modo nvpmodel. Se aplica SIEMPRE (aunque ya sea el activo) para partir de un estado limpio:
#        nvpmodel -m repone núcleos, límites, máscara de TPC y límite del EMC del modo.
#        "echo no" responde a la pregunta de reinicio si nvpmodel la hace, para que el script no se quede esperando.
echo "[1/5] nvpmodel -m $MODO_ID"
SAL=$(echo "no" | sudo nvpmodel -m "$MODO_ID" 2>&1)
[ -n "$SAL" ] && echo "$SAL"
if echo "$SAL" | grep -qi "reboot"; then
  echo
  echo "AVISO: este cambio de modo requiere REINICIAR la placa."
  echo "  1) sudo reboot"
  echo "  2) tras reiniciar: bash perfiles/set_profile.sh $PERFIL"
  echo "  Si tras reiniciar vuelve a pedirlo, ejecuta 'sudo nvpmodel -m $MODO_ID', responde YES y repite."
  exit 3
fi
ACTUAL=$(sudo nvpmodel -q | tail -n 1 | tr -d '[:space:]')
if [ "$ACTUAL" != "$MODO_ID" ]; then
  echo "ERROR: tras nvpmodel -m $MODO_ID el modo activo es '$ACTUAL'."; exit 1
fi
sleep 1

# --- 2) Ventilador fijo: se para el control automático y se fija la potencia del ventilador
echo "[2/5] Ventilador: nvfancontrol parado, pwm1=$PWM"
sudo systemctl stop nvfancontrol
echo "$PWM" | sudo tee "$PWM_DIR/pwm1" > /dev/null

# --- 3) Límite EMC (solo perfiles con limites_sysfs.emc_cap_hz) ANTES de jetson_clocks,
#        para que jetson_clocks tome ese límite como máximo del EMC.
if [ -n "$EMC_LIMITE" ]; then
  echo "[3/5] Límite EMC por sysfs: $EMC_LIMITE Hz (antes de jetson_clocks)"
  echo "$EMC_LIMITE" | sudo tee "$EMC_CAP_FILE" > /dev/null
else
  echo "[3/5] Sin límites sysfs adicionales"
fi

# --- 4) jetson_clocks: fija CPU, GPU y EMC en su máximo permitido (mínimo = máximo).
#        Se registra si toca el ventilador (pregunta pendiente de la bitácora).
echo "[4/5] jetson_clocks"
PWM_ANTES=$(cat "$PWM_DIR/pwm1")
sudo jetson_clocks
PWM_DESPUES=$(cat "$PWM_DIR/pwm1")
FAN_CAMBIADO=0
if [ "$PWM_ANTES" != "$PWM_DESPUES" ]; then
  FAN_CAMBIADO=1
  echo "  Nota: jetson_clocks cambió pwm1 de $PWM_ANTES a $PWM_DESPUES; se vuelve a fijar a $PWM"
  echo "$PWM" | sudo tee "$PWM_DIR/pwm1" > /dev/null
fi
# Se reescribe el límite EMC después de jetson_clocks por si jetson_clocks lo hubiera cambiado
if [ -n "$EMC_LIMITE" ]; then
  echo "$EMC_LIMITE" | sudo tee "$EMC_CAP_FILE" > /dev/null
fi

# --- 5) Verificación: se espera a que el ventilador y los relojes se asienten y se leen los valores efectivos
echo "[5/5] Esperando 5 s y verificando valores efectivos..."
sleep 5
python3 "$DIR/estado_perfil.py" --perfil "$PERFIL" \
  --extra "pwm_antes_jetson_clocks=$PWM_ANTES" \
  --extra "pwm_despues_jetson_clocks=$PWM_DESPUES" \
  --extra "jetson_clocks_cambio_ventilador=$FAN_CAMBIADO"
exit $?
