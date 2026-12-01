#!/bin/bash
# EXP-P1 · Paso 4b · Diagnóstico: ¿quién cambia el ventilador y por qué no se aplica el límite del EMC?
#
# Parte 1 (secciones 1-6): SOLO LECTURA.
# Parte 2 (secciones 7-8): pruebas cortas que MODIFICAN el sistema:
#   7) escribe el límite EMC 665600000 Hz y lo relee durante 4 s; después repone el valor original.
#   8) para nvfancontrol, fija pwm1=255 y observa el ventilador durante 8 s.
# Sección 9: ejecuta restore.sh, que deja la placa como en el estado original y lo verifica.
#
# Uso: bash perfiles/diagnostico_p4.sh
# Salida: resultados/diagnostico/diagnostico_p4_<fecha>.txt

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$DIR/.." && pwd)"
mkdir -p "$RAIZ/resultados/diagnostico"
SALIDA="$RAIZ/resultados/diagnostico/diagnostico_p4_$(date +%Y%m%d_%H%M%S).txt"
sudo -v || exit 1
sec() { echo; echo "===== $1 ====="; }

CAP=/sys/kernel/nvpmodel_clk_cap/emc
EMCD=/sys/kernel/debug/bpmp/debug/clk/emc
PWM_DIR=$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")
TACH_DIR=$(dirname "$(grep -l '^pwm_tach$' /sys/class/hwmon/hwmon*/name | head -n 1)")

# Dispositivos de refrigeración del kernel cuyo tipo contiene "fan"
fan_cdevs() { for c in /sys/class/thermal/cooling_device*; do grep -qi fan "$c/type" 2>/dev/null && echo "$c"; done; }

{
sec "0. Fecha"
date -Iseconds

sec "1. Qué hace jetson_clocks con el ventilador y con el EMC (lectura del script de NVIDIA)"
JC=$(command -v jetson_clocks); echo "$JC"; file "$JC"
echo "--- líneas sobre ventilador"
grep -n -i -E 'fan|pwm|cooling' "$JC" | head -60
echo "--- líneas sobre EMC"
grep -n -i -E 'emc|clk_cap|mrq_rate_locked|bpmp' "$JC" | head -80

sec "2. Dispositivos de refrigeración del kernel (cooling devices)"
for c in /sys/class/thermal/cooling_device*; do
  echo "$(basename "$c") type=$(cat "$c/type") cur_state=$(cat "$c/cur_state" 2>&1) max_state=$(cat "$c/max_state" 2>&1)"
done

sec "3. Zonas térmicas: política (governor) y a qué refrigeración están enlazadas"
for z in /sys/class/thermal/thermal_zone*; do
  echo "--- $(basename "$z") type=$(cat "$z/type") policy=$(cat "$z/policy" 2>&1) mode=$(cat "$z/mode" 2>&1)"
  echo "    available_policies=$(cat "$z/available_policies" 2>&1)"
  for cd in "$z"/cdev[0-9]*; do
    [ -L "$cd" ] && echo "    $(basename "$cd") -> $(basename "$(readlink -f "$cd")") type=$(cat "$cd/type") trip=$(cat "${cd}_trip_point" 2>/dev/null)"
  done
  for t in "$z"/trip_point_*_temp; do
    [ -e "$t" ] && echo "    $(basename "$t")=$(cat "$t") tipo=$(cat "${t%_temp}_type" 2>/dev/null)"
  done
done

sec "4. hwmon del ventilador ($PWM_DIR)"
ls -l "$PWM_DIR"/
for f in "$PWM_DIR"/*; do [ -f "$f" ] && echo "$(basename "$f") = $(cat "$f" 2>&1)"; done

sec "5. Servicios que podrían tocar ventilador, potencia o relojes"
systemctl list-units --all --no-pager | grep -i -E 'fan|therm|nvpmodel|power|clock'

sec "6. EMC: estado actual"
ls -l /sys/kernel/nvpmodel_clk_cap/
echo "cap=$(cat $CAP)"
for f in rate min_rate max_rate mrq_rate_locked; do echo "debugfs $f=$(sudo cat $EMCD/$f 2>&1)"; done

sec "7. PRUEBA EMC (modifica): escribir 665600000 en el límite y releer 4 s"
CAP_ORIG=$(cat $CAP)
echo 665600000 | sudo tee $CAP; echo "código de salida de la escritura: ${PIPESTATUS[1]}"
for i in 0 1 2 3 4; do
  echo "t=${i}s cap=$(cat $CAP) rate=$(sudo cat $EMCD/rate) locked=$(sudo cat $EMCD/mrq_rate_locked)"
  sleep 1
done
echo "--- dmesg reciente"
sudo dmesg | tail -n 15
echo "$CAP_ORIG" | sudo tee $CAP > /dev/null
echo "límite EMC repuesto a: $(cat $CAP)"

sec "8. PRUEBA VENTILADOR (modifica): nvfancontrol parado, pwm1=255, observar 8 s"
sudo systemctl stop nvfancontrol
echo "nvfancontrol: $(systemctl is-active nvfancontrol)"
echo 255 | sudo tee "$PWM_DIR/pwm1" > /dev/null
for i in $(seq 0 16); do
  ESTADOS=""
  for c in $(fan_cdevs); do ESTADOS="$ESTADOS $(basename "$c").cur_state=$(cat "$c/cur_state")"; done
  echo "muestra $i (cada 0,5 s): pwm1=$(cat "$PWM_DIR/pwm1") rpm=$(cat "$TACH_DIR/rpm" 2>/dev/null)$ESTADOS"
  sleep 0.5
done

sec "9. Deshacer todo: restore.sh"
bash "$DIR/restore.sh"
} 2>&1 | tee "$SALIDA"

echo; echo "Diagnóstico guardado en: $SALIDA"
