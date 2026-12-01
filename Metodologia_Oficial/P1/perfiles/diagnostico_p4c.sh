#!/bin/bash
# EXP-P1 · Paso 4c · Diagnóstico dirigido
#   Parte A: ¿en qué momento vuelve el límite del EMC a 2133 MHz en la secuencia de set_profile?
#   Parte B: ¿se mantiene 665,6 MHz escribiendo la frecuencia directamente en el reloj del EMC
#            (debugfs), que es el mismo mecanismo que usa jetson_clocks?
#   Parte C: ¿se mantiene el ventilador a 255 si se desactiva la zona térmica tj-thermal?
#
# MODIFICA EL SISTEMA durante ~1 min (todo se deshace al final con restore.sh):
#   nvpmodel -m 3, jetson_clocks, límite EMC, frecuencia EMC, ventilador, modo de la zona tj-thermal.
# Seguridad: si el script se corta, la zona tj-thermal se vuelve a activar sola (trap) y
#            basta con ejecutar 'bash perfiles/restore.sh'.
# Aviso: con el EMC a 665,6 MHz la pantalla puede parpadear un momento (el driver de pantalla pide ancho de banda).
#
# Uso: bash perfiles/diagnostico_p4c.sh
# Salida: resultados/diagnostico/diagnostico_p4c_<fecha>.txt

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$DIR/.." && pwd)"
mkdir -p "$RAIZ/resultados/diagnostico"
SALIDA="$RAIZ/resultados/diagnostico/diagnostico_p4c_$(date +%Y%m%d_%H%M%S).txt"
sudo -v || exit 1

CAP=/sys/kernel/nvpmodel_clk_cap/emc
EMCD=/sys/kernel/debug/bpmp/debug/clk/emc
BWD=/sys/kernel/debug/bpmp/debug/bwmgr
PWM_DIR=$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")
TACH_DIR=$(dirname "$(grep -l '^pwm_tach$' /sys/class/hwmon/hwmon*/name | head -n 1)")
TZ_TJ=$(for z in /sys/class/thermal/thermal_zone*; do [ "$(cat "$z/type")" = "tj-thermal" ] && echo "$z"; done)
CDEV_FAN=$(for c in /sys/class/thermal/cooling_device*; do [ "$(cat "$c/type")" = "pwm-fan" ] && echo "$c"; done)

# Pase lo que pase, al salir se vuelve a activar la zona térmica tj-thermal
trap 'echo enabled | sudo tee "$TZ_TJ/mode" > /dev/null 2>&1' EXIT

sec()  { echo; echo "===== $1 ====="; }
up()   { cut -d' ' -f1 /proc/uptime; }                     # segundos desde el arranque (para cruzar con dmesg)
emc()  { echo "  [uptime $(up)] $1: cap=$(cat $CAP) rate=$(sudo cat $EMCD/rate) locked=$(sudo cat $EMCD/mrq_rate_locked) bwmgr_halt=$(sudo cat $BWD/bwmgr_halt 2>&1)"; }
muestrear_emc() { for i in $(seq 0 $(( $2 - 1 ))); do emc "$1 +${i}x0,5s"; sleep 0.5; done; }
fan()  { echo "  [uptime $(up)] $1: pwm1=$(cat "$PWM_DIR/pwm1") rpm=$(cat "$TACH_DIR/rpm") cur_state=$(cat "$CDEV_FAN/cur_state") tj_mode=$(cat "$TZ_TJ/mode") tj=$(( $(cat "$TZ_TJ/temp") / 1000 ))C"; }

{
sec "0. Fecha y rutas"
date -Iseconds
echo "zona tj: $TZ_TJ | ventilador kernel: $CDEV_FAN | hwmon pwm: $PWM_DIR"

sec "1. Código de jetson_clocks: funciones do_emc y do_fan completas, y uso de bwmgr"
sed -n '/^do_emc()/,/^}/p' /usr/bin/jetson_clocks
sed -n '/^do_fan()/,/^}/p' /usr/bin/jetson_clocks
grep -n -i 'bwmgr' /usr/bin/jetson_clocks

sec "2. PARTE A: secuencia de set_profile NANO_EMU con lectura del EMC cada 0,5 s"
emc "inicio"
SAL=$(echo "no" | sudo nvpmodel -m 3 2>&1); [ -n "$SAL" ] && echo "$SAL"
muestrear_emc "tras nvpmodel -m 3" 2
echo "  -> escribo límite 665600000"; echo 665600000 | sudo tee $CAP > /dev/null
muestrear_emc "tras escribir límite" 6
echo "  -> jetson_clocks"; sudo jetson_clocks
muestrear_emc "tras jetson_clocks" 6
echo "  -> reescribo límite 665600000"; echo 665600000 | sudo tee $CAP > /dev/null
muestrear_emc "tras reescribir límite" 10
echo "--- dmesg (últimas 20 líneas; comparar su [tiempo] con los uptime de arriba)"
sudo dmesg | tail -n 20

sec "3. PARTE B: escribir 665600000 directamente en el reloj del EMC (debugfs), con jetson_clocks activo"
emc "antes"
echo 665600000 | sudo tee $CAP > /dev/null
echo 665600000 | sudo tee $EMCD/rate > /dev/null
muestrear_emc "tras escribir límite + reloj" 12
echo "--- dmesg (últimas 10 líneas)"
sudo dmesg | tail -n 10

sec "4. Restaurar antes de la parte C"
bash "$DIR/restore.sh" | tail -n 3
emc "tras restore"

sec "5. PARTE C: ventilador a 255 con la zona tj-thermal DESACTIVADA (20 s) y luego reactivada (6 s)"
sudo systemctl stop nvfancontrol
fan "inicio (nvfancontrol parado)"
echo disabled | sudo tee "$TZ_TJ/mode" > /dev/null
echo 255 | sudo tee "$PWM_DIR/pwm1" > /dev/null
for i in $(seq 1 20); do sleep 1; fan "zona desactivada +${i}s"; done
echo enabled | sudo tee "$TZ_TJ/mode" > /dev/null
for i in $(seq 1 6); do sleep 1; fan "zona reactivada +${i}s"; done

sec "6. Deshacer todo: restore.sh"
bash "$DIR/restore.sh"
fan "final"
} 2>&1 | tee "$SALIDA"

echo; echo "Diagnóstico guardado en: $SALIDA"
