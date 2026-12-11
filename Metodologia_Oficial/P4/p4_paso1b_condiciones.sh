#!/usr/bin/env bash
# VERSION: EXP-P4-paso1b-v1
# EXP-P4 - Paso 1b: registro de las condiciones de medida en MAXN (SOLO LECTURA).
# Se ejecuta DENTRO del lanzador de P2, que antes aplica MAXN con set_profile.sh y lo verifica:
#   bash P2/scripts/p2_lanzar.sh MAXN -- bash P4/p4_paso1b_condiciones.sh
# (el lanzador hace cd a Metodologia_Oficial, por eso la ruta es relativa a esa carpeta).
# Salida: Metodologia_Oficial/P4/resultados/P4_paso1b_condiciones.txt

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MO="$(cd "$AQUI/.." && pwd)"
R="$MO/P4/resultados"; mkdir -p "$R"
OUT="$R/P4_paso1b_condiciones.txt"

sec() { echo; echo "===== $1 ====="; }

{
echo "EXP-P4-paso1b-v1 (condiciones)  $(date -Is)"
echo "TFG_PERFIL=${TFG_PERFIL:-} TFG_TEMP_AMBIENTE=${TFG_TEMP_AMBIENTE:-}"

sec "nvpmodel -q"
sudo nvpmodel -q
sec "jetson_clocks --show"
sudo jetson_clocks --show
sec "Escritorio"
echo "default: $(systemctl get-default)  display-manager: $(systemctl is-active display-manager)"
sec "Temperaturas por zona (mC, con un reintento si la lectura falla)"
for z in /sys/class/thermal/thermal_zone*; do
  t=$(cat "$z/temp" 2>/dev/null) || { sleep 0.3; t=$(cat "$z/temp" 2>/dev/null); }
  echo "$(cat "$z/type") ${t:-NO_LEGIBLE} modo=$(cat "$z/mode" 2>/dev/null)"
done
sec "Ventilador"
for h in /sys/class/hwmon/hwmon*; do echo "$h $(cat "$h/name" 2>/dev/null) pwm1=$(cat "$h/pwm1" 2>/dev/null)"; done
systemctl is-active nvfancontrol
sec "Línea base de sobrecorriente (soctherm_oc): todos los ficheros legibles"
for h in /sys/class/hwmon/hwmon*; do
  if [ "$(cat "$h/name" 2>/dev/null)" = "soctherm_oc" ]; then
    for f in "$h"/*; do [ -f "$f" ] && echo "$(basename "$f")=$(cat "$f" 2>/dev/null)"; done
  fi
done
sec "Avisos del kernel de sobrecorriente o throttling (últimos 20)"
sudo dmesg -T | grep -iE "over.?current|throttl|soctherm" | tail -n 20
echo "(fin de dmesg)"
sec "tegrastats (5 muestras)"
timeout 6 tegrastats --interval 1000 | head -n 5
sec "medir.py: versión y estado"
grep -n '^VERSION' "$MO/medicion/medir.py"
python3 "$MO/medicion/medir.py" estado
echo "medir.py estado -> código $?"
} 2>&1 | tee "$OUT"
