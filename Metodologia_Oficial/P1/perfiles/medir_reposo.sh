#!/bin/bash
# EXP-P1 · Paso 6 · Mide el consumo en REPOSO de un perfil.
#
# Uso: bash perfiles/medir_reposo.sh <PERFIL> <REPETICION> [BLOQUE]
#   Variables opcionales: PERMITIR_ESCRITORIO=1 (medir aunque el escritorio esté activo; queda registrado)
#
# Procedimiento (valores de perfiles/plan_reposo.json):
#   1) set_profile.sh <PERFIL> (aplica y verifica el perfil)
#   2) espera de estabilización (60 s)
#   3) tegrastats cada 100 ms durante 70 s -> resultados/tegrastats/reposo_<PERFIL>_r<REP>_<fecha>.log
#   4) procesar_reposo.py: descarta los 10 primeros segundos y añade una fila a resultados/reposo.csv
#   5) estado_perfil.py de nuevo: comprueba que el perfil seguía igual al terminar la medida
#
# MODIFICA EL SISTEMA: lo mismo que set_profile.sh. No restaura al final (lo hace el plan o restore.sh).
# Salida: 0 = medida válida | 1 = problema (perfil no válido o pocas muestras) | 3 = hace falta reiniciar

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$DIR/.." && pwd)"
PERFIL="${1:-}"; REP="${2:-}"; BLOQUE="${3:-}"
if [ -z "$PERFIL" ] || [ -z "$REP" ]; then
  echo "Uso: bash $0 <PERFIL> <REPETICION> [BLOQUE]"; exit 2
fi
eval "$(python3 -c "
import json; m=json.load(open('$DIR/plan_reposo.json'))['medida']
print(f'ESTAB={m[\"estabilizacion_s\"]}; DUR={m[\"duracion_s\"]}; DESC={m[\"descartar_s\"]}; INT={m[\"intervalo_ms\"]}')
")"
mkdir -p "$RAIZ/resultados/tegrastats"
sudo -v || exit 2

# Condición: sin escritorio gráfico (su actividad mete ruido en el reposo)
ESCRITORIO=$(systemctl is-active display-manager 2>/dev/null)
if [ "$ESCRITORIO" = "active" ] && [ "${PERMITIR_ESCRITORIO:-0}" != "1" ]; then
  echo "ERROR: el escritorio gráfico está activo. Desactívalo (ver comandos del paso 6)"
  echo "       o ejecuta con PERMITIR_ESCRITORIO=1 si es una prueba (quedará registrado)."
  exit 1
fi

echo "==================== REPOSO $PERFIL · repetición $REP · bloque ${BLOQUE:--} ===================="
bash "$DIR/set_profile.sh" "$PERFIL"
RC=$?
[ $RC -eq 3 ] && exit 3
VALIDO_INI=$([ $RC -eq 0 ] && echo 1 || echo 0)
if [ $RC -ne 0 ]; then echo "ERROR: el perfil no es válido; no se mide."; exit 1; fi

echo "Estabilizando $ESTAB s (no toques la placa)..."
for ((t=ESTAB; t>0; t-=10)); do echo "  quedan $t s"; sleep 10; sudo -v; done

CARGA=$(cut -d' ' -f1 /proc/loadavg)
PWM=$(cat "$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")/pwm1")
LOG="$RAIZ/resultados/tegrastats/reposo_${PERFIL}_r${REP}_$(date +%Y%m%d_%H%M%S).log"
echo "Midiendo $DUR s con tegrastats cada $INT ms -> $(basename "$LOG")"
{
  echo "# EXP-P1 reposo perfil=$PERFIL rep=$REP bloque=$BLOQUE inicio=$(date -Iseconds) carga1min=$CARGA escritorio=$ESCRITORIO"
  echo "# procesos con más CPU antes de medir:"
  ps -eo pid,comm,%cpu --sort=-%cpu | head -6 | sed 's/^/# /'
} > "$LOG"
sudo timeout "$DUR" tegrastats --interval "$INT" >> "$LOG"

python3 "$DIR/estado_perfil.py" --perfil "$PERFIL" --extra "momento=fin_reposo_r$REP" > /tmp/estado_fin_$$.txt
RC_FIN=$?
VALIDO_FIN=$([ $RC_FIN -eq 0 ] && echo 1 || echo 0)
grep -E "RESULTADO|MAL" /tmp/estado_fin_$$.txt; rm -f /tmp/estado_fin_$$.txt

python3 "$DIR/procesar_reposo.py" --log "$LOG" --csv "$RAIZ/resultados/reposo.csv" \
  --perfil "$PERFIL" --repeticion "$REP" --bloque "$BLOQUE" --descartar "$DESC" \
  --carga "$CARGA" --escritorio "$ESCRITORIO" --pwm1 "$PWM" \
  --valido-inicio "$VALIDO_INI" --valido-fin "$VALIDO_FIN"
RC_P=$?
[ $VALIDO_FIN -eq 1 ] && [ $RC_P -eq 0 ] && exit 0 || exit 1
