#!/bin/bash
# EXP-P2 · P2-4a-v1 · Lanzador de medidas SIN escritorio (plantilla para P3-P8).
#
#   bash P2/scripts/p2_lanzar.sh <PERFIL> [opciones] -- <comando ...>
#
#   <PERFIL>                 MAXN | 25W | 15W | 7W | NANO_EMU
#   --restr "cores=4|mem=2g" restricciones: TFG_PERFIL pasa a "<PERFIL>|cores=4|mem=2g"
#   --ya-aplicado            el perfil ya está puesto: no vuelve a ejecutar set_profile.sh ni a estabilizar
#   --estabilizar <s>        espera tras aplicar el perfil (por defecto 60 s, como en el reposo de P1)
#   --siguiente "<texto>"    texto que se imprime al terminar (el siguiente comando)
#
# Qué hace: 1) comprueba que NO hay escritorio; 2) pide la temperatura ambiente (una vez por sesión);
# 3) aplica el perfil con P1/perfiles/set_profile.sh y espera; 4) comprueba con `medir.py estado` que el
# perfil es VÁLIDO; 5) ejecuta el comando con TFG_PERFIL y TFG_TEMP_AMBIENTE en su entorno;
# 6) imprime el resultado y el siguiente comando.
# MODIFICA EL SISTEMA solo a través de set_profile.sh (se deshace con P1/perfiles/restore.sh).
# Salida: 0 = comando correcto | 1 = condiciones no válidas o comando fallido | 3 = hace falta reiniciar.
set -u
M="$(cd "$(dirname "$0")/../.." && pwd)"          # .../Metodologia_Oficial
PERFIL="${1:-}"; shift || true
RESTR=""; YA=0; ESTAB=60; SIGUIENTE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --restr) RESTR="$2"; shift 2;;
    --ya-aplicado) YA=1; shift;;
    --estabilizar) ESTAB="$2"; shift 2;;
    --siguiente) SIGUIENTE="$2"; shift 2;;
    --) shift; break;;
    *) echo "Opción desconocida: $1"; exit 2;;
  esac
done
if [ -z "$PERFIL" ] || [ $# -eq 0 ]; then
  sed -n '2,19p' "$0"; exit 2
fi

echo "=== p2_lanzar.sh P2-4a-v1 · perfil $PERFIL ${RESTR:+($RESTR)} · $(date '+%F %T') ==="
# 1) Sin escritorio
ESC=$(systemctl is-active display-manager 2>/dev/null)
if [ "$ESC" = "active" ]; then
  echo "PARA: el escritorio está activo (las medidas válidas se hacen SIN escritorio)."
  echo "  sudo systemctl set-default multi-user.target && sudo reboot"
  exit 1
fi
# 2) Temperatura ambiente
if [ -z "${TFG_TEMP_AMBIENTE:-}" ]; then
  read -r -p "Temperatura ambiente de la sala en °C (ENTER si no la sabes): " TFG_TEMP_AMBIENTE
fi
export TFG_TEMP_AMBIENTE
# 3) Perfil
cd "$M" || exit 1
if [ "$YA" -eq 0 ]; then
  bash P1/perfiles/set_profile.sh "$PERFIL"; rc=$?
  if [ "$rc" -eq 3 ]; then
    echo; echo "REINICIO NECESARIO (cambio de grupo de TPC). Sigue las instrucciones de arriba y, después de reiniciar, repite este mismo comando."
    exit 3
  fi
  if [ "$rc" -ne 0 ]; then echo "PARA: set_profile.sh terminó con código $rc."; exit 1; fi
  echo "Estabilizando $ESTAB s..."; sleep "$ESTAB"
fi
# 4) Perfil válido
export TFG_PERFIL="$PERFIL${RESTR:+|$RESTR}"
python3 medicion/medir.py estado; rc=$?
if [ "$rc" -ne 0 ]; then
  echo "PARA: el estado de la placa no es válido para $TFG_PERFIL (ver arriba)."; exit 1
fi
# 5) El comando
echo "--- Ejecutando: $* (TFG_PERFIL=$TFG_PERFIL)"
"$@"; rc=$?
echo "--- Comando terminado con código $rc"
# 6) Siguiente
[ "$rc" -eq 0 ] && echo "RESULTADO: OK" || echo "RESULTADO: FALLO (código $rc)"
[ -n "$SIGUIENTE" ] && { echo; echo "SIGUIENTE:"; echo "  $SIGUIENTE"; }
exit "$rc"
