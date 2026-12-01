#!/bin/bash
# EXP-P1 · Paso 6 · Ejecuta un bloque del plan de medidas de reposo (perfiles/plan_reposo.json).
#
# Uso: bash perfiles/ejecutar_plan_reposo.sh <BLOQUE>
#   BLOQUE 0     = prueba del ventilador en VDD_IN (grupo 2TPC)
#   BLOQUE 1..6  = medidas de reposo según el plan
#
# Comprueba que la placa está en el grupo de TPC correcto. Si no, dice qué comando ejecutar
# (sudo nvpmodel -m <ID> + YES, que reinicia). Al terminar el bloque dice qué hacer después.
# Pensado para escribir poco: sirve igual desde SSH que desde una consola de texto.

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$DIR/.." && pwd)"
B="${1:-}"
[ -z "$B" ] && { echo "Uso: bash $0 <BLOQUE 0-6>"; exit 2; }
sudo -v || exit 2

# Datos del bloque, del grupo y del siguiente bloque
eval "$(python3 - "$DIR/plan_reposo.json" "$B" << 'PY'
import json, sys
p = json.load(open(sys.argv[1])); b = int(sys.argv[2])
bl = {x["bloque"]: x for x in p["bloques"]}
if b == 0:
    actual = {"grupo": "2TPC", "perfiles": [], "repeticion": 0}
elif b in bl:
    actual = bl[b]
else:
    print('echo "ERROR: bloque inexistente"; exit 2'); sys.exit()
g = p["grupos"][actual["grupo"]]
print(f'GRUPO={actual["grupo"]}; ID_GRUPO={g["nvpmodel_id_arranque"]}; REP={actual["repeticion"]}')
print(f'PERFILES="{" ".join(actual["perfiles"])}"')
print(f'MODOS_GRUPO="{" ".join(str(x) for x in ([3] if actual["grupo"]=="2TPC" else [2,1,0]))}"')
sig = bl.get(b + 1)
if sig:
    gs = p["grupos"][sig["grupo"]]
    print(f'SIG={b+1}; SIG_GRUPO={sig["grupo"]}; SIG_ID={gs["nvpmodel_id_arranque"]}')
else:
    print('SIG=""; SIG_GRUPO=""; SIG_ID=""')
PY
)"

# ¿Está la placa en un modo del grupo correcto?
MODO=$(sudo nvpmodel -q | tail -n 1 | tr -d '[:space:]')
if ! echo " $MODOS_GRUPO " | grep -q " $MODO "; then
  echo "La placa está en el modo $MODO, que no pertenece al grupo $GRUPO de este bloque."
  echo "  1) sudo nvpmodel -m $ID_GRUPO    -> escribe YES (la placa se reinicia)"
  echo "  2) tras reiniciar: bash perfiles/ejecutar_plan_reposo.sh $B"
  exit 3
fi

LOGB="$RAIZ/resultados/reposo_bloques.log"
echo "$(date -Iseconds) INICIO bloque $B grupo $GRUPO perfiles: ${PERFILES:-prueba_ventilador}" >> "$LOGB"

if [ "$B" = "0" ]; then
  bash "$DIR/prueba_ventilador_vdd.sh"
  echo "$(date -Iseconds) FIN bloque 0 rc=$?" >> "$LOGB"
else
  for P in $PERFILES; do
    bash "$DIR/medir_reposo.sh" "$P" "$REP" "$B"
    RC=$?
    echo "$(date -Iseconds) bloque $B perfil $P rep $REP rc=$RC" >> "$LOGB"
    if [ $RC -eq 3 ]; then echo "Reinicio inesperado requerido; sigue las instrucciones de arriba."; exit 3; fi
    [ $RC -ne 0 ] && echo "AVISO: la medida de $P salió con código $RC (queda registrada; revisar en el paso 7)."
  done
  echo "$(date -Iseconds) FIN bloque $B" >> "$LOGB"
fi

echo
echo "==================== Bloque $B terminado ===================="
if [ -z "$SIG" ]; then
  echo "Era el último bloque. Siguiente: volver al estado original:"
  echo "  1) sudo nvpmodel -m 3    -> escribe YES (la placa se reinicia)"
  echo "  2) tras reiniciar: bash perfiles/restore.sh"
elif [ "$SIG_GRUPO" = "$GRUPO" ]; then
  echo "Siguiente (mismo grupo, sin reiniciar):  bash perfiles/ejecutar_plan_reposo.sh $SIG"
else
  echo "Siguiente bloque ($SIG) es del grupo $SIG_GRUPO y necesita reiniciar:"
  echo "  1) sudo nvpmodel -m $SIG_ID    -> escribe YES (la placa se reinicia)"
  echo "  2) tras reiniciar: bash perfiles/ejecutar_plan_reposo.sh $SIG"
fi
