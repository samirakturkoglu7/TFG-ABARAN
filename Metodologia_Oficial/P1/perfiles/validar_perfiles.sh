#!/bin/bash
# EXP-P1 · Paso 5 · Aplica y verifica varios perfiles seguidos, y deja un resumen.
#
# Uso:   bash perfiles/validar_perfiles.sh [PERFIL ...]
#        sin argumentos: 7W NANO_EMU MAXN 25W 15W
#        (se empieza por los que usan el modo actual, 7W, que no deberían pedir reinicio)
#
# MODIFICA EL SISTEMA: lo mismo que set_profile.sh para cada perfil. Al final ejecuta restore.sh.
# Si un cambio de modo exige reiniciar, se detiene y dice exactamente qué ejecutar después del reinicio.
#
# Usa set_profile.sh versión 2 (paso 4c: desbloqueo previo del EMC y zona tj-thermal desactivada).
#
# Salida: resultados/validacion/validacion_p5_<fecha>.txt

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$DIR/.." && pwd)"
mkdir -p "$RAIZ/resultados/validacion"
SALIDA="$RAIZ/resultados/validacion/validacion_p5_$(date +%Y%m%d_%H%M%S).txt"
PERFILES=("$@")
[ ${#PERFILES[@]} -eq 0 ] && PERFILES=(7W NANO_EMU MAXN 25W 15W)
sudo -v || exit 1
INICIO=$(date +%s)

{
echo "Validación de perfiles EXP-P1 — $(date -Iseconds)"
echo "Perfiles: ${PERFILES[*]}"
REINICIO=0
for i in "${!PERFILES[@]}"; do
  p="${PERFILES[$i]}"
  echo; echo "#################### $p ####################"
  sudo -v
  bash "$DIR/set_profile.sh" "$p"
  rc=$?
  echo "código de salida de set_profile $p: $rc"
  if [ $rc -eq 3 ]; then
    REINICIO=1
    echo
    ID=$(python3 -c "import json,sys; print(json.load(open('$DIR/perfiles.json'))['perfiles']['$p']['nvpmodel_id'])")
    echo ">>> El perfil $p necesita REINICIAR (el modo NO se ha cambiado). Pasos:"
    echo ">>>   1) sudo nvpmodel -m $ID     -> escribe YES: la placa se reinicia sola y arranca en ese modo"
    echo ">>>   2) cd $RAIZ && bash perfiles/validar_perfiles.sh ${PERFILES[*]:$i}"
    break
  fi
done

echo; echo "==================== RESUMEN ===================="
python3 - "$DIR" "$INICIO" "${PERFILES[@]}" << 'PY'
import json, sys, datetime
from pathlib import Path
d, inicio, perfiles = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
CONOCIDOS = ()   # sin fallos conocidos desde set_profile v2 (paso 4c)
for p in perfiles:
    f = d / f"estado_{p}.json"
    if not f.exists():
        print(f"{p:9s} SIN DATOS (no se aplicó)"); continue
    e = json.load(open(f))
    if datetime.datetime.fromisoformat(e["fecha"]).timestamp() < inicio:
        print(f"{p:9s} SIN DATOS de esta ejecución (el estado guardado es anterior)"); continue
    malos = [c["campo"] for c in e["comprobaciones"] if not c["ok"]]
    conocidos = [m for m in malos if m.startswith(CONOCIDOS)]
    nuevos = [m for m in malos if m not in conocidos]
    ef = e["efectivo"]
    print(f"{p:9s} {'OK' if not nuevos else 'FALLOS NUEVOS: ' + ', '.join(nuevos)}"
          f"  | conocidos: {', '.join(conocidos) or '-'}"
          f"  | TPC={ef['tpc_activos']} EMC={ef['emc']['rate_hz']} cap={ef['emc']['cap_hz']}")
PY

if [ $REINICIO -eq 0 ]; then
  echo; echo "#################### restore.sh ####################"
  bash "$DIR/restore.sh"
  rc=$?
  [ $rc -eq 3 ] && echo ">>> Volver al estado original necesita REINICIAR: sigue las instrucciones de restore.sh de arriba"
fi
} 2>&1 | tee "$SALIDA"

echo; echo "Validación guardada en: $SALIDA"
