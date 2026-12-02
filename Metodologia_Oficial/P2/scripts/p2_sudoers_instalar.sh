#!/bin/bash
# EXP-P2 · P2-3d-v1 · Instala (o quita) la regla sudoers que deja a medir.py leer el estado de la placa
# sin pedir contraseña. Solo autoriza 4 lecturas con argumentos FIJOS; nada más.
#
#   bash p2_sudoers_instalar.sh instalar    -> crea /etc/sudoers.d/tfg-medicion
#   bash p2_sudoers_instalar.sh comprobar   -> prueba que funciona y que no abre nada más
#   bash p2_sudoers_instalar.sh quitar      -> la borra (deshace todo)
#
# Qué cambia en el sistema: SOLO el fichero /etc/sudoers.d/tfg-medicion (root:root, modo 0440).
# Cómo deshacerlo: sudo rm /etc/sudoers.d/tfg-medicion
set -u
DEST=/etc/sudoers.d/tfg-medicion
USUARIO=$(id -un)
SEC="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"   # el PATH que usa sudo (secure_path)
ACCION=${1:-}

ruta() { PATH=$SEC command -v "$1" 2>/dev/null; }

case "$ACCION" in
  instalar)
    NVP=$(ruta nvpmodel); JC=$(ruta jetson_clocks); CAT=$(ruta cat)
    for x in "$NVP" "$JC" "$CAT"; do
      [ -n "$x" ] || { echo "ERROR: no encuentro nvpmodel, jetson_clocks o cat en $SEC. No toco nada."; exit 1; }
    done
    EMC=/sys/kernel/debug/bpmp/debug/clk/emc
    TMP=$(mktemp)
    {
      echo "# EXP-P2 (TFG): lecturas de estado para medicion/medir.py. Quitar con: sudo rm $DEST"
      echo "$USUARIO ALL=(root) NOPASSWD: $NVP -q, $JC --show, $CAT $EMC/rate, $CAT $EMC/mrq_rate_locked"
    } > "$TMP"
    echo "--- Contenido que se va a instalar:"; cat "$TMP"; echo "---"
    # Validar la sintaxis ANTES de instalar: un error en sudoers puede dejarte sin sudo
    if ! sudo visudo -cf "$TMP"; then
      echo "ERROR: visudo rechaza el fichero. No se instala nada."; rm -f "$TMP"; exit 1
    fi
    sudo install -m 0440 -o root -g root "$TMP" "$DEST" || { echo "ERROR al instalar"; rm -f "$TMP"; exit 1; }
    rm -f "$TMP"
    # Validar el conjunto de reglas ya instalado; si algo va mal, se retira lo instalado
    if ! sudo visudo -c >/dev/null; then
      echo "ERROR: el conjunto de reglas no es válido. Retiro $DEST."; sudo rm -f "$DEST"; exit 1
    fi
    echo "Instalado: $DEST"
    echo "Ahora ejecuta:  bash $0 comprobar"
    ;;
  comprobar)
    fallos=0
    sudo -k                        # olvida la contraseña en caché: si no, todo "funcionaría" por la caché
    ok()   { echo "  [OK ] $1"; }
    mal()  { echo "  [MAL] $1"; fallos=$((fallos+1)); }
    echo "Lecturas que DEBEN funcionar sin contraseña:"
    sudo -n nvpmodel -q 2>&1 | grep -q "NV Power Mode" && ok "nvpmodel -q" || mal "nvpmodel -q"
    sudo -n jetson_clocks --show 2>&1 | grep -q "SOC family" && ok "jetson_clocks --show" || mal "jetson_clocks --show"
    v=$(sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/rate 2>&1); [[ "$v" =~ ^[0-9]+$ ]] && ok "emc/rate = $v Hz" || mal "emc/rate ($v)"
    v=$(sudo -n cat /sys/kernel/debug/bpmp/debug/clk/emc/mrq_rate_locked 2>&1); [ -n "$v" ] && ok "emc/mrq_rate_locked = $v" || mal "mrq_rate_locked"
    echo "Cosas que NO deben funcionar sin contraseña (si alguna funciona, la regla es demasiado amplia):"
    for c in "cat /etc/shadow" "nvpmodel -m 0" "jetson_clocks" "true"; do
      if sudo -n $c >/dev/null 2>&1; then mal "sudo -n $c FUNCIONA (no debería)"; else ok "sudo -n $c pide contraseña"; fi
    done
    [ "$fallos" -eq 0 ] && echo "RESULTADO: OK" || echo "RESULTADO: HAY $fallos FALLOS"
    exit "$fallos"
    ;;
  quitar)
    sudo rm -f "$DEST" && echo "Quitado $DEST. Todo como antes."
    ;;
  *)
    echo "Uso: bash $0 instalar | comprobar | quitar"; exit 2
    ;;
esac
