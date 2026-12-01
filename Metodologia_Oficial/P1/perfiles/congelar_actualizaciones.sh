#!/bin/bash
# EXP-P1 · Paso 2 · Congelar las actualizaciones de paquetes durante la campaña de experimentos
#
# MODIFICA EL SISTEMA (reversible):
#   1) Desactiva los temporizadores apt-daily.timer y apt-daily-upgrade.timer
#      (son los que descargan e instalan actualizaciones automáticas).
#   2) Marca como "hold" los paquetes de NVIDIA / CUDA / cuDNN / TensorRT:
#      apt no los actualizará aunque alguien ejecute "apt upgrade".
#
# Uso:
#   bash perfiles/congelar_actualizaciones.sh             -> congela
#   bash perfiles/congelar_actualizaciones.sh --estado    -> muestra el estado (solo lectura)
#   bash perfiles/congelar_actualizaciones.sh --deshacer  -> lo revierte todo

set -u
RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$RAIZ/perfiles/estado_original"
LISTA="$DIR/paquetes_congelados.txt"        # paquetes que ESTE script ha congelado
PREVIOS="$DIR/paquetes_hold_previos.txt"    # paquetes que ya estaban congelados antes (no se tocan al deshacer)
TIMERS="apt-daily.timer apt-daily-upgrade.timer"

estado() {
  echo "--- Temporizadores apt (habilitado / activo)"
  for t in $TIMERS; do echo "$t: $(systemctl is-enabled $t 2>&1) / $(systemctl is-active $t 2>&1)"; done
  echo "--- Paquetes en hold: $(apt-mark showhold | wc -l)"
  [ -f "$LISTA" ] && echo "--- Congelados por este script: $(wc -l < "$LISTA") (lista en $LISTA)"
}

case "${1:-}" in
  --estado)
    estado
    ;;
  --deshacer)
    sudo -v || exit 1
    sudo systemctl enable --now $TIMERS
    if [ -f "$LISTA" ]; then
      xargs -a "$LISTA" sudo apt-mark unhold > /dev/null
      echo "Descongelados $(wc -l < "$LISTA") paquetes."
    fi
    estado
    ;;
  "")
    sudo -v || exit 1
    mkdir -p "$DIR"
    apt-mark showhold | sort -u > "$PREVIOS"
    # Paquetes de la pila NVIDIA instalados ahora mismo
    dpkg-query -W -f='${Package}\n' \
      | grep -E '^(nvidia-|cuda-|libcudnn|cudnn|libnvinfer|python3-libnvinfer|tensorrt)' \
      | sort -u | comm -23 - "$PREVIOS" > "$LISTA"
    echo "Se van a congelar $(wc -l < "$LISTA") paquetes (lista en $LISTA)."
    xargs -a "$LISTA" sudo apt-mark hold > /dev/null
    sudo systemctl disable --now $TIMERS
    estado
    ;;
  *)
    echo "Uso: bash $0 [--estado | --deshacer]"; exit 1
    ;;
esac
