#!/bin/bash
# EXP-P1 · Paso 6 (bloque 0) · ¿El consumo del ventilador entra en VDD_IN?
#
# En el perfil 7W, alterna el ventilador entre pwm 255 y pwm 0 en 4 fases de 40 s
# (255, 0, 255, 0) midiendo con tegrastats. Si VDD_IN cambia de forma clara entre fases,
# el ventilador SÍ se mide en VDD_IN. Resultado en resultados/prueba_ventilador.csv.
#
# MODIFICA EL SISTEMA: perfil 7W (set_profile) y el ventilador. Con pwm 0 la placa
# se calienta algo (40 s en reposo; las zonas térmicas siguen protegiendo). Al terminar deja pwm 255.

set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$DIR/.." && pwd)"
mkdir -p "$RAIZ/resultados/tegrastats"
sudo -v || exit 2
ESCRITORIO=$(systemctl is-active display-manager 2>/dev/null)

bash "$DIR/set_profile.sh" 7W || { echo "ERROR: 7W no válido"; exit 1; }
PWM_FILE="$(dirname "$(grep -l '^pwmfan$' /sys/class/hwmon/hwmon*/name | head -n 1)")/pwm1"
echo "Estabilizando 60 s..."; sleep 60

N=1
for PWM in 255 0 255 0; do
  sudo -v
  echo "$PWM" | sudo tee "$PWM_FILE" > /dev/null
  LOG="$RAIZ/resultados/tegrastats/ventilador_7W_fase${N}_pwm${PWM}_$(date +%Y%m%d_%H%M%S).log"
  echo "Fase $N: pwm1=$PWM, 40 s"
  sudo timeout 40 tegrastats --interval 100 > "$LOG"
  python3 "$DIR/procesar_reposo.py" --log "$LOG" --csv "$RAIZ/resultados/prueba_ventilador.csv" \
    --perfil "7W|pwm=$PWM" --repeticion "$N" --bloque 0 --descartar 10 --min-muestras 200 \
    --escritorio "$ESCRITORIO" --pwm1 "$PWM"
  N=$((N+1))
done
echo 255 | sudo tee "$PWM_FILE" > /dev/null
echo "Ventilador de vuelta a 255."
