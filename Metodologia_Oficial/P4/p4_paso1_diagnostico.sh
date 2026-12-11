#!/usr/bin/env bash
# VERSION: EXP-P4-paso1-v2
# EXP-P4 - Paso 1a: diagnóstico del entorno (SOLO LECTURA).
# No cambia el modo de potencia, ni sysfs, ni /etc. No construye engines.
# Uso (desde cualquier carpeta):  bash Metodologia_Oficial/P4/p4_paso1_diagnostico.sh
# Genera en Metodologia_Oficial/P4/resultados/:
#   P4_paso1_sistema.txt, P4_paso1_repo.txt, P4_paso1_entorno.txt,
#   P4_paso1_entorno.json (lo escribe p4_entorno.py), P4_paso1_pip_freeze.txt
# No usa "set -e": si un comando falla, se registra el error y se sigue.

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"      # .../Metodologia_Oficial/P4
MO="$(cd "$AQUI/.." && pwd)"                               # .../Metodologia_Oficial
RAIZ="$(cd "$MO/.." && pwd)"                               # raíz del repo
R="$MO/P4/resultados"
mkdir -p "$R"
SIS="$R/P4_paso1_sistema.txt"
REP="$R/P4_paso1_repo.txt"
: > "$SIS"
: > "$REP"
cd "$RAIZ" || { echo "No puedo entrar en $RAIZ"; exit 1; }

sec() { echo; echo "===== $1 ====="; }

echo "EXP-P4-paso1-v2  raiz=$RAIZ"
echo "Se pedirá la contraseña de sudo una vez (solo para nvpmodel -q y jetson_clocks --show)."
sudo -v

{
sec "Fecha, kernel, L4T"
date -Is; uname -r; cat /etc/nv_tegra_release
sec "nvpmodel -q"
sudo nvpmodel -q
sec "Modos definidos (POWER_MODEL)"
ls -l /etc/nvpmodel.conf /etc/nvpmodel/ 2>&1
grep -h "POWER_MODEL" /etc/nvpmodel.conf /etc/nvpmodel/nvpmodel_p3767_0003_super.conf 2>&1
sec "jetson_clocks --show"
sudo jetson_clocks --show
sec "Escritorio"
echo "default: $(systemctl get-default)"
echo "graphical.target: $(systemctl is-active graphical.target)"
echo "display-manager: $(systemctl is-active display-manager)"
sec "Temperaturas (mC)"
paste <(cat /sys/class/thermal/thermal_zone*/type) <(cat /sys/class/thermal/thermal_zone*/temp)
sec "Ventilador (hwmon, pwm1)"
for h in /sys/class/hwmon/hwmon*; do echo "$h $(cat "$h/name" 2>/dev/null) pwm1=$(cat "$h/pwm1" 2>/dev/null)"; done
sec "tegrastats (una muestra)"
timeout 3 tegrastats --interval 1000 | head -n 2
sec "Memoria y disco"
free -m; df -h "$RAIZ"
sec "Paquetes TensorRT / cuDNN / CUDA"
dpkg -l | grep -E "nvinfer|tensorrt|cudnn|cuda-toolkit|cuda-cudart" | awk '{print $2, $3}'
sec "trtexec y polygraphy"
ls -l /usr/src/tensorrt/bin/trtexec
/usr/src/tensorrt/bin/trtexec --help 2>&1 | head -n 3
which polygraphy || echo "polygraphy: no está en el PATH"
sec "pip"
python3 -m pip --version
python3 -m pip list 2>/dev/null | grep -iE "numpy|torch|onnx|protobuf|tensorrt|polygraphy|graphsurgeon|modelopt|pycuda|cuda-python|matplotlib"
} 2>&1 | tee -a "$SIS"

python3 -m pip freeze > "$R/P4_paso1_pip_freeze.txt" 2>&1

{
sec "Último commit"
git log -1 --format="%h %ad %s"
sec "medir.py: marcador de versión y funciones"
grep -nE "P2-[0-9]+[a-z]?-v[0-9]+" "$MO/medicion/medir.py" | head -n 5
grep -nE "^def |^    def " "$MO/medicion/medir.py"
sec "Firma de medir_inferencia"
grep -n -A 25 "def medir_inferencia" "$MO/medicion/medir.py"
sec "P1/perfiles"
ls -la "$MO/P1/perfiles/"
sec "Lanzador de P2 (primeras 120 líneas)"
sed -n '1,120p' "$MO/P2/scripts/p2_lanzar.sh"
sec "git check-ignore (lo que aparece con '::' NO se ignora)"
git check-ignore -v -n Metodologia_Oficial/engines/x.engine Metodologia_Oficial/engines/x.plan \
  Metodologia_Oficial/datos/x.npy Metodologia_Oficial/engines/timing_cache.bin \
  Metodologia_Oficial/engines/calib/x.cache Metodologia_Oficial/engines/manifest.json \
  Metodologia_Oficial/modelos/x.onnx
sec "modelos/, datos/, engines/"
ls -la "$MO/modelos/" "$MO/datos/" "$MO/engines/"
sec "modelos_onnx.json (inicio)"
head -c 2000 "$MO/modelos/modelos_onnx.json"; echo
sec "datos/hashes.txt (inicio)"
head -n 20 "$MO/datos/hashes.txt"
sec "Scripts de P3 y sus funciones"
ls "$MO/P3/"
grep -nE "VERSION|EXP-P3|^def " "$MO/P3/calidad.py" "$MO/P3/evaluar.py" "$MO/P3/exportar_onnx.py"
sec "Último D en la bitácora de P3"
grep -oE "\bD[0-9]{2,3}\b" "$MO/P3/analisis/EXP-P3_bitacora.md" | sort -V | uniq | tail -n 3
sec ".pth del teacher (búsqueda en ~, profundidad 6)"
find ~ -maxdepth 6 -name "unet64_no_s*.pth" 2>/dev/null
} 2>&1 | tee -a "$REP"

echo
echo "===== p4_entorno.py (2-3 min) ====="
python3 "$MO/P4/p4_entorno.py" 2>&1 | tee "$R/P4_paso1_entorno.txt"

echo
echo "===== Ficheros generados ====="
ls -l "$R"/P4_paso1_*
