#!/usr/bin/env bash
# Marcador de versión: EXP-P3-paso1-v1
# EXP-P3 · Paso 1 · Reconocimiento del entorno de la Jetson.
# SOLO LECTURA: no modifica nada del sistema ni del repo.
# Uso (desde la raíz del repo): bash Metodologia_Oficial/P3/paso1_entorno.sh

MO="Metodologia_Oficial"

# Separador para que la salida se lea por secciones
sec() { echo; echo "===== $1 ====="; }

sec "Fecha y sistema"
date -Iseconds
hostname
uname -r
cat /etc/nv_tegra_release 2>/dev/null || echo "sin /etc/nv_tegra_release"
systemctl get-default

sec "Modo nvpmodel actual (sudo -n: no pide contraseña, falla si la necesita)"
nvpmodel -q 2>&1 || sudo -n nvpmodel -q 2>&1 || echo "nvpmodel -q no disponible sin contraseña"

sec "Modos definidos en /etc/nvpmodel.conf (ID y nombre)"
grep -n "POWER_MODEL" /etc/nvpmodel.conf 2>/dev/null || echo "no se pudo leer /etc/nvpmodel.conf"

sec "CPU y memoria"
nproc
cat /sys/devices/system/cpu/online
free -m

sec "Disco en el repo"
df -h .

sec "Estructura de Metodologia_Oficial"
ls -la "$MO"
ls -la "$MO/P1/perfiles" 2>&1
ls -la "$MO/medicion" 2>&1
ls -la "$MO/resultados" 2>&1

sec "Versión de medir.py (debe aparecer P2-4c-v1)"
grep -n "P2-4c-v1" "$MO/medicion/medir.py" || echo "AVISO: medir.py NO marca P2-4c-v1"

sec "Funciones y clases públicas de medir.py"
grep -nE "^(def|class) " "$MO/medicion/medir.py"

sec "Cabeceras y nº de filas de los CSV compartidos"
for f in mediciones.csv etapas.csv sesiones.csv; do
  if [ -f "$MO/resultados/$f" ]; then
    echo "--- $f ($(wc -l < "$MO/resultados/$f") líneas)"; head -1 "$MO/resultados/$f"
  else
    echo "--- $f no existe"
  fi
done

sec "Reposo propio de P2"
cat "$MO/P2/resultados/reposo_medir.csv" 2>&1

sec "Python y librerías"
python3 --version
python3 - <<'EOF'
import importlib
for nombre in ["numpy", "scipy", "matplotlib", "torch", "onnx", "onnxruntime", "tensorrt", "pandas"]:
    try:
        m = importlib.import_module(nombre)
        print(f"{nombre:12s} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"{nombre:12s} NO ({type(e).__name__})")
try:
    import torch
    print("cuda disponible:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("dispositivo:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch no importable:", e)
try:
    import onnxruntime as ort
    print("onnxruntime providers:", ort.get_available_providers())
except Exception:
    pass
EOF

sec "Herramientas"
for h in tmux nohup tegrastats jetson_clocks git; do
  printf "%-14s %s\n" "$h" "$(command -v $h || echo NO)"
done

sec "Qué ignora git (líneas que empiezan por :: = NO ignorado)"
git check-ignore -v -n \
  "$MO/datos/train_ruidosa.npy" \
  "$MO/datos/hashes.txt" \
  "$MO/engines/m.engine" \
  "$MO/engines/m.plan" \
  "$MO/modelos/m.pth" \
  "$MO/modelos/m.onnx" \
  "$MO/resultados/mediciones.csv" \
  "$MO/resultados/tegrastats_crudo.log" \
  "$MO/P3/resultados/x.log"

sec "Fin del reconocimiento"
