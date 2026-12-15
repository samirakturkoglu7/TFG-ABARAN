#!/usr/bin/env bash
# VERSION: EXP-P4-paso2-v1
# EXP-P4 - Paso 2: instalación de onnx-graphsurgeon y polygraphy (D74), con protección del entorno (A6).
# QUÉ CAMBIA: añade 2 paquetes Python puros en ~/.local (pip --user). No toca torch, numpy, onnx ni protobuf
#   (fijados con -c; si pip intentara cambiarlos, la instalación falla en vez de cambiarlos).
# CÓMO SE DESHACE: python3 -m pip uninstall -y polygraphy onnx-graphsurgeon
# Uso: bash Metodologia_Oficial/P4/p4_paso2_instalar.sh
# Salida: P4/resultados/P4_paso2_instalar.txt, P4_paso2_pip_antes.txt, P4_paso2_pip_despues.txt

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MO="$(cd "$AQUI/.." && pwd)"
R="$MO/P4/resultados"; mkdir -p "$R"
OUT="$R/P4_paso2_instalar.txt"
RESTR="/tmp/p4_restricciones_paso2.txt"

sec() { echo; echo "===== $1 ====="; }

{
echo "EXP-P4-paso2-v1  $(date -Is)"

sec "pip freeze ANTES"
python3 -m pip freeze > "$R/P4_paso2_pip_antes.txt" 2>&1
wc -l < "$R/P4_paso2_pip_antes.txt"

sec "Restricciones (no se pueden cambiar)"
cat > "$RESTR" <<'EOF'
numpy==1.26.4
onnx==1.23.2
protobuf==7.37.0
onnxruntime==1.23.2
EOF
cat "$RESTR"

sec "Instalación (--user, versiones fijadas)"
python3 -m pip install --user --no-cache-dir -c "$RESTR" polygraphy==0.53.6 onnx-graphsurgeon==0.6.1
echo "pip install -> código $?"

sec "pip freeze DESPUÉS y diferencias (solo deben aparecer polygraphy y onnx_graphsurgeon)"
python3 -m pip freeze > "$R/P4_paso2_pip_despues.txt" 2>&1
diff "$R/P4_paso2_pip_antes.txt" "$R/P4_paso2_pip_despues.txt"

sec "Comprobación de importación y versiones"
python3 - <<'EOF'
import numpy, torch, onnx, onnxruntime, google.protobuf, tensorrt
import onnx_graphsurgeon as gs, polygraphy
print("numpy", numpy.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
print("onnx", onnx.__version__, "| onnxruntime", onnxruntime.__version__, "| protobuf", google.protobuf.__version__)
print("tensorrt", tensorrt.__version__, "| onnx_graphsurgeon", gs.__version__, "| polygraphy", polygraphy.__version__)
ok = (numpy.__version__ == "1.26.4" and torch.__version__.startswith("2.5.0a0+872d972e41")
      and onnx.__version__ == "1.23.2" and tensorrt.__version__ == "10.3.0" and torch.cuda.is_available())
print("ENTORNO INTACTO:", "OK" if ok else "FALLO")
EOF
} 2>&1 | tee "$OUT"
