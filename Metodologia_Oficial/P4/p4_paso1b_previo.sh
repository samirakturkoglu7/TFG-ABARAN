#!/usr/bin/env bash
# VERSION: EXP-P4-paso1b-v1
# EXP-P4 - Paso 1b (parte previa, con escritorio): copia del teacher (D72) e instalabilidad (A6).
# NO instala nada: "pip install --dry-run" solo resuelve dependencias y dice qué instalaría.
# Lo único que escribe fuera del repo es la copia de seguridad ~/ABARAN/respaldo_P3_teacher/
# (se deshace con: rm -r ~/ABARAN/respaldo_P3_teacher).
# Uso: bash Metodologia_Oficial/P4/p4_paso1b_previo.sh
# Salida: Metodologia_Oficial/P4/resultados/P4_paso1b_previo.txt

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MO="$(cd "$AQUI/.." && pwd)"
R="$MO/P4/resultados"; mkdir -p "$R"
OUT="$R/P4_paso1b_previo.txt"
RESP="$HOME/ABARAN/respaldo_P3_teacher"
RESTR="/tmp/p4_restricciones.txt"

sec() { echo; echo "===== $1 ====="; }

{
echo "EXP-P4-paso1b-v1 (previo)  $(date -Is)"

sec "D72: copia de seguridad del teacher (copia, no mueve)"
mkdir -p "$RESP"
for f in unet64_no_s1.pth unet64_no_s2.pth unet64_no_s3.pth unet64_no_s2.onnx; do
  if [ -f "$RESP/$f" ]; then
    echo "ya existe: $f (no se sobrescribe)"
  else
    cp -p "$MO/modelos/$f" "$RESP/$f" && echo "copiado: $f"
  fi
done
(cd "$MO/modelos" && sha256sum unet64_no_s1.pth unet64_no_s2.pth unet64_no_s3.pth unet64_no_s2.onnx) > "$RESP/SHA256SUMS"
echo "Comprobación de la copia:"
(cd "$RESP" && sha256sum -c SHA256SUMS)
du -sh "$RESP"

sec "A6: instalabilidad SIN instalar (pip install --dry-run, restricción numpy==1.26.4)"
echo "numpy==1.26.4" > "$RESTR"
python3 -m pip --version
for p in polygraphy onnx-graphsurgeon "nvidia-modelopt[onnx]"; do
  echo
  echo "--- $p"
  python3 -m pip install --user --dry-run --no-cache-dir -c "$RESTR" "$p" 2>&1 | tail -n 30
done
echo
echo "--- versiones publicadas de nvidia-modelopt"
python3 -m pip index versions nvidia-modelopt 2>&1 | head -n 3

sec "Comprobación: nada ha cambiado en pip"
python3 -m pip freeze > /tmp/p4_freeze_ahora.txt 2>&1
if diff -q "$R/P4_paso1_pip_freeze.txt" /tmp/p4_freeze_ahora.txt >/dev/null; then
  echo "pip freeze idéntico al del Paso 1a: OK"
else
  echo "pip freeze DISTINTO del Paso 1a (no debería). Diferencias:"
  diff "$R/P4_paso1_pip_freeze.txt" /tmp/p4_freeze_ahora.txt
fi
} 2>&1 | tee "$OUT"
