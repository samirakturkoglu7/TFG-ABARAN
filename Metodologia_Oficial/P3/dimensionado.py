#!/usr/bin/env python3
"""
EXP-P3 · Paso 5 · Dimensionado de la UNet1D ANTES de entrenar (perfil MAXN, PyTorch FP32).
Marcador de versión: EXP-P3-paso5-v1

Mide con medicion/medir.py (P2-4c-v1) la latencia de inferencia de:
  - identidad (suelo de coste fijo) y unet<ancho> para cada ancho, con pesos aleatorios SIN entrenar
    (la latencia no depende de los valores de los pesos);
  - batch 1 y 32 (por defecto), modo "latencia" (eventos CUDA, sincronizando cada iteración).
Cada medida se añade a resultados/mediciones.csv. Valores de las columnas (D52):
  fase=infer, runtime=pytorch, precision=fp32, kd=no, seed=0 (= pesos aleatorios sin entrenar),
  tamano_bc=<ancho> (vacío en la identidad), repeticion=--repeticion.
Es reanudable: si una medida OK/AVISO con el mismo run_id ya existe, la salta.

NO se lanza a mano: va dentro del lanzador de P2 (aplica y verifica el perfil, ver el .txt):
    bash P2/scripts/p2_lanzar.sh MAXN -- python3 P3/dimensionado.py
Exige la temperatura ambiente: --temp-ambiente o export TFG_TEMP_AMBIENTE (A3).
"""
import argparse
import csv
import gc
import os
import subprocess
import sys
from pathlib import Path

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent                      # Metodologia_Oficial/
sys.path.insert(0, str(DIR_BASE / "medicion"))
sys.path.insert(0, str(DIR_P3))

import medir      # noqa: E402
import modelos    # noqa: E402
import torch      # noqa: E402

VERSION = "EXP-P3-paso5-v1"
VERSION_MEDIR_ESPERADA = "P2-4c-v1"
DISPOSITIVO = "cuda"                          # solo se cambia en las pruebas sin GPU
SEED_SIN_ENTRENAR = 0                         # semilla de pesos y entrada; en la columna seed
KD_DIMENSIONADO = "no"


def nombre_nvpmodel():
    """Nombre real del modo activo (p. ej. 'MAXN_SUPER (ID 2)'), leído de `nvpmodel -q` (A3)."""
    try:
        lineas = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout.splitlines()
        nombre = next((l.split(":", 1)[1].strip() for l in lineas if l.startswith("NV Power Mode:")), None)
        ident = next((l.strip() for l in lineas if l.strip().isdigit()), None)
        return f"{nombre} (ID {ident})" if nombre else "desconocido"
    except Exception:
        return "desconocido"


def flags_pytorch():
    """Opciones de PyTorch que afectan a lo que significa 'fp32' en las convoluciones (D53)."""
    return (f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} "
            f"cudnn.benchmark={torch.backends.cudnn.benchmark} "
            f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}")


def run_ids_validos(ruta):
    """run_id de las medidas OK/AVISO ya registradas (medir.py no permite duplicarlas)."""
    ruta = Path(ruta)
    if not ruta.is_file():
        return set()
    with open(ruta, newline="") as f:
        return {r["run_id"] for r in csv.DictReader(f) if r["estado"].startswith(("OK", "AVISO"))}


def crear_infer(modelo, x):
    """UNA inferencia. Sin sincronizar dentro (lo hace medir.py)."""
    def infer():
        with torch.no_grad():
            modelo(x)
    return infer


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3 paso 5: dimensionado de la UNet1D (latencia, MAXN, PyTorch FP32).")
    ap.add_argument("--anchos", type=int, nargs="+", default=list(modelos.ANCHOS_DIMENSIONADO))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--repeticion", type=int, default=1)
    ap.add_argument("--min-iter", type=int, default=200,
                    help="iteraciones mínimas de la pasada de latencia (con 10 s de ventana mínima; D52)")
    ap.add_argument("--min-seg", type=float, default=10.0)
    ap.add_argument("--temp-ambiente", type=float, default=None,
                    help="°C de la sala (o export TFG_TEMP_AMBIENTE); obligatoria (A3)")
    args = ap.parse_args(argv)

    print(f"[{VERSION}] medir.py {medir.VERSION} · torch {torch.__version__} · {flags_pytorch()}")
    if medir.VERSION != VERSION_MEDIR_ESPERADA:
        print(f"ERROR: medir.py es {medir.VERSION} y se esperaba {VERSION_MEDIR_ESPERADA}. PARA.")
        return 2
    temp = args.temp_ambiente
    if temp is None and os.environ.get("TFG_TEMP_AMBIENTE"):
        temp = float(os.environ["TFG_TEMP_AMBIENTE"].replace(",", "."))
    if temp is None:
        print("ERROR: falta la temperatura ambiente (--temp-ambiente o export TFG_TEMP_AMBIENTE). PARA.")
        return 2

    nvp = nombre_nvpmodel()
    notas = f"EXP-P3 paso5 dimensionado; nvpmodel={nvp}; {flags_pytorch()}"
    try:
        perfil = medir.iniciar_sesion(temp_ambiente_c=temp, notas=notas)
    except medir.CondicionInvalida as e:
        print(f"NO SE MIDE: {e}")
        return 1
    medir.escribir_sesion(medir.fila_sesion())
    print(f"perfil: {perfil.cadena} | nvpmodel: {nvp} | reposo: {perfil.p_reposo_w} W ({perfil.reposo_fuente}) | "
          f"T ambiente: {temp} °C")

    configuraciones = [("identidad", None)] + [(f"unet{a}", a) for a in args.anchos]
    total = len(configuraciones) * len(args.batches)
    hechas = {"ok": 0, "saltadas": 0, "mal": 0}
    ruta_med = medir.RUTA_RESULTADOS / "mediciones.csv"
    n = 0
    for nombre, ancho in configuraciones:
        torch.manual_seed(SEED_SIN_ENTRENAR)
        modelo = modelos.crear_modelo(nombre).to(DISPOSITIVO).eval()
        for batch in args.batches:
            n += 1
            ctx = medir.ContextoMedida(fase="infer", modelo=nombre, tamano_bc=ancho, kd=KD_DIMENSIONADO,
                                       runtime="pytorch", precision="fp32", batch=batch,
                                       repeticion=args.repeticion, seed=SEED_SIN_ENTRENAR)
            run_id = medir.generar_run_id(perfil.cadena, ctx.fase, ctx.modelo, ctx.tamano_bc, ctx.kd,
                                          ctx.runtime, ctx.precision, ctx.batch, ctx.repeticion)
            etiqueta = f"[{n}/{total}] {nombre} b{batch}"
            if run_id in run_ids_validos(ruta_med):
                print(f"{etiqueta}: ya medido (run_id {run_id}); se salta. Para repetir usa --repeticion.")
                hechas["saltadas"] += 1
                continue
            x = torch.randn(batch, 2, modelos.LONGITUD, device=DISPOSITIVO)
            infer = crear_infer(modelo, x)
            try:
                r = medir.medir_inferencia(infer, ctx, modo="latencia", calentamiento=50,
                                           min_iter=args.min_iter, min_seg=args.min_seg)
            except medir.ParadaSeguridad as e:
                medir.registrar_medicion(e.resultado)
                print(f"{etiqueta}: PARADA DE SEGURIDAD por temperatura. Se registra y se para todo.")
                return 3
            medir.registrar_medicion(r)
            if r.estado.startswith(("OK", "AVISO")):
                hechas["ok"] += 1
                print(f"{etiqueta}: {r.estado} | p50 {r.lat_p50_ms:.4f} ms  p95 {r.lat_p95_ms:.4f} ms  "
                      f"media {r.lat_media_ms:.4f} ms | n={r.n_iter} | T ini {r.temp_ini_c} °C  max {r.temp_max_c} °C | "
                      f"CUDA max {r.cuda_max_alloc_mb:.1f} MB", flush=True)
            else:
                hechas["mal"] += 1
                print(f"{etiqueta}: {r.estado}  {r.error}", flush=True)
                if r.estado.startswith("INVALIDA"):
                    print("Condiciones inválidas: se para (se repetirían en todas las medidas). Corrige y relanza: "
                          "las medidas OK ya hechas se saltan.")
                    return 1
            del x, infer
        del modelo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[{VERSION}] medidas OK/AVISO: {hechas['ok']} · saltadas: {hechas['saltadas']} · fallidas: {hechas['mal']}")
    print(f"mediciones: {ruta_med}")
    return 0 if hechas["mal"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
