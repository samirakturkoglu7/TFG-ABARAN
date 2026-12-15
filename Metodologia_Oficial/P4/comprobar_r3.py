#!/usr/bin/env python3
# VERSION: EXP-P4-paso3b-v1
"""
EXP-P4 - Paso 3b: regla R3 (fijada en el Paso 2, antes de construir) para los engines fp32 de TensorRT.

R3: diferencia absoluta máxima entre el engine fp32 (FP32 estricto, TF32 desactivado) y PyTorch FP32 ESTRICTO en GPU
    (cudnn.allow_tf32 = False, matmul.allow_tf32 = False), en 500 ejemplos de test (100 por grupo de SNR):
      <= 1e-4 en w64 y w16, <= 1e-3 en w4  -> OK
    Si se supera: árbitro float64 (PyTorch .double() en CPU):
      error(TensorRT frente a f64) <= 2 x error(PyTorch estricto frente a f64) -> OK_F64; si no, FALLO.
Además (informativo, sin criterio): error frente a float64 de todas las variantes (PyTorch estricto, PyTorch con TF32
permitido, PyTorch CPU, ONNX Runtime, TensorRT fp32/tf32/fp16). Así cada diferencia se atribuye a quien la produce.

Solo comprobación numérica: el test no se usa para ajustar nada. No mide tiempo ni energía (no necesita el lanzador).
Los engines se ejecutan en un stream de CUDA propio (D87).
Reutiliza sin modificar P3/modelos.py (crear_modelo) y P4/construir_engines.py (MotorTRT, salida_ort).
Salida: P4/resultados/P4_paso3b_r3.csv (y la tabla por pantalla).
"""
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR_P4 = Path(__file__).resolve().parent
MO = DIR_P4.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(DIR_P4))
import modelos  # noqa: E402  (P3, EXP-P3-paso4-v1)
import construir_engines as ce  # noqa: E402

VERSION = "EXP-P4-paso3b-v1"
GRUPOS = (0.0, 5.0, 10.0, 15.0, 20.0)
N_POR_GRUPO = 100
UMBRAL_R3 = {"unet64": 1e-4, "unet16": 1e-4, "unet4": 1e-3}
LOTE = 32
SALIDA_CSV = MO / "P4" / "resultados" / "P4_paso3b_r3.csv"


def subconjunto():
    """Los mismos 500 ejemplos que construir_engines.py (se comprueba que los índices coinciden)."""
    x = np.load(MO / "datos" / "test_ruidosa.npy", mmap_mode="r")
    s = np.load(MO / "datos" / "test_snr_db.npy").astype(np.float64)
    idx = np.concatenate([np.where(np.isclose(s, g))[0][:N_POR_GRUPO] for g in GRUPOS])
    g_cercano = np.array(GRUPOS)[np.argmin(np.abs(s[:, None] - np.array(GRUPOS)[None, :]), axis=1)]
    idx_ce = np.concatenate([np.where(g_cercano == g)[0][:N_POR_GRUPO] for g in GRUPOS])
    if not np.array_equal(idx, idx_ce):
        raise RuntimeError("los 500 índices no coinciden con los de construir_engines.py")
    return np.ascontiguousarray(x[idx], dtype=np.float32)


def fijar_tf32(cudnn, matmul):
    torch.backends.cudnn.allow_tf32 = cudnn
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def salida_torch(modelo, x, dev, dtype=torch.float32):
    modelo.eval()
    out = []
    for i in range(0, len(x), LOTE):
        xb = torch.from_numpy(x[i:i + LOTE]).to(dev).to(dtype)
        out.append(modelo(xb).double().cpu().numpy())
    return np.concatenate(out)


def salida_trt(ruta, x):
    with torch.cuda.stream(torch.cuda.Stream()):          # D87: stream propio, no el de por defecto
        m = ce.MotorTRT(ruta)
        y = m.inferir(x, LOTE).astype(np.float64)
        m.liberar()
    return y


def dmax(a, b):
    return float(np.max(np.abs(a - b)))


def main():
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    dev = torch.device("cuda")
    defecto = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    print(f"[{VERSION}] torch {torch.__version__} | valores por defecto: cudnn.allow_tf32={defecto[0]} "
          f"matmul.allow_tf32={defecto[1]}")
    x = subconjunto()
    print(f"    {len(x)} ejemplos de test (100 por grupo de SNR), los mismos que en el Paso 3a")
    with open(MO / "modelos" / "modelos_onnx.json") as f:
        manif = json.load(f)["modelos"]
    filas, fallos = [], 0
    for clave, d in manif.items():
        run = d["run"]
        base = clave.split("_")[0]                         # unet64 / unet16 / unet4
        umbral = UMBRAL_R3[base]
        t0 = time.monotonic()
        print(f"\n--- {run} (umbral R3 {umbral:.0e})", flush=True)
        red = modelos.crear_modelo(base)
        red.load_state_dict(torch.load(MO / "modelos" / f"{run}.pth", map_location="cpu", weights_only=True))
        red.eval()
        y64 = salida_torch(copy.deepcopy(red).double(), x, torch.device("cpu"), torch.float64)
        ycpu = salida_torch(red, x, torch.device("cpu"))
        red_gpu = copy.deepcopy(red).to(dev)
        fijar_tf32(False, False)
        yest = salida_torch(red_gpu, x, dev)
        fijar_tf32(True, defecto[1])                       # "FP32 (TF32 permitido)" de P3: cudnn True, matmul False
        ytf = salida_torch(red_gpu, x, dev)
        fijar_tf32(*defecto)
        yort = ce.salida_ort(MO / "modelos" / d["archivo"], x).astype(np.float64)
        trt = {p: salida_trt(MO / "engines" / f"{run}_{p}.engine", x) for p in ("fp32", "tf32", "fp16")}

        d_r3 = dmax(trt["fp32"], yest)
        e_trt, e_est = dmax(trt["fp32"], y64), dmax(yest, y64)
        if d_r3 <= umbral:
            veredicto = "OK"
        elif e_trt <= 2 * e_est:
            veredicto = "OK_F64"
        else:
            veredicto = "FALLO"
            fallos += 1
        fila = {
            "run": run, "modelo": base, "umbral_r3": umbral, "escala_salida": float(np.max(np.abs(y64))),
            "dif_trt_fp32_vs_torch_estricto_gpu": d_r3, "veredicto_r3": veredicto,
            "dif_trt_fp32_vs_torch_cpu": dmax(trt["fp32"], ycpu), "dif_trt_fp32_vs_ort": dmax(trt["fp32"], yort),
            "dif_torch_estricto_gpu_vs_cpu": dmax(yest, ycpu),
            "dif_trt_tf32_vs_torch_tf32": dmax(trt["tf32"], ytf),
            "err_f64_torch_estricto_gpu": e_est, "err_f64_torch_cpu": dmax(ycpu, y64), "err_f64_ort": dmax(yort, y64),
            "err_f64_trt_fp32": e_trt, "err_f64_torch_tf32": dmax(ytf, y64),
            "err_f64_trt_tf32": dmax(trt["tf32"], y64), "err_f64_trt_fp16": dmax(trt["fp16"], y64),
            "version": VERSION,
        }
        filas.append(fila)
        print(f"    R3: TensorRT fp32 frente a PyTorch estricto GPU = {d_r3:.3e} -> {veredicto}")
        print(f"    error frente a float64: torch estricto GPU {e_est:.2e} | torch CPU {fila['err_f64_torch_cpu']:.2e} | "
              f"ORT {fila['err_f64_ort']:.2e} | TRT fp32 {e_trt:.2e}")
        print(f"                            torch TF32 {fila['err_f64_torch_tf32']:.2e} | TRT tf32 "
              f"{fila['err_f64_trt_tf32']:.2e} | TRT fp16 {fila['err_f64_trt_fp16']:.2e}   ({time.monotonic() - t0:.0f} s)")
        del red_gpu
        torch.cuda.empty_cache()

    SALIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SALIDA_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        for fl in filas:
            w.writerow({k: (f"{v:.4e}" if isinstance(v, float) else v) for k, v in fl.items()})
    print("\n===== RESUMEN R3 (diferencia absoluta máxima; escala de la salida ~2,5) =====")
    print(f"{'run':24s} {'umbral':>7s} {'TRT-torchE':>11s} {'R3':>7s} | {'f64:torchE':>10s} {'f64:TRT32':>10s} "
          f"{'f64:torchTF':>11s} {'f64:TRTtf':>10s} {'f64:TRT16':>10s}")
    for fl in filas:
        print(f"{fl['run']:24s} {fl['umbral_r3']:7.0e} {fl['dif_trt_fp32_vs_torch_estricto_gpu']:11.2e} "
              f"{fl['veredicto_r3']:>7s} | {fl['err_f64_torch_estricto_gpu']:10.2e} {fl['err_f64_trt_fp32']:10.2e} "
              f"{fl['err_f64_torch_tf32']:11.2e} {fl['err_f64_trt_tf32']:10.2e} {fl['err_f64_trt_fp16']:10.2e}")
    print(f"escrito {SALIDA_CSV}")
    print(f"[{VERSION}] {'OK' if fallos == 0 else f'FALLO R3 en {fallos} modelo(s): PARA'}")
    return 0 if fallos == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
