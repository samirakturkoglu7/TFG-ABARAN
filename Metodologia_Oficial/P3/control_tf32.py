#!/usr/bin/env python3
"""
EXP-P3 · Control de TF32 (adenda al Paso 7) · ¿Cambia la calidad de test según se permita o no TF32 en la GPU?
Marcador de versión: EXP-P3-control-tf32-v1

Motivo: PyTorch convoluciona por defecto con cudnn.allow_tf32=True (D53) y la GPU de la Orin es Ampere (TF32 de 10 bits de
mantisa). Los modelos se entrenaron y se evaluaron (Paso 7) con ese valor por defecto, así que la referencia "PyTorch FP32"
de modelos/calidad.csv puede ser en parte TF32. Este control mide cuánto cambia la calidad con TF32 desactivado.
Compara, con los mismos 21 modelos (los mismos .pth) y el conjunto de TEST completo (5000 ejemplos):
  - GPU con TF32 permitido (cudnn.allow_tf32=True, el valor por defecto de P3) y
  - GPU estricto (cudnn.allow_tf32=False y matmul.allow_tf32=False).
Y, como comprobación independiente de la GPU, en CPU fp32 (estricto por construcción) sobre un subconjunto de test
(100 ejemplos por grupo de SNR) para los 7 modelos que se exportaron a ONNX.
No toca modelos/calidad.csv (escribe P3/resultados/P3_control_tf32.csv). No es una medición de tiempo ni de energía.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent
sys.path.insert(0, str(DIR_P3))
import calidad  # noqa: E402
import modelos  # noqa: E402

VERSION = "EXP-P3-control-tf32-v1"
SEMILLAS = (1, 2, 3)
LOTE = 500
POR_GRUPO_CPU = 100


def configuraciones(alfa, beta):
    cfg = [(64, "no", None)]
    for ancho in (16, 4):
        cfg += [(ancho, "no", None), (ancho, "resp", alfa), (ancho, "akd", beta)]
    return cfg


def nombre_run(ancho, kd, par, seed):
    n = f"unet{ancho}_{kd}"
    if kd == "resp":
        n += f"_a{par:g}"
    elif kd == "akd":
        n += f"_b{par:g}"
    return f"{n}_s{seed}"


def fijar_tf32(permitido):
    torch.backends.cudnn.allow_tf32 = permitido
    torch.backends.cuda.matmul.allow_tf32 = permitido
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def inferir(modelo, x, dev):
    modelo.eval()
    out = []
    for i in range(0, len(x), LOTE):
        out.append(modelo(torch.from_numpy(x[i:i + LOTE]).to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def mejoras(salida, y, x, snr):
    m = calidad.metricas_por_ejemplo(salida, y, x)
    mej = np.asarray(m["mejora_snr_db"], dtype=np.float64)
    por_grupo = [float(mej[np.isclose(snr, g)].mean()) for g in (0.0, 5.0, 10.0, 15.0, 20.0)]
    return float(mej.mean()), por_grupo


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3: control de TF32 en la evaluación de test.")
    ap.add_argument("--alfa", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--dir-datos", type=Path, default=DIR_BASE / "datos")
    ap.add_argument("--dir-modelos", type=Path, default=DIR_BASE / "modelos")
    ap.add_argument("--dir-entrenamiento", type=Path, default=DIR_P3 / "resultados" / "entrenamiento")
    ap.add_argument("--salida", type=Path, default=DIR_P3 / "resultados" / "P3_control_tf32.csv")
    ap.add_argument("--manifiesto", type=Path, default=DIR_BASE / "modelos" / "modelos_onnx.json")
    ap.add_argument("--permitir-cpu", action="store_true", help="solo para pruebas fuera de la Jetson (TF32 no aplica)")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available() and not args.permitir_cpu:
        print("ERROR: sin GPU el control no tiene sentido (TF32 solo existe en GPU). PARA.")
        return 2
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{VERSION}] dispositivo {dev} · torch {torch.__version__}")
    print(f"valores por defecto de PyTorch en esta sesión: cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} "
          f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}")

    xt = np.load(args.dir_datos / "test_ruidosa.npy").astype(np.float32)
    yt = np.load(args.dir_datos / "test_limpia.npy").astype(np.float32)
    st = np.load(args.dir_datos / "test_snr_db.npy").astype(np.float64)
    runs_onnx = set(v["run"] for v in json.loads(args.manifiesto.read_text())["modelos"].values()) if args.manifiesto.is_file() else set()
    idx_cpu = np.concatenate([np.where(np.isclose(st, g))[0][:POR_GRUPO_CPU] for g in (0.0, 5.0, 10.0, 15.0, 20.0)])

    cabecera = ["run", "modelo", "kd", "seed", "mejora_tf32_db", "mejora_estricto_db", "delta_db_tf32_menos_estricto",
                "delta_max_por_grupo_db", "dif_abs_max_salida", "cpu_subconjunto", "mejora_cpu_sub_db",
                "mejora_estricto_sub_db", "delta_db_cpu_menos_estricto_sub", "dif_abs_max_salida_cpu_vs_estricto_sub"]
    filas = []
    print(f"{'modelo':26s} {'TF32':>9s} {'estricto':>9s} {'delta dB':>10s} {'dif abs max':>12s}")
    for ancho, kd, par in configuraciones(args.alfa, args.beta):
        for seed in SEMILLAS:
            run = nombre_run(ancho, kd, par, seed)
            pth, js = args.dir_modelos / f"{run}.pth", args.dir_entrenamiento / f"{run}.json"
            if not pth.is_file() or not js.is_file():
                print(f"ERROR: falta {pth} o {js}. PARA.")
                return 3
            modelo = modelos.crear_modelo(f"unet{ancho}").to(dev)
            modelo.load_state_dict(torch.load(pth, map_location=dev, weights_only=True))
            fijar_tf32(True)
            s_tf32 = inferir(modelo, xt, dev)
            fijar_tf32(False)
            s_est = inferir(modelo, xt, dev)
            fijar_tf32(True)   # se deja el valor por defecto de P3
            m_tf32, g_tf32 = mejoras(s_tf32, yt, xt, st)
            m_est, g_est = mejoras(s_est, yt, xt, st)
            fila = {"run": run, "modelo": f"unet{ancho}", "kd": kd, "seed": seed,
                    "mejora_tf32_db": f"{m_tf32:.6f}", "mejora_estricto_db": f"{m_est:.6f}",
                    "delta_db_tf32_menos_estricto": f"{m_tf32 - m_est:+.6f}",
                    "delta_max_por_grupo_db": f"{max(abs(a - b) for a, b in zip(g_tf32, g_est)):.6f}",
                    "dif_abs_max_salida": f"{float(np.max(np.abs(s_tf32 - s_est))):.3e}",
                    "cpu_subconjunto": "no", "mejora_cpu_sub_db": "", "mejora_estricto_sub_db": "",
                    "delta_db_cpu_menos_estricto_sub": "", "dif_abs_max_salida_cpu_vs_estricto_sub": ""}
            if run in runs_onnx:
                mc = modelos.crear_modelo(f"unet{ancho}")
                mc.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
                s_cpu = inferir(mc, xt[idx_cpu], torch.device("cpu"))
                a, _ = mejoras(s_cpu, yt[idx_cpu], xt[idx_cpu], st[idx_cpu])
                b, _ = mejoras(s_est[idx_cpu], yt[idx_cpu], xt[idx_cpu], st[idx_cpu])
                fila.update({"cpu_subconjunto": "si", "mejora_cpu_sub_db": f"{a:.6f}", "mejora_estricto_sub_db": f"{b:.6f}",
                             "delta_db_cpu_menos_estricto_sub": f"{a - b:+.6f}",
                             "dif_abs_max_salida_cpu_vs_estricto_sub": f"{float(np.max(np.abs(s_cpu - s_est[idx_cpu]))):.3e}"})
            filas.append(fila)
            print(f"{run:26s} {m_tf32:9.4f} {m_est:9.4f} {m_tf32 - m_est:+10.6f} {fila['dif_abs_max_salida']:>12s}", flush=True)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.salida, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cabecera)
        w.writeheader()
        w.writerows(filas)
    d = [abs(float(f["delta_db_tf32_menos_estricto"])) for f in filas]
    dm = [float(f["dif_abs_max_salida"]) for f in filas]
    print(f"escrito {args.salida}")
    print(f"RESUMEN: |delta de mejora de SNR| máximo {max(d):.6f} dB · media {sum(d) / len(d):.6f} dB · "
          f"dif. abs. máxima de la salida {max(dm):.3e}")
    print(f"[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
