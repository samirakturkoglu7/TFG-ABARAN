#!/usr/bin/env python3
"""
EXP-P3 · Paso 7 · Evaluación de los modelos entrenados en el conjunto de TEST (se mira una sola vez).
Marcador de versión: EXP-P3-paso7-v1

Evalúa 21 modelos: teacher w64 sin KD y, para los anchos 16 y 4, sin KD / KD de respuesta (alfa) / AKD (beta),
con las semillas 1, 2 y 3. Los valores de alfa y beta son los elegidos en el barrido sobre VALIDACIÓN (D62, D64):
el test no interviene en ninguna elección. Usa los mejores pesos en validación (modelos/<run>.pth).
Métricas (definidas en calidad.py, D45): MSE, mejora de SNR (principal), PSNR, por ejemplo y por grupo de SNR de
entrada (0, 5, 10, 15 y 20 dB). Escribe las filas en modelos/calidad.csv (volver a ejecutar sustituye, no duplica).
No es una medición de tiempo ni de energía: no usa medir.py.
Comprobación interna: pasar el modelo identidad por la misma tubería debe dar 0,0000 dB de mejora.
"""
import argparse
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

VERSION = "EXP-P3-paso7-v1"
SEMILLAS = (1, 2, 3)
LOTE = 500


def configuraciones(alfa, beta):
    """(ancho, kd, parámetro de KD)."""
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


@torch.no_grad()
def inferir(modelo, x, dev, lote=LOTE):
    modelo.eval()
    salidas = []
    for i in range(0, len(x), lote):
        salidas.append(modelo(torch.from_numpy(x[i:i + lote]).to(dev)).float().cpu().numpy())
    return np.concatenate(salidas)


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3 paso 7: evaluación en test de los modelos entrenados.")
    ap.add_argument("--alfa", type=float, default=0.3, help="alfa del KD de respuesta elegido en el barrido")
    ap.add_argument("--beta", type=float, default=0.03, help="beta del AKD elegido en el barrido")
    ap.add_argument("--dir-datos", type=Path, default=DIR_BASE / "datos")
    ap.add_argument("--dir-modelos", type=Path, default=DIR_BASE / "modelos")
    ap.add_argument("--dir-entrenamiento", type=Path, default=DIR_P3 / "resultados" / "entrenamiento")
    ap.add_argument("--calidad", type=Path, default=DIR_BASE / "modelos" / "calidad.csv")
    args = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{VERSION}] dispositivo {dev} · torch {torch.__version__} · alfa {args.alfa:g} · beta {args.beta:g}")

    # --- comprobar que están todos los entrenamientos terminados antes de tocar el test
    plan, faltan = [], []
    for ancho, kd, par in configuraciones(args.alfa, args.beta):
        for seed in SEMILLAS:
            run = nombre_run(ancho, kd, par, seed)
            pth, js = args.dir_modelos / f"{run}.pth", args.dir_entrenamiento / f"{run}.json"
            if not pth.is_file() or not js.is_file() or json.loads(js.read_text()).get("prueba", False):
                faltan.append(run)
            else:
                plan.append((ancho, kd, par, seed, run, pth))
    if faltan:
        print("ERROR: faltan estos entrenamientos terminados (.pth y .json). PARA.")
        for r in faltan:
            print("   ", r)
        return 2
    print(f"{len(plan)} modelos listos (esperados 21).")

    xt = np.load(args.dir_datos / "test_ruidosa.npy").astype(np.float32)
    yt = np.load(args.dir_datos / "test_limpia.npy").astype(np.float32)
    st = np.load(args.dir_datos / "test_snr_db.npy").astype(np.float64)
    print(f"test: {xt.shape[0]} ejemplos · SNR de entrada: {sorted(set(np.round(st, 6).tolist()))}")

    # --- comprobación de la tubería con el modelo identidad
    m_id = calidad.metricas_por_ejemplo(inferir(modelos.crear_modelo("identidad").to(dev), xt, dev), yt, xt)
    mej_id = float(np.mean(m_id["mejora_snr_db"]))
    print(f"comprobación: modelo identidad por la misma tubería -> mejora de SNR {mej_id:+.6f} dB (debe ser 0)")
    if abs(mej_id) > 1e-6:
        print("ERROR: la identidad no da 0 dB. PARA.")
        return 3

    todas = []
    print(f"{'modelo':26s} {'mejora SNR (dB)':>16s} {'MSE test':>12s}")
    for ancho, kd, par, seed, run, pth in plan:
        modelo = modelos.crear_modelo(f"unet{ancho}").to(dev)
        modelo.load_state_dict(torch.load(pth, map_location=dev, weights_only=True))
        salida = inferir(modelo, xt, dev)
        m = calidad.metricas_por_ejemplo(salida, yt, xt)
        ident = {"modelo": f"unet{ancho}", "tamano_bc": ancho, "kd": kd, "runtime": "pytorch",
                 "precision": "fp32", "seed": seed, "particion": "test"}
        filas = calidad.filas_calidad(ident, m, st)
        todas += filas
        g = next(f for f in filas if f["snr_grupo"] == "todos")
        print(f"{run:26s} {float(g['mejora_snr_media_db']):16.4f} {float(g['mse_media']):12.6e}", flush=True)
    calidad.escribir_calidad(todas, args.calidad)
    print(f"escritas {len(todas)} filas en {args.calidad}")
    print(f"[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
