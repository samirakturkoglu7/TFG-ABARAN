#!/usr/bin/env python3
"""
EXP-P3 · Paso 8 · Exportación a ONNX de los modelos finales y comprobación frente a PyTorch.
Marcador de versión: EXP-P3-paso8-v2

Para cada una de las 7 configuraciones finales (teacher w64 sin KD; w16 y w4 sin KD / KD de respuesta / AKD) se exporta UNA
semilla: la más REPRESENTATIVA, es decir, la cuya mejora de SNR en test (modelos/calidad.csv, grupo "todos") está más
cerca de la media de sus 3 semillas (no la mejor). Ante empate, la semilla menor.
Exportación: opset 17, entrada "entrada" (N, 2, 1024) float32, salida "salida" (N, 2, 1024), batch dinámico (1 a 32).
Comprobación: onnx.checker + ONNX Runtime (CPU) frente a PyTorch (CPU, fp32) con ejemplos reales de test (32 por cada SNR),
en lotes de 1, 7 y 32. Criterio: diferencia absoluta máxima < 1e-4. Se compara en CPU en ambos lados: en la GPU, TF32
introduce diferencias de ~1e-3 que no son del ONNX.
Si un modelo supera 1e-4, se diagnostica con una referencia en float64 (PyTorch .double()): se mide cuánto se aleja de ella
PyTorch fp32 y cuánto ONNX Runtime fp32. Si ONNX Runtime no se aleja más del doble que PyTorch (y ambos < 1e-3), la diferencia es
ruido de redondeo fp32 y el modelo se marca OK_FP32 (se declara en la bitácora); si no, FALLA.
Salidas: modelos/<run>.onnx, modelos/modelos_onnx.json (manifiesto: configuración -> archivo, semilla, sha256) y
P3/resultados/P3_paso8_onnx.csv. Los .onnx del teacher (~68 MB) no se versionan.
"""
import argparse
import copy
import csv
import hashlib
import inspect
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent
sys.path.insert(0, str(DIR_P3))
import modelos  # noqa: E402

VERSION = "EXP-P3-paso8-v2"
OPSET = 17
LOTES = (1, 7, 32)
TOLERANCIA = 1e-4
SEMILLAS = (1, 2, 3)
CONFIGS = [("unet64", "no"), ("unet16", "no"), ("unet16", "resp"), ("unet16", "akd"),
           ("unet4", "no"), ("unet4", "resp"), ("unet4", "akd")]


def nombre_run(modelo, kd, seed, alfa, beta):
    n = f"{modelo}_{kd}"
    if kd == "resp":
        n += f"_a{alfa:g}"
    elif kd == "akd":
        n += f"_b{beta:g}"
    return f"{n}_s{seed}"


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def exportar(modelo, ruta):
    modelo.eval()
    ejemplo = torch.zeros(1, 2, modelos.LONGITUD)
    kw = dict(input_names=["entrada"], output_names=["salida"], opset_version=OPSET,
              dynamic_axes={"entrada": {0: "batch"}, "salida": {0: "batch"}}, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False                      # exportador clásico (TorchScript): opset y ejes dinámicos explícitos
    torch.onnx.export(modelo, ejemplo, str(ruta), **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3 paso 8: exportar a ONNX y comprobar.")
    ap.add_argument("--tolerancia", type=float, default=TOLERANCIA)
    ap.add_argument("--alfa", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--dir-datos", type=Path, default=DIR_BASE / "datos")
    ap.add_argument("--dir-modelos", type=Path, default=DIR_BASE / "modelos")
    ap.add_argument("--calidad", type=Path, default=DIR_BASE / "modelos" / "calidad.csv")
    ap.add_argument("--dir-resultados", type=Path, default=DIR_P3 / "resultados")
    args = ap.parse_args(argv)

    try:
        import onnx
        import onnxruntime as ort
    except ImportError as e:
        print(f"ERROR: falta {e.name}. Instálalo siguiendo la parte B del .txt (con numpy fijado). PARA.")
        return 2
    print(f"[{VERSION}] torch {torch.__version__} · numpy {np.__version__} · onnx {onnx.__version__} · "
          f"onnxruntime {ort.__version__} · opset {OPSET}")

    # --- elegir la semilla más cercana a la media (mejora de SNR global en test)
    mejora = {}
    with open(args.calidad, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["particion"] == "test" and r["snr_grupo"] == "todos" and r["seed"] in ("1", "2", "3"):
                mejora.setdefault((r["modelo"], r["kd"]), {})[int(r["seed"])] = float(r["mejora_snr_media_db"])
    seleccion = []
    for modelo, kd in CONFIGS:
        por_seed = mejora.get((modelo, kd), {})
        if set(por_seed) != set(SEMILLAS):
            print(f"ERROR: faltan filas de test de {modelo} {kd} en {args.calidad} (semillas {sorted(por_seed)}). PARA.")
            return 3
        media = st.mean(por_seed.values())
        seed = min(SEMILLAS, key=lambda s: (abs(por_seed[s] - media), s))
        seleccion.append((modelo, kd, seed, por_seed[seed], media))

    # --- ejemplos reales de test: 32 por grupo de SNR, mezclados
    xt = np.load(args.dir_datos / "test_ruidosa.npy").astype(np.float32)
    st_db = np.load(args.dir_datos / "test_snr_db.npy").astype(np.float64)
    cols = [np.where(np.isclose(st_db, g))[0][:32] for g in (0.0, 5.0, 10.0, 15.0, 20.0)]
    idx = np.stack(cols).T.ravel()                       # 160 ejemplos, grupos alternados
    xs = xt[idx]

    filas, manifiesto, mal = [], {}, 0
    print(f"{'archivo':28s} {'semilla':>7s} {'KB':>7s} " + " ".join(f"{'dif b' + str(b):>10s}" for b in LOTES) + "  estado")
    for modelo, kd, seed, mej, media in seleccion:
        run = nombre_run(modelo, kd, seed, args.alfa, args.beta)
        pth = args.dir_modelos / f"{run}.pth"
        ruta = args.dir_modelos / f"{run}.onnx"
        red = modelos.crear_modelo(modelo)
        red.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
        red.eval()
        exportar(red, ruta)
        m = onnx.load(str(ruta))
        onnx.checker.check_model(m)
        opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
        sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        difs, err_t, err_o, escala = [], [], [], 0.0
        red64 = copy.deepcopy(red).double()
        for b in LOTES:
            x = xs[:b]
            with torch.no_grad():
                ref = red(torch.from_numpy(x)).numpy()
                ref64 = red64(torch.from_numpy(x).double()).numpy()
            out = sesion.run(["salida"], {"entrada": x})[0]
            if out.shape != ref.shape:
                difs.append(float("inf")); err_t.append(float("inf")); err_o.append(float("inf"))
            else:
                difs.append(float(np.max(np.abs(out - ref))))
                err_t.append(float(np.max(np.abs(ref - ref64))))
                err_o.append(float(np.max(np.abs(out - ref64))))
                escala = max(escala, float(np.max(np.abs(ref64))))
        estricto = all(d < args.tolerancia for d in difs) and opset == OPSET
        et, eo = max(err_t), max(err_o)
        if estricto:
            estado = "OK"
        elif opset == OPSET and eo <= 2 * et and max(et, eo) < 1e-3:
            estado = "OK_FP32"
        else:
            estado = "FALLA"
        ok = estado != "FALLA"
        mal += (not ok)
        kb = ruta.stat().st_size / 1024
        print(f"{ruta.name:28s} {seed:7d} {kb:7.0f} " + " ".join(f"{d:10.2e}" for d in difs) + "  " + estado
              + ("" if estado == "OK" else f"  [vs fp64: torch {et:.2e}, ort {eo:.2e}, escala {escala:.2f}]"), flush=True)
        filas.append({"modelo": modelo, "kd": kd, "run": run, "seed": seed, "mejora_test_db": f"{mej:.4f}",
                      "media_semillas_db": f"{media:.4f}", "dif_a_media_db": f"{mej - media:+.4f}",
                      "archivo": ruta.name, "tamano_kb": f"{kb:.0f}", "opset": opset,
                      "dif_max_b1": f"{difs[0]:.3e}", "dif_max_b7": f"{difs[1]:.3e}", "dif_max_b32": f"{difs[2]:.3e}",
                      "err_torch_vs_fp64": f"{et:.3e}", "err_ort_vs_fp64": f"{eo:.3e}", "escala_salida": f"{escala:.3f}",
                      "estado": estado})
        manifiesto[f"{modelo}_{kd}"] = {"archivo": ruta.name, "run": run, "seed": seed, "opset": opset,
                                        "sha256": sha256(ruta), "mejora_test_db": round(mej, 4)}

    manif = {"version": VERSION, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "opset": OPSET,
             "entrada": "entrada (N, 2, 1024) float32", "salida": "salida (N, 2, 1024) float32",
             "batch_dinamico": "1-32", "tolerancia": TOLERANCIA, "modelos": manifiesto}
    (args.dir_modelos / "modelos_onnx.json").write_text(json.dumps(manif, indent=2, ensure_ascii=False))
    args.dir_resultados.mkdir(parents=True, exist_ok=True)
    ruta_csv = args.dir_resultados / "P3_paso8_onnx.csv"
    with open(ruta_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"escrito {args.dir_modelos / 'modelos_onnx.json'}\nescrito {ruta_csv}")
    if mal:
        print(f"[{VERSION}] FALLAN {mal} de {len(filas)} modelos (diferencia >= {args.tolerancia:g} no explicada por fp32, u opset distinto). PARA.")
        return 1
    print(f"[{VERSION}] OK: {len(filas)} modelos exportados y comprobados (OK_FP32 = diferencia explicada por redondeo fp32, ver arriba).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
