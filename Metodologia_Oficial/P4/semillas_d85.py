#!/usr/bin/env python3
# VERSION: EXP-P4-paso4c-v1
"""
EXP-P4 - Paso 4c (D85): semillas adicionales.

Modelos: unet16_resp_a0.3 s2 y s3; unet4_no s1 y s2 (las otras dos semillas de los dos students del contraste,
D74). Los .pth están versionados por P3 (modelos/<run>.pth).

Subórdenes:
  exportar  (CPU, sin lanzador): exporta cada .pth a ONNX con la MISMA función que P3/exportar_onnx.py
            (opset 17, batch dinámico) y lo comprueba frente a PyTorch CPU fp32 con el criterio de P3 (< 1e-4; si no,
            referencia float64 y OK_FP32, D68). Ejemplos de comprobación: 160 de VALIDACIÓN (32 por tramo de SNR),
            no de test. Salidas: P4/onnx_semillas/<run>.onnx (versionados: son students, como en P3) y
            P4/onnx_semillas/semillas_onnx.json (manifiesto con sha256). No modifica modelos/modelos_onnx.json.
  int8      (lanzador MAXN): construye el INT8 implícito con los dos calibradores (entropía y min-max) llamando a
            cuantizar_implicito.py sin cambiar nada de su lógica; solo se le añaden estos 4 modelos a la lista de
            modelos disponibles. Mismo conjunto de calibración (D82), mismas flags (D80). CSV: P4_paso4c_engines.csv.
La evaluación en validación se hace con evaluar_engines.py (ver el .txt del paso). El test no se usa.
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

DIR_P4 = Path(__file__).resolve().parent
MO = DIR_P4.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(DIR_P4))

VERSION = "EXP-P4-paso4c-v1"
RUNS = ("unet16_resp_a0.3_s2", "unet16_resp_a0.3_s3", "unet4_no_s1", "unet4_no_s2")
DIR_ONNX = DIR_P4 / "onnx_semillas"
MANIFIESTO = DIR_ONNX / "semillas_onnx.json"
LOTES = (1, 7, 32)
TOLERANCIA = 1e-4
TRAMOS = ((0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0))


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def ejemplos_val():
    x = np.load(MO / "datos" / "val_ruidosa.npy", mmap_mode="r")
    s = np.load(MO / "datos" / "val_snr_db.npy").astype(np.float64)
    cols = []
    for k, (lo, hi) in enumerate(TRAMOS):
        m = (s >= lo) & ((s <= hi) if k == 4 else (s < hi))
        cols.append(np.where(m)[0][:32])
    idx = np.stack(cols).T.ravel()
    return np.ascontiguousarray(x[idx]).astype(np.float32)


def exportar(args):
    import onnx
    import onnxruntime as ort
    import torch
    import exportar_onnx as eo  # P3: misma función de exportación
    import modelos
    print(f"[{VERSION}] exportar | torch {torch.__version__} | onnx {onnx.__version__} | ort {ort.__version__} | "
          f"opset {eo.OPSET} | comprobación con 160 ejemplos de VALIDACIÓN")
    DIR_ONNX.mkdir(parents=True, exist_ok=True)
    xs = ejemplos_val()
    man = json.loads(MANIFIESTO.read_text(encoding="utf-8")) if MANIFIESTO.is_file() else {"modelos": {}}
    mal = 0
    for run in args.runs:
        ancho = run.split("_")[0]
        pth = MO / "modelos" / f"{run}.pth"
        ruta = DIR_ONNX / f"{run}.onnx"
        red = modelos.crear_modelo(ancho)
        red.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
        red.eval()
        eo.exportar(red, ruta)
        m = onnx.load(str(ruta))
        onnx.checker.check_model(m)
        opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
        ses = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        red64 = copy.deepcopy(red).double()
        difs, et, eo_, escala = [], [], [], 0.0
        for b in LOTES:
            x = xs[:b]
            with torch.no_grad():
                ref = red(torch.from_numpy(x)).numpy()
                ref64 = red64(torch.from_numpy(x).double()).numpy()
            out = ses.run(["salida"], {"entrada": x})[0]
            difs.append(float(np.max(np.abs(out - ref))))
            et.append(float(np.max(np.abs(ref - ref64))))
            eo_.append(float(np.max(np.abs(out - ref64))))
            escala = max(escala, float(np.max(np.abs(ref64))))
        if all(d < TOLERANCIA for d in difs) and opset == eo.OPSET:
            estado = "OK"
        elif opset == eo.OPSET and max(eo_) <= 2 * max(et) and max(max(et), max(eo_)) < 1e-3:
            estado = "OK_FP32"
        else:
            estado = "FALLA"
        mal += estado == "FALLA"
        print(f"  {ruta.name:28s} {ruta.stat().st_size / 1024:6.0f} KB | dif b1/b7/b32 "
              + " ".join(f"{d:.2e}" for d in difs) + f" | {estado}"
              + ("" if estado == "OK" else f" [vs fp64: torch {max(et):.2e}, ort {max(eo_):.2e}, escala {escala:.2f}]"))
        man["modelos"][run] = {"archivo": ruta.name, "run": run, "pth": pth.name, "pth_sha256": sha256(pth),
                               "sha256": sha256(ruta), "opset": opset, "estado": estado,
                               "dif_max": max(difs), "err_torch_vs_fp64": max(et), "err_ort_vs_fp64": max(eo_)}
    man.update({"version": VERSION, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "decision": "D85",
                "comprobacion": "160 ejemplos de validación (32 por tramo), lotes 1/7/32, criterio de P3 (D68)"})
    MANIFIESTO.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"escrito {MANIFIESTO}")
    if mal:
        print(f"[{VERSION}] FALLAN {mal} modelos. PARA.")
        return 1
    print(f"[{VERSION}] exportar OK")
    return 0


def int8(args):
    import construir_engines as ce
    import cuantizar_implicito as ci
    ce.CSV_SALIDA = ce.RES / "P4_paso4c_engines.csv"
    man = json.loads(MANIFIESTO.read_text(encoding="utf-8"))["modelos"]
    original = ce.modelos_p3

    def modelos_ampliados():
        d = original()
        for run, e in man.items():
            if e["estado"] == "FALLA":
                continue
            d[run] = (DIR_ONNX / e["archivo"], e["sha256"])
        return d

    ce.modelos_p3 = modelos_ampliados
    print(f"[{VERSION}] int8 | se delega en {ci.VERSION} con los modelos {list(args.runs)}")
    return ci.main(["--modelos", *args.runs])


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4 paso 4c (D85): semillas adicionales.")
    ap.add_argument("orden", choices=("exportar", "int8"))
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    args = ap.parse_args(argv)
    return exportar(args) if args.orden == "exportar" else int8(args)


if __name__ == "__main__":
    sys.exit(main())
