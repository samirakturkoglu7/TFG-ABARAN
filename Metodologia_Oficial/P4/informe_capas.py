#!/usr/bin/env python3
# VERSION: EXP-P4-paso5-v1
"""
EXP-P4 - Paso 5: informe por capa de los engines (inspector de TensorRT) y análisis de pesos y rangos.

1) Inspector (ProfilingVerbosity.DETAILED, D83) de cada engine de manifest.json ("engines"):
   - P4/resultados/capas/<engine>.json : información completa del inspector (contexto con batch 8)
   - P4/resultados/capas/<engine>.txt  : tabla por capa: tipo, tipo de dato de entrada y salida, táctica
   - P4/resultados/P4_paso5_capas_resumen.csv : por engine, número de capas, capas de reformateo y
     convoluciones/deconvoluciones según el tipo de dato de su entrada (precisión de cálculo).
   - P4/resultados/P4_paso5_conv_precision.csv : para cada uno de los 23 nodos Conv/ConvTranspose del ONNX,
     en qué capa del engine quedó y con qué tipo de dato calcula, por precisión (reparto de capas).
2) Pesos (A3): para cada Conv/ConvTranspose del ONNX (BatchNorm ya plegada), máximo absoluto por canal de salida
   y su dispersión entre canales -> P4/resultados/P4_paso5_pesos.csv
3) Rangos de activación de las cachés de calibración (entropía frente a min-max), por tensor
   -> P4/resultados/P4_paso5_rangos.csv
Solo lectura de engines, ONNX y cachés. No mide tiempo. No usa datos de test.
"""
import csv
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DIR_P4 = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR_P4))
import construir_engines as ce  # noqa: E402

VERSION = "EXP-P4-paso5-v1"
DIR_CAPAS = ce.RES / "capas"
CALIB_DIR = ce.ENGINES / "calib"
SEP = re.compile(r"\s*\+\s*|\s*\|\|\s*")


def tipo_dato(fmt):
    s = (fmt or "").lower()
    for clave, t in (("int8", "int8"), ("fp16", "fp16"), ("half", "fp16"), ("bf16", "bf16"),
                     ("fp32", "fp32"), ("float", "fp32"), ("int32", "int32"), ("int64", "int64"), ("bool", "bool")):
        if clave in s:
            return t
    return "?"


def inspeccionar(ruta):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    rt = trt.Runtime(logger)
    eng = rt.deserialize_cuda_engine(ruta.read_bytes())
    ctx = eng.create_execution_context()
    ctx.set_input_shape(ce.ENTRADA, (ce.PERFIL_BATCH["opt"],) + ce.FORMA)
    insp = eng.create_engine_inspector()
    insp.execution_context = ctx
    info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
    del insp, ctx, eng, rt
    return info


def resumir_capa(c):
    if isinstance(c, str):
        return {"nombre": c, "tipo": "?", "entradas": "?", "salidas": "?", "tactica": ""}
    ent = [tipo_dato(i.get("Format/Datatype", "")) for i in c.get("Inputs", [])]
    sal = [tipo_dato(o.get("Format/Datatype", "")) for o in c.get("Outputs", [])]
    return {"nombre": c.get("Name", ""), "tipo": c.get("LayerType", "?"), "entradas": "/".join(ent) or "-",
            "salidas": "/".join(sal) or "-", "tactica": c.get("TacticName", "")}


def nodos_conv(ruta_onnx):
    """[(nombre_nodo, op, tensor_peso)] de los Conv/ConvTranspose del ONNX, en orden."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(ruta_onnx))
    ini = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    out = []
    for n in m.graph.node:
        if n.op_type in ("Conv", "ConvTranspose"):
            w = ini.get(n.input[1])
            b = ini.get(n.input[2]) if len(n.input) > 2 else None
            out.append((n.name, n.op_type, w, b))
    return out


def localizar(nodo, capas):
    """Capa del engine (no de reformateo) cuyo nombre contiene exactamente el nodo ONNX; si no, nodo fusionado."""
    for c in capas:
        if "reformat" in c["tipo"].lower() or c["nombre"].lower().startswith("reformatting"):
            continue
        if nodo in SEP.split(c["nombre"]):
            return c, "capa"
    for c in capas:
        if nodo in c["nombre"]:
            return c, "dentro_de_capa_fusionada"
    return None, "no_encontrada"


def leer_cache(ruta):
    lineas = ruta.read_text(errors="replace").splitlines()
    rangos = {}
    for l in lineas[1:]:
        if ":" not in l:
            continue
        nombre, h = l.rsplit(":", 1)
        try:
            escala = struct.unpack("!f", bytes.fromhex(h.strip()))[0]
            rangos[nombre.strip()] = escala * 127.0
        except (ValueError, struct.error):
            pass
    return (lineas[0] if lineas else ""), rangos


def escribir_csv(ruta, filas):
    if not filas:
        return
    with open(ruta, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"escrito {ruta}")


def main():
    import torch
    torch.zeros(1, device="cuda")
    DIR_CAPAS.mkdir(parents=True, exist_ok=True)
    man = ce.cargar_manifiesto()["engines"]
    modelos = ce.modelos_p3()
    print(f"[{VERSION}] {len(man)} engines | inspector con batch {ce.PERFIL_BATCH['opt']}")

    # ---------------- 1) inspector
    resumen, conv_prec = [], []
    convs_por_run = {run: nodos_conv(ruta) for run, (ruta, _) in modelos.items()}
    for clave in sorted(man):
        e = man[clave]
        run = e["modelo"]
        info = inspeccionar(ce.ENGINES / e["engine"]["archivo"])
        (DIR_CAPAS / f"{clave}.json").write_text(json.dumps(info, indent=1))
        capas = [resumir_capa(c) for c in info.get("Layers", [])]
        with open(DIR_CAPAS / f"{clave}.txt", "w") as f:
            f.write(f"# {clave} | {len(capas)} capas | {VERSION}\n")
            f.write(f"{'#':>4} {'tipo':22s} {'entrada':12s} {'salida':12s} nombre | táctica\n")
            for i, c in enumerate(capas):
                f.write(f"{i:4d} {c['tipo'][:22]:22s} {c['entradas'][:12]:12s} {c['salidas'][:12]:12s} "
                        f"{c['nombre']} | {c['tactica']}\n")
        tipos = Counter(c["tipo"] for c in capas)
        n_ref = sum(1 for c in capas if "reformat" in c["tipo"].lower() or c["nombre"].lower().startswith("reformatting"))
        calc = Counter()
        for nodo, op, _, _ in convs_por_run[run]:
            c, como = localizar(nodo, capas)
            dt = c["entradas"].split("/")[0] if c else "?"
            calc[f"{op}:{dt}"] += 1
            conv_prec.append({"engine": clave, "run": run, "precision": e["precision"],
                              "calibrador": e.get("calibrador", ""), "nodo_onnx": nodo, "op": op, "localizacion": como,
                              "capa_engine": c["nombre"] if c else "", "tipo_capa": c["tipo"] if c else "",
                              "dato_entrada": dt, "dato_salida": c["salidas"] if c else "", "version": VERSION})
        fila = {"engine": clave, "run": run, "precision": e["precision"], "calibrador": e.get("calibrador", ""),
                "n_capas": len(capas), "n_reformateo": n_ref,
                "conv_int8": calc.get("Conv:int8", 0), "conv_fp16": calc.get("Conv:fp16", 0),
                "conv_fp32": calc.get("Conv:fp32", 0), "deconv_int8": calc.get("ConvTranspose:int8", 0),
                "deconv_fp16": calc.get("ConvTranspose:fp16", 0), "deconv_fp32": calc.get("ConvTranspose:fp32", 0),
                "conv_otro": sum(v for k, v in calc.items() if k.split(":")[1] not in ("int8", "fp16", "fp32")),
                "tipos_capa": json.dumps(dict(tipos), ensure_ascii=False), "version": VERSION}
        resumen.append(fila)
        print(f"  {clave:38s} capas {len(capas):4d} | reformateo {n_ref:3d} | Conv int8/fp16/fp32 "
              f"{fila['conv_int8']}/{fila['conv_fp16']}/{fila['conv_fp32']} | ConvT int8/fp16/fp32 "
              f"{fila['deconv_int8']}/{fila['deconv_fp16']}/{fila['deconv_fp32']} | otro {fila['conv_otro']}")
    escribir_csv(ce.RES / "P4_paso5_capas_resumen.csv", resumen)
    escribir_csv(ce.RES / "P4_paso5_conv_precision.csv", conv_prec)

    # ---------------- 2) pesos por canal (BatchNorm plegada)
    print("\n=== Pesos por canal de salida (max |w| por canal; BatchNorm plegada en el ONNX) ===")
    pesos = []
    for run, convs in convs_por_run.items():
        peor = (0.0, "")
        for nodo, op, w, b in convs:
            eje = 0 if op == "Conv" else 1                       # ConvTranspose: (Cin, Cout, k)
            wc = np.moveaxis(w, eje, 0).reshape(w.shape[eje], -1)
            amax = np.abs(wc).max(axis=1)
            disp = float(amax.max() / max(amax.min(), 1e-12))
            pesos.append({"run": run, "nodo_onnx": nodo, "op": op, "c_salida": int(w.shape[eje]),
                          "absmax_global": f"{float(amax.max()):.4e}", "absmax_canal_min": f"{float(amax.min()):.4e}",
                          "absmax_canal_mediana": f"{float(np.median(amax)):.4e}",
                          "dispersion_max_min": f"{disp:.2f}",
                          "bias_absmax": f"{float(np.abs(b).max()):.4e}" if b is not None else "",
                          "version": VERSION})
            if float(amax.max()) > peor[0]:
                peor = (float(amax.max()), nodo)
        disp_max = max(float(p["dispersion_max_min"]) for p in pesos if p["run"] == run)
        print(f"  {run:24s} max |w| global {peor[0]:9.3f} (en {peor[1]}) | dispersión entre canales máx {disp_max:9.1f}")
    escribir_csv(ce.RES / "P4_paso5_pesos.csv", pesos)

    # ---------------- 3) rangos de activación de las cachés de calibración
    print("\n=== Rangos de activación (umbral = escala x 127) de las cachés: min-max frente a entropía ===")
    rangos = []
    for run in modelos:
        ce_, re_ = CALIB_DIR / f"{run}_entropia.cache", CALIB_DIR / f"{run}_minmax.cache"
        if not (ce_.is_file() and re_.is_file()):
            continue
        cab_e, r_e = leer_cache(ce_)
        cab_m, r_m = leer_cache(re_)
        cocientes = []
        for t in sorted(set(r_e) & set(r_m)):
            q = r_m[t] / r_e[t] if r_e[t] > 0 else float("inf")
            cocientes.append((q, t))
            rangos.append({"run": run, "tensor": t, "rango_entropia": f"{r_e[t]:.5g}",
                           "rango_minmax": f"{r_m[t]:.5g}", "cociente_minmax_entropia": f"{q:.3f}",
                           "version": VERSION})
        cocientes.sort(reverse=True)
        qs = np.array([q for q, _ in cocientes if np.isfinite(q)])
        print(f"  {run:24s} {len(cocientes)} tensores | cociente min-max/entropía: mediana {np.median(qs):.2f}, "
              f"máx {qs.max():.2f} ({cocientes[0][1]}) | cabeceras: {cab_e} / {cab_m}")
    escribir_csv(ce.RES / "P4_paso5_rangos.csv", rangos)
    print(f"[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
