#!/usr/bin/env python3
# VERSION: EXP-P4-paso4b-v1
"""
EXP-P4 - Paso 4b: cuantización INT8 EXPLÍCITA (nodos Q/DQ insertados por este script; D74, D94).

Diseño (fijado ANTES de ver resultados explícitos, bitácora D94):
  - Q/DQ en la ENTRADA de cada Conv y ConvTranspose (23 por modelo): activación por tensor, simétrica,
    zero-point 0, escala = T / 127.
  - Q/DQ en los PESOS de cada Conv/ConvTranspose: por canal de salida (Conv eje 0, ConvTranspose eje 1),
    escala = max|w| del canal / 127 (igual para los tres calibradores).
  - Umbral T de las activaciones, con tres calibradores calculados aquí sobre las MISMAS 1000 muestras de
    train de D82 (engines/calib/calib_indices.json), con ONNX Runtime en CPU (FP32):
      minmax    : T = max |x|
      percentil : T = percentil 99,99 de |x| (histograma de 2048 bins en [0, max|x|])
      entropia  : T que minimiza la divergencia KL entre el histograma original y su versión de 128 niveles
                  (mismo principio que el calibrador de entropía de TensorRT; implementación propia, D94)
  - Engine: flags INT8 + FP16, TF32 desactivado (igual que el int8 implícito, D80), mismo perfil de batch,
    workspace, timing cache y ProfilingVerbosity. Sin calibrador de TensorRT.
Salidas:
  engines/calib/<run>_qdq_umbrales.json (versionado: umbrales por tensor de los tres calibradores)
  engines/qdq/<run>_qdq-<cal>.onnx      (no versionado; se regenera con los umbrales, D93)
  engines/<run>_qdq-<cal>.engine y su entrada en manifest.json (metodo = explicita)
Comprobación tras construir: diferencia máxima frente a ONNX Runtime ejecutando EL MISMO ONNX Q/DQ, en 500
ejemplos de VALIDACIÓN (el test no se toca, D84, D89).
Uso (lanzador, MAXN): python3 P4/cuantizar_explicito.py [--modelos RUN ...] [--calibradores ...] [--forzar]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DIR_P4 = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR_P4))
import construir_engines as ce  # noqa: E402
import cuantizar_implicito as ci  # noqa: E402

VERSION = "EXP-P4-paso4b-v1"
DIR_QDQ = ce.ENGINES / "qdq"
CALIBRADORES = ("minmax", "percentil", "entropia")
MODELOS_DEFECTO = ("unet16_resp_a0.3_s1", "unet4_no_s3", "unet64_no_s2")   # D74 + D92
N_BINS = 2048
N_NIVELES = 128
PERCENTIL = 99.99
LOTE_ORT = 20
ce.CSV_SALIDA = ce.RES / "P4_paso4b_engines.csv"


# ---------------------------------------------------------------------------
# estadísticas de activación con ONNX Runtime
# ---------------------------------------------------------------------------
def entradas_conv(modelo_onnx):
    return [(n.name, n.op_type, n.input[0]) for n in modelo_onnx.graph.node if n.op_type in ("Conv", "ConvTranspose")]


def sesion_con_salidas(modelo_onnx, nombres):
    import onnx
    import onnxruntime as ort
    m = onnx.ModelProto()
    m.CopyFrom(modelo_onnx)
    existentes = {o.name for o in m.graph.output} | {i.name for i in m.graph.input}
    for t in nombres:
        if t not in existentes:
            m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def recorrer(sesion, nombres, x):
    salidas = [t for t in nombres if t != ce.ENTRADA]
    for i in range(0, len(x), LOTE_ORT):
        xb = x[i:i + LOTE_ORT]
        res = dict(zip(salidas, sesion.run(salidas, {ce.ENTRADA: xb})))
        if ce.ENTRADA in nombres:
            res[ce.ENTRADA] = xb
        yield res


def umbral_kl(hist, bordes):
    """Umbral que minimiza KL(P||Q), P = histograma recortado (atípicos al último bin), Q = P con 128 niveles."""
    hist = hist.astype(np.float64)
    mejor_kl, mejor_i = np.inf, len(hist)
    for i in range(N_NIVELES, len(hist) + 1):
        ref = hist[:i].copy()
        p = ref.copy()
        p[-1] += hist[i:].sum()
        q = np.zeros(i)
        paso = i / N_NIVELES
        for j in range(N_NIVELES):
            a = int(np.floor(j * paso))
            b = int(np.floor((j + 1) * paso)) if j < N_NIVELES - 1 else i
            seg = ref[a:b]
            nz = seg > 0
            if nz.any():
                q[a:b][nz] = seg[nz].sum() / nz.sum()
        if q.sum() == 0 or p.sum() == 0:
            continue
        pn, qn = p / p.sum(), q / q.sum()
        m = pn > 0
        kl = float(np.sum(pn[m] * np.log(pn[m] / np.maximum(qn[m], 1e-12))))
        if kl < mejor_kl:
            mejor_kl, mejor_i = kl, i
    return float(bordes[mejor_i]), mejor_kl


def umbrales(ruta_onnx, x_cal):
    import onnx
    m = onnx.load(str(ruta_onnx))
    convs = entradas_conv(m)
    tensores = sorted({t for _, _, t in convs})
    ses = sesion_con_salidas(m, tensores)
    t0 = time.monotonic()
    amax = {t: 0.0 for t in tensores}
    for res in recorrer(ses, tensores, x_cal):                         # pasada 1: máximo
        for t in tensores:
            amax[t] = max(amax[t], float(np.max(np.abs(res[t]))))
    hist = {t: np.zeros(N_BINS, np.int64) for t in tensores}
    for res in recorrer(ses, tensores, x_cal):                         # pasada 2: histogramas
        for t in tensores:
            h, _ = np.histogram(np.abs(res[t]), bins=N_BINS, range=(0.0, amax[t]))
            hist[t] += h
    print(f"    estadísticas de {len(tensores)} tensores en {time.monotonic() - t0:.0f} s (ONNX Runtime CPU)")
    out = {}
    for t in tensores:
        bordes = np.linspace(0.0, amax[t], N_BINS + 1)
        acum = np.cumsum(hist[t]) / max(hist[t].sum(), 1)
        k = int(np.searchsorted(acum, PERCENTIL / 100.0))
        t_pct = float(bordes[min(k + 1, N_BINS)])
        t_kl, kl = umbral_kl(hist[t], bordes)
        out[t] = {"minmax": amax[t], "percentil": t_pct, "entropia": t_kl, "kl": kl}
    return m, convs, out


# ---------------------------------------------------------------------------
# inserción de Q/DQ con onnx-graphsurgeon
# ---------------------------------------------------------------------------
def insertar_qdq(modelo_onnx, tabla, cal, ruta_salida):
    import onnx
    import onnx_graphsurgeon as gs
    g = gs.import_onnx(modelo_onnx)
    k = 0
    for nodo in [n for n in g.nodes if n.op in ("Conv", "ConvTranspose")]:
        k += 1
        x = nodo.inputs[0]
        s = max(tabla[x.name][cal], 1e-12) / 127.0
        sc = gs.Constant(f"qdq_a{k}_s", np.array(s, dtype=np.float32))
        zp = gs.Constant(f"qdq_a{k}_z", np.array(0, dtype=np.int8))
        xq = gs.Variable(f"qdq_a{k}_q", dtype=np.int8)
        xdq = gs.Variable(f"qdq_a{k}_dq", dtype=np.float32)
        g.nodes.append(gs.Node("QuantizeLinear", name=f"qdq_a{k}_Q", inputs=[x, sc, zp], outputs=[xq]))
        g.nodes.append(gs.Node("DequantizeLinear", name=f"qdq_a{k}_DQ", inputs=[xq, sc, zp], outputs=[xdq]))
        nodo.inputs[0] = xdq
        w = nodo.inputs[1]
        eje = 0 if nodo.op == "Conv" else 1
        wv = np.asarray(w.values, dtype=np.float32)
        amax_c = np.abs(np.moveaxis(wv, eje, 0).reshape(wv.shape[eje], -1)).max(axis=1)
        ws = (np.maximum(amax_c, 1e-12) / 127.0).astype(np.float32)
        wsc = gs.Constant(f"qdq_w{k}_s", ws)
        wzp = gs.Constant(f"qdq_w{k}_z", np.zeros(wv.shape[eje], dtype=np.int8))
        wq = gs.Variable(f"qdq_w{k}_q", dtype=np.int8)
        wdq = gs.Variable(f"qdq_w{k}_dq", dtype=np.float32)
        g.nodes.append(gs.Node("QuantizeLinear", name=f"qdq_w{k}_Q", attrs={"axis": eje}, inputs=[w, wsc, wzp], outputs=[wq]))
        g.nodes.append(gs.Node("DequantizeLinear", name=f"qdq_w{k}_DQ", attrs={"axis": eje}, inputs=[wq, wsc, wzp], outputs=[wdq]))
        nodo.inputs[1] = wdq
    g.cleanup().toposort()
    m = gs.export_onnx(g)
    onnx.checker.check_model(m)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(ruta_salida))
    return k


# ---------------------------------------------------------------------------
# construcción del engine explícito
# ---------------------------------------------------------------------------
def construir_qdq(ruta_onnx):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    red = builder.create_network(0)
    parser = trt.OnnxParser(red, logger)
    if not parser.parse_from_file(str(ruta_onnx)):
        raise RuntimeError(f"parser ONNX: {[str(parser.get_error(i)) for i in range(parser.num_errors)]}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ce.WORKSPACE_BYTES)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    pb = ce.PERFIL_BATCH
    perfil = builder.create_optimization_profile()
    perfil.set_shape(ce.ENTRADA, (pb["min"],) + ce.FORMA, (pb["opt"],) + ce.FORMA, (pb["max"],) + ce.FORMA)
    cfg.add_optimization_profile(perfil)
    cfg.set_flag(trt.BuilderFlag.INT8)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.clear_flag(trt.BuilderFlag.TF32)
    datos = ce.TIMING_CACHE.read_bytes() if ce.TIMING_CACHE.is_file() else b""
    cache = cfg.create_timing_cache(datos)
    if not cfg.set_timing_cache(cache, ignore_mismatch=False):
        raise RuntimeError("set_timing_cache devolvió False")
    flags = [n for n in dir(trt.BuilderFlag) if n.isupper() and cfg.get_flag(getattr(trt.BuilderFlag, n))]
    t0 = time.monotonic()
    plan = builder.build_serialized_network(red, cfg)
    t_build = time.monotonic() - t0
    if plan is None:
        raise RuntimeError("build_serialized_network devolvió None (ver mensajes de TensorRT)")
    return bytes(plan), t_build, sorted(flags), cfg.builder_optimization_level, bytes(cfg.get_timing_cache().serialize())


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4 paso 4b: INT8 explícito con Q/DQ propios.")
    ap.add_argument("--modelos", nargs="*", default=list(MODELOS_DEFECTO))
    ap.add_argument("--calibradores", nargs="*", default=list(CALIBRADORES), choices=CALIBRADORES)
    ap.add_argument("--forzar", action="store_true")
    args = ap.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    torch.zeros(1, device="cuda")
    ce.exigir_maxn()
    todos = ce.modelos_p3()
    for n in args.modelos:
        if n not in todos:
            print(f"PARA: modelo desconocido {n}")
            return 2
    print(f"[{VERSION}] INT8 explícito (Q/DQ) | modelos={args.modelos} | calibradores={args.calibradores} | "
          f"flags INT8+FP16, TF32 off | bins {N_BINS}, niveles {N_NIVELES}, percentil {PERCENTIL}")
    x_cal, sha_indices = ci.conjunto_calibracion()
    x_val = ci.subconjunto_val()
    man = ce.cargar_manifiesto()
    resumen = []
    for nombre in args.modelos:
        ruta_onnx, sha_ref = todos[nombre]
        sha_onnx = ce.sha256_fichero(ruta_onnx)
        if sha_onnx != sha_ref:
            print(f"PARA: SHA-256 de {ruta_onnx.name} distinto del manifiesto ONNX")
            return 2
        print(f"\n=== {nombre}")
        ruta_umb = ci.CALIB_DIR / f"{nombre}_qdq_umbrales.json"
        modelo_onnx, convs, tabla = umbrales(ruta_onnx, x_cal)
        ce.escribir_atomico(ruta_umb, (json.dumps({
            "version_script": VERSION, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "run": nombre,
            "onnx_sha256": sha_onnx, "indices": ci.INDICES.name, "indices_sha256": sha_indices,
            "n_bins": N_BINS, "n_niveles": N_NIVELES, "percentil": PERCENTIL,
            "pesos": "por canal de salida, max|w|/127 (Conv eje 0, ConvTranspose eje 1)",
            "convs": [{"nodo": n, "op": op, "tensor_entrada": t} for n, op, t in convs],
            "umbrales": tabla}, indent=1) + "\n").encode())
        for t in sorted(tabla, key=lambda t: -tabla[t]["minmax"] / max(tabla[t]["entropia"], 1e-12))[:5]:
            u = tabla[t]
            print(f"    {t[:44]:44s} minmax {u['minmax']:9.3f} | p99,99 {u['percentil']:8.3f} | entropía {u['entropia']:8.3f}")
        for cal in args.calibradores:
            clave = f"{nombre}_qdq-{cal}"
            ruta_qdq = DIR_QDQ / f"{clave}.onnx"
            ruta_eng = ce.ENGINES / f"{clave}.engine"
            print(f"\n--- {clave}")
            n_qdq = insertar_qdq(modelo_onnx, tabla, cal, ruta_qdq)
            sha_qdq = ce.sha256_fichero(ruta_qdq)
            previo = man["engines"].get(clave)
            if (not args.forzar and previo and ruta_eng.is_file()
                    and previo.get("engine", {}).get("sha256") == ce.sha256_fichero(ruta_eng)
                    and previo.get("onnx_qdq", {}).get("sha256") == sha_qdq):
                print("    ya construido (engine y ONNX Q/DQ coinciden con el manifiesto): se salta")
                resumen.append((clave, "SALTADO", previo.get("comprobacion", {})))
                continue
            t_ini = ce.esperar_temp()
            oc0 = ce.leer_oc()
            sha_tc_antes = ce.sha256_fichero(ce.TIMING_CACHE) if ce.TIMING_CACHE.is_file() else None
            try:
                plan, t_build, flags, nivel, datos_tc = construir_qdq(ruta_qdq)
            except Exception as e:  # noqa: BLE001
                print(f"    FALLO de construcción: {type(e).__name__}: {e}")
                return 3
            oc1 = ce.leer_oc()
            t_fin = ce.temp_max_c()
            print(f"    {n_qdq} convoluciones con Q/DQ | construido en {t_build:.1f} s | {len(plan) / 2**20:.2f} MB | "
                  f"flags {flags} | T {t_ini} -> {t_fin} °C | soctherm_oc {oc0} -> {oc1}")
            if oc1 != oc0:
                print("PARA: un contador de sobrecorriente ha subido durante la construcción (D78). No se guarda nada.")
                return 4
            ce.escribir_atomico(ruta_eng, plan)
            ce.escribir_atomico(ce.TIMING_CACHE, datos_tc)
            comp = ce.comprobar_engine(ruta_eng, ruta_qdq, x_val)
            ce.imprimir_comprobacion(comp)
            print("      (frente a ONNX Runtime con el MISMO ONNX Q/DQ, 500 ejemplos de VALIDACIÓN)")
            sha_eng = ce.sha256_bytes(plan)
            man["engines"][clave] = {
                "modelo": nombre, "precision": "int8", "metodo": "explicita", "calibrador": cal,
                "onnx": {"archivo": ruta_onnx.name, "sha256": sha_onnx},
                "onnx_qdq": {"archivo": f"qdq/{ruta_qdq.name}", "sha256": sha_qdq, "n_convs_qdq": n_qdq},
                "engine": {"archivo": ruta_eng.name, "sha256": sha_eng, "mb": round(len(plan) / 2**20, 4)},
                "flags": flags, "tf32": "TF32" in flags, "nivel_optimizacion": nivel,
                "perfil_batch": ce.PERFIL_BATCH, "workspace_bytes": ce.WORKSPACE_BYTES,
                "profiling_verbosity": "DETAILED",
                "calibracion": {"umbrales": ruta_umb.name, "umbrales_sha256": ce.sha256_fichero(ruta_umb),
                                "n_muestras": int(len(x_cal)), "indices": ci.INDICES.name,
                                "indices_sha256": sha_indices, "particion": "train", "motor": "onnxruntime-cpu"},
                "timing_cache": {"usada": True, "sha256_antes": sha_tc_antes,
                                 "sha256_despues": ce.sha256_fichero(ce.TIMING_CACHE)},
                "t_build_s": round(t_build, 2), "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "perfil": os.environ.get("TFG_PERFIL"), "temp_ini_c": t_ini, "temp_fin_c": t_fin,
                "soctherm_oc_antes": oc0, "soctherm_oc_despues": oc1,
                "comprobacion": dict(comp, particion="val", referencia="onnxruntime_qdq"),
                "version_script": VERSION,
            }
            ce.guardar_manifiesto(man)
            ce.anadir_csv({"fecha": man["engines"][clave]["fecha"], "tipo": "engines", "etiqueta": clave,
                           "modelo": nombre, "precision": f"qdq-{cal}", "estado": "OK", "t_build_s": round(t_build, 2),
                           "engine_mb": round(len(plan) / 2**20, 4), "sha_engine_16": sha_eng[:16],
                           "n_capas_engine": comp["n_capas_engine"], "dif_max_ort_b32": comp["dif_max_ort_b32"],
                           "dif_max_ort_b1": comp["dif_max_ort_b1"], "escala_salida": comp["escala_salida"],
                           "temp_ini_c": t_ini, "temp_fin_c": t_fin, "oc_antes": json.dumps(oc0),
                           "oc_despues": json.dumps(oc1), "version": VERSION})
            resumen.append((clave, "OK", comp))
    print("\n===== RESUMEN (dif. máx. frente a ONNX Runtime con el mismo ONNX Q/DQ, VALIDACIÓN) =====")
    for clave, est, c in resumen:
        print(f"{clave:36s} {est:8s} capas {c.get('n_capas_engine', ''):>4} dif {c.get('dif_max_ort_b32', float('nan')):10.3e}")
    print(f"[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
