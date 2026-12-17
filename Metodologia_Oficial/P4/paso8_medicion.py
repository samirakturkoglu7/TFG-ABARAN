#!/usr/bin/env python3
# VERSION: EXP-P4-paso8-v2
"""
EXP-P4 - Paso 8 (reducido, D103-D104): preparar la medición de P5. No mide la campaña: comprueba que se puede.

Subcomandos (los dos con el lanzador en MAXN):
  gpu : (1) medicion/medir.py:medir_inferencia con un engine de TensorRT (unet16_resp_a0.3_s1 fp16, batch 1 y 32):
            ¿funciona?, ¿da la latencia del Paso 7?, ¿qué registra? Se calcula además el USO DE CPU y GPU en la
            ventana de medida a partir de las muestras de tegrastats (medir.py las lee pero no las guarda).
        (2) Memoria de todos los engines oficiales según TensorRT: pesos (tamaño del plan) y activaciones
            (device_memory_size del contexto). Es el valor que P5 debe pasar como ContextoMedida.cuda_extra_mb.
  cpu : (3) Calidad en TEST con ONNX Runtime en CPU, con optimizaciones (ORT_ENABLE_ALL), del ONNX FP32 y del
            ONNX Q/DQ mixto (D96) de unet16_resp_a0.3_s1, unet4_no_s3 y unet64_no_s2. Se cuentan los nodos del
            grafo optimizado (¿hay convoluciones INT8 de verdad, QLinearConv?) y, en w16 y w4, se compara con la
            simulación ideal (ORT_DISABLE_ALL, la de D95; la del teacher ya está en D95 sobre val).
        (4) medir_inferencia con ONNX Runtime en CPU (w16, FP32 e INT8 mixto, batch 1): ¿vale el instrumento para
            una carga de CPU? Control: latencia por eventos de CUDA frente a perf_counter.
No escribe en el resultados/mediciones.csv compartido ni en modelos/calidad.csv: todo va a P4/resultados/P4_paso8_*.csv.
El test no ajusta nada: los modelos y las reglas están fijados antes.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

DIR_P4 = Path(__file__).resolve().parent
MO = DIR_P4.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(MO / "medicion"))
sys.path.insert(0, str(DIR_P4))
import calidad  # noqa: E402  (P3, sin modificar)
import construir_engines as ce  # noqa: E402
import evaluar_engines as ev  # noqa: E402
import medir  # noqa: E402  (P2-4c-v1, sin modificar)

VERSION = "EXP-P4-paso8-v2"
RES = MO / "P4" / "resultados"
RUN_W16 = "unet16_resp_a0.3_s1"
RUNS_CPU = ("unet16_resp_a0.3_s1", "unet4_no_s3", "unet64_no_s2")
CSV_MEDIR = RES / "P4_paso8_medir.csv"
CSV_MEM = RES / "P4_paso8_memoria.csv"
CSV_CPU = RES / "P4_paso8_cpu_calidad.csv"
JSON_OPS = RES / "P4_paso8_ort_nodos.json"
LOTE = 32


def ahora():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def exigir_maxn():
    perfil = os.environ.get("TFG_PERFIL", "")
    if perfil.split("|")[0] != "MAXN":
        print(f"PARA: TFG_PERFIL='{perfil}'. El Paso 8 se ejecuta con el lanzador en MAXN.")
        sys.exit(2)


def anadir(ruta, filas):
    cols = list(filas[0].keys())
    nuevo = not ruta.is_file()
    with open(ruta, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if nuevo:
            w.writeheader()
        w.writerows(filas)


def reemplazar(ruta, filas, claves):
    """Escribe las filas sustituyendo las previas con la misma clave (repetir no duplica)."""
    nuevas = {tuple(str(f[k]) for k in claves) for f in filas}
    previas = []
    if ruta.is_file():
        with open(ruta, newline="") as f:
            previas = [r for r in csv.DictReader(f) if tuple(r[k] for k in claves) not in nuevas]
    tmp = ruta.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(previas + filas)
    tmp.replace(ruta)


def parse_run(run):
    return ev.parse_run(run)        # (ancho, kd, seed)


# ---------------------------------------------------------------------------
# uso de CPU y GPU en la ventana, a partir de las muestras de tegrastats
# ---------------------------------------------------------------------------
def uso_en_ventana(sampler, t0, t1):
    ms = [m for m in list(sampler.muestras) if t0 <= m.t <= t1]
    if not ms:
        return {"n_muestras_uso": 0}
    gpu = [m.gr3d_pct for m in ms if m.gr3d_pct is not None]
    cpu_media, cpu_max_nucleo = [], []
    for m in ms:
        vals = [c[0] for c in m.cpu if c is not None]
        if vals:
            cpu_media.append(sum(vals) / len(vals))
            cpu_max_nucleo.append(max(vals))
    return {"n_muestras_uso": len(ms),
            "gpu_uso_medio_pct": round(float(np.mean(gpu)), 2) if gpu else None,
            "gpu_uso_p95_pct": round(float(np.percentile(gpu, 95)), 2) if gpu else None,
            "cpu_uso_medio_pct": round(float(np.mean(cpu_media)), 2) if cpu_media else None,
            "cpu_nucleo_max_medio_pct": round(float(np.mean(cpu_max_nucleo)), 2) if cpu_max_nucleo else None}


def medir_una(infer_fn, ctx, etiqueta):
    """medir_inferencia con un sampler propio para poder calcular el uso de CPU y GPU en la ventana."""
    s = medir.TegrastatsSampler(usar_sudo=False)
    s.start()
    try:
        r = medir.medir_inferencia(infer_fn, ctx, modo="ambos", sampler=s)
        uso = uso_en_ventana(s, *r.t_thr) if r.t_thr else {}
    finally:
        s.stop()
    medir._imprimir_resultado(r, ctx.batch)
    if uso:
        print(f"  USO (ventana de throughput): GPU {uso.get('gpu_uso_medio_pct')} % (p95 {uso.get('gpu_uso_p95_pct')}) | "
              f"CPU media de núcleos {uso.get('cpu_uso_medio_pct')} % | núcleo más cargado {uso.get('cpu_nucleo_max_medio_pct')} % "
              f"| {uso.get('n_muestras_uso')} muestras")
    fila = {"fecha": ahora(), "etiqueta": etiqueta, **r.fila_mediciones(run_id=f"p4paso8_{etiqueta}"),
            "lat_wall_p50_ms": r.lat_wall_p50_ms, "sobrecoste_wall_ms": r.sobrecoste_wall_ms,
            "cobertura_energia": r.cobertura_energia, "rss_pico_mb": r.rss_pico_mb, "avisos": ";".join(r.avisos),
            **{k: uso.get(k) for k in ("n_muestras_uso", "gpu_uso_medio_pct", "gpu_uso_p95_pct",
                                       "cpu_uso_medio_pct", "cpu_nucleo_max_medio_pct")},
            "version": VERSION}
    anadir(CSV_MEDIR, [fila])
    return r, uso


# ---------------------------------------------------------------------------
# gpu
# ---------------------------------------------------------------------------
def memoria_engine(ruta):
    import tensorrt as trt
    rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    eng = rt.deserialize_cuda_engine(ruta.read_bytes())
    ctx = eng.create_execution_context()
    try:
        act = eng.get_device_memory_size_for_profile_v2(0)
    except Exception:  # noqa: BLE001
        act = eng.device_memory_size
    d = {"capas": eng.num_layers, "activaciones_mb": round(act / 2**20, 4)}
    del ctx, eng, rt
    return d


def cmd_gpu():
    man = ce.cargar_manifiesto()["engines"]
    # (2) memoria de todos los engines oficiales
    print(f"[{VERSION}] gpu | (2) memoria de los engines según TensorRT")
    sel = json.loads(ev.SELECCION.read_text())
    filas = []
    for clave in sorted(man):
        e = man[clave]
        if not ev.es_oficial(clave, e, sel) and e.get("metodo") != "mixta":
            continue
        ruta = ce.ENGINES / e["engine"]["archivo"]
        m = memoria_engine(ruta)
        pesos = ruta.stat().st_size / 2**20
        filas.append({"fecha": ahora(), "engine": clave, "run": e["modelo"], "precision": e["precision"],
                      "metodo": e.get("metodo", ""), "plan_mb": round(pesos, 4), "activaciones_mb": m["activaciones_mb"],
                      "total_mb": round(pesos + m["activaciones_mb"], 4), "capas": m["capas"],
                      "sha_engine_16": e["engine"]["sha256"][:16], "version": VERSION})
        print(f"    {clave:38s} plan {pesos:8.3f} MB | activaciones (batch hasta 32) {m['activaciones_mb']:8.3f} MB")
    anadir(CSV_MEM, filas)

    # (1) medir_inferencia con TensorRT
    print(f"\n[{VERSION}] gpu | (1) medir_inferencia con TensorRT ({RUN_W16} fp16)")
    medir.iniciar_sesion(notas="EXP-P4 paso 8")
    e = man[f"{RUN_W16}_fp16"]
    ruta = ce.ENGINES / e["engine"]["archivo"]
    mem = memoria_engine(ruta)
    ancho, kd, seed = parse_run(RUN_W16)
    mt = ce.MotorTRT(ruta)
    for b in (1, 32):
        xb = torch.randn((b,) + ce.FORMA, device="cuda")
        yb = torch.empty_like(xb)
        mt.ctx.set_input_shape(ce.ENTRADA, tuple(xb.shape))
        mt.ctx.set_tensor_address(ce.ENTRADA, xb.data_ptr())
        mt.ctx.set_tensor_address(ce.SALIDA, yb.data_ptr())

        def infer():
            mt.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)

        ctx = medir.ContextoMedida(fase="infer", modelo=f"unet{ancho}", tamano_bc=ancho, kd=kd, runtime="tensorrt",
                                   precision="fp16", batch=b, repeticion=1, seed=seed, engine_mb=e["engine"]["mb"],
                                   cuda_extra_mb=e["engine"]["mb"] + mem["activaciones_mb"])
        print(f"\n--- TensorRT batch {b}")
        medir_una(infer, ctx, f"trt_{RUN_W16}_fp16_b{b}")
    mt.liberar()
    print("\n  Paso 7 (referencia, eventos CUDA en bucle): batch 1 0,536 ms | batch 32 2,359 ms")
    print(f"[{VERSION}] OK")
    return 0


# ---------------------------------------------------------------------------
# cpu
# ---------------------------------------------------------------------------
def sesion_ort(ruta, optimizar, ruta_opt=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = len(os.sched_getaffinity(0))
    so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimizar
                                   else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    if ruta_opt is not None:
        so.optimized_model_filepath = str(ruta_opt)
    return ort.InferenceSession(str(ruta), so, providers=["CPUExecutionProvider"])


def inferir_ort(s, x):
    return np.concatenate([s.run([ce.SALIDA], {ce.ENTRADA: x[i:i + LOTE]})[0] for i in range(0, len(x), LOTE)])


def rutas_cpu(run):
    onnx32 = ce.modelos_p3()[run][0]
    cfg = json.loads((ce.ENGINES / "calib" / f"{run}_mixto.json").read_text())
    qdq = ce.ENGINES / "qdq" / f"{run}_qdq-mixto.onnx"
    if not qdq.is_file() or ce.sha256_fichero(qdq) != cfg["onnx_qdq_sha256"]:
        print(f"PARA: falta {qdq.name} o su SHA-256 no coincide con {run}_mixto.json")
        sys.exit(3)
    return {"fp32": onnx32, "int8-mixto": qdq}


def l_trt_mixto(run):
    for f in ev.leer_variantes():
        if f["particion"] == "test" and f["engine"] == f"{run}_qdq-mixto" and f["snr_grupo"] == "todos":
            return float(f["perdida_db"])
    return None


def cmd_cpu():
    import onnx
    import onnxruntime as ort
    nh = len(os.sched_getaffinity(0))
    print(f"[{VERSION}] cpu | ONNX Runtime {ort.__version__} CPU, {nh} hilos | (3) calidad en test")
    x, y, s, grupos = ev.cargar_particion("test")
    tmp = ce.ENGINES / "portabilidad"
    tmp.mkdir(parents=True, exist_ok=True)
    nodos = json.loads(JSON_OPS.read_text()) if JSON_OPS.is_file() else {}
    for run in RUNS_CPU:
        rc = ev.ref_calidad_csv(run)
        ancho, kd, seed = parse_run(run)
        for prec, ruta in rutas_cpu(run).items():
            sim = prec == "int8-mixto" and run != "unet64_no_s2"     # la simulación del teacher ya está en D95 (val)
            for optimizar in ((True, False) if sim else (True,)):
                modo = "ENABLE_ALL" if optimizar else "DISABLE_ALL(simulacion)"
                ruta_opt = tmp / f"{run}_{prec}_ort_opt.onnx" if optimizar else None
                t0 = time.monotonic()
                ses = sesion_ort(ruta, optimizar, ruta_opt)
                ye = inferir_ort(ses, x)
                dur = time.monotonic() - t0
                del ses
                if optimizar:
                    ops = Counter(n.op_type for n in onnx.load(str(ruta_opt)).graph.node)
                    nodos[f"{run}_{prec}"] = dict(sorted(ops.items()))
                    resumen_ops = {k: v for k, v in ops.items() if "Conv" in k or k in ("QuantizeLinear", "DequantizeLinear")}
                else:
                    resumen_ops = {}
                if prec == "int8-mixto" and not optimizar:
                    y_sim = ye
                me = calidad.metricas_por_ejemplo(ye, y, x)
                filas, linea = [], []
                for g, masc in grupos:
                    mej = float(np.mean(me["mejora_snr_db"][masc]))
                    L = rc[g][0] - mej
                    linea.append(f"{g}:{L:+.4f}")
                    filas.append({"fecha": ahora(), "run": run, "modelo": f"unet{ancho}", "kd": kd, "seed": seed,
                                  "runtime": "onnxruntime-cpu", "precision": prec, "optimizacion": modo,
                                  "hilos": nh, "snr_grupo": g, "n": int(masc.sum()),
                                  "mejora_ref_db": f"{rc[g][0]:.4f}", "mejora_db": f"{mej:.4f}", "perdida_db": f"{L:+.4f}",
                                  "t_total_s": round(dur, 1), "version": VERSION})
                reemplazar(CSV_CPU, filas, ("run", "precision", "optimizacion", "snr_grupo"))
                print(f"  {run:22s} {prec:10s} {modo:24s} {dur:6.0f} s | L (dB) " + " ".join(linea))
                if resumen_ops:
                    print(f"      nodos del grafo optimizado: {resumen_ops}")
                if prec == "int8-mixto" and optimizar:
                    y_opt = ye
            if prec != "int8-mixto":
                continue
            lt = l_trt_mixto(run)
            if sim:
                d = float(np.max(np.abs(y_opt - y_sim)))
                print(f"      INT8 optimizado frente a simulación: dif. máx. {d:.3e} | L TensorRT mixto (Paso 6): {lt}")
            else:
                print(f"      L TensorRT mixto (Paso 6): {lt}")
    ce.escribir_atomico(JSON_OPS, (json.dumps(nodos, indent=1) + "\n").encode())

    # (4) medir_inferencia con una carga de CPU
    print(f"\n[{VERSION}] cpu | (4) medir_inferencia con ONNX Runtime en CPU ({RUN_W16}, batch 1)")
    medir.iniciar_sesion(notas="EXP-P4 paso 8 cpu")
    ancho, kd, seed = parse_run(RUN_W16)
    xb = np.ascontiguousarray(x[:1])
    for prec, ruta in rutas_cpu(RUN_W16).items():
        ses = sesion_ort(ruta, True)

        def infer():
            ses.run([ce.SALIDA], {ce.ENTRADA: xb})

        ctx = medir.ContextoMedida(fase="infer", modelo=f"unet{ancho}", tamano_bc=ancho, kd=kd,
                                   runtime="onnxruntime-cpu", precision=prec, batch=1, repeticion=1, seed=seed,
                                   engine_mb=round(ruta.stat().st_size / 2**20, 4))
        print(f"\n--- ONNX Runtime CPU {prec} batch 1")
        medir_una(infer, ctx, f"ortcpu_{RUN_W16}_{prec}_b1")
        ses = None  # noqa: F841
    print(f"[{VERSION}] OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4 paso 8 (reducido).")
    ap.add_argument("parte", choices=("gpu", "cpu"))
    a = ap.parse_args(argv)
    exigir_maxn()
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    torch.zeros(1, device="cuda")
    print(f"[{VERSION}] medir.py {medir.VERSION}")
    return cmd_gpu() if a.parte == "gpu" else cmd_cpu()


if __name__ == "__main__":
    sys.exit(main())
