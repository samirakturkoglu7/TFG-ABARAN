#!/usr/bin/env python3
# VERSION: EXP-P4-paso3-v2
"""
EXP-P4 - Paso 3 (parte 3a): construcción de los engines de TensorRT fp32 / tf32 / fp16
y comprobación de cada engine frente a ONNX Runtime (CPU, fp32).

Decisiones aplicadas (bitácora EXP-P4): D75 API de Python; D76 perfil de batch 1/8/32;
D77 WORKSPACE 1 GiB; D78 timing cache persistente; D79 controles de determinismo;
D80 flags por precisión; D83 ProfilingVerbosity.DETAILED.

  fp32 : sin flags, TF32 DESACTIVADO (FP32 estricto)
  tf32 : TF32 activado (valor por defecto de TensorRT)
  fp16 : FP16, TF32 desactivado
(int8 se añade en el Paso 4a.)

La comprobación R3 frente a PyTorch FP32 estricto NO está aquí (parte 3b). Aquí se informa
la diferencia frente a ONNX Runtime en CPU, como dato adicional.

Subcomandos:
  construir  [--modelos M ...] [--precisiones fp32 tf32 fp16] [--forzar]
             [--repeticion ETIQUETA [--sin-timing-cache]]   -> engine de control (D79)
  comparar   --engine RUTA --modelo M --precision P --etiqueta E  -> engine externo (trtexec)

Las construcciones oficiales exigen TFG_PERFIL=MAXN (ejecutar con P2/scripts/p2_lanzar.sh).
Es reanudable: salta los engines ya construidos cuyo SHA-256 coincide con manifest.json.
Si un contador de sobrecorriente (soctherm_oc) sube durante una construcción, NO se guardan
ni el engine ni la timing cache, y el script para (código 4).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

VERSION = "EXP-P4-paso3-v2"
MO = Path(__file__).resolve().parents[1]          # Metodologia_Oficial
MODELOS = MO / "modelos"
DATOS = MO / "datos"
ENGINES = MO / "engines"
RES = MO / "P4" / "resultados"
MANIFIESTO = ENGINES / "manifest.json"
TIMING_CACHE = ENGINES / "timing_cache_trt10.3.0.bin"
CSV_SALIDA = RES / "P4_paso3_engines.csv"

ENTRADA, SALIDA = "entrada", "salida"
FORMA = (2, 1024)
PERFIL_BATCH = {"min": 1, "opt": 8, "max": 32}
WORKSPACE_BYTES = 1 << 30
PRECISIONES = ("fp32", "tf32", "fp16")
GRUPOS = (0.0, 5.0, 10.0, 15.0, 20.0)
N_POR_GRUPO = 100          # 500 ejemplos de test: solo comprobación numérica, no se ajusta nada
N_LOTE1 = 20               # ejemplos para la comprobación con batch 1
UMBRAL_TEMP_C = 50.0

COLUMNAS_CSV = ["fecha", "tipo", "etiqueta", "modelo", "precision", "estado", "t_build_s", "engine_mb",
                "sha_engine_16", "n_capas_engine", "dif_max_ort_b32", "dif_max_ort_b1", "dif_max_vs_oficial",
                "escala_salida", "temp_ini_c", "temp_fin_c", "oc_antes", "oc_despues", "version"]


# ---------------------------------------------------------------------------
# utilidades
# ---------------------------------------------------------------------------
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_fichero(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def escribir_atomico(ruta, datos: bytes):
    tmp = Path(str(ruta) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(datos)
    os.replace(tmp, ruta)


def leer_oc():
    """Contadores de eventos de sobrecorriente (hwmon soctherm_oc)."""
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            with open(os.path.join(h, "name")) as fh:
                nombre = fh.read().strip()
        except Exception:  # noqa: BLE001
            continue
        if nombre == "soctherm_oc":
            d = {}
            for f in sorted(glob.glob(os.path.join(h, "oc*_event_cnt"))):
                try:
                    with open(f) as fh:
                        d[os.path.basename(f)] = int(fh.read().strip())
                except Exception:  # noqa: BLE001
                    d[os.path.basename(f)] = None
            return d
    return {}


def temp_max_c():
    """Máximo de las zonas legibles. Las zonas cv0-cv2 dan EAGAIN cuando los aceleradores de visión
    están apagados (Paso 1b); Python lo convierte en TypeError, no en OSError: se ignoran todas."""
    vals = []
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(z) as f:
                vals.append(int(f.read().strip()) / 1000.0)
        except Exception:  # noqa: BLE001  (OSError, ValueError, TypeError por EAGAIN)
            pass
    return max(vals) if vals else None


def esperar_temp(umbral=UMBRAL_TEMP_C, timeout_s=900):
    t0 = time.monotonic()
    t = temp_max_c()
    while t is not None and t > umbral and time.monotonic() - t0 < timeout_s:
        print(f"    esperando enfriamiento: {t:.1f} °C > {umbral} °C", flush=True)
        time.sleep(10)
        t = temp_max_c()
    return t


def cargar_manifiesto():
    if MANIFIESTO.is_file():
        with open(MANIFIESTO) as f:
            return json.load(f)
    return {"engines": {}, "controles": {}}


def guardar_manifiesto(m):
    import tensorrt as trt
    import torch
    m["version_script"] = VERSION
    m["actualizado"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    m["tensorrt"] = trt.__version__
    m["torch"] = torch.__version__
    m["gpu"] = torch.cuda.get_device_name(0)
    m["perfil_batch"] = PERFIL_BATCH
    m["workspace_bytes"] = WORKSPACE_BYTES
    m["timing_cache"] = {"archivo": TIMING_CACHE.name, "versionado": False,
                         "sha256": sha256_fichero(TIMING_CACHE) if TIMING_CACHE.is_file() else None}
    m.setdefault("engines", {})
    m.setdefault("controles", {})
    escribir_atomico(MANIFIESTO, (json.dumps(m, indent=2, ensure_ascii=False) + "\n").encode())


def anadir_csv(fila):
    RES.mkdir(parents=True, exist_ok=True)
    nuevo = not CSV_SALIDA.is_file()
    with open(CSV_SALIDA, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_CSV)
        if nuevo:
            w.writeheader()
        w.writerow({k: fila.get(k, "") for k in COLUMNAS_CSV})


def modelos_p3():
    """Modelos del manifiesto ONNX de P3: run -> (ruta onnx, sha256 de referencia)."""
    with open(MODELOS / "modelos_onnx.json") as f:
        j = json.load(f)
    out = {}
    for _, d in j["modelos"].items():
        out[d["run"]] = (MODELOS / d["archivo"], d["sha256"])
    return out


# ---------------------------------------------------------------------------
# datos de comprobación (500 de test, 100 por grupo de SNR)
# ---------------------------------------------------------------------------
def subconjunto_test():
    x = np.load(DATOS / "test_ruidosa.npy", mmap_mode="r")
    snr = np.load(DATOS / "test_snr_db.npy")
    g = np.array(GRUPOS)[np.argmin(np.abs(snr[:, None] - np.array(GRUPOS)[None, :]), axis=1)]
    idx = []
    for grupo in GRUPOS:
        ids = np.where(g == grupo)[0]
        print(f"    grupo {grupo:4.0f} dB: {len(ids)} ejemplos en test; se toman los {N_POR_GRUPO} primeros")
        idx.extend(ids[:N_POR_GRUPO].tolist())
    xs = np.ascontiguousarray(x[np.array(idx)], dtype=np.float32)
    rms = np.sqrt(np.mean(xs.astype(np.float64) ** 2, axis=(1, 2)))
    print(f"    RMS por valor real de la entrada: media {rms.mean():.4f}, min {rms.min():.4f}, max {rms.max():.4f}"
          f"  (informativo: comprueba la normalización)")
    return xs


_CACHE_ORT = {}


def salida_ort(ruta_onnx, x, lote=32):
    clave = str(ruta_onnx)
    if clave not in _CACHE_ORT:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(ruta_onnx), so, providers=["CPUExecutionProvider"])
        t0 = time.monotonic()
        y = np.concatenate([s.run([SALIDA], {ENTRADA: x[i:i + lote]})[0] for i in range(0, len(x), lote)])
        print(f"    referencia ONNX Runtime CPU: {len(x)} ejemplos en {time.monotonic() - t0:.1f} s")
        _CACHE_ORT[clave] = y
    return _CACHE_ORT[clave]


# ---------------------------------------------------------------------------
# TensorRT: ejecutar un engine
# ---------------------------------------------------------------------------
class MotorTRT:
    def __init__(self, ruta):
        import tensorrt as trt
        import torch
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(ruta, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"no se pudo deserializar {ruta}")
        for nombre in (ENTRADA, SALIDA):
            dt = self.engine.get_tensor_dtype(nombre)
            if dt != trt.DataType.FLOAT:
                raise RuntimeError(f"el tensor {nombre} es {dt}, se esperaba FLOAT")
        self.ctx = self.engine.create_execution_context()
        self.n_capas = self.engine.num_layers

    def inferir(self, x_np, lote=32):
        torch = self.torch
        stream = torch.cuda.current_stream()   # el mismo stream que usa medir.py (P2)
        outs = []
        for i in range(0, len(x_np), lote):
            xb = torch.from_numpy(np.ascontiguousarray(x_np[i:i + lote])).cuda()
            yb = torch.empty_like(xb)
            self.ctx.set_input_shape(ENTRADA, tuple(xb.shape))
            forma_sal = tuple(self.ctx.get_tensor_shape(SALIDA))
            if forma_sal != tuple(xb.shape):
                raise RuntimeError(f"forma de salida {forma_sal} != entrada {tuple(xb.shape)}")
            self.ctx.set_tensor_address(ENTRADA, xb.data_ptr())
            self.ctx.set_tensor_address(SALIDA, yb.data_ptr())
            if not self.ctx.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("execute_async_v3 devolvió False")
            stream.synchronize()
            outs.append(yb.cpu().numpy())
        return np.concatenate(outs)

    def liberar(self):
        del self.ctx, self.engine, self.runtime
        self.torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# TensorRT: construir un engine
# ---------------------------------------------------------------------------
def construir_plan(ruta_onnx, precision, usar_cache=True):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    red = builder.create_network(0)            # TRT 10: batch explícito siempre
    parser = trt.OnnxParser(red, logger)
    if not parser.parse_from_file(str(ruta_onnx)):
        errores = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"parser ONNX: {errores}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    perfil = builder.create_optimization_profile()
    perfil.set_shape(ENTRADA, (PERFIL_BATCH["min"],) + FORMA, (PERFIL_BATCH["opt"],) + FORMA,
                     (PERFIL_BATCH["max"],) + FORMA)
    cfg.add_optimization_profile(perfil)
    if precision == "fp32":
        cfg.clear_flag(trt.BuilderFlag.TF32)
    elif precision == "tf32":
        cfg.set_flag(trt.BuilderFlag.TF32)
    elif precision == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
        cfg.clear_flag(trt.BuilderFlag.TF32)
    else:
        raise ValueError(precision)
    if usar_cache:
        datos = TIMING_CACHE.read_bytes() if TIMING_CACHE.is_file() else b""
        cache = cfg.create_timing_cache(datos)
        if not cfg.set_timing_cache(cache, ignore_mismatch=False):
            raise RuntimeError("set_timing_cache devolvió False (caché incompatible)")
    flags = []
    for n in dir(trt.BuilderFlag):
        if n.isupper():
            try:
                if cfg.get_flag(getattr(trt.BuilderFlag, n)):
                    flags.append(n)
            except Exception:  # noqa: BLE001
                pass
    t0 = time.monotonic()
    plan = builder.build_serialized_network(red, cfg)
    t_build = time.monotonic() - t0
    if plan is None:
        raise RuntimeError("build_serialized_network devolvió None (ver mensajes de TensorRT)")
    datos_cache = bytes(cfg.get_timing_cache().serialize()) if usar_cache else None
    return bytes(plan), t_build, sorted(flags), cfg.builder_optimization_level, datos_cache


# ---------------------------------------------------------------------------
# comparación de un engine ya en disco
# ---------------------------------------------------------------------------
def comprobar_engine(ruta_engine, ruta_onnx, x, ruta_oficial=None):
    ref = salida_ort(ruta_onnx, x)
    m = MotorTRT(ruta_engine)
    y32 = m.inferir(x, 32)
    y1 = m.inferir(x[:N_LOTE1], 1)
    res = {"n_capas_engine": m.n_capas,
           "dif_max_ort_b32": float(np.max(np.abs(y32 - ref))),
           "dif_max_ort_b1": float(np.max(np.abs(y1 - ref[:N_LOTE1]))),
           "dif_max_b1_vs_b32": float(np.max(np.abs(y1 - y32[:N_LOTE1]))),
           "escala_salida": float(np.max(np.abs(ref))),
           "n_ejemplos": int(len(x))}
    m.liberar()
    if ruta_oficial is not None:
        mo = MotorTRT(ruta_oficial)
        yo = mo.inferir(x, 32)
        mo.liberar()
        res["dif_max_vs_oficial"] = float(np.max(np.abs(y32 - yo)))
    return res


def imprimir_comprobacion(c):
    print(f"    capas en el engine: {c['n_capas_engine']} | escala de la salida (máx |y|): {c['escala_salida']:.3f}")
    print(f"    dif. máx. frente a ONNX Runtime CPU: batch 32 {c['dif_max_ort_b32']:.3e} | "
          f"batch 1 {c['dif_max_ort_b1']:.3e} | batch 1 frente a batch 32: {c['dif_max_b1_vs_b32']:.3e}")
    if "dif_max_vs_oficial" in c:
        print(f"    dif. máx. frente al engine oficial: {c['dif_max_vs_oficial']:.3e}")


# ---------------------------------------------------------------------------
# subcomandos
# ---------------------------------------------------------------------------
def exigir_maxn():
    perfil = os.environ.get("TFG_PERFIL", "")
    if perfil.split("|")[0] != "MAXN":
        print(f"PARA: TFG_PERFIL='{perfil}'. Las construcciones oficiales se hacen con el lanzador en MAXN.")
        sys.exit(2)


def cmd_construir(args):
    exigir_maxn()
    ENGINES.mkdir(parents=True, exist_ok=True)
    todos = modelos_p3()
    nombres = args.modelos or list(todos.keys())
    for n in nombres:
        if n not in todos:
            print(f"PARA: modelo desconocido {n}. Disponibles: {list(todos)}")
            return 2
    control = args.repeticion is not None
    usar_cache = not args.sin_timing_cache
    if args.sin_timing_cache and not control:
        print("PARA: --sin-timing-cache solo se permite con --repeticion (engines de control).")
        return 2
    print(f"[{VERSION}] construir | modelos={nombres} | precisiones={args.precisiones} | "
          f"control={args.repeticion} | timing cache={'sí' if usar_cache else 'NO'}")
    print(f"    TensorRT WORKSPACE={WORKSPACE_BYTES / 2**30:.0f} GiB | perfil batch {PERFIL_BATCH} | "
          f"TFG_PERFIL={os.environ.get('TFG_PERFIL')}")
    x = subconjunto_test()
    man = cargar_manifiesto()
    resumen = []
    for nombre in nombres:
        ruta_onnx, sha_ref = todos[nombre]
        sha_onnx = sha256_fichero(ruta_onnx)
        if sha_onnx != sha_ref:
            print(f"PARA: el SHA-256 de {ruta_onnx.name} no coincide con modelos_onnx.json")
            return 2
        for prec in args.precisiones:
            clave = f"{nombre}_{prec}" + (f"_rep-{args.repeticion}" if control else "")
            ruta_eng = ENGINES / f"{clave}.engine"
            seccion = "controles" if control else "engines"
            previo = man[seccion].get(clave)
            print(f"\n--- {clave}")
            if (not args.forzar and previo and ruta_eng.is_file()
                    and previo.get("engine", {}).get("sha256") == sha256_fichero(ruta_eng)
                    and previo.get("onnx", {}).get("sha256") == sha_onnx):
                print("    ya construido (SHA-256 coincide con el manifiesto): se salta")
                resumen.append((clave, "SALTADO", previo.get("comprobacion", {})))
                continue
            t_ini = esperar_temp()
            oc0 = leer_oc()
            try:
                plan, t_build, flags, nivel, datos_cache = construir_plan(ruta_onnx, prec, usar_cache)
            except Exception as e:  # noqa: BLE001
                print(f"    FALLO de construcción: {type(e).__name__}: {e}")
                anadir_csv({"fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tipo": seccion, "etiqueta": clave,
                            "modelo": nombre, "precision": prec, "estado": f"FALLO:{type(e).__name__}",
                            "version": VERSION})
                return 3
            oc1 = leer_oc()
            t_fin = temp_max_c()
            print(f"    construido en {t_build:.1f} s | {len(plan) / 2**20:.2f} MB | flags {flags} | "
                  f"nivel de optimización {nivel} | T {t_ini} -> {t_fin} °C | soctherm_oc {oc0} -> {oc1}")
            if oc1 != oc0:
                print("PARA: un contador de sobrecorriente ha subido durante la construcción (D78).")
                print("      No se guardan ni el engine ni la timing cache. Avísame antes de repetir.")
                anadir_csv({"fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tipo": seccion, "etiqueta": clave,
                            "modelo": nombre, "precision": prec, "estado": "INVALIDA:sobrecorriente",
                            "oc_antes": json.dumps(oc0), "oc_despues": json.dumps(oc1), "version": VERSION})
                return 4
            sha_cache_antes = sha256_fichero(TIMING_CACHE) if TIMING_CACHE.is_file() else None
            escribir_atomico(ruta_eng, plan)
            if usar_cache and datos_cache is not None:
                escribir_atomico(TIMING_CACHE, datos_cache)
            ruta_oficial = ENGINES / f"{nombre}_{prec}.engine" if control else None
            if control and not ruta_oficial.is_file():
                print(f"PARA: falta el engine oficial {ruta_oficial.name} para comparar el control.")
                return 2
            comp = comprobar_engine(ruta_eng, ruta_onnx, x, ruta_oficial)
            imprimir_comprobacion(comp)
            sha_eng = sha256_bytes(plan)
            entrada = {
                "modelo": nombre, "precision": prec,
                "onnx": {"archivo": ruta_onnx.name, "sha256": sha_onnx},
                "engine": {"archivo": ruta_eng.name, "sha256": sha_eng, "mb": round(len(plan) / 2**20, 4)},
                "flags": flags, "tf32": "TF32" in flags, "nivel_optimizacion": nivel,
                "perfil_batch": PERFIL_BATCH, "workspace_bytes": WORKSPACE_BYTES,
                "profiling_verbosity": "DETAILED",
                "timing_cache": {"usada": usar_cache, "sha256_antes": sha_cache_antes,
                                 "sha256_despues": sha256_fichero(TIMING_CACHE) if usar_cache else None},
                "t_build_s": round(t_build, 2), "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "perfil": os.environ.get("TFG_PERFIL"), "temp_ini_c": t_ini, "temp_fin_c": t_fin,
                "soctherm_oc_antes": oc0, "soctherm_oc_despues": oc1,
                "comprobacion": comp, "version_script": VERSION,
            }
            if control:
                previo_of = man["engines"].get(f"{nombre}_{prec}", {})
                entrada["sha256_igual_al_oficial"] = (sha_eng == previo_of.get("engine", {}).get("sha256"))
                print(f"    SHA-256 igual al engine oficial: {entrada['sha256_igual_al_oficial']}")
            man[seccion][clave] = entrada
            guardar_manifiesto(man)
            anadir_csv({"fecha": entrada["fecha"], "tipo": seccion, "etiqueta": clave, "modelo": nombre,
                        "precision": prec, "estado": "OK", "t_build_s": entrada["t_build_s"],
                        "engine_mb": entrada["engine"]["mb"], "sha_engine_16": sha_eng[:16],
                        "n_capas_engine": comp["n_capas_engine"], "dif_max_ort_b32": comp["dif_max_ort_b32"],
                        "dif_max_ort_b1": comp["dif_max_ort_b1"],
                        "dif_max_vs_oficial": comp.get("dif_max_vs_oficial", ""),
                        "escala_salida": comp["escala_salida"], "temp_ini_c": t_ini, "temp_fin_c": t_fin,
                        "oc_antes": json.dumps(oc0), "oc_despues": json.dumps(oc1), "version": VERSION})
            resumen.append((clave, "OK", comp))
    print("\n===== RESUMEN =====")
    print(f"{'engine':42s} {'estado':8s} {'capas':>6s} {'dif ORT b32':>12s} {'dif ORT b1':>12s} {'vs oficial':>12s}")
    for clave, est, c in resumen:
        vo = c.get("dif_max_vs_oficial")
        print(f"{clave:42s} {est:8s} {c.get('n_capas_engine', ''):>6} "
              f"{c.get('dif_max_ort_b32', float('nan')):12.3e} {c.get('dif_max_ort_b1', float('nan')):12.3e} "
              f"{(f'{vo:12.3e}' if vo is not None else ''):>12s}")
    print(f"[{VERSION}] OK")
    return 0


def cmd_comparar(args):
    todos = modelos_p3()
    if args.modelo not in todos:
        print(f"PARA: modelo desconocido {args.modelo}")
        return 2
    ruta_onnx, _ = todos[args.modelo]
    ruta_eng = Path(args.engine)
    ruta_oficial = ENGINES / f"{args.modelo}_{args.precision}.engine"
    if not ruta_eng.is_file() or not ruta_oficial.is_file():
        print(f"PARA: falta {ruta_eng} o {ruta_oficial}")
        return 2
    print(f"[{VERSION}] comparar {ruta_eng.name} con ONNX Runtime y con {ruta_oficial.name}")
    x = subconjunto_test()
    comp = comprobar_engine(ruta_eng, ruta_onnx, x, ruta_oficial)
    imprimir_comprobacion(comp)
    man = cargar_manifiesto()
    sha = sha256_fichero(ruta_eng)
    man["controles"][args.etiqueta] = {
        "modelo": args.modelo, "precision": args.precision,
        "engine": {"archivo": ruta_eng.name, "sha256": sha, "mb": round(ruta_eng.stat().st_size / 2**20, 4)},
        "comprobacion": comp, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "version_script": VERSION,
        "nota": "engine construido fuera de construir_engines.py (p. ej., trtexec); ver el log del paso",
    }
    guardar_manifiesto(man)
    anadir_csv({"fecha": man["controles"][args.etiqueta]["fecha"], "tipo": "controles", "etiqueta": args.etiqueta,
                "modelo": args.modelo, "precision": args.precision, "estado": "OK",
                "engine_mb": man["controles"][args.etiqueta]["engine"]["mb"], "sha_engine_16": sha[:16],
                "n_capas_engine": comp["n_capas_engine"], "dif_max_ort_b32": comp["dif_max_ort_b32"],
                "dif_max_ort_b1": comp["dif_max_ort_b1"], "dif_max_vs_oficial": comp["dif_max_vs_oficial"],
                "escala_salida": comp["escala_salida"], "version": VERSION})
    print(f"[{VERSION}] OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4 paso 3: construcción de engines de TensorRT.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("construir")
    c.add_argument("--modelos", nargs="*")
    c.add_argument("--precisiones", nargs="*", default=list(PRECISIONES), choices=PRECISIONES)
    c.add_argument("--forzar", action="store_true")
    c.add_argument("--repeticion", default=None, help="etiqueta de un engine de control (D79)")
    c.add_argument("--sin-timing-cache", action="store_true")
    k = sub.add_parser("comparar")
    k.add_argument("--engine", required=True)
    k.add_argument("--modelo", required=True)
    k.add_argument("--precision", required=True, choices=PRECISIONES)
    k.add_argument("--etiqueta", required=True)
    args = ap.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    torch.zeros(1, device="cuda")        # crea el contexto CUDA antes que TensorRT
    return cmd_construir(args) if args.cmd == "construir" else cmd_comparar(args)


if __name__ == "__main__":
    sys.exit(main())
