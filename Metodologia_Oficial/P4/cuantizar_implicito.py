#!/usr/bin/env python3
# VERSION: EXP-P4-paso4a-v1
"""
EXP-P4 - Paso 4a: cuantización INT8 IMPLÍCITA de TensorRT (D74) con dos calibradores.

  entropia : trt.IInt8EntropyCalibrator2 (umbral que minimiza la divergencia KL)
  minmax   : trt.IInt8MinMaxCalibrator   (umbral = máximo absoluto observado)

Conjunto de calibración (D82): 1000 muestras de TRAIN, 200 por tramo de SNR [0,4) [4,8) [8,12) [12,16) [16,20],
semilla 20261215, sin reemplazo, en un orden barajado fijo (los lotes mezclan SNR). Índices y orden en
engines/calib/calib_indices.json (versionado). Mismas muestras para todos los modelos y calibradores.
Lotes de calibración de 8 (perfil de calibración fijo 8x2x1024). get_batch_size() devuelve 1: con batch explícito
TensorRT toma el tamaño del lote de la forma del tensor (igual que el calibrador de Polygraphy).
Cachés de calibración en engines/calib/<run>_<calibrador>.cache (versionadas, A12): si existe la caché,
TensorRT no recalibra y reutiliza las escalas (reconstrucción reproducible).

Flags del engine (D80): INT8 + FP16, TF32 desactivado. Mismo perfil de batch, workspace, timing cache y
ProfilingVerbosity que el Paso 3 (se reutilizan las constantes de construir_engines.py).
Comprobación tras construir: diferencia máxima frente a ONNX Runtime en 500 ejemplos de VALIDACIÓN
(100 por tramo de SNR). El test NO se toca en este paso (D84).

Uso (dentro del lanzador, MAXN):
  python3 P4/cuantizar_implicito.py [--modelos RUN ...] [--calibradores entropia minmax] [--forzar]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DIR_P4 = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR_P4))
import construir_engines as ce  # noqa: E402

VERSION = "EXP-P4-paso4a-v1"
CALIB_DIR = ce.ENGINES / "calib"
INDICES = CALIB_DIR / "calib_indices.json"
SEMILLA = 20261215
TRAMOS = ((0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0))
POR_TRAMO = 200
LOTE_CAL = 8
CALIBRADORES = ("entropia", "minmax")
ce.CSV_SALIDA = ce.RES / "P4_paso4a_engines.csv"


def mascara_tramo(snr, lo, hi, ultimo):
    return (snr >= lo) & ((snr <= hi) if ultimo else (snr < hi))


# ---------------------------------------------------------------------------
# conjunto de calibración (D82)
# ---------------------------------------------------------------------------
def conjunto_calibracion():
    x = np.load(ce.DATOS / "train_ruidosa.npy", mmap_mode="r")
    snr = np.load(ce.DATOS / "train_snr_db.npy").astype(np.float64)
    sha_snr = ce.sha256_fichero(ce.DATOS / "train_snr_db.npy")
    if INDICES.is_file():
        info = json.loads(INDICES.read_text())
        if info["semilla"] != SEMILLA or info["sha256_train_snr_db"] != sha_snr:
            raise RuntimeError("calib_indices.json no corresponde a esta semilla o a estos datos")
        orden = np.array(info["indices_en_orden"])
        print(f"    conjunto de calibración: reutilizado {INDICES.name} ({len(orden)} índices)")
    else:
        rng = np.random.default_rng(SEMILLA)
        sel, recuento = [], {}
        for k, (lo, hi) in enumerate(TRAMOS):
            cand = np.where(mascara_tramo(snr, lo, hi, k == len(TRAMOS) - 1))[0]
            elegidos = rng.choice(cand, POR_TRAMO, replace=False)
            sel.append(np.sort(elegidos))
            recuento[f"{lo:g}-{hi:g}"] = {"candidatos": int(len(cand)), "elegidos": POR_TRAMO}
        ordenados = np.sort(np.concatenate(sel))
        orden = rng.permutation(ordenados)
        info = {"version_script": VERSION, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "semilla": SEMILLA,
                "particion": "train", "tramos_snr_db": [list(t) for t in TRAMOS], "por_tramo": POR_TRAMO,
                "recuento": recuento, "lote_calibracion": LOTE_CAL,
                "sha256_train_snr_db": sha_snr,
                "sha256_train_ruidosa": ce.sha256_fichero(ce.DATOS / "train_ruidosa.npy"),
                "indices_en_orden": [int(i) for i in orden]}
        CALIB_DIR.mkdir(parents=True, exist_ok=True)
        ce.escribir_atomico(INDICES, (json.dumps(info, indent=1) + "\n").encode())
        print(f"    conjunto de calibración: creado {INDICES.name}: {recuento}")
    xc = np.ascontiguousarray(x[np.sort(orden)], dtype=np.float32)
    # volver al orden barajado (x[orden] con mmap exige índices ordenados para leer eficiente)
    pos = {int(i): j for j, i in enumerate(np.sort(orden))}
    xc = xc[[pos[int(i)] for i in orden]]
    s = snr[orden]
    rms = np.sqrt(np.mean(xc.astype(np.float64) ** 2, axis=(1, 2)))
    print(f"    {len(xc)} muestras de train; SNR {s.min():.2f}-{s.max():.2f} dB; RMS por valor real "
          f"{rms.min():.4f}-{rms.max():.4f} (normalizado si es 0,7071)")
    for k, (lo, hi) in enumerate(TRAMOS):
        n = int(mascara_tramo(s, lo, hi, k == len(TRAMOS) - 1).sum())
        print(f"      tramo {lo:4.0f}-{hi:<4.0f} dB: {n} muestras")
    if len(xc) % LOTE_CAL:
        raise RuntimeError("el número de muestras no es múltiplo del lote de calibración")
    return xc, ce.sha256_fichero(INDICES)


def subconjunto_val():
    """500 ejemplos de VALIDACIÓN, 100 por tramo de SNR (comprobación numérica tras construir)."""
    x = np.load(ce.DATOS / "val_ruidosa.npy", mmap_mode="r")
    snr = np.load(ce.DATOS / "val_snr_db.npy").astype(np.float64)
    idx = np.concatenate([np.where(mascara_tramo(snr, lo, hi, k == len(TRAMOS) - 1))[0][:100]
                          for k, (lo, hi) in enumerate(TRAMOS)])
    return np.ascontiguousarray(x[np.sort(idx)], dtype=np.float32)


# ---------------------------------------------------------------------------
# calibrador
# ---------------------------------------------------------------------------
def crear_calibrador(tipo, x_cal, ruta_cache):
    import tensorrt as trt
    import torch
    base = {"entropia": trt.IInt8EntropyCalibrator2, "minmax": trt.IInt8MinMaxCalibrator}[tipo]

    class Calibrador(base):
        def __init__(self):
            base.__init__(self)              # obligatorio en las clases trampolín de los bindings
            self.x = x_cal
            self.i = 0
            self.lotes = 0
            self.buf = None
            self.leida_cache = False
            self.escrita_cache = False

        def get_batch_size(self):
            return 1                         # batch explícito: el lote real es la forma del tensor

        def get_batch(self, names):
            if self.i >= len(self.x):
                return None
            self.buf = torch.from_numpy(self.x[self.i:self.i + LOTE_CAL]).cuda().contiguous()
            torch.cuda.synchronize()
            self.i += LOTE_CAL
            self.lotes += 1
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            if ruta_cache.is_file() and ruta_cache.stat().st_size > 0:
                self.leida_cache = True
                return ruta_cache.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            ce.escribir_atomico(ruta_cache, bytes(cache))
            self.escrita_cache = True

    return Calibrador()


def construir_int8(ruta_onnx, calib):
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
    pcal = builder.create_optimization_profile()
    pcal.set_shape(ce.ENTRADA, (LOTE_CAL,) + ce.FORMA, (LOTE_CAL,) + ce.FORMA, (LOTE_CAL,) + ce.FORMA)
    cfg.set_calibration_profile(pcal)
    cfg.set_flag(trt.BuilderFlag.INT8)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.int8_calibrator = calib
    datos = ce.TIMING_CACHE.read_bytes() if ce.TIMING_CACHE.is_file() else b""
    cache = cfg.create_timing_cache(datos)
    if not cfg.set_timing_cache(cache, ignore_mismatch=False):
        raise RuntimeError("set_timing_cache devolvió False")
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
    return bytes(plan), t_build, sorted(flags), cfg.builder_optimization_level, bytes(cfg.get_timing_cache().serialize())


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4 paso 4a: INT8 implícito (entropía y min-max).")
    ap.add_argument("--modelos", nargs="*")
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
    nombres = args.modelos or list(todos.keys())
    for n in nombres:
        if n not in todos:
            print(f"PARA: modelo desconocido {n}")
            return 2
    print(f"[{VERSION}] INT8 implícito | modelos={nombres} | calibradores={args.calibradores} | flags INT8+FP16, "
          f"TF32 off | lote de calibración {LOTE_CAL}")
    x_cal, sha_indices = conjunto_calibracion()
    x_val = subconjunto_val()
    man = ce.cargar_manifiesto()
    resumen = []
    for nombre in nombres:
        ruta_onnx, sha_ref = todos[nombre]
        sha_onnx = ce.sha256_fichero(ruta_onnx)
        if sha_onnx != sha_ref:
            print(f"PARA: SHA-256 de {ruta_onnx.name} distinto del manifiesto ONNX")
            return 2
        for cal in args.calibradores:
            clave = f"{nombre}_int8-{cal}"
            ruta_eng = ce.ENGINES / f"{clave}.engine"
            ruta_cache = CALIB_DIR / f"{nombre}_{cal}.cache"
            previo = man["engines"].get(clave)
            print(f"\n--- {clave}")
            if (not args.forzar and previo and ruta_eng.is_file() and ruta_cache.is_file()
                    and previo.get("engine", {}).get("sha256") == ce.sha256_fichero(ruta_eng)
                    and previo.get("calibracion", {}).get("cache_sha256") == ce.sha256_fichero(ruta_cache)):
                print("    ya construido (engine y caché coinciden con el manifiesto): se salta")
                resumen.append((clave, "SALTADO", previo.get("comprobacion", {})))
                continue
            calib = crear_calibrador(cal, x_cal, ruta_cache)
            t_ini = ce.esperar_temp()
            oc0 = ce.leer_oc()
            sha_tc_antes = ce.sha256_fichero(ce.TIMING_CACHE) if ce.TIMING_CACHE.is_file() else None
            try:
                plan, t_build, flags, nivel, datos_tc = construir_int8(ruta_onnx, calib)
            except Exception as e:  # noqa: BLE001
                print(f"    FALLO de construcción: {type(e).__name__}: {e}")
                ce.anadir_csv({"fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tipo": "engines", "etiqueta": clave,
                               "modelo": nombre, "precision": "int8", "estado": f"FALLO:{type(e).__name__}",
                               "version": VERSION})
                return 3
            oc1 = ce.leer_oc()
            t_fin = ce.temp_max_c()
            print(f"    construido en {t_build:.1f} s | {len(plan) / 2**20:.2f} MB | flags {flags} | "
                  f"calibración: {'caché reutilizada' if calib.leida_cache else f'{calib.lotes} lotes de {LOTE_CAL}'} | "
                  f"T {t_ini} -> {t_fin} °C | soctherm_oc {oc0} -> {oc1}")
            if oc1 != oc0:
                print("PARA: un contador de sobrecorriente ha subido durante la construcción o la calibración (D78).")
                print("      No se guardan ni el engine ni la timing cache. Avísame antes de repetir.")
                if calib.escrita_cache and not calib.leida_cache and ruta_cache.is_file():
                    ruta_cache.unlink()
                    print(f"      Se borra la caché de calibración recién escrita: {ruta_cache.name}")
                return 4
            if not calib.leida_cache and not calib.escrita_cache:
                print("PARA: TensorRT no calibró ni leyó caché (¿se ignoró el calibrador?).")
                return 3
            ce.escribir_atomico(ruta_eng, plan)
            ce.escribir_atomico(ce.TIMING_CACHE, datos_tc)
            comp = ce.comprobar_engine(ruta_eng, ruta_onnx, x_val)
            ce.imprimir_comprobacion(comp)
            print("      (comprobación en 500 ejemplos de VALIDACIÓN; el test no se toca, D84)")
            sha_eng = ce.sha256_bytes(plan)
            entrada = {
                "modelo": nombre, "precision": "int8", "metodo": "implicita", "calibrador": cal,
                "onnx": {"archivo": ruta_onnx.name, "sha256": sha_onnx},
                "engine": {"archivo": ruta_eng.name, "sha256": sha_eng, "mb": round(len(plan) / 2**20, 4)},
                "flags": flags, "tf32": "TF32" in flags, "nivel_optimizacion": nivel,
                "perfil_batch": ce.PERFIL_BATCH, "workspace_bytes": ce.WORKSPACE_BYTES,
                "profiling_verbosity": "DETAILED",
                "calibracion": {"clase": type(calib).__mro__[1].__name__, "cache": ruta_cache.name,
                                "cache_sha256": ce.sha256_fichero(ruta_cache),
                                "cache_reutilizada": calib.leida_cache, "lotes": calib.lotes, "lote": LOTE_CAL,
                                "n_muestras": int(len(x_cal)), "indices": INDICES.name,
                                "indices_sha256": sha_indices, "particion": "train"},
                "timing_cache": {"usada": True, "sha256_antes": sha_tc_antes,
                                 "sha256_despues": ce.sha256_fichero(ce.TIMING_CACHE)},
                "t_build_s": round(t_build, 2), "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "perfil": os.environ.get("TFG_PERFIL"), "temp_ini_c": t_ini, "temp_fin_c": t_fin,
                "soctherm_oc_antes": oc0, "soctherm_oc_despues": oc1,
                "comprobacion": dict(comp, particion="val"), "version_script": VERSION,
            }
            man["engines"][clave] = entrada
            ce.guardar_manifiesto(man)
            ce.anadir_csv({"fecha": entrada["fecha"], "tipo": "engines", "etiqueta": clave, "modelo": nombre,
                           "precision": f"int8-{cal}", "estado": "OK", "t_build_s": entrada["t_build_s"],
                           "engine_mb": entrada["engine"]["mb"], "sha_engine_16": sha_eng[:16],
                           "n_capas_engine": comp["n_capas_engine"], "dif_max_ort_b32": comp["dif_max_ort_b32"],
                           "dif_max_ort_b1": comp["dif_max_ort_b1"], "escala_salida": comp["escala_salida"],
                           "temp_ini_c": t_ini, "temp_fin_c": t_fin, "oc_antes": json.dumps(oc0),
                           "oc_despues": json.dumps(oc1), "version": VERSION})
            resumen.append((clave, "OK", comp))
    print("\n===== RESUMEN (dif. máx. frente a ONNX Runtime CPU en 500 ejemplos de VALIDACIÓN) =====")
    print(f"{'engine':40s} {'estado':8s} {'capas':>6s} {'dif ORT b32':>12s}")
    for clave, est, c in resumen:
        print(f"{clave:40s} {est:8s} {c.get('n_capas_engine', ''):>6} {c.get('dif_max_ort_b32', float('nan')):12.3e}")
    print(f"[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
