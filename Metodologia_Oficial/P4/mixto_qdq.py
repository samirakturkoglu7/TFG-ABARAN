#!/usr/bin/env python3
# VERSION: EXP-P4-mixto-v1
"""
EXP-P4 - Paso 4b (PARADA 2, opción B; D96): cuantización INT8 explícita MIXTA.

Regla D96 (fijada ANTES de ejecutar este script; bitácora v9):
  1. Umbrales de activación: se comparan dos fuentes, ambas de entropía y ambas calculadas sobre train:
       propio : engines/calib/<run>_qdq_umbrales.json (cuantizar_explicito.py, D94)
       trt    : caché del calibrador de entropía de TensorRT, engines/calib/<run>_entropia.cache (Paso 4a)
     Se usa la fuente con menor L_ORT en VALIDACIÓN completa con todas las convoluciones cuantizadas
     (la de 'propio' se toma de P4_diag_completo.csv; la de 'trt' se calcula aquí = diagnóstico C del teacher).
  2. Orden de sensibilidad: P4_diag_sensibilidad.csv (una convolución cada vez, umbrales propios, 1000 val),
     de mayor a menor L.
  3. Voraz: se dejan sin Q/DQ (FP16 en TensorRT) las k convoluciones más sensibles, k = 1, 2, ..., y se para en
     el primer k con L_ORT en VALIDACIÓN completa (5000) <= 0,25 dB (mitad del umbral de R2).
  Pesos: por canal, max|w|/127, como D94. Simulación: ONNX Runtime CPU sin optimizaciones (diagnostico_qdq.py).

Subórdenes:
  simular   (CPU, sin lanzador; reanudable)  -> P4/resultados/P4_mixto_fuentes.csv, P4_mixto_pasos.csv,
                                                engines/calib/<run>_mixto.json
  construir (lanzador MAXN)                  -> engines/<run>_qdq-mixto.engine, manifest.json (metodo = mixta),
                                                P4/resultados/P4_mixto_engines.csv; añade "mixta" a
                                                seleccion_calibrador.json (fijada por D96, no por R1)
El test no se usa.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DIR_P4 = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR_P4))
import construir_engines as ce  # noqa: E402
import diagnostico_qdq as dq  # noqa: E402

VERSION = "EXP-P4-mixto-v1"
MODELOS = ("unet16_resp_a0.3_s1", "unet4_no_s3", "unet64_no_s2")
OBJETIVO_DB = 0.25
CALIB = ce.ENGINES / "calib"
DIR_QDQ = ce.ENGINES / "qdq"
CSV_FUENTES = ce.RES / "P4_mixto_fuentes.csv"
CSV_PASOS = ce.RES / "P4_mixto_pasos.csv"
SELECCION = CALIB / "seleccion_calibrador.json"


def leer_cache_trt(ruta):
    import struct
    lineas = ruta.read_text(errors="replace").splitlines()
    rangos = {}
    for l in lineas[1:]:
        if ":" not in l:
            continue
        nombre, h = l.rsplit(":", 1)
        try:
            rangos[nombre.strip()] = struct.unpack("!f", bytes.fromhex(h.strip()))[0] * 127.0
        except (ValueError, struct.error):
            pass
    return (lineas[0] if lineas else ""), rangos


def tablas_umbrales(run, m):
    """Devuelve {tensor: {'propio': T, 'trt': T}} para las entradas de todas las convoluciones, y nº de tensores sin caché."""
    propio = json.loads((CALIB / f"{run}_qdq_umbrales.json").read_text())["umbrales"]
    cab, trt = leer_cache_trt(CALIB / f"{run}_entropia.cache")
    if "Entropy" not in cab:
        raise RuntimeError(f"cabecera inesperada en la caché de {run}: {cab}")
    tabla, faltan = {}, []
    for n in m.graph.node:
        if n.op_type in ("Conv", "ConvTranspose"):
            t = n.input[0]
            tabla[t] = {"propio": propio[t]["entropia"], "trt": trt.get(t, propio[t]["entropia"])}
            if t not in trt:
                faltan.append(t)
    return tabla, faltan


def nombrar(mb):
    """Da nombre determinista a los nodos Q/DQ sin nombre (el parser de TensorRT y los informes lo agradecen)."""
    import onnx
    mq = onnx.load_from_string(mb)
    for i, n in enumerate(mq.graph.node):
        if not n.name:
            n.name = f"mixto_{n.op_type}_{i}"
    onnx.checker.check_model(mq)
    return mq


def leer_csv(ruta):
    if not ruta.is_file():
        return []
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def l_propio(run):
    for r in leer_csv(ce.RES / "P4_diag_completo.csv"):
        if r["run"] == run and r["calibrador"] == "entropia":
            return float(r["L_ort_val_db"])
    raise RuntimeError(f"falta {run} entropía en P4_diag_completo.csv")


def ranking(run, n_conv):
    filas = [r for r in leer_csv(ce.RES / "P4_diag_sensibilidad.csv")
             if r["run"] == run and r["config"].startswith("solo_/")]
    if len(filas) != n_conv:
        raise RuntimeError(f"{run}: se esperaban {n_conv} filas de sensibilidad por capa, hay {len(filas)}")
    filas.sort(key=lambda r: -float(r["L_db"]))  # orden estable: empate -> orden del CSV (orden del grafo)
    return [(r["config"][len("solo_"):], float(r["L_db"])) for r in filas]


def simular(args):
    import onnx
    print(f"[{VERSION}] simular | regla D96 | objetivo L_val <= {OBJETIVO_DB} dB | ONNX Runtime CPU, ORT_DISABLE_ALL")
    x, y, s = dq.datos_val()
    print(f"    validación completa: {len(x)} ejemplos")
    for run in args.modelos:
        ruta_json = CALIB / f"{run}_mixto.json"
        if ruta_json.is_file() and not args.forzar:
            print(f"\n=== {run}: ya hecho ({ruta_json.name}); se salta")
            continue
        ruta_onnx = ce.MO / "modelos" / f"{run}.onnx"
        m = onnx.load(str(ruta_onnx))
        tabla, faltan = tablas_umbrales(run, m)
        t0 = time.monotonic()
        ref = dq.inferir(dq.sesion(m.SerializeToString()), x)
        print(f"\n=== {run}: referencia ORT FP32 ({time.monotonic() - t0:.0f} s) | tensores sin caché TRT: {len(faltan)} {faltan}")
        dif = sorted(((t, v["propio"], v["trt"]) for t, v in tabla.items()), key=lambda z: -abs(np.log(z[2] / z[1])))
        for t, p, r in dif[:5]:
            print(f"    umbral {t[:46]:46s} propio {p:9.3f} | TensorRT {r:9.3f} | cociente {r / p:6.2f}")
        n_conv = sum(n.op_type in ("Conv", "ConvTranspose") for n in m.graph.node)
        todas = set(range(n_conv))
        # 1. fuente de umbrales
        L = {"propio": l_propio(run)}
        t0 = time.monotonic()
        mb, nombres = dq.qdq_parcial(m, tabla, "trt", todas, todas)
        Lt = dq.perdidas(ref, dq.inferir(dq.sesion(mb), x), y, x, s)
        L["trt"] = Lt["todos"]
        fuente = min(L, key=L.get)
        dq.anadir(CSV_FUENTES, {"run": run, "L_ort_val_propio_db": f"{L['propio']:+.4f}",
                                "L_ort_val_trt_db": f"{L['trt']:+.4f}",
                                **{f"L_trt_{g}": f"{v:+.4f}" for g, v in Lt.items() if g != "todos"},
                                "tensores_sin_cache": len(faltan), "fuente_elegida": fuente, "n": len(x), "version": VERSION})
        print(f"  fuente de umbrales: propio {L['propio']:+.4f} dB | TensorRT {L['trt']:+.4f} dB "
              f"({time.monotonic() - t0:.0f} s) -> {fuente}", flush=True)
        # 2-3. voraz
        orden = ranking(run, n_conv)
        idx = {n: k for k, n in enumerate(nombres)}
        pasos, k, L_k, excl = [], 0, L[fuente], []
        dq.anadir(CSV_PASOS, {"run": run, "fuente": fuente, "k": 0, "excluida": "", "L_capa_sola_db": "",
                              "L_ort_val_db": f"{L_k:+.4f}", "n": len(x), "version": VERSION})
        print(f"  k= 0 (todas en INT8)                                L {L_k:+.4f} dB")
        while L_k > OBJETIVO_DB and k < n_conv:
            nodo, l_sola = orden[k]
            excl.append(nodo)
            k += 1
            cuant = todas - {idx[n] for n in excl}
            t0 = time.monotonic()
            mb, _ = dq.qdq_parcial(m, tabla, fuente, cuant, cuant)
            Lg = dq.perdidas(ref, dq.inferir(dq.sesion(mb), x), y, x, s)
            L_k = Lg["todos"]
            dq.anadir(CSV_PASOS, {"run": run, "fuente": fuente, "k": k, "excluida": nodo, "L_capa_sola_db": f"{l_sola:+.4f}",
                                  "L_ort_val_db": f"{L_k:+.4f}", "n": len(x), "version": VERSION})
            print(f"  k={k:2d} + {nodo:42s} L {L_k:+.4f} dB | 16-20 {Lg['16-20']:+.4f} ({time.monotonic() - t0:.0f} s)", flush=True)
        cuant = sorted(todas - {idx[n] for n in excl})
        mb, _ = dq.qdq_parcial(m, tabla, fuente, set(cuant), set(cuant))
        mq = nombrar(mb)
        ruta_qdq = DIR_QDQ / f"{run}_qdq-mixto.onnx"
        ruta_qdq.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(mq, str(ruta_qdq))
        ce.escribir_atomico(ruta_json, (json.dumps({
            "version_script": VERSION, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "run": run,
            "regla": "D96", "objetivo_db": OBJETIVO_DB, "fuente_umbrales": fuente,
            "L_ort_val_todas_db": L, "k_excluidas": len(excl), "excluidas_fp16": excl,
            "n_convs_int8": len(cuant), "L_ort_val_final_db": L_k,
            "onnx_sha256": ce.sha256_fichero(ruta_onnx), "onnx_qdq_sha256": ce.sha256_fichero(ruta_qdq),
            "umbrales_usados": {t: v[fuente] for t, v in tabla.items()},
            "pesos": "por canal de salida, max|w|/127 (Conv eje 0, ConvTranspose eje 1)"}, indent=1) + "\n").encode())
        print(f"  RESULTADO {run}: {len(excl)} convoluciones en FP16, {len(cuant)} en INT8 | L_ORT val {L_k:+.4f} dB")
    print(f"\n[{VERSION}] simular OK")
    return 0


def construir(args):
    import onnx
    import torch
    import cuantizar_explicito as cx
    import cuantizar_implicito as ci
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    torch.zeros(1, device="cuda")
    ce.exigir_maxn()
    ce.CSV_SALIDA = ce.RES / "P4_mixto_engines.csv"
    todos = ce.modelos_p3()
    x_val = ci.subconjunto_val()
    man = ce.cargar_manifiesto()
    print(f"[{VERSION}] construir | flags INT8+FP16, TF32 off | modelos={args.modelos}")
    for run in args.modelos:
        cfg = json.loads((CALIB / f"{run}_mixto.json").read_text())
        ruta_onnx, sha_ref = todos[run]
        if ce.sha256_fichero(ruta_onnx) != sha_ref or cfg["onnx_sha256"] != sha_ref:
            print(f"PARA: SHA-256 del ONNX de {run} no coincide")
            return 2
        m = onnx.load(str(ruta_onnx))
        tabla = {t: {"x": v} for t, v in cfg["umbrales_usados"].items()}
        convs = [n.name for n in m.graph.node if n.op_type in ("Conv", "ConvTranspose")]
        cuant = {k for k, n in enumerate(convs) if n not in set(cfg["excluidas_fp16"])}
        mb, _ = dq.qdq_parcial(m, tabla, "x", cuant, cuant)
        ruta_qdq = DIR_QDQ / f"{run}_qdq-mixto.onnx"
        ruta_qdq.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(nombrar(mb), str(ruta_qdq))
        if ce.sha256_fichero(ruta_qdq) != cfg["onnx_qdq_sha256"]:
            print(f"PARA: el ONNX mixto regenerado de {run} no coincide con el de la simulación")
            return 2
        clave = f"{run}_qdq-mixto"
        ruta_eng = ce.ENGINES / f"{clave}.engine"
        print(f"\n--- {clave}: {len(cuant)} convoluciones INT8, {len(cfg['excluidas_fp16'])} FP16 {cfg['excluidas_fp16']}")
        previo = man["engines"].get(clave)
        if (not args.forzar and previo and ruta_eng.is_file()
                and previo["engine"]["sha256"] == ce.sha256_fichero(ruta_eng)
                and previo["onnx_qdq"]["sha256"] == cfg["onnx_qdq_sha256"]):
            print("    ya construido: se salta")
            continue
        t_ini = ce.esperar_temp()
        oc0 = ce.leer_oc()
        sha_tc_antes = ce.sha256_fichero(ce.TIMING_CACHE) if ce.TIMING_CACHE.is_file() else None
        plan, t_build, flags, nivel, datos_tc = cx.construir_qdq(ruta_qdq)
        oc1 = ce.leer_oc()
        t_fin = ce.temp_max_c()
        print(f"    construido en {t_build:.1f} s | {len(plan) / 2**20:.2f} MB | flags {flags} | T {t_ini} -> {t_fin} °C | "
              f"soctherm_oc {oc0} -> {oc1}")
        if oc1 != oc0:
            print("PARA: un contador de sobrecorriente ha subido durante la construcción (D78). No se guarda nada.")
            return 4
        ce.escribir_atomico(ruta_eng, plan)
        ce.escribir_atomico(ce.TIMING_CACHE, datos_tc)
        comp = ce.comprobar_engine(ruta_eng, ruta_qdq, x_val)
        ce.imprimir_comprobacion(comp)
        sha_eng = ce.sha256_bytes(plan)
        man["engines"][clave] = {
            "modelo": run, "precision": "int8", "metodo": "mixta",
            "calibrador": "entropia" if cfg["fuente_umbrales"] == "propio" else "entropia-trt",
            "onnx": {"archivo": ruta_onnx.name, "sha256": sha_ref},
            "onnx_qdq": {"archivo": f"qdq/{ruta_qdq.name}", "sha256": cfg["onnx_qdq_sha256"], "n_convs_qdq": len(cuant)},
            "mixto": {"regla": "D96", "excluidas_fp16": cfg["excluidas_fp16"], "fuente_umbrales": cfg["fuente_umbrales"],
                      "config": f"{run}_mixto.json", "config_sha256": ce.sha256_fichero(CALIB / f"{run}_mixto.json"),
                      "L_ort_val_db": cfg["L_ort_val_final_db"]},
            "engine": {"archivo": ruta_eng.name, "sha256": sha_eng, "mb": round(len(plan) / 2**20, 4)},
            "flags": flags, "tf32": "TF32" in flags, "nivel_optimizacion": nivel,
            "perfil_batch": ce.PERFIL_BATCH, "workspace_bytes": ce.WORKSPACE_BYTES, "profiling_verbosity": "DETAILED",
            "timing_cache": {"usada": True, "sha256_antes": sha_tc_antes, "sha256_despues": ce.sha256_fichero(ce.TIMING_CACHE)},
            "t_build_s": round(t_build, 2), "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "perfil": os.environ.get("TFG_PERFIL"), "temp_ini_c": t_ini, "temp_fin_c": t_fin,
            "soctherm_oc_antes": oc0, "soctherm_oc_despues": oc1,
            "comprobacion": dict(comp, particion="val", referencia="onnxruntime_qdq"), "version_script": VERSION}
        ce.guardar_manifiesto(man)
        ce.anadir_csv({"fecha": man["engines"][clave]["fecha"], "tipo": "engines", "etiqueta": clave, "modelo": run,
                       "precision": "qdq-mixto", "estado": "OK", "t_build_s": round(t_build, 2),
                       "engine_mb": round(len(plan) / 2**20, 4), "sha_engine_16": sha_eng[:16],
                       "n_capas_engine": comp["n_capas_engine"], "dif_max_ort_b32": comp["dif_max_ort_b32"],
                       "dif_max_ort_b1": comp["dif_max_ort_b1"], "escala_salida": comp["escala_salida"],
                       "temp_ini_c": t_ini, "temp_fin_c": t_fin, "oc_antes": json.dumps(oc0),
                       "oc_despues": json.dumps(oc1), "version": VERSION})
    sel = json.loads(SELECCION.read_text()) if SELECCION.is_file() else {}
    if "mixta" not in sel:
        sel["mixta"] = {"elegido": "D96", "criterio_aplicado": "fijado por la regla D96 (no por R1)",
                        "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "version_script": VERSION}
        ce.escribir_atomico(SELECCION, (json.dumps(sel, indent=1) + "\n").encode())
    print(f"\n[{VERSION}] construir OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4: INT8 explícito mixto (D96).")
    ap.add_argument("orden", choices=("simular", "construir"))
    ap.add_argument("--modelos", nargs="*", default=list(MODELOS))
    ap.add_argument("--forzar", action="store_true")
    args = ap.parse_args(argv)
    return simular(args) if args.orden == "simular" else construir(args)


if __name__ == "__main__":
    sys.exit(main())
