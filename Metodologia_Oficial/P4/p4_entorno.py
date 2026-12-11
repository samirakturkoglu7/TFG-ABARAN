#!/usr/bin/env python3
# VERSION: EXP-P4-paso1-v1
"""
EXP-P4 (Experimento 4: Cuantizacion de los modelos de denoising con TensorRT
y efecto de la precision numerica sobre la calidad) - Paso 1a.

Comprobacion del entorno y del punto de partida. SOLO LECTURA:
no construye engines, no mide coste, no modifica el sistema ni el repo
(salvo escribir P4/resultados/P4_paso1_entorno.json).

Comprueba:
  1. Versiones de Python, numpy, torch, onnx, onnxruntime, protobuf, tensorrt
     y herramientas opcionales (polygraphy, onnx_graphsurgeon, modelopt).
  2. torch: CUDA, cuDNN, valores por defecto de TF32, backends cuantizados (qnnpack).
  3. TensorRT: bindings, Builder, flags disponibles, calibradores INT8 y si la
     documentacion del binding marca IInt8Calibrator como obsoleto.
  4. Los .onnx frente a modelos/modelos_onnx.json (SHA-256), su opset, E/S,
     tipos de nodo, y que el parser ONNX de TensorRT los acepta (sin construir).
  5. Los datos frente a datos/hashes.txt (SHA-256) y forma/dtype de cada .npy.
Uso: python3 Metodologia_Oficial/P4/p4_entorno.py
"""
import hashlib
import json
import platform
import re
import shutil
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

VERSION = "EXP-P4-paso1-v1"
BASE = Path(__file__).resolve().parents[1]  # Metodologia_Oficial
MODELOS = BASE / "modelos"
DATOS = BASE / "datos"
RES = BASE / "P4" / "resultados"
SALIDA_JSON = RES / "P4_paso1_entorno.json"
NUMPY_ESPERADO = "1.26.4"
TRT_ESPERADO = "10.3"
TRTEXEC = Path("/usr/src/tensorrt/bin/trtexec")
N_ONNX_ESPERADO = 7

informe = {
    "version_script": VERSION,
    "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "base": str(BASE),
    "comprobaciones": [],
}
fallos_criticos = []


def reg(nombre, ok, detalle, critico=False):
    """Registra una comprobacion. critico=True -> FALLO si no se cumple; si no, AVISO."""
    estado = "OK" if ok else ("FALLO" if critico else "AVISO")
    print(f"[{estado}] {nombre}: {detalle}", flush=True)
    informe["comprobaciones"].append({"nombre": nombre, "estado": estado, "detalle": detalle})
    if not ok and critico:
        fallos_criticos.append(nombre)


def seccion(titulo):
    print("\n" + "=" * 70 + f"\n{titulo}\n" + "=" * 70, flush=True)


def sha256(ruta, bloque=1 << 22):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Versiones
# ---------------------------------------------------------------------------
def comprobar_versiones():
    seccion("1. Versiones de Python y paquetes")
    v = {"python": sys.version.split()[0], "ejecutable": sys.executable,
         "plataforma": platform.platform()}
    avisos_import = []
    for mod in ["numpy", "torch", "onnx", "onnxruntime", "google.protobuf",
                "tensorrt", "matplotlib", "polygraphy", "onnx_graphsurgeon", "modelopt"]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m = __import__(mod, fromlist=["__version__"])
                v[mod] = getattr(m, "__version__", "sin __version__")
                v[mod + "_ruta"] = getattr(m, "__file__", None)
            except Exception as e:  # noqa: BLE001
                v[mod] = f"NO IMPORTA ({type(e).__name__}: {e})"
            for x in w:
                avisos_import.append(f"{mod}: {x.category.__name__}: {x.message}")
    for k in ["python", "numpy", "torch", "onnx", "onnxruntime", "google.protobuf",
              "tensorrt", "matplotlib", "polygraphy", "onnx_graphsurgeon", "modelopt"]:
        print(f"  {k:18s} {v[k]}")
    informe["versiones"] = v
    informe["avisos_import"] = avisos_import
    for a in avisos_import:
        print(f"  aviso de importacion -> {a}")

    reg("numpy fijado", v["numpy"] == NUMPY_ESPERADO,
        f"{v['numpy']} (esperado {NUMPY_ESPERADO})", critico=True)
    reg("tensorrt version", str(v["tensorrt"]).startswith(TRT_ESPERADO),
        f"{v['tensorrt']} (esperado {TRT_ESPERADO}.x)", critico=True)
    for mod in ["torch", "onnx", "onnxruntime", "google.protobuf"]:
        reg(f"{mod} importa", not str(v[mod]).startswith("NO IMPORTA"), str(v[mod]), critico=True)
    for mod in ["polygraphy", "onnx_graphsurgeon", "modelopt"]:
        reg(f"{mod} (opcional)", not str(v[mod]).startswith("NO IMPORTA"),
            "instalado" if not str(v[mod]).startswith("NO IMPORTA") else "no instalado (no se instala en este paso)")
    reg("trtexec", TRTEXEC.is_file() and TRTEXEC.stat().st_mode & 0o111 != 0, str(TRTEXEC), critico=False)
    informe["polygraphy_cli"] = shutil.which("polygraphy")
    du = shutil.disk_usage(BASE)
    informe["disco_libre_gb"] = round(du.free / 1e9, 2)
    reg("disco libre", du.free > 5e9, f"{du.free / 1e9:.1f} GB libres en {BASE}")


# ---------------------------------------------------------------------------
# 2. torch
# ---------------------------------------------------------------------------
def comprobar_torch():
    seccion("2. torch: CUDA, cuDNN, TF32 y backends cuantizados")
    import torch
    t = {
        "cuda_disponible": torch.cuda.is_available(),
        "cuda_version_compilada": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_allow_tf32_defecto": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32_defecto": torch.backends.cuda.matmul.allow_tf32,
        "quantized_engines": list(torch.backends.quantized.supported_engines),
    }
    if t["cuda_disponible"]:
        p = torch.cuda.get_device_properties(0)
        t["gpu"] = p.name
        t["capacidad"] = f"{p.major}.{p.minor}"
        t["memoria_total_mb"] = round(p.total_memory / 2**20)
    for k, val in t.items():
        print(f"  {k:28s} {val}")
    informe["torch"] = t
    reg("torch CUDA", t["cuda_disponible"], f"GPU={t.get('gpu')} cc={t.get('capacidad')}", critico=True)
    reg("qnnpack disponible (Paso 9)", "qnnpack" in t["quantized_engines"],
        f"supported_engines={t['quantized_engines']}")


# ---------------------------------------------------------------------------
# 3. TensorRT
# ---------------------------------------------------------------------------
def comprobar_tensorrt():
    seccion("3. TensorRT: bindings, Builder, flags y calibradores INT8")
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    r = {"version": trt.__version__, "ruta": trt.__file__}
    for atr in ["platform_has_tf32", "platform_has_fast_fp16", "platform_has_fast_int8", "num_DLA_cores"]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                r[atr] = getattr(builder, atr)
            except Exception as e:  # noqa: BLE001
                r[atr] = f"no disponible ({type(e).__name__})"
            if w:
                r[atr + "_aviso"] = str(w[0].message)
    r["builder_flags"] = sorted(n for n in dir(trt.BuilderFlag) if n.isupper())
    r["memory_pool_types"] = sorted(n for n in dir(trt.MemoryPoolType) if n.isupper())
    calib = {}
    for nombre in ["IInt8Calibrator", "IInt8EntropyCalibrator2", "IInt8EntropyCalibrator",
                   "IInt8MinMaxCalibrator", "IInt8LegacyCalibrator"]:
        cls = getattr(trt, nombre, None)
        if cls is None:
            calib[nombre] = {"existe": False}
            continue
        doc = (cls.__doc__ or "").strip()
        calib[nombre] = {
            "existe": True,
            "doc_menciona_deprecated": "deprecat" in doc.lower(),
            "doc_inicio": " ".join(doc.split())[:300],
        }
    r["calibradores"] = calib
    # La API de cuantizacion explicita se apoya en capas Quantize/Dequantize
    r["red_tiene_add_quantize"] = hasattr(trt.INetworkDefinition, "add_quantize")
    r["red_tiene_add_dequantize"] = hasattr(trt.INetworkDefinition, "add_dequantize")

    for k in ["version", "platform_has_tf32", "platform_has_fast_fp16", "platform_has_fast_int8", "num_DLA_cores"]:
        print(f"  {k:24s} {r[k]}")
    print(f"  builder_flags            {r['builder_flags']}")
    print(f"  memory_pool_types        {r['memory_pool_types']}")
    for n, c in calib.items():
        print(f"  {n:24s} {c}")
    print(f"  add_quantize/dequantize  {r['red_tiene_add_quantize']}/{r['red_tiene_add_dequantize']}")
    informe["tensorrt"] = r
    for f in ["FP16", "INT8", "TF32"]:
        reg(f"BuilderFlag.{f}", f in r["builder_flags"], "presente" if f in r["builder_flags"] else "ausente", critico=True)
    reg("pool WORKSPACE", "WORKSPACE" in r["memory_pool_types"], str(r["memory_pool_types"]), critico=True)
    del builder


# ---------------------------------------------------------------------------
# 4. ONNX frente al manifiesto de P3
# ---------------------------------------------------------------------------
CLAVES_NOMBRE = ("onnx", "fichero_onnx", "fichero", "archivo", "ruta", "path", "nombre", "name", "modelo")


def pares_manifiesto(obj, clave_padre=None):
    """Busca recursivamente diccionarios con 'sha256' y su nombre de fichero."""
    out = []
    if isinstance(obj, dict):
        if isinstance(obj.get("sha256"), str):
            nombre = None
            for k in CLAVES_NOMBRE:
                if isinstance(obj.get(k), str):
                    nombre = obj[k]
                    break
            out.append((nombre if nombre is not None else clave_padre, obj["sha256"]))
        for k, val in obj.items():
            if k != "sha256":
                out += pares_manifiesto(val, k if isinstance(k, str) else clave_padre)
    elif isinstance(obj, list):
        for val in obj:
            out += pares_manifiesto(val, clave_padre)
    return out


def resolver_onnx(nombre):
    if not nombre:
        return None
    p = Path(nombre)
    cands = [p] if p.is_absolute() else []
    cands += [BASE / nombre, MODELOS / nombre, MODELOS / p.name]
    if not nombre.endswith(".onnx"):
        cands.append(MODELOS / (p.name + ".onnx"))
    for c in cands:
        if c.is_file():
            return c
    return None


def describir_onnx(ruta):
    import onnx
    m = onnx.load(str(ruta), load_external_data=False)
    onnx.checker.check_model(m)

    def forma(vi):
        return [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]
    return {
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
        "entradas": {i.name: forma(i) for i in m.graph.input},
        "salidas": {o.name: forma(o) for o in m.graph.output},
        "nodos": dict(Counter(n.op_type for n in m.graph.node)),
        "n_inicializadores": len(m.graph.initializer),
    }


def parsear_trt(ruta):
    """Solo parsea el ONNX con TensorRT (no construye engine)."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    red = builder.create_network(0)  # en TRT 10 la red es siempre de batch explicito
    parser = trt.OnnxParser(red, logger)
    ok = parser.parse_from_file(str(ruta))
    errores = [str(parser.get_error(i)) for i in range(parser.num_errors)]
    tipos = Counter(str(red.get_layer(i).type).replace("LayerType.", "") for i in range(red.num_layers))
    res = {"parse_ok": bool(ok), "errores": errores, "n_capas_red": red.num_layers, "tipos_capa": dict(tipos)}
    del parser, red, builder
    return res


def comprobar_onnx():
    seccion("4. ONNX frente a modelos/modelos_onnx.json (P3)")
    manif = MODELOS / "modelos_onnx.json"
    if not manif.is_file():
        reg("modelos_onnx.json", False, f"no existe {manif}", critico=True)
        return
    with open(manif) as f:
        j = json.load(f)
    pares = pares_manifiesto(j)
    informe["onnx_manifiesto_claves_raiz"] = list(j.keys()) if isinstance(j, dict) else f"lista de {len(j)}"
    reg("entradas con sha256 en el manifiesto", len(pares) == N_ONNX_ESPERADO,
        f"{len(pares)} (esperadas {N_ONNX_ESPERADO})", critico=True)
    resultados = {}
    vistos = set()
    for nombre, sha_ref in pares:
        ruta = resolver_onnx(nombre)
        clave = nombre or "?"
        if ruta is None:
            es_teacher = "unet64" in str(nombre)
            reg(f"onnx {clave}", False,
                "NO ENCONTRADO" + (" (teacher: regenerar con P3/exportar_onnx.py, A1)" if es_teacher else ""),
                critico=True)
            resultados[clave] = {"encontrado": False}
            continue
        vistos.add(ruta.resolve())
        t0 = time.time()
        sha = sha256(ruta)
        d = {"ruta": str(ruta.relative_to(BASE)) if BASE in ruta.parents else str(ruta),
             "tam_mb": round(ruta.stat().st_size / 2**20, 3), "sha256": sha, "sha256_ref": sha_ref,
             "sha_coincide": sha == sha_ref}
        reg(f"sha256 {ruta.name}", d["sha_coincide"],
            f"{d['tam_mb']} MB, {'coincide' if d['sha_coincide'] else 'DIFIERE: ' + sha[:16] + ' vs ' + sha_ref[:16]}",
            critico=True)
        try:
            d["onnx"] = describir_onnx(ruta)
            print(f"    opset={d['onnx']['opset']} E={d['onnx']['entradas']} S={d['onnx']['salidas']}")
            print(f"    nodos ONNX: {d['onnx']['nodos']}")
        except Exception as e:  # noqa: BLE001
            reg(f"onnx.checker {ruta.name}", False, f"{type(e).__name__}: {e}", critico=True)
        try:
            d["trt_parse"] = parsear_trt(ruta)
            p = d["trt_parse"]
            reg(f"parser TensorRT {ruta.name}", p["parse_ok"] and not p["errores"],
                f"{p['n_capas_red']} capas; errores={p['errores'] or 'ninguno'}", critico=True)
            print(f"    capas TensorRT (antes de fusionar): {p['tipos_capa']}")
        except Exception as e:  # noqa: BLE001
            reg(f"parser TensorRT {ruta.name}", False, f"{type(e).__name__}: {e}", critico=True)
        d["segundos"] = round(time.time() - t0, 1)
        resultados[ruta.name] = d
    sobrantes = [p.name for p in sorted(MODELOS.glob("*.onnx")) if p.resolve() not in vistos]
    reg("onnx en modelos/ fuera del manifiesto", not sobrantes, str(sobrantes or "ninguno"))
    informe["onnx"] = resultados


# ---------------------------------------------------------------------------
# 5. Datos frente a datos/hashes.txt
# ---------------------------------------------------------------------------
def comprobar_datos():
    seccion("5. Datos frente a datos/hashes.txt")
    import numpy as np
    ht = DATOS / "hashes.txt"
    if not ht.is_file():
        reg("hashes.txt", False, f"no existe {ht}", critico=True)
        return
    res = {}
    comprobados = set()
    for linea in ht.read_text().splitlines():
        m = re.search(r"\b([0-9a-fA-F]{64})\b", linea)
        if not m:
            continue
        sha_ref = m.group(1).lower()
        nombre = (linea[:m.start()] + linea[m.end():]).strip().lstrip("*").strip(" :,;=\t")
        if not nombre:
            continue
        p = Path(nombre)
        ruta = next((c for c in [BASE / nombre, DATOS / nombre, DATOS / p.name] if c.is_file()), None)
        if ruta is None:
            reg(f"dato {nombre}", False, "NO ENCONTRADO", critico=True)
            res[nombre] = {"encontrado": False}
            continue
        comprobados.add(ruta.resolve())
        sha = sha256(ruta)
        d = {"sha_coincide": sha == sha_ref, "tam_mb": round(ruta.stat().st_size / 2**20, 2)}
        if ruta.suffix == ".npy":
            a = np.load(ruta, mmap_mode="r")
            d["forma"] = list(a.shape)
            d["dtype"] = str(a.dtype)
        reg(f"sha256 {ruta.name}", d["sha_coincide"],
            f"{d['tam_mb']} MB forma={d.get('forma')} dtype={d.get('dtype')}", critico=True)
        res[ruta.name] = d
    sin_hash = [p.name for p in sorted(DATOS.rglob("*.npy")) if p.resolve() not in comprobados]
    reg(".npy sin hash registrado", not sin_hash, str(sin_hash or "ninguno"))
    reg("train_snr_db.npy presente (estratificacion, A1)",
        any(p.name == "train_snr_db.npy" for p in DATOS.rglob("*.npy")), "necesario para el Paso 4")
    informe["datos"] = res


def main():
    print(f"EXP-P4 Paso 1a - {VERSION} - {informe['fecha']}\nBASE={BASE}", flush=True)
    for f in (comprobar_versiones, comprobar_torch, comprobar_tensorrt, comprobar_onnx, comprobar_datos):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            reg(f.__name__, False, f"excepcion {type(e).__name__}: {e}", critico=True)
            traceback.print_exc()
    seccion("RESUMEN")
    n = Counter(c["estado"] for c in informe["comprobaciones"])
    print(f"  OK={n.get('OK', 0)}  AVISO={n.get('AVISO', 0)}  FALLO={n.get('FALLO', 0)}")
    print(f"  fallos criticos: {fallos_criticos or 'ninguno'}")
    informe["resumen"] = dict(n)
    informe["fallos_criticos"] = fallos_criticos
    RES.mkdir(parents=True, exist_ok=True)
    with open(SALIDA_JSON, "w") as f:
        json.dump(informe, f, indent=2, ensure_ascii=False, default=str)
    print(f"  JSON: {SALIDA_JSON}")
    sys.exit(1 if fallos_criticos else 0)


if __name__ == "__main__":
    main()
