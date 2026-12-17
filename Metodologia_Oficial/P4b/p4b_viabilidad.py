#!/usr/bin/env python3
# VERSION: EXP-P4b-etapaA-v1
"""
EXP-P4b - Etapa A (viabilidad, D106-D109): ¿acelera TensorRT la dispersión 2:4 en estos modelos?

La velocidad de un kernel disperso no depende del VALOR de los pesos, solo de que cumplan el patrón 2:4. Por eso
esta etapa poda por magnitud SIN reajustar y mide: qué capas son elegibles, en cuáles elige TensorRT el kernel
disperso y si el engine es más rápido. El fine-tuning (Etapa B) solo se hace si la regla D109 da GO.

Modelos (D107): unet64_no_s2 (teacher), unet16_resp_a0.3_s1 (mejor student con KD, P3), unet4_no_s3 (control).
Poda (D107): Conv1d con canales de entrada múltiplos de 4 (18 de 23 capas); en cada salida k y cada posición del
kernel, de cada grupo de 4 canales de entrada consecutivos se dejan los 2 de mayor |w|. No se podan la primera
convolución (2 canales) ni las ConvTranspose (TensorRT solo aplica la dispersión a Convolution y MatrixMultiply).
La BatchNorm se pliega al exportar multiplicando por un factor por canal de salida: los ceros se conservan.

Subcomandos:
  podar   : (sin lanzador) máscara, comprobación del patrón en PyTorch y en el ONNX (propia + polygraphy),
            ONNX frente a PyTorch en CPU, calidad "en bruto" en val y test frente al modelo denso.
  engines : (lanzador MAXN) por modelo: fp16 y int8, cada uno sin flag de dispersión (2 construcciones: control del
            azar del builder) y con SPARSE_WEIGHTS (1). Sin timing cache (D108). INT8 implícito con entropía y el
            mismo conjunto de calibración de P4 (D82), con caché propia. Log de dispersión de TensorRT y tácticas
            del inspector en P4b/resultados/capas_dispersas_<engine>.txt. Sección "p4b" de engines/manifest.json.
  sonda   : (lanzador MAXN) medir_inferencia batch 1 y 32 de cada engine, en stream propio (D87), con uso de CPU/GPU
            y sobrecorriente; P4b/resultados/sonda_coste.csv (NO mediciones.csv). Aplica la regla D109.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR_P4B = Path(__file__).resolve().parent
MO = DIR_P4B.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(MO / "P4"))
sys.path.insert(0, str(MO / "medicion"))
import calidad  # noqa: E402  (P3, sin modificar)
import modelos  # noqa: E402  (P3, sin modificar)
import exportar_onnx  # noqa: E402  (P3, sin modificar)
import construir_engines as ce  # noqa: E402
import cuantizar_implicito as ci  # noqa: E402
import evaluar_engines as ev  # noqa: E402
import informe_capas as ic  # noqa: E402
import medir  # noqa: E402

VERSION = "EXP-P4b-etapaA-v1"
RUNS = ("unet64_no_s2", "unet16_resp_a0.3_s1", "unet4_no_s3")
RES = DIR_P4B / "resultados"
DIRE = ce.ENGINES / "p4b"
JSON_PODA = RES / "P4b_poda.json"
CSV_BRUTO = RES / "P4b_calidad_bruto.csv"
CSV_ENG = RES / "P4b_engines.csv"
CSV_SONDA = RES / "sonda_coste.csv"
JSON_DEC = RES / "P4b_decision.json"
VARIANTES = [("fp16", False, 1), ("fp16", False, 2), ("fp16", True, 1),
             ("int8", False, 1), ("int8", False, 2), ("int8", True, 1)]
UMBRAL_GO = 0.10            # D109: mejora mínima (10 %)


def ahora():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def reemplazar(ruta, filas, claves):
    nuevas = {tuple(str(f[k]) for k in claves) for f in filas}
    previas = []
    if ruta.is_file():
        with open(ruta, newline="") as f:
            previas = [r for r in csv.DictReader(f) if tuple(r[k] for k in claves) not in nuevas]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(previas + filas)
    tmp.replace(ruta)


def exigir_maxn():
    perfil = os.environ.get("TFG_PERFIL", "")
    if perfil.split("|")[0] != "MAXN":
        print(f"PARA: TFG_PERFIL='{perfil}'. Este subcomando se ejecuta con el lanzador en MAXN.")
        sys.exit(2)


# ---------------------------------------------------------------------------
# poda 2:4
# ---------------------------------------------------------------------------
def capas_elegibles(m):
    return [(n, c) for n, c in m.named_modules()
            if isinstance(c, torch.nn.Conv1d) and c.groups == 1 and c.in_channels % 4 == 0]


def mascara_24(w):
    """w: (K, C, k). Devuelve una máscara 0/1 que deja los 2 de mayor |w| en cada grupo de 4 canales de entrada."""
    K, C, k = w.shape
    g = w.detach().abs().reshape(K, C // 4, 4, k)
    idx = g.topk(2, dim=2).indices
    m = torch.zeros_like(g)
    m.scatter_(2, idx, 1.0)
    return m.reshape(K, C, k)


def grupos_malos(w):
    """Número de grupos de 4 (eje de canales de entrada) con más de 2 valores no nulos, y total de grupos."""
    w = np.asarray(w)
    K, C = w.shape[0], w.shape[1]
    g = w.reshape(K, C // 4, 4, -1)
    nz = np.count_nonzero(g, axis=2)
    return int((nz > 2).sum()), int(nz.size)


def cargar(run, podar):
    ancho = ev.parse_run(run)[0]
    m = modelos.crear_modelo(f"unet{ancho}")
    m.load_state_dict(torch.load(MO / "modelos" / f"{run}.pth", map_location="cpu", weights_only=True))
    m.eval()
    info = []
    if podar:
        with torch.no_grad():
            for n, c in capas_elegibles(m):
                c.weight.mul_(mascara_24(c.weight))
                malos, tot = grupos_malos(c.weight.numpy())
                info.append({"capa": n, "C": c.in_channels, "K": c.out_channels, "k": c.kernel_size[0],
                             "grupos": tot, "grupos_mal": malos,
                             "ceros_pct": round(100 * float((c.weight == 0).float().mean()), 2)})
    return m, info


@torch.no_grad()
def salida_gpu(m, x):
    torch.backends.cudnn.allow_tf32 = True            # ajustes de P3/evaluar.py
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    m = m.cuda()
    out = [m(torch.from_numpy(x[i:i + 500]).cuda()).float().cpu().numpy() for i in range(0, len(x), 500)]
    m.cpu()
    torch.cuda.empty_cache()
    return np.concatenate(out)


def verificar_onnx(ruta):
    import onnx
    from onnx import numpy_helper
    mo = onnx.load(str(ruta))
    ini = {i.name: numpy_helper.to_array(i) for i in mo.graph.initializer}
    filas = []
    for nodo in mo.graph.node:
        if nodo.op_type != "Conv":
            continue
        w = ini.get(nodo.input[1])
        if w is None or w.shape[1] % 4:
            filas.append({"nodo": nodo.name, "forma": list(w.shape) if w is not None else None, "elegible": False})
            continue
        malos, tot = grupos_malos(w)
        filas.append({"nodo": nodo.name, "forma": list(w.shape), "elegible": True, "grupos": tot, "grupos_mal": malos,
                      "ceros_pct": round(100 * float((w == 0).mean()), 2)})
    return filas


def polygraphy_sparsity(ruta):
    exe = shutil.which("polygraphy") or str(Path.home() / ".local" / "bin" / "polygraphy")
    try:
        r = subprocess.run([exe, "inspect", "sparsity", str(ruta)], capture_output=True, text=True, timeout=300)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"no disponible: {type(e).__name__}: {e}"


def cmd_podar():
    import onnxruntime as ort
    print(f"[{VERSION}] podar | modelos {RUNS}")
    DIRE.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    estado = json.loads(JSON_PODA.read_text()) if JSON_PODA.is_file() else {}
    xv, yv, sv, gv = ev.cargar_particion("val")
    xt, yt, st_, gt = ev.cargar_particion("test")
    filas = []
    for run in RUNS:
        print(f"\n=== {run}")
        m, info = cargar(run, True)
        mal = sum(i["grupos_mal"] for i in info)
        print(f"    capas podadas: {len(info)} | grupos que incumplen 2:4 en PyTorch: {mal}")
        ruta = DIRE / f"{run}_p24.onnx"
        exportar_onnx.exportar(m, ruta)
        vo = verificar_onnx(ruta)
        mal_onnx = sum(f.get("grupos_mal", 0) for f in vo if f["elegible"])
        print(f"    ONNX: {sum(f['elegible'] for f in vo)} Conv elegibles | grupos que incumplen 2:4: {mal_onnx}")
        poly = polygraphy_sparsity(ruta)
        (RES / f"P4b_polygraphy_{run}.txt").write_text(poly + "\n", encoding="utf-8")
        # ONNX frente a PyTorch en CPU (criterio de P3), 160 ejemplos de val (32 por tramo)
        idx = np.concatenate([np.where(masc)[0][:32] for g, masc in gv if g != "todos"])
        xs = np.ascontiguousarray(xv[idx])
        with torch.no_grad():
            yp = m(torch.from_numpy(xs)).numpy()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        yo = ort.InferenceSession(str(ruta), so, providers=["CPUExecutionProvider"]).run(None, {ce.ENTRADA: xs})[0]
        dif = float(np.max(np.abs(yo - yp)))
        print(f"    ONNX Runtime frente a PyTorch (CPU, 160 val): dif. máx. {dif:.3e}")
        # calidad en bruto
        md, _ = cargar(run, False)
        ref_val = calidad.metricas_por_ejemplo(salida_gpu(md, xv), yv, xv)
        del md
        mp_val = calidad.metricas_por_ejemplo(salida_gpu(m, xv), yv, xv)
        mp_test = calidad.metricas_por_ejemplo(salida_gpu(m, xt), yt, xt)
        rc = ev.ref_calidad_csv(run)
        linea = []
        for part, grupos, mp in (("val", gv, mp_val), ("test", gt, mp_test)):
            for g, masc in grupos:
                if part == "val":
                    mr, pr = float(np.mean(ref_val["mejora_snr_db"][masc])), float(np.mean(ref_val["psnr_db"][masc]))
                else:
                    mr, pr = rc[g]
                mj, ps = float(np.mean(mp["mejora_snr_db"][masc])), float(np.mean(mp["psnr_db"][masc]))
                filas.append({"fecha": ahora(), "run": run, "particion": part, "snr_grupo": g, "n": int(masc.sum()),
                              "mejora_ref_db": f"{mr:.4f}", "mejora_db": f"{mj:.4f}", "perdida_db": f"{mr - mj:+.4f}",
                              "psnr_ref_db": f"{pr:.4f}", "psnr_db": f"{ps:.4f}", "perdida_psnr_db": f"{pr - ps:+.4f}",
                              "std_mejora_db": f"{float(np.std(mp['mejora_snr_db'][masc])):.4f}",
                              "version": VERSION})
                if g == "todos":
                    linea.append(f"{part}: L {mr - mj:+.3f} dB (PSNR {pr - ps:+.3f})")
        print("    calidad en bruto (sin reajustar): " + " | ".join(linea))
        estado[run] = {"capas": info, "onnx": {"archivo": ruta.name, "sha256": ce.sha256_fichero(ruta),
                                               "verificacion": vo, "grupos_mal": mal_onnx,
                                               "dif_max_ort_vs_pytorch_cpu": dif},
                       "grupos_mal_pytorch": mal, "fecha": ahora(), "version": VERSION}
        ce.escribir_atomico(JSON_PODA, (json.dumps(estado, indent=1, ensure_ascii=True) + "\n").encode())
        if mal or mal_onnx:
            print("PARA: el patrón 2:4 no se cumple al 100 %.")
            return 3
    reemplazar(CSV_BRUTO, filas, ("run", "particion", "snr_grupo"))
    print(f"[{VERSION}] OK")
    return 0


# ---------------------------------------------------------------------------
# engines
# ---------------------------------------------------------------------------
def construir(ruta_onnx, prec, disperso, calib):
    import tensorrt as trt

    class Captura(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.dispersion, self.avisos = [], []

        def log(self, sev, msg):
            if "parsity" in msg:
                self.dispersion.append(msg)
            elif int(sev) <= int(trt.ILogger.Severity.WARNING):
                self.avisos.append(f"{sev.name}: {msg}")

    lg = Captura()
    lg.min_severity = trt.ILogger.Severity.VERBOSE
    builder = trt.Builder(lg)
    red = builder.create_network(0)
    parser = trt.OnnxParser(red, lg)
    if not parser.parse_from_file(str(ruta_onnx)):
        raise RuntimeError(f"parser ONNX: {[str(parser.get_error(i)) for i in range(parser.num_errors)]}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ce.WORKSPACE_BYTES)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    pb = ce.PERFIL_BATCH
    perfil = builder.create_optimization_profile()
    perfil.set_shape(ce.ENTRADA, (pb["min"],) + ce.FORMA, (pb["opt"],) + ce.FORMA, (pb["max"],) + ce.FORMA)
    cfg.add_optimization_profile(perfil)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.clear_flag(trt.BuilderFlag.TF32)
    if prec == "int8":
        pcal = builder.create_optimization_profile()
        pcal.set_shape(ce.ENTRADA, (ci.LOTE_CAL,) + ce.FORMA, (ci.LOTE_CAL,) + ce.FORMA, (ci.LOTE_CAL,) + ce.FORMA)
        cfg.set_calibration_profile(pcal)
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = calib
    if disperso:
        cfg.set_flag(trt.BuilderFlag.SPARSE_WEIGHTS)
    flags = []
    for n in dir(trt.BuilderFlag):
        if n.isupper():
            try:
                if cfg.get_flag(getattr(trt.BuilderFlag, n)):
                    flags.append(n)
            except Exception:  # noqa: BLE001
                pass
    t0 = time.monotonic()
    plan = builder.build_serialized_network(red, cfg)       # sin timing cache (D108)
    t_build = time.monotonic() - t0
    if plan is None:
        raise RuntimeError("build_serialized_network devolvió None")
    return bytes(plan), t_build, sorted(flags), lg.dispersion, lg.avisos


def clave_de(run, prec, disperso, rep):
    return f"{run}_p24_{prec}{'_sp24' if disperso else ''}_r{rep}"


def tacticas(ruta):
    info = ic.inspeccionar(ruta)
    capas = [ic.resumir_capa(c) for c in info.get("Layers", [])]
    conv = [c for c in capas if "Conv" in c["tipo"] or "conv" in c["tactica"].lower()]
    disp = [c for c in conv if "sparse" in c["tactica"].lower()]
    return capas, conv, disp


def cmd_engines():
    exigir_maxn()
    import tensorrt as trt  # noqa: F401
    estado = json.loads(JSON_PODA.read_text())
    man = ce.cargar_manifiesto()
    man.setdefault("p4b", {})
    x_cal, sha_idx = ci.conjunto_calibracion()
    xval = ci.subconjunto_val()
    filas = []
    print(f"[{VERSION}] engines | sin timing cache | variantes {VARIANTES}")
    for run in RUNS:
        ruta_onnx = DIRE / estado[run]["onnx"]["archivo"]
        if ce.sha256_fichero(ruta_onnx) != estado[run]["onnx"]["sha256"]:
            print(f"PARA: {ruta_onnx.name} no coincide con P4b_poda.json")
            return 2
        for prec, disperso, rep in VARIANTES:
            clave = clave_de(run, prec, disperso, rep)
            ruta = DIRE / f"{clave}.engine"
            previo = man["p4b"].get(clave)
            print(f"\n--- {clave}")
            if previo and ruta.is_file() and ce.sha256_fichero(ruta) == previo["engine"]["sha256"]:
                print("    ya construido (SHA-256 coincide): se salta")
                continue
            calib = None
            ruta_cache = ci.CALIB_DIR / f"{run}_p24_entropia.cache"
            if prec == "int8":
                calib = ci.crear_calibrador("entropia", x_cal, ruta_cache)
            t_ini = ce.esperar_temp()
            oc0 = ce.leer_oc()
            plan, t_build, flags, ldisp, avisos = construir(ruta_onnx, prec, disperso, calib)
            oc1 = ce.leer_oc()
            if oc1 != oc0:
                print(f"PARA: sobrecorriente durante la construcción ({oc0} -> {oc1}); no se guarda (D78).")
                return 4
            ce.escribir_atomico(ruta, plan)
            capas, conv, disp = tacticas(ruta)
            n_log = 0
            for l in ldisp:
                if "picked sparse" in l and ":" in l:
                    n_log = len([t for t in l.split(":", 1)[1].split(",") if t.strip()])
            comp = ce.comprobar_engine(ruta, ruta_onnx, xval)
            txt = [f"# {clave} ({VERSION}, {ahora()})", f"# flags: {flags}", "", "## Log de dispersión de TensorRT"]
            txt += ldisp or ["(ninguna línea de dispersión)"]
            txt += ["", f"## Convoluciones del engine ({len(conv)}); táctica dispersa: {len(disp)}"]
            txt += [f"{'SPARSE' if c in disp else 'denso '} | {c['tipo']} | {c['entradas']}->{c['salidas']} | "
                    f"{c['nombre']} | {c['tactica']}" for c in conv]
            (RES / f"capas_dispersas_{clave}.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
            sha = ce.sha256_bytes(plan)
            entrada = {"modelo": f"{run}_p24", "run": run, "precision": f"{prec}{'_sp24' if disperso else ''}",
                       "repeticion": rep, "onnx": {"archivo": f"p4b/{ruta_onnx.name}",
                                                   "sha256": estado[run]["onnx"]["sha256"]},
                       "engine": {"archivo": f"p4b/{ruta.name}", "sha256": sha, "mb": round(len(plan) / 2**20, 4)},
                       "flags": flags, "timing_cache": {"usada": False}, "perfil_batch": ce.PERFIL_BATCH,
                       "workspace_bytes": ce.WORKSPACE_BYTES, "profiling_verbosity": "DETAILED",
                       "calibrador": "entropia" if prec == "int8" else "",
                       "calib_cache": ruta_cache.name if prec == "int8" else "", "calib_indices_sha256": sha_idx,
                       "n_capas": len(capas), "n_conv": len(conv),
                       "n_conv_dispersas": max(len(disp), n_log), "n_dispersas_inspector": len(disp),
                       "n_dispersas_log": n_log,
                       "log_dispersion": ldisp, "t_build_s": round(t_build, 2), "fecha": ahora(),
                       "perfil": os.environ.get("TFG_PERFIL"), "temp_ini_c": t_ini, "temp_fin_c": ce.temp_max_c(),
                       "soctherm_oc_antes": oc0, "soctherm_oc_despues": oc1,
                       "comprobacion_val": comp, "version_script": VERSION}
            man["p4b"][clave] = entrada
            ce.guardar_manifiesto(man)
            print(f"    {t_build:.1f} s | {len(plan) / 2**20:.2f} MB | conv {len(conv)}, dispersas: inspector "
                  f"{len(disp)}, log {n_log} | dif. máx. frente a ORT (500 val) {comp['dif_max_ort_b32']:.3e}")
            for l in ldisp:
                print(f"    [TRT] {l}")
            filas.append({"fecha": ahora(), "engine": clave, "run": run, "precision": entrada["precision"],
                          "repeticion": rep, "t_build_s": round(t_build, 2), "engine_mb": entrada["engine"]["mb"],
                          "n_conv": len(conv), "n_conv_dispersas": max(len(disp), n_log),
                          "dif_max_ort_val": f"{comp['dif_max_ort_b32']:.3e}", "sha_engine_16": sha[:16],
                          "version": VERSION})
    if filas:
        reemplazar(CSV_ENG, filas, ("engine",))
    print(f"[{VERSION}] OK")
    return 0


# ---------------------------------------------------------------------------
# sonda
# ---------------------------------------------------------------------------
def uso_en_ventana(sampler, t0, t1):
    ms = [m for m in list(sampler.muestras) if t0 <= m.t <= t1]
    gpu = [m.gr3d_pct for m in ms if m.gr3d_pct is not None]
    cpu = []
    for m in ms:
        v = [c[0] for c in m.cpu if c is not None]
        if v:
            cpu.append(sum(v) / len(v))
    return {"gpu_uso_medio_pct": round(float(np.mean(gpu)), 2) if gpu else None,
            "cpu_uso_medio_pct": round(float(np.mean(cpu)), 2) if cpu else None}


def actividades(ruta):
    import tensorrt as trt
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(ruta.read_bytes())
    try:
        act = eng.get_device_memory_size_for_profile_v2(0)
    except Exception:  # noqa: BLE001
        act = eng.device_memory_size
    del eng
    return act / 2**20


def cmd_sonda():
    exigir_maxn()
    man = ce.cargar_manifiesto().get("p4b", {})
    medir.iniciar_sesion(notas="EXP-P4b etapa A sonda")
    filas = []
    for clave in sorted(man):
        e = man[clave]
        ruta = ce.ENGINES / e["engine"]["archivo"]
        if ce.sha256_fichero(ruta) != e["engine"]["sha256"]:
            print(f"PARA: {ruta.name} no coincide con el manifiesto")
            return 3
        ancho, kd, seed = ev.parse_run(e["run"])
        extra = e["engine"]["mb"] + actividades(ruta)
        for b in (1, 32):
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):                       # D87: stream propio
                mt = ce.MotorTRT(ruta)
                xb = torch.randn((b,) + ce.FORMA, device="cuda")
                yb = torch.empty_like(xb)
                mt.ctx.set_input_shape(ce.ENTRADA, tuple(xb.shape))
                mt.ctx.set_tensor_address(ce.ENTRADA, xb.data_ptr())
                mt.ctx.set_tensor_address(ce.SALIDA, yb.data_ptr())

                def infer():
                    mt.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)

                ctx = medir.ContextoMedida(fase="infer", modelo=f"unet{ancho}_p24", tamano_bc=ancho, kd=kd,
                                           runtime="tensorrt", precision=e["precision"], batch=b,
                                           repeticion=e["repeticion"], seed=seed, engine_mb=e["engine"]["mb"],
                                           cuda_extra_mb=extra)
                sampler = medir.TegrastatsSampler()
                sampler.start()
                oc0 = ce.leer_oc()
                try:
                    r = medir.medir_inferencia(infer, ctx, modo="ambos", sampler=sampler)
                    uso = uso_en_ventana(sampler, *r.t_thr) if r.t_thr else {}
                finally:
                    sampler.stop()
                oc1 = ce.leer_oc()
                mt.liberar()
            print(f"  {clave:44s} b{b:<2d} {r.estado:10s} p50 {r.lat_p50_ms or float('nan'):8.4f} ms | "
                  f"{r.throughput_mps or float('nan'):9.1f} señales/s | GPU {uso.get('gpu_uso_medio_pct')} % | "
                  f"oc {'cambia' if oc1 != oc0 else 'igual'}", flush=True)
            filas.append({"fecha": ahora(), "engine": clave, "run": e["run"], "modelo": f"unet{ancho}_p24",
                          "precision": e["precision"], "repeticion": e["repeticion"], "batch": b,
                          "n_conv_dispersas": e["n_conv_dispersas"], "estado": r.estado,
                          "lat_p50_ms": r.lat_p50_ms, "lat_p99_ms": r.lat_p99_ms, "throughput_mps": r.throughput_mps,
                          "p_media_w": r.p_media_w, "energia_neta_muestra_mj": r.energia_neta_muestra_mj,
                          "cuda_max_alloc_mb": r.cuda_max_alloc_mb, "temp_max_c": r.temp_max_c,
                          "gpu_uso_medio_pct": uso.get("gpu_uso_medio_pct"),
                          "cpu_uso_medio_pct": uso.get("cpu_uso_medio_pct"),
                          "oc_cambio": int(oc1 != oc0), "sha_engine_16": e["engine"]["sha256"][:16],
                          "version": VERSION})
            reemplazar(CSV_SONDA, filas, ("engine", "batch"))
    with open(CSV_SONDA, newline="") as f:
        decidir(list(csv.DictReader(f)))
    print(f"[{VERSION}] OK")
    return 0


def decidir(filas):
    """D109: GO para (modelo, precisión) si hay al menos 1 convolución con táctica dispersa Y el engine disperso
    mejora al denso (media de las 2 construcciones) en >= 10 % y en más del doble de la diferencia entre las 2
    construcciones densas, en latencia p50 con batch 1 o en throughput con batch 32."""
    d = {(f["run"], f["precision"], str(f["repeticion"]), str(f["batch"])): f for f in filas}
    dec = {}
    print("\n===== REGLA D109 =====")
    for run in RUNS:
        for prec in ("fp16", "int8"):
            sp = f"{prec}_sp24"
            res = {"go": False}
            for b, met, mejor in ((1, "lat_p50_ms", "menor"), (32, "throughput_mps", "mayor")):
                try:
                    a, c = float(d[(run, prec, "1", str(b))][met]), float(d[(run, prec, "2", str(b))][met])
                    v = float(d[(run, sp, "1", str(b))][met])
                except (KeyError, TypeError, ValueError):
                    continue
                base = (a + c) / 2
                ganancia = (base - v) / base if mejor == "menor" else (v - base) / base
                ruido = abs(a - c) / base
                ndisp = int(d[(run, sp, "1", str(b))]["n_conv_dispersas"])
                ok = ndisp >= 1 and ganancia >= UMBRAL_GO and ganancia > 2 * ruido
                res[f"b{b}"] = {"metrica": met, "denso_r1": a, "denso_r2": c, "disperso": v,
                                "ganancia": round(ganancia, 4), "ruido_builder": round(ruido, 4),
                                "conv_dispersas": ndisp, "go": ok}
                res["go"] = res["go"] or ok
                print(f"  {run:22s} {prec:4s} b{b:<2d} {met:15s} ganancia {100 * ganancia:+6.1f} % | ruido entre "
                      f"construcciones densas {100 * ruido:5.1f} % | conv dispersas {ndisp:2d} -> {'GO' if ok else 'no'}")
            dec[f"{run}_{prec}"] = res
    hay = any(v["go"] for v in dec.values())
    print(f"  DECISIÓN D109: {'GO a la Etapa B para: ' + ', '.join(k for k, v in dec.items() if v['go']) if hay else 'NO-GO: se cierra P4b como resultado negativo (sin fine-tuning)'}")
    ce.escribir_atomico(JSON_DEC, (json.dumps({"version": VERSION, "fecha": ahora(), "umbral": UMBRAL_GO,
                                                "decision": dec, "go": hay}, indent=1) + "\n").encode())


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4b etapa A (viabilidad de la dispersión 2:4).")
    ap.add_argument("parte", choices=("podar", "engines", "sonda"))
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    torch.zeros(1, device="cuda")
    print(f"[{VERSION}] TensorRT {__import__('tensorrt').__version__} | medir.py {medir.VERSION}")
    return {"podar": cmd_podar, "engines": cmd_engines, "sonda": cmd_sonda}[a.parte]()


if __name__ == "__main__":
    sys.exit(main())
