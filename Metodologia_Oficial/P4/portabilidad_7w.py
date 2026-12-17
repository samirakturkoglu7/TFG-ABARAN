#!/usr/bin/env python3
# VERSION: EXP-P4-paso7-v1
"""
EXP-P4 - Paso 7: portabilidad de un engine entre MAXN y 7W (D101).

Pregunta: un engine construido en MAXN, ¿sirve tal cual en 7W (y al revés), o hay que construir uno por perfil?
Modelo: unet16_resp_a0.3_s1, fp16 (el student de contraste de D74).

Engines:
  A   = engine oficial unet16_resp_a0.3_s1_fp16 (MAXN, con la timing cache oficial).
  A0  = reconstrucción en MAXN SIN timing cache (control: separa el efecto del perfil del de construir sin caché).
  B   = construcción nativa en 7W SIN timing cache.
  BC  = construcción en 7W CON la timing cache de MAXN, solo lectura (control: ¿la caché arrastra las tácticas?).
Fases (cada una exige su perfil por TFG_PERFIL, es decir, ejecutar con P2/scripts/p2_lanzar.sh):
  fase1 (MAXN): A y A0 en MAXN.
  fase2 (7W)  : A y A0 en 7W; construir B y BC; B y BC en 7W.
  fase3 (MAXN): B y BC en MAXN; A otra vez (control de deriva entre sesiones).
En cada ejecución "engine en perfil":
  - salida sobre todo el test (5000), guardada en engines/portabilidad/<engine>_<fase>.npy (no se versiona);
  - comparación bit a bit con la salida del mismo engine en las fases anteriores (otro perfil y, en la fase 3,
    el mismo perfil en otra sesión) y con A en el mismo perfil;
  - calidad (P3/calidad.py, sin modificar): L = mejora(PyTorch, calidad.csv) - mejora(engine), global y por grupo;
  - latencia INDICATIVA con eventos de CUDA (batch 1, 8, 32). La medida oficial de latencia y energía es la de P5
    con medir_inferencia (validada en el Paso 8); estos números solo sirven para comparar engines entre sí.
No escribe en modelos/calidad.csv ni en manifest.json, y no modifica la timing cache oficial (se comprueba su SHA-256).
El test no se usa para ajustar nada: el engine y las reglas están fijados antes (D101).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

DIR_P4 = Path(__file__).resolve().parent
MO = DIR_P4.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(DIR_P4))
import calidad  # noqa: E402  (P3, sin modificar)
import construir_engines as ce  # noqa: E402
import evaluar_engines as ev  # noqa: E402

VERSION = "EXP-P4-paso7-v1"
RUN = "unet16_resp_a0.3_s1"
PREC = "fp16"
DIR = ce.ENGINES / "portabilidad"
RES = MO / "P4" / "resultados"
ESTADO_JSON = RES / "P4_paso7_portabilidad.json"
CSV_CAL = RES / "P4_paso7_calidad.csv"
CSV_LAT = RES / "P4_paso7_latencia.csv"
BATCHES = (1, 8, 32)
N_CALENT = 100
N_ITER = 300
N_REP = 5
PERFIL_FASE = {"fase1": "MAXN", "fase2": "7W", "fase3": "MAXN"}

COL_CAL = ["fecha", "fase", "perfil", "engine", "snr_grupo", "n", "mejora_ref_db", "mejora_db", "perdida_db",
           "dif_max_vs_otro_perfil", "identica_bit_a_bit", "sha_engine_16", "version"]
COL_LAT = ["fecha", "fase", "perfil", "engine", "batch", "mediana_ms", "min_rep_ms", "max_rep_ms",
           "ms_por_muestra", "temp_ini_c", "temp_fin_c", "oc_antes", "oc_despues", "sha_engine_16", "version"]


# ---------------------------------------------------------------------------
def ahora():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def exigir_perfil(esperado):
    perfil = os.environ.get("TFG_PERFIL", "")
    if perfil.split("|")[0] != esperado:
        print(f"PARA: TFG_PERFIL='{perfil}'. Esta fase se ejecuta con el lanzador en {esperado}.")
        sys.exit(2)
    return perfil


def estado_placa():
    d = {"TFG_PERFIL": os.environ.get("TFG_PERFIL"),
         "sm_cuda": torch.cuda.get_device_properties(0).multi_processor_count,
         "temp_max_c": ce.temp_max_c(), "soctherm_oc": ce.leer_oc()}
    try:
        d["nvpmodel_q"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True,
                                         timeout=20).stdout.strip().splitlines()
    except Exception as e:  # noqa: BLE001
        d["nvpmodel_q"] = f"no disponible: {type(e).__name__}"
    d["gpu_cur_freq"] = {}
    for r in glob.glob("/sys/class/devfreq/*/cur_freq"):
        if "gpu" in r or "ga10b" in r:
            try:
                d["gpu_cur_freq"][r] = Path(r).read_text().strip()
            except Exception:  # noqa: BLE001
                d["gpu_cur_freq"][r] = None
    return d


def cargar_estado():
    if ESTADO_JSON.is_file():
        return json.loads(ESTADO_JSON.read_text())
    return {"version": VERSION, "run": RUN, "precision": PREC, "engines": {}, "fases": {}}


def guardar_estado(st):
    RES.mkdir(parents=True, exist_ok=True)
    ce.escribir_atomico(ESTADO_JSON, (json.dumps(st, indent=2, ensure_ascii=True) + "\n").encode())


def anadir(ruta, columnas, filas):
    nuevo = not ruta.is_file()
    with open(ruta, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        if nuevo:
            w.writeheader()
        w.writerows(filas)


def ruta_engine(nombre):
    if nombre == "A":
        return ce.ENGINES / f"{RUN}_{PREC}.engine"
    return DIR / f"{RUN}_{PREC}_{nombre}.engine"


def avisos_deserializar(ruta):
    """Deserializa con un logger propio para guardar los avisos de TensorRT (p. ej., cambio de dispositivo)."""
    import tensorrt as trt

    class Captura(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.msgs = []

        def log(self, sev, msg):
            if int(sev) <= int(trt.ILogger.Severity.WARNING):
                self.msgs.append(f"{sev.name}: {msg}")

    lg = Captura()
    rt = trt.Runtime(lg)
    eng = rt.deserialize_cuda_engine(ruta.read_bytes())
    ok = eng is not None
    del eng, rt
    return ok, lg.msgs


# ---------------------------------------------------------------------------
def construir(nombre, usar_cache, st, fase):
    """Construye A0, B o BC. Nunca escribe la timing cache oficial."""
    ruta_onnx, sha_ref = ce.modelos_p3()[RUN]
    if ce.sha256_fichero(ruta_onnx) != sha_ref:
        print(f"PARA: el SHA-256 de {ruta_onnx.name} no coincide con modelos_onnx.json")
        sys.exit(2)
    ruta = ruta_engine(nombre)
    previo = st["engines"].get(nombre)
    if previo and "sha256" in previo and ruta.is_file() and ce.sha256_fichero(ruta) == previo["sha256"]:
        print(f"    {nombre}: ya construido (SHA-256 coincide): se salta")
        return
    sha_cache0 = ce.sha256_fichero(ce.TIMING_CACHE) if ce.TIMING_CACHE.is_file() else None
    t_ini = ce.esperar_temp()
    oc0 = ce.leer_oc()
    try:
        plan, t_build, flags, nivel, _ = ce.construir_plan(ruta_onnx, PREC, usar_cache)   # la caché devuelta se descarta
    except Exception as e:  # noqa: BLE001
        if not usar_cache:
            raise
        msg = f"{type(e).__name__}: {e}"
        print(f"    {nombre}: TensorRT rechaza la timing cache de MAXN en este perfil ({msg}). Se anota y se sigue.")
        st["engines"][nombre] = {"construido": False, "motivo": msg, "fase": fase, "fecha": ahora(),
                                 "version": VERSION}
        guardar_estado(st)
        return
    oc1 = ce.leer_oc()
    sha_cache1 = ce.sha256_fichero(ce.TIMING_CACHE) if ce.TIMING_CACHE.is_file() else None
    if sha_cache1 != sha_cache0:
        print("PARA: la timing cache oficial ha cambiado; no debería ocurrir. Avísame.")
        sys.exit(3)
    if oc1 != oc0:
        print(f"PARA: sobrecorriente durante la construcción de {nombre} ({oc0} -> {oc1}); no se guarda (D78).")
        sys.exit(4)
    DIR.mkdir(parents=True, exist_ok=True)
    ce.escribir_atomico(ruta, plan)
    import tensorrt as trt
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    st["engines"][nombre] = {"archivo": ruta.name, "sha256": ce.sha256_bytes(plan), "mb": round(len(plan) / 2**20, 4),
                             "n_capas": eng.num_layers, "construido_en": PERFIL_FASE[fase], "fase": fase,
                             "timing_cache": "oficial MAXN (solo lectura)" if usar_cache else "ninguna",
                             "sha_timing_cache": sha_cache0 if usar_cache else None,
                             "t_build_s": round(t_build, 2), "flags": flags, "nivel_optimizacion": nivel,
                             "temp_ini_c": t_ini, "temp_fin_c": ce.temp_max_c(), "oc_antes": oc0, "oc_despues": oc1,
                             "fecha": ahora(), "version": VERSION}
    del eng
    guardar_estado(st)
    print(f"    {nombre}: construido en {t_build:.1f} s | {len(plan) / 2**20:.2f} MB | "
          f"{st['engines'][nombre]['n_capas']} capas | caché: {st['engines'][nombre]['timing_cache']}")


@torch.no_grad()
def latencia(ruta):
    """Mediana de N_REP repeticiones de N_ITER inferencias por batch, en un stream propio (D87). Indicativa."""
    mt = ce.MotorTRT(ruta)
    out = {}
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for b in BATCHES:
            xb = torch.randn((b,) + ce.FORMA, device="cuda")
            yb = torch.empty_like(xb)
            mt.ctx.set_input_shape(ce.ENTRADA, tuple(xb.shape))
            mt.ctx.set_tensor_address(ce.ENTRADA, xb.data_ptr())
            mt.ctx.set_tensor_address(ce.SALIDA, yb.data_ptr())
            for _ in range(N_CALENT):
                mt.ctx.execute_async_v3(s.cuda_stream)
            s.synchronize()
            reps = []
            for _ in range(N_REP):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(s)
                for _ in range(N_ITER):
                    mt.ctx.execute_async_v3(s.cuda_stream)
                e1.record(s)
                e1.synchronize()
                reps.append(e0.elapsed_time(e1) / N_ITER)
            out[b] = reps
    mt.liberar()
    return out


def ejecutar(nombre, fase, st, datos):
    perfil = PERFIL_FASE[fase]
    ruta = ruta_engine(nombre)
    if nombre == "A":
        sha_man = ce.cargar_manifiesto()["engines"][f"{RUN}_{PREC}"]["engine"]["sha256"]
    else:
        sha_man = st["engines"][nombre]["sha256"]
    if not ruta.is_file() or ce.sha256_fichero(ruta) != sha_man:
        print(f"PARA: {ruta.name} no existe o su SHA-256 no coincide")
        sys.exit(3)
    print(f"\n--- engine {nombre} en {perfil} ({ruta.name})")
    ok, msgs = avisos_deserializar(ruta)
    print(f"    deserializa: {ok} | avisos de TensorRT: {len(msgs)}")
    for m in msgs:
        print(f"      {m}")
    if not ok:
        print("PARA: el engine no se puede deserializar en este perfil (resultado: NO portable).")
        st["fases"].setdefault(fase, {})[nombre] = {"deserializa": False, "avisos_trt": msgs}
        guardar_estado(st)
        sys.exit(6)
    x, y, s, grupos = datos
    ye = ev.salida_engine(ruta, x)
    ye2 = ev.salida_engine(ruta, x[:500])
    det = bool(np.array_equal(ye[:500], ye2))
    np.save(DIR / f"{nombre}_{fase}.npy", ye)
    comp = {}
    # misma pieza en el otro perfil (fase anterior) y, en la fase 3, deriva del mismo perfil entre sesiones
    previa = {"fase1": [], "fase2": ["fase1"], "fase3": ["fase2", "fase1"]}[fase]
    for fp in previa:
        r = DIR / f"{nombre}_{fp}.npy"
        if not r.is_file():
            continue
        yo = np.load(r)
        tipo = "otro_perfil" if PERFIL_FASE[fp] != perfil else "mismo_perfil_otra_sesion"
        c = {"identica_bit_a_bit": bool(np.array_equal(ye, yo)), "dif_max": float(np.max(np.abs(ye - yo))),
             "frac_valores_distintos": float(np.mean(ye != yo))}
        comp[f"{tipo}_{fp}"] = c
        if tipo == "otro_perfil" and "dif_max" not in comp:
            comp.update(c)
        print(f"    frente a {nombre} en {PERFIL_FASE[fp]} ({fp}): idéntica bit a bit {c['identica_bit_a_bit']} | "
              f"dif. máx. {c['dif_max']:.3e} | valores distintos {c['frac_valores_distintos']:.2e}")
    if nombre != "A":
        ra = DIR / f"A_{fase}.npy"
        if ra.is_file():
            ya = np.load(ra)
            comp["vs_A_mismo_perfil"] = {"identica_bit_a_bit": bool(np.array_equal(ye, ya)),
                                         "dif_max": float(np.max(np.abs(ye - ya)))}
            print(f"    frente a A en {perfil}: idéntica {comp['vs_A_mismo_perfil']['identica_bit_a_bit']} | "
                  f"dif. máx. {comp['vs_A_mismo_perfil']['dif_max']:.3e}")
    me = calidad.metricas_por_ejemplo(ye, y, x)
    rc = ev.ref_calidad_csv(RUN)
    filas, linea = [], []
    for g, masc in grupos:
        mej = float(np.mean(me["mejora_snr_db"][masc]))
        L = rc[g][0] - mej
        linea.append(f"{g}:{L:+.4f}")
        filas.append({"fecha": ahora(), "fase": fase, "perfil": perfil, "engine": nombre, "snr_grupo": g,
                      "n": int(masc.sum()), "mejora_ref_db": f"{rc[g][0]:.4f}", "mejora_db": f"{mej:.4f}",
                      "perdida_db": f"{L:+.4f}",
                      "dif_max_vs_otro_perfil": f"{comp['dif_max']:.3e}" if "dif_max" in comp else "",
                      "identica_bit_a_bit": comp.get("identica_bit_a_bit", ""),
                      "sha_engine_16": sha_man[:16], "version": VERSION})
    anadir(CSV_CAL, COL_CAL, filas)
    print(f"    determinista en este perfil (500 ejemplos, 2 pasadas): {det}")
    print("    L (dB) " + " ".join(linea))
    t0, oc0 = ce.esperar_temp(), ce.leer_oc()
    lat = latencia(ruta)
    t1, oc1 = ce.temp_max_c(), ce.leer_oc()
    flat = []
    for b, reps in lat.items():
        med = float(np.median(reps))
        print(f"    latencia batch {b:2d}: mediana {med:.4f} ms ({med / b:.4f} ms por muestra) | "
              f"repeticiones {min(reps):.4f}-{max(reps):.4f} ms")
        flat.append({"fecha": ahora(), "fase": fase, "perfil": perfil, "engine": nombre, "batch": b,
                     "mediana_ms": f"{med:.5f}", "min_rep_ms": f"{min(reps):.5f}", "max_rep_ms": f"{max(reps):.5f}",
                     "ms_por_muestra": f"{med / b:.5f}", "temp_ini_c": t0, "temp_fin_c": t1,
                     "oc_antes": json.dumps(oc0), "oc_despues": json.dumps(oc1), "sha_engine_16": sha_man[:16],
                     "version": VERSION})
    anadir(CSV_LAT, COL_LAT, flat)
    if oc1 != oc0:
        print(f"    AVISO: soctherm_oc cambió durante la latencia ({oc0} -> {oc1}); latencia marcada como dudosa")
    st["fases"].setdefault(fase, {})[nombre] = {"deserializa": True, "avisos_trt": msgs, "determinista": det,
                                                "comparacion": comp, "L_global_db": float(filas[0]["perdida_db"]),
                                                "latencia_mediana_ms": {str(b): float(np.median(r))
                                                                        for b, r in lat.items()},
                                                "oc_latencia_cambio": oc1 != oc0, "fecha": ahora()}
    guardar_estado(st)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4 paso 7: portabilidad MAXN / 7W (D101).")
    ap.add_argument("fase", choices=tuple(PERFIL_FASE))
    args = ap.parse_args(argv)
    perfil = exigir_perfil(PERFIL_FASE[args.fase])
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    torch.zeros(1, device="cuda")
    st = cargar_estado()
    DIR.mkdir(parents=True, exist_ok=True)
    if args.fase == "fase2" and "fase1" not in st["fases"]:
        print("PARA: falta la fase 1 (MAXN)")
        return 2
    if args.fase == "fase3" and "fase2" not in st["fases"]:
        print("PARA: falta la fase 2 (7W)")
        return 2
    eb = estado_placa()
    st["fases"].setdefault(args.fase, {})["placa"] = eb
    guardar_estado(st)
    print(f"[{VERSION}] {args.fase} | TFG_PERFIL={perfil} | SM visibles para CUDA: {eb['sm_cuda']} | "
          f"T máx {eb['temp_max_c']} °C | soctherm_oc {eb['soctherm_oc']}")
    print(f"    nvpmodel -q: {eb['nvpmodel_q']}")
    datos = ev.cargar_particion("test")
    if args.fase == "fase1":
        construir("A0", False, st, args.fase)
        for n in ("A", "A0"):
            ejecutar(n, args.fase, st, datos)
    elif args.fase == "fase2":
        for n in ("A", "A0"):
            ejecutar(n, args.fase, st, datos)
        construir("B", False, st, args.fase)
        construir("BC", True, st, args.fase)
        for n in ("B", "BC"):
            if st["engines"].get(n, {}).get("construido", True):
                ejecutar(n, args.fase, st, datos)
    else:
        for n in ("A", "B", "BC"):
            if st["engines"].get(n, {}).get("construido", True):
                ejecutar(n, args.fase, st, datos)
        resumen(st)
    print(f"[{VERSION}] OK")
    return 0


def resumen(st):
    print("\n===== RESUMEN (latencia indicativa, mediana en ms, batch 1 / 8 / 32) =====")
    for n in ("A", "A0", "B", "BC"):
        e = st["engines"].get(n, {})
        origen = e.get("construido_en", "MAXN (oficial)") if n != "A" else "MAXN (oficial)"
        for fase in ("fase1", "fase2", "fase3"):
            d = st["fases"].get(fase, {}).get(n)
            if not d or "latencia_mediana_ms" not in d:
                continue
            lat = d["latencia_mediana_ms"]
            print(f"  {n:3s} construido en {origen:15s} ejecutado en {PERFIL_FASE[fase]:4s} ({fase}): "
                  + " / ".join(f"{lat[str(b)]:.4f}" for b in BATCHES)
                  + f" | L {d['L_global_db']:+.4f} dB | igual al otro perfil: "
                  + str(d["comparacion"].get("identica_bit_a_bit", "-")))
    for n in ("A0", "B", "BC"):
        e = st["engines"].get(n)
        if e and "sha256" not in e:
            print(f"  {n}: no construido ({e.get('motivo')})")
        elif e:
            print(f"  {n}: {e['n_capas']} capas, {e['mb']} MB, {e['t_build_s']} s de construcción en "
                  f"{e['construido_en']}, caché {e['timing_cache']}")


if __name__ == "__main__":
    sys.exit(main())
