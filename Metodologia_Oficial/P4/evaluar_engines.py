#!/usr/bin/env python3
# VERSION: EXP-P4-eval-v3
"""
EXP-P4 - Evaluación de la calidad de los engines (Paso 4a en VALIDACIÓN; Paso 6 en TEST).

Métricas: las de P3/calidad.py, sin modificar (MSE, PSNR, mejora de SNR; por ejemplo y luego media).
Referencia: el MISMO modelo y semilla en PyTorch "FP32 (TF32 permitido)", con los ajustes de P3/evaluar.py
(cudnn.allow_tf32 = True, matmul.allow_tf32 = False, lotes de 500 en GPU).
  - En val, la referencia se calcula aquí.
  - En test, la referencia oficial es modelos/calidad.csv (R2); también se recalcula aquí y se informa la diferencia
    como comprobación de la tubería.
Pérdida L = mejora_SNR(referencia) - mejora_SNR(engine), en dB (L > 0: el engine es peor). Igual para PSNR.
Grupos: test -> 0, 5, 10, 15, 20 dB (exactos); val -> tramos 0-4, 4-8, 8-12, 12-16, 16-20 dB.

Reglas aplicadas (fijadas en el Paso 2, bitácora EXP-P4):
  R1 (--seleccion-r1, solo con --particion val): un calibrador por método, el de menor L_val global media sobre
     sus modelos; empate (< 0,01 dB) -> menor L máxima; nuevo empate (< 0,01 dB) -> entropía.
     Escribe engines/calib/seleccion_calibrador.json (no sobrescribe un método ya elegido salvo --forzar-seleccion).
  D84: con --particion test se niega a evaluar engines int8 si no existe la selección del calibrador.
  R2 (test): PARADA 2 si algún int8 CANDIDATO tiene L global > 0,5 dB (D100: candidatos = int8 implícito con el
     calibrador elegido por R1, en cualquier semilla, y los mixtos de D96; los descartados en val -min-max implícito,
     explícitos con todas las capas- se informan sin parar). Se informa toda L > 0,03 dB y, aparte, todo grupo de SNR
     con L > 0,5 dB. FP16 debe tener L < 0,1 dB.
  D100: "oficial" (modelos/calidad.csv) solo para la semilla representativa de P3 (modelos/modelos_onnx.json); las
     semillas adicionales de D85 van solo a P4_calidad_variantes.csv.
Escritura:
  - P4/resultados/P4_calidad_variantes.csv: todas las filas (sustituye las de la misma partición, engine y grupo).
  - modelos/calidad.csv (solo en test y solo engines oficiales, D81): runtime=tensorrt, precision fp32|tf32|fp16|int8.
Los engines se ejecutan en un stream de CUDA propio (D87). No mide tiempo ni energía.
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

DIR_P4 = Path(__file__).resolve().parent
MO = DIR_P4.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(DIR_P4))
import calidad  # noqa: E402  (P3, EXP-P3-paso3-v1)
import modelos  # noqa: E402  (P3, EXP-P3-paso4-v1)
import construir_engines as ce  # noqa: E402

VERSION = "EXP-P4-eval-v3"
# D92: en el método explícito, R1 solo usa los 2 modelos registrados en D74 (el teacher se informa aparte)
RUNS_R1 = {"explicita": {"unet16_resp_a0.3_s1", "unet4_no_s3"}}
SELECCION = ce.ENGINES / "calib" / "seleccion_calibrador.json"
VARIANTES = MO / "P4" / "resultados" / "P4_calidad_variantes.csv"
CALIDAD_CSV = MO / "modelos" / "calidad.csv"
LOTE_REF = 500
LOTE_TRT = 32
RE_RUN = re.compile(r"^unet(\d+)_(no|resp|akd)(?:_[ab][0-9.]+)?_s(\d+)$")
GRUPOS_TEST = (0.0, 5.0, 10.0, 15.0, 20.0)
TRAMOS_VAL = ((0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0))
COLUMNAS = ["fecha", "particion", "engine", "run", "modelo", "tamano_bc", "kd", "seed", "runtime", "precision",
            "metodo", "calibrador", "oficial", "snr_grupo", "n", "mejora_ref_db", "mejora_db", "perdida_db",
            "psnr_ref_db", "psnr_db", "perdida_psnr_db", "mse_ref", "mse", "dif_max_salida_vs_ref",
            "sha_engine_16", "version"]


def parse_run(run):
    m = RE_RUN.match(run)
    if not m:
        raise ValueError(f"nombre de run no reconocido: {run}")
    return int(m.group(1)), m.group(2), int(m.group(3))


def cargar_particion(p):
    x = np.load(MO / "datos" / f"{p}_ruidosa.npy").astype(np.float32)
    y = np.load(MO / "datos" / f"{p}_limpia.npy").astype(np.float32)
    s = np.load(MO / "datos" / f"{p}_snr_db.npy").astype(np.float64)
    if p == "test":
        grupos = [(f"{g:g}", np.isclose(s, g)) for g in GRUPOS_TEST]
    else:
        grupos = [(f"{lo:g}-{hi:g}", (s >= lo) & ((s <= hi) if k == len(TRAMOS_VAL) - 1 else (s < hi)))
                  for k, (lo, hi) in enumerate(TRAMOS_VAL)]
    return x, y, s, [("todos", np.ones(len(x), bool))] + grupos


@torch.no_grad()
def salida_pytorch(run, x):
    ancho, _, _ = parse_run(run)
    torch.backends.cudnn.allow_tf32 = True           # ajustes de P3/evaluar.py (D53)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    m = modelos.crear_modelo(f"unet{ancho}").cuda()
    m.load_state_dict(torch.load(MO / "modelos" / f"{run}.pth", map_location="cuda", weights_only=True))
    m.eval()
    out = [m(torch.from_numpy(x[i:i + LOTE_REF]).cuda()).float().cpu().numpy() for i in range(0, len(x), LOTE_REF)]
    del m
    torch.cuda.empty_cache()
    return np.concatenate(out)


def salida_engine(ruta, x):
    with torch.cuda.stream(torch.cuda.Stream()):     # D87
        mt = ce.MotorTRT(ruta)
        y = mt.inferir(x, LOTE_TRT)
        mt.liberar()
    return y


def ref_calidad_csv(run):
    """Mejora de SNR y PSNR de referencia (test) de modelos/calidad.csv: {grupo: (mejora, psnr)}."""
    ancho, kd, seed = parse_run(run)
    out = {}
    with open(CALIDAD_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if (r["modelo"] == f"unet{ancho}" and r["kd"] == kd and r["seed"] == str(seed)
                    and r["runtime"] == "pytorch" and r["precision"] == "fp32" and r["particion"] == "test"):
                out[r["snr_grupo"]] = (float(r["mejora_snr_media_db"]), float(r["psnr_media_db"]))
    return out


def leer_variantes():
    if not VARIANTES.is_file():
        return []
    with open(VARIANTES, newline="") as f:
        return list(csv.DictReader(f))


def escribir_variantes(nuevas):
    claves = {(f["particion"], f["engine"], f["snr_grupo"]) for f in nuevas}
    previas = [p for p in leer_variantes() if (p["particion"], p["engine"], p["snr_grupo"]) not in claves]
    VARIANTES.parent.mkdir(parents=True, exist_ok=True)
    tmp = VARIANTES.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(previas + nuevas)
    tmp.replace(VARIANTES)


def aplicar_r1(filas, metodo):
    """R1 sobre las filas globales de validación de los int8 de un método."""
    por_cal = defaultdict(dict)
    for f in filas:
        if f["particion"] == "val" and f["snr_grupo"] == "todos" and f["metodo"] == metodo:
            if metodo in RUNS_R1 and f["run"] not in RUNS_R1[metodo]:
                continue
            por_cal[f["calibrador"]][f["run"]] = float(f["perdida_db"])
    if len(por_cal) < 2:
        raise RuntimeError(f"R1 necesita al menos 2 calibradores evaluados en val para el método {metodo}")
    runs = {c: set(d) for c, d in por_cal.items()}
    if len({frozenset(v) for v in runs.values()}) != 1:
        raise RuntimeError(f"R1: los calibradores no tienen evaluados los mismos modelos: {runs}")
    stats = {c: {"media": float(np.mean(list(d.values()))), "maxima": float(np.max(list(d.values()))),
                 "por_modelo": d} for c, d in por_cal.items()}
    mejor = min(stats, key=lambda c: stats[c]["media"])
    cands = [c for c in stats if stats[c]["media"] - stats[mejor]["media"] < 0.01]
    if len(cands) == 1:
        elegido, criterio = mejor, "menor pérdida media en val"
    else:
        min_max = min(stats[c]["maxima"] for c in cands)
        cands2 = [c for c in cands if stats[c]["maxima"] - min_max < 0.01]
        if len(cands2) == 1:
            elegido, criterio = cands2[0], "empate en la media (< 0,01 dB): menor pérdida máxima"
        else:
            elegido = "entropia" if "entropia" in cands2 else sorted(cands2)[0]
            criterio = "empate en media y en máximo (< 0,01 dB): entropía"
    return {"elegido": elegido, "criterio_aplicado": criterio, "estadisticos": stats,
            "regla": "R1 (bitácora EXP-P4, Paso 2): menor L_val global media; empate < 0,01 dB -> menor L máxima; "
                     "nuevo empate -> entropía",
            "modelos_r1": sorted(RUNS_R1[metodo]) if metodo in RUNS_R1 else "todos los del método", "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "version_script": VERSION}


def runs_representativos():
    j = json.loads((MO / "modelos" / "modelos_onnx.json").read_text(encoding="utf-8"))
    return {d["run"] for d in j["modelos"].values()}


def es_candidato(e, seleccion):
    """D100: int8 que podría usarse (R2 le aplica con PARADA 2)."""
    if e["precision"] != "int8":
        return False
    if e.get("metodo") == "mixta":
        return True
    if e.get("metodo") == "implicita":
        return seleccion.get("implicita", {}).get("elegido") == e.get("calibrador")
    return False


def es_oficial(clave, e, seleccion):
    if e["modelo"] not in runs_representativos():
        return False
    if e["precision"] in ("fp32", "tf32", "fp16"):
        return True
    if e["precision"] == "int8" and e.get("metodo") == "implicita":
        return seleccion.get("implicita", {}).get("elegido") == e.get("calibrador")
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4: calidad de los engines frente a PyTorch FP32.")
    ap.add_argument("--particion", required=True, choices=("val", "test"))
    ap.add_argument("--engines", nargs="*", help="claves de manifest.json (por defecto, todas las de 'engines')")
    ap.add_argument("--metodo", choices=("implicita", "explicita"), help="solo los int8 de ese método")
    ap.add_argument("--seleccion-r1", action="store_true")
    ap.add_argument("--forzar-seleccion", action="store_true")
    args = ap.parse_args(argv)
    if args.seleccion_r1 and args.particion != "val":
        print("PARA: R1 solo se aplica en validación.")
        return 2
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    torch.zeros(1, device="cuda")
    man = ce.cargar_manifiesto()["engines"]
    claves = args.engines or sorted(man)
    if args.metodo:
        claves = [c for c in claves if man[c].get("metodo") == args.metodo]
    faltan = [c for c in claves if c not in man]
    if faltan:
        print(f"PARA: claves no encontradas en manifest.json: {faltan}")
        return 2
    seleccion = json.loads(SELECCION.read_text()) if SELECCION.is_file() else {}
    if args.particion == "test":
        int8 = [c for c in claves if man[c]["precision"] == "int8"]
        sin_sel = [c for c in int8 if man[c].get("metodo", "implicita") not in seleccion]
        if sin_sel:
            print(f"PARA (D84): no hay selección de calibrador para el método de {sin_sel}. "
                  f"Primero R1 en validación.")
            return 2
    print(f"[{VERSION}] partición={args.particion} | {len(claves)} engines | referencia PyTorch "
          f"FP32 (TF32 permitido), lote {LOTE_REF}")
    x, y, s, grupos = cargar_particion(args.particion)
    print(f"    {len(x)} ejemplos; grupos: " + ", ".join(f"{g} ({int(m.sum())})" for g, m in grupos))

    refs = {}
    filas = []
    fecha = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for clave in claves:
        e = man[clave]
        run = e["modelo"]
        ancho, kd, seed = parse_run(run)
        ruta = ce.ENGINES / e["engine"]["archivo"]
        if not ruta.is_file() or ce.sha256_fichero(ruta) != e["engine"]["sha256"]:
            print(f"PARA: {ruta.name} no existe o su SHA-256 no coincide con manifest.json")
            return 3
        if run not in refs:
            t0 = time.monotonic()
            yr = salida_pytorch(run, x)
            mr = calidad.metricas_por_ejemplo(yr, y, x)
            refs[run] = (yr, mr)
            g_ref = float(np.mean(mr["mejora_snr_db"]))
            msg = f"\n=== referencia PyTorch {run}: mejora de SNR global {g_ref:.4f} dB ({time.monotonic() - t0:.0f} s)"
            if args.particion == "test":
                rc = ref_calidad_csv(run)
                if "todos" in rc:
                    msg += f" | calidad.csv {rc['todos'][0]:.4f} dB | diferencia {g_ref - rc['todos'][0]:+.5f} dB"
            print(msg, flush=True)
        yr, mr = refs[run]
        ye = salida_engine(ruta, x)
        me = calidad.metricas_por_ejemplo(ye, y, x)
        rc = ref_calidad_csv(run) if args.particion == "test" else {}
        oficial = es_oficial(clave, e, seleccion)
        linea = []
        for g, masc in grupos:
            mej_ref = rc[g][0] if g in rc else float(np.mean(mr["mejora_snr_db"][masc]))
            psnr_ref = rc[g][1] if g in rc else float(np.mean(mr["psnr_db"][masc]))
            mej = float(np.mean(me["mejora_snr_db"][masc]))
            psnr = float(np.mean(me["psnr_db"][masc]))
            fila = {"fecha": fecha, "particion": args.particion, "engine": clave, "run": run,
                    "modelo": f"unet{ancho}", "tamano_bc": ancho, "kd": kd, "seed": seed, "runtime": "tensorrt",
                    "precision": e["precision"], "metodo": e.get("metodo", ""), "calibrador": e.get("calibrador", ""),
                    "oficial": "si" if oficial else "no", "snr_grupo": g, "n": int(masc.sum()),
                    "mejora_ref_db": f"{mej_ref:.4f}", "mejora_db": f"{mej:.4f}", "perdida_db": f"{mej_ref - mej:+.4f}",
                    "psnr_ref_db": f"{psnr_ref:.4f}", "psnr_db": f"{psnr:.4f}",
                    "perdida_psnr_db": f"{psnr_ref - psnr:+.4f}",
                    "mse_ref": f"{float(np.mean(mr['mse'][masc])):.6e}", "mse": f"{float(np.mean(me['mse'][masc])):.6e}",
                    "dif_max_salida_vs_ref": f"{float(np.max(np.abs(ye[masc] - yr[masc]))):.3e}",
                    "sha_engine_16": e["engine"]["sha256"][:16], "version": VERSION}
            filas.append(fila)
            linea.append(f"{g}:{mej_ref - mej:+.4f}")
        print(f"  {clave:38s} L (dB) " + " ".join(linea), flush=True)
        if args.particion == "test" and oficial:
            ident = {"modelo": f"unet{ancho}", "tamano_bc": ancho, "kd": kd, "runtime": "tensorrt",
                     "precision": e["precision"], "seed": seed, "particion": "test"}
            calidad.escribir_calidad(calidad.filas_calidad(ident, me, s), CALIDAD_CSV)

    escribir_variantes(filas)
    print(f"\nescrito {VARIANTES}" + (f" y filas oficiales en {CALIDAD_CSV}" if args.particion == "test" else ""))

    # --- avisos (R2 en test; informativos en val)
    glob = [f for f in filas if f["snr_grupo"] == "todos"]
    for f in filas:
        if float(f["perdida_db"]) > 0.03:
            print(f"  AVISO L > 0,03 dB: {f['engine']} grupo {f['snr_grupo']}: {f['perdida_db']} dB")
    parada = False
    if args.particion == "test":
        for f in glob:
            if f["precision"] == "int8" and float(f["perdida_db"]) > 0.5:
                if es_candidato(man[f["engine"]], seleccion):
                    print(f"  PARADA 2: {f['engine']} pierde {f['perdida_db']} dB (> 0,5 dB)")
                    parada = True
                else:
                    print(f"  R2 informativo (descartado en val, D100): {f['engine']} pierde {f['perdida_db']} dB")
        for f in filas:
            if f["snr_grupo"] != "todos" and f["precision"] == "int8" and float(f["perdida_db"]) > 0.5 \
                    and es_candidato(man[f["engine"]], seleccion):
                print(f"  AVISO R2 por grupo (no para): {f['engine']} grupo {f['snr_grupo']}: {f['perdida_db']} dB")
            if f["precision"] == "fp16":
                ok = float(f["perdida_db"]) < 0.1
                print(f"  criterio FP16 (< 0,1 dB): {f['engine']} {f['perdida_db']} dB -> {'CUMPLE' if ok else 'NO CUMPLE'}")

    if args.seleccion_r1:
        metodos = sorted({man[c].get("metodo") for c in claves if man[c]["precision"] == "int8"} - {None})
        for metodo in metodos:
            if metodo in seleccion and not args.forzar_seleccion:
                print(f"  R1 {metodo}: ya elegido ({seleccion[metodo]['elegido']}); no se sobrescribe")
                continue
            r = aplicar_r1(leer_variantes(), metodo)
            seleccion[metodo] = r
            print(f"\n  R1 {metodo}: elegido '{r['elegido']}' ({r['criterio_aplicado']})")
            for c, st in sorted(r["estadisticos"].items()):
                print(f"     {c:10s} L_val media {st['media']:+.4f} dB | máxima {st['maxima']:+.4f} dB")
        SELECCION.parent.mkdir(parents=True, exist_ok=True)
        ce.escribir_atomico(SELECCION, (json.dumps(seleccion, indent=2, ensure_ascii=False) + "\n").encode())
        print(f"  escrito {SELECCION}")
    if parada:
        print(f"[{VERSION}] PARADA 2 activada: PARA y espera decisión.")
        return 5
    print(f"[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
