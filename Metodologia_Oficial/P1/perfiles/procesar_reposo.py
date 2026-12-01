#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P1 · Procesa un log crudo de tegrastats y añade una fila a un CSV de resultados.

- Descarta los primeros --descartar segundos (transitorio inicial).
- Calcula media y desviación típica (muestral) de VDD_IN, VDD_CPU_GPU_CV y VDD_SOC (mW).
- Temperatura tj media y máxima, temperatura máxima de cualquier sensor, RAM usada media.
- Extrae la frecuencia del EMC y de la GPU que informa tegrastats (moda), como comprobación
  cruzada del perfil durante la medida.
Solo lee el log y escribe el CSV. No toca el sistema.

Formato esperado de cada línea (verificado en el paso 1):
  12-01-2026 13:58:42 RAM 1614/7620MB ... EMC_FREQ 4%@665 GR3D_FREQ 31%@[306] ... cpu@41.531C ...
  tj@43.718C VDD_IN 3408mW/3408mW VDD_CPU_GPU_CV 405mW/405mW VDD_SOC 1095mW/1095mW
  (en cada raíl: valor instantáneo / media acumulada; se usa el instantáneo)
"""
import argparse
import csv
import datetime
import statistics
import sys
from collections import Counter
from pathlib import Path
import re

RE_TS = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)")
RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
RE_TEMP = re.compile(r"(\w+)@(-?\d+(?:\.\d+)?)C\b")
RE_EMC = re.compile(r"EMC_FREQ \d+%@(\d+)")
RE_GPU = re.compile(r"GR3D_FREQ \d+%@\[?(\d+)")
RAILES = ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC")
RE_RAIL = {r: re.compile(rf"\b{r} (\d+)mW/\d+mW") for r in RAILES}

COLUMNAS = [
    "perfil", "repeticion", "bloque", "fecha_inicio", "duracion_s", "descartados_s", "n_muestras",
    "vdd_in_media_mw", "vdd_in_std_mw", "vdd_in_cv_pct",
    "vdd_cpu_gpu_cv_media_mw", "vdd_cpu_gpu_cv_std_mw",
    "vdd_soc_media_mw", "vdd_soc_std_mw",
    "temp_tj_media_c", "temp_tj_max_c", "temp_max_c", "ram_usada_media_mb",
    "emc_mhz_tegrastats", "gpu_mhz_tegrastats",
    "carga_1min", "escritorio", "pwm1", "valido_inicio", "valido_fin", "log",
]


def parsear(ruta):
    muestras = []
    for linea in Path(ruta).read_text(errors="replace").splitlines():
        m = RE_TS.match(linea)
        if not m:
            continue
        s = {"t": datetime.datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S")}
        for r, rx in RE_RAIL.items():
            mm = rx.search(linea)
            s[r] = int(mm.group(1)) if mm else None
        mm = RE_RAM.search(linea)
        s["ram"] = int(mm.group(1)) if mm else None
        s["temps"] = {k: float(v) for k, v in RE_TEMP.findall(linea)}
        mm = RE_EMC.search(linea)
        s["emc"] = int(mm.group(1)) if mm else None
        mm = RE_GPU.search(linea)
        s["gpu"] = int(mm.group(1)) if mm else None
        if s["VDD_IN"] is not None:
            muestras.append(s)
    return muestras


def media_std(valores):
    v = [x for x in valores if x is not None]
    if len(v) < 2:
        return (v[0] if v else None), None
    return statistics.mean(v), statistics.stdev(v)


def moda(valores):
    v = [x for x in valores if x is not None]
    return Counter(v).most_common(1)[0][0] if v else None


def main():
    ap = argparse.ArgumentParser(description="Procesa un log de tegrastats y añade una fila al CSV.")
    ap.add_argument("--log", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--perfil", required=True)
    ap.add_argument("--repeticion", default="")
    ap.add_argument("--bloque", default="")
    ap.add_argument("--descartar", type=float, default=10.0, help="segundos iniciales a descartar")
    ap.add_argument("--min-muestras", type=int, default=400)
    ap.add_argument("--carga", default="")
    ap.add_argument("--escritorio", default="")
    ap.add_argument("--pwm1", default="")
    ap.add_argument("--valido-inicio", default="")
    ap.add_argument("--valido-fin", default="")
    a = ap.parse_args()

    todas = parsear(a.log)
    if not todas:
        print(f"ERROR: no hay muestras válidas en {a.log}")
        return 1
    t0 = todas[0]["t"]
    m = [s for s in todas if (s["t"] - t0).total_seconds() >= a.descartar]
    duracion = (todas[-1]["t"] - t0).total_seconds()

    fila = {"perfil": a.perfil, "repeticion": a.repeticion, "bloque": a.bloque,
            "fecha_inicio": t0.isoformat(), "duracion_s": round(duracion, 1),
            "descartados_s": a.descartar, "n_muestras": len(m)}
    for r, pref in zip(RAILES, ("vdd_in", "vdd_cpu_gpu_cv", "vdd_soc")):
        mu, sd = media_std([s[r] for s in m])
        fila[f"{pref}_media_mw"] = round(mu, 1) if mu is not None else ""
        fila[f"{pref}_std_mw"] = round(sd, 1) if sd is not None else ""
    fila["vdd_in_cv_pct"] = (round(100 * fila["vdd_in_std_mw"] / fila["vdd_in_media_mw"], 2)
                             if fila["vdd_in_std_mw"] != "" else "")
    tj = [s["temps"].get("tj") for s in m]
    mu_tj, _ = media_std(tj)
    fila["temp_tj_media_c"] = round(mu_tj, 2) if mu_tj is not None else ""
    fila["temp_tj_max_c"] = max(x for x in tj if x is not None) if any(x is not None for x in tj) else ""
    todas_t = [v for s in m for v in s["temps"].values()]
    fila["temp_max_c"] = max(todas_t) if todas_t else ""
    mu_ram, _ = media_std([s["ram"] for s in m])
    fila["ram_usada_media_mb"] = round(mu_ram, 1) if mu_ram is not None else ""
    fila["emc_mhz_tegrastats"] = moda([s["emc"] for s in m])
    fila["gpu_mhz_tegrastats"] = moda([s["gpu"] for s in m])
    fila.update({"carga_1min": a.carga, "escritorio": a.escritorio, "pwm1": a.pwm1,
                 "valido_inicio": a.valido_inicio, "valido_fin": a.valido_fin, "log": a.log})

    ruta_csv = Path(a.csv)
    nuevo = not ruta_csv.exists()
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        if nuevo:
            w.writeheader()
        w.writerow(fila)

    print(f"  {a.perfil} rep {a.repeticion}: n={len(m)} muestras (descartados {a.descartar:g} s) | "
          f"VDD_IN = {fila['vdd_in_media_mw']} ± {fila['vdd_in_std_mw']} mW (CV {fila['vdd_in_cv_pct']} %) | "
          f"CPU_GPU_CV = {fila['vdd_cpu_gpu_cv_media_mw']} mW | SOC = {fila['vdd_soc_media_mw']} mW | "
          f"tj {fila['temp_tj_media_c']} °C (máx {fila['temp_tj_max_c']}) | "
          f"EMC {fila['emc_mhz_tegrastats']} MHz | GPU {fila['gpu_mhz_tegrastats']} MHz")
    print(f"  Fila añadida a {ruta_csv}")
    if len(m) < a.min_muestras:
        print(f"AVISO: solo {len(m)} muestras (< {a.min_muestras}). Revisa el log.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
