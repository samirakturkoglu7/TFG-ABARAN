#!/usr/bin/env python3
"""
potencia_resumen.py (v2)
========================
Une, por modo de potencia, entrenamiento (events.jsonl y json), tegrastats y latencia.

Nombres en results/:
  idle_<ID>.tegra                  reposo, intervalo nominal 500 ms
  pw<ID>_r<R>.events.jsonl/.json/.tegra   entrenamiento, intervalo nominal 200 ms
  lat<ID>_r<R>.txt                 salida de benchmark_docker_latency.py

Cambios respecto a v1:
  - El intervalo real se calcula con los timestamps del log (no se asume el nominal).
  - Se estiman tiempos finos por muestra y se calcula la energia dentro de la ventana de
    entrenamiento (train_start_wall..train_end_wall del .json), ademas de la de ejecucion completa.
  - CPU, GPU y temperatura se promedian en la ventana de entrenamiento.
  - GR3D_FREQ se lee aunque no traiga @frecuencia.
  - Se anade temperatura al inicio de la ejecucion (sesgo termico/de orden).
Salida: results/potencia_resumen.csv, results/potencia_latencia.csv y tablas en consola.
"""
import csv
import glob
import json
import os
import re
import statistics
import sys
import time

D = sys.argv[1] if len(sys.argv) > 1 else "results"
DT_RUN = 0.2
DT_IDLE = 0.5
MODES = {"0": "15W", "1": "25W", "2": "MAXN_SUPER", "3": "7W"}
WARN = []

RE_TS = re.compile(r"^(\d\d)-(\d\d)-(\d{4}) (\d\d):(\d\d):(\d\d)")
RE_VDD = re.compile(r"VDD_IN (\d+)mW")
RE_CPU = re.compile(r"CPU \[([^\]]*)\]")
RE_CORE = re.compile(r"(\d+)%@(\d+)")
RE_GPU = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+))?")
RE_TJ = re.compile(r"tj@([\d.]+)C")
RE_LAT = re.compile(r"Latencia Media \(BS=1\):\s*([\d.]+)\s*ms\s*\(\D{0,3}([\d.]+)\s*ms\)")


def parse_tegra(path, nominal):
    """Devuelve (muestras, dt_real, tiempos_ok). Cada muestra: dict con vdd, cpu, gpu_util, gpu_freq, tj, t."""
    S = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = RE_VDD.search(line)
                if not m:
                    continue
                s = {"vdd": int(m.group(1)), "stamp": None, "t": None, "cpu": None,
                     "gpu_util": None, "gpu_freq": None, "tj": None}
                ts = RE_TS.match(line)
                if ts:
                    mo, d, y, H, M, Sx = map(int, ts.groups())
                    try:
                        s["stamp"] = time.mktime((y, mo, d, H, M, Sx, 0, 0, -1))
                    except (ValueError, OverflowError):
                        pass
                c = RE_CPU.search(line)
                if c:
                    fr = [int(b) for _, b in RE_CORE.findall(c.group(1))]
                    s["cpu"] = max(fr) if fr else None
                g = RE_GPU.search(line)
                if g:
                    s["gpu_util"] = int(g.group(1))
                    s["gpu_freq"] = int(g.group(2)) if g.group(2) else None
                t = RE_TJ.search(line)
                if t:
                    s["tj"] = float(t.group(1))
                S.append(s)
    except OSError:
        return None, nominal, False
    if not S:
        return None, nominal, False
    st = [s["stamp"] for s in S]
    n = len(S)
    if n >= 10 and all(x is not None for x in st):
        b = [i for i in range(1, n) if st[i] != st[i - 1]]
        if len(b) >= 2:
            i1, i2 = b[0], b[-1]
            dt = (st[i2] - st[i1]) / (i2 - i1)
            if 0.5 * nominal < dt < 2 * nominal:
                for i, s in enumerate(S):
                    s["t"] = st[i1] + (i - i1) * dt + dt / 2
                return S, dt, True
    return S, nominal, False


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 2) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.stdev(xs), 2) if len(xs) > 1 else None


# ---- reposo ----------------------------------------------------------------
idle = {}
for p in sorted(glob.glob(os.path.join(D, "idle_*.tegra"))):
    mode = os.path.basename(p)[len("idle_"):-len(".tegra")]
    S, dt, ok = parse_tegra(p, DT_IDLE)
    if S:
        v = [s["vdd"] for s in S][6:] or [s["vdd"] for s in S]
        idle[mode] = {"mW": statistics.mean(v), "tj": mean([s["tj"] for s in S]), "n": len(S), "dt": dt, "ok": ok}
        if abs(dt - DT_IDLE) > 0.1 * DT_IDLE:
            WARN.append(f"idle_{mode}: intervalo real {dt:.3f} s frente a {DT_IDLE} nominal")

# ---- entrenamiento -----------------------------------------------------------
rows = []
for ev in sorted(glob.glob(os.path.join(D, "pw*_r*.events.jsonl"))):
    tag = os.path.basename(ev)[: -len(".events.jsonl")]
    m = re.match(r"pw(\d)_r(\d+)$", tag)
    if not m:
        continue
    mode, seed = m.group(1), int(m.group(2))
    events = [json.loads(line) for line in open(ev) if line.strip()]
    res_path = os.path.join(D, tag + ".json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else None
    epochs = [e for e in events if e["stage"].startswith("epoch_")]
    anon = [e[k] for e in events for k in ("cg_anon_peak_sampled_mb", "cg_anon_mb") if e.get(k) is not None]
    S, dt, tok = parse_tegra(os.path.join(D, tag + ".tegra"), DT_RUN)

    row = {
        "tag": tag, "mode_id": mode, "mode": MODES.get(mode, mode), "seed": seed,
        "status": (res or {}).get("status", "killed"),
        "val_acc": (res or {}).get("final_val_acc", epochs[-1].get("val_acc") if epochs else None),
        "train_s": (res or {}).get("train_time_s"),
        "t_end_s": epochs[-1]["t"] if epochs else None,
        "anon_peak_mb": max(anon) if anon else None,
    }
    if S:
        n = len(S)
        idle_mW = idle[mode]["mW"] if mode in idle else None
        e_run = sum(s["vdd"] for s in S) * dt / 1000.0
        row.update({
            "log_samples": n, "dt_real_s": round(dt, 3), "log_s": round(n * dt, 1),
            "tj_start_C": S[0]["tj"],
            "energy_run_J": round(e_run, 1),
            "energy_run_net_J": round(e_run - idle_mW * n * dt / 1000.0, 1) if idle_mW else None,
            "max_VDD_IN_mW": max(s["vdd"] for s in S),
        })
        if abs(dt - DT_RUN) > 0.1 * DT_RUN:
            WARN.append(f"{tag}: intervalo real {dt:.3f} s frente a {DT_RUN} nominal")
        W = S  # ventana: por defecto, todo el log
        win = False
        a, b = (res or {}).get("train_start_wall"), (res or {}).get("train_end_wall")
        if a and b and tok:
            if S[0]["t"] - 1 <= a and b <= S[-1]["t"] + 1:
                W = [s for s in S if a <= s["t"] <= b]
                win = bool(W)
            else:
                WARN.append(f"{tag}: la ventana de entrenamiento no cae dentro del log (zona horaria o formato de fecha)")
        elif a and b:
            WARN.append(f"{tag}: sin timestamps utilizables en el log; sin ventana de entrenamiento")
        if not win:
            W = []
        if W:
            ew = sum(s["vdd"] for s in W) * dt / 1000.0
            row.update({
                "win_s": round(len(W) * dt, 1),
                "avg_train_VDD_IN_mW": round(statistics.mean(s["vdd"] for s in W)),
                "energy_train_J": round(ew, 1),
                "energy_train_net_J": round(ew - idle_mW * len(W) * dt / 1000.0, 1) if idle_mW else None,
                "cpu_fmax_avg_MHz": mean([s["cpu"] for s in W]),
                "gpu_util_avg_pct": mean([s["gpu_util"] for s in W]),
                "gpu_freq_avg_MHz": mean([s["gpu_freq"] for s in W]),
                "tj_max_C": max([s["tj"] for s in W if s["tj"] is not None], default=None),
            })
    rows.append(row)

# ---- latencia ------------------------------------------------------------------
lat_rows = []
for p in sorted(glob.glob(os.path.join(D, "lat*_r*.txt"))):
    tag = os.path.basename(p)[:-4]
    m = re.match(r"lat(\d)_r(\d+)$", tag)
    if not m:
        continue
    l = RE_LAT.search(open(p, errors="replace").read())
    if l:
        lat_rows.append({"tag": tag, "mode_id": m.group(1), "mode": MODES.get(m.group(1), m.group(1)),
                         "rep": int(m.group(2)), "lat_mean_ms": float(l.group(1)), "lat_std_ms": float(l.group(2))})
    else:
        WARN.append(f"{tag}: no se pudo leer la latencia")


def write_csv(path, data):
    if not data:
        return
    cols = []
    for r in data:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(data)


write_csv(os.path.join(D, "potencia_resumen.csv"), rows)
write_csv(os.path.join(D, "potencia_latencia.csv"), lat_rows)

# ---- consola ---------------------------------------------------------------------
print("Reposo por modo (VDD_IN medio, tj, muestras, intervalo real):")
for mode in sorted(idle):
    i = idle[mode]
    print(f"  modo {mode} {MODES.get(mode, ''):<11} {i['mW']:.0f} mW   tj {i['tj']} C   n={i['n']}  dt={i['dt']:.3f}s{'' if i['ok'] else ' (nominal)'}")

print("\nEntrenamiento por modo (media sobre semillas; entre parentesis la desviacion).")
print("train_s y win_s deben coincidir (ventana de tegrastats frente a tiempo medido en el script).")
hdr = ["modo", "n", "ok", "train_s", "win_s", "avg_W", "E_train_J", "E_neta_J", "E_run_J", "cpu_MHz",
       "gpu_%", "gpu_MHz", "tj_ini", "tj_max", "anon_MB", "acc"]
print("  " + "  ".join(f"{h:>11}" for h in hdr))
for mode in sorted({r["mode_id"] for r in rows}):
    g = [r for r in rows if r["mode_id"] == mode]
    ok = [r for r in g if r["status"] == "ok"]

    def col(key):
        vals = [r[key] for r in ok if r.get(key) is not None]
        return (mean(vals), sd(vals))

    def fmt(t):
        return "-" if t[0] is None else (f"{t[0]}" if t[1] is None else f"{t[0]} ({t[1]})")

    avgw = [r["avg_train_VDD_IN_mW"] / 1000 for r in ok if r.get("avg_train_VDD_IN_mW")]
    cells = [f"{mode} {MODES.get(mode, '')}", str(len(g)), str(len(ok)), fmt(col("train_s")), fmt(col("win_s")),
             fmt((mean(avgw), sd(avgw))), fmt(col("energy_train_J")), fmt(col("energy_train_net_J")),
             fmt(col("energy_run_J")), fmt(col("cpu_fmax_avg_MHz")), fmt(col("gpu_util_avg_pct")),
             fmt(col("gpu_freq_avg_MHz")), fmt(col("tj_start_C")), fmt(col("tj_max_C")),
             fmt(col("anon_peak_mb")), fmt(col("val_acc"))]
    print("  " + "  ".join(f"{c:>11}" for c in cells))

print("\nLatencia de inferencia (batch 1) por modo:")
for mode in sorted({r["mode_id"] for r in lat_rows}):
    g = [r["lat_mean_ms"] for r in lat_rows if r["mode_id"] == mode]
    print(f"  modo {mode} {MODES.get(mode, ''):<11} n={len(g)}  media {mean(g)} ms  rango {min(g)} a {max(g)} ms")

if any(r.get("gpu_freq_avg_MHz") is None for r in rows if r.get("log_samples")):
    WARN.append("frecuencia de GPU ausente en tegrastats: hay que leerla de sysfs (devfreq)")
if WARN:
    print("\nAVISOS:")
    for w in sorted(set(WARN)):
        print("  -", w)
print(f"\nEscrito: {os.path.join(D, 'potencia_resumen.csv')}, {os.path.join(D, 'potencia_latencia.csv')}")
