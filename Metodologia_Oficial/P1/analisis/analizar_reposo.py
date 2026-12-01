#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P1 · Paso 7 · Análisis de las medidas de reposo.

Lee (rutas relativas a la carpeta P1):
  resultados/reposo.csv              una fila por medida (perfil x repetición)
  resultados/prueba_ventilador.csv   prueba del ventilador en VDD_IN (bloque 0)
Genera:
  resultados/reposo_resumen.csv      media ± desviación ENTRE repeticiones por perfil
  analisis/EXP-P1_resultados.md      tablas y comprobación de los criterios de aceptación
  analisis/EXP-P1_reposo.png         gráfico de VDD_IN en reposo por perfil (si hay matplotlib)

Ningún número se escribe a mano: todo sale de los CSV.
Criterios (fase P1):
  C1  los 5 perfiles se aplican y verifican (valido_inicio = valido_fin = 1 en todas las medidas)
  C2  la variación de la potencia en reposo entre repeticiones es < 5 % de la media (CV de VDD_IN)
  C3  orden esperado en reposo: MAXN >= 25W >= 15W >= 7W
"""
import argparse
import statistics
import sys
from pathlib import Path

import csv

ORDEN = ["MAXN", "25W", "15W", "7W", "NANO_EMU"]
RAILES = [("vdd_in_media_mw", "VDD_IN"), ("vdd_cpu_gpu_cv_media_mw", "VDD_CPU_GPU_CV"),
          ("vdd_soc_media_mw", "VDD_SOC")]


def leer_csv(ruta):
    with open(ruta, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ms(valores):
    v = [x for x in valores if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description="Análisis de reposo EXP-P1")
    ap.add_argument("--raiz", default=str(Path(__file__).resolve().parent.parent),
                    help="carpeta P1 (por defecto, la carpeta padre de analisis/)")
    ap.add_argument("--umbral-cv", type=float, default=5.0)
    a = ap.parse_args()
    raiz = Path(a.raiz)
    filas = leer_csv(raiz / "resultados" / "reposo.csv")

    # ---- Resumen por perfil (entre repeticiones)
    resumen = []
    for p in ORDEN:
        f = [r for r in filas if r["perfil"] == p]
        if not f:
            continue
        d = {"perfil": p, "n_repeticiones": len(f)}
        for col, nombre in RAILES:
            mu, sd = ms([num(r[col]) for r in f])
            d[f"{nombre}_media_mw"] = round(mu, 1)
            d[f"{nombre}_std_mw"] = round(sd, 1)
        d["VDD_IN_cv_entre_rep_pct"] = round(100 * d["VDD_IN_std_mw"] / d["VDD_IN_media_mw"], 2)
        d["VDD_IN_cv_intra_max_pct"] = max(num(r["vdd_in_cv_pct"]) for r in f)
        d["resto_mw"] = round(d["VDD_IN_media_mw"] - d["VDD_CPU_GPU_CV_media_mw"] - d["VDD_SOC_media_mw"], 1)
        mu_t, _ = ms([num(r["temp_tj_media_c"]) for r in f])
        d["tj_media_c"] = round(mu_t, 1)
        d["tj_max_c"] = max(num(r["temp_tj_max_c"]) for r in f)
        mu_ram, _ = ms([num(r["ram_usada_media_mb"]) for r in f])
        d["ram_media_mb"] = round(mu_ram)
        d["emc_mhz"] = "/".join(sorted({r["emc_mhz_tegrastats"] for r in f}))
        d["gpu_mhz"] = "/".join(sorted({r["gpu_mhz_tegrastats"] for r in f}))
        d["n_muestras_min"] = min(int(r["n_muestras"]) for r in f)
        d["carga_1min_max"] = max(num(r["carga_1min"]) for r in f)
        d["validas"] = sum(1 for r in f if r["valido_inicio"] == "1" and r["valido_fin"] == "1")
        d["escritorio"] = "/".join(sorted({r["escritorio"] for r in f}))
        resumen.append(d)

    with open(raiz / "resultados" / "reposo_resumen.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(resumen[0].keys()))
        w.writeheader()
        w.writerows(resumen)

    R = {d["perfil"]: d for d in resumen}

    # ---- Criterios
    c1 = all(d["validas"] == d["n_repeticiones"] for d in resumen) and len(resumen) == 5
    c2 = all(d["VDD_IN_cv_entre_rep_pct"] < a.umbral_cv for d in resumen)
    seq = [R[p]["VDD_IN_media_mw"] for p in ["MAXN", "25W", "15W", "7W"]]
    c3 = all(x >= y for x, y in zip(seq, seq[1:]))

    # ---- Prueba del ventilador
    vent = leer_csv(raiz / "resultados" / "prueba_ventilador.csv")
    v255 = [num(r["vdd_in_media_mw"]) for r in vent if r["pwm1"] == "255"]
    v0 = [num(r["vdd_in_media_mw"]) for r in vent if r["pwm1"] == "0"]

    # ---- Informe markdown
    L = []
    L.append("# EXP-P1 — Resultados del consumo en reposo (generado por analizar_reposo.py)\n")
    L.append("Condiciones: jetson_clocks activo, ventilador fijo (pwm1=255, zona tj-thermal desactivada), "
             "sin escritorio gráfico, 60 s de estabilización, 70 s de tegrastats a 100 ms, "
             "10 s iniciales descartados. Media ± desviación típica ENTRE las 3 repeticiones.\n")
    L.append("## Tabla 1. Potencia en reposo por perfil (mW)\n")
    L.append("| Perfil | n | VDD_IN | VDD_CPU_GPU_CV | VDD_SOC | Resto (IN−CPU_GPU_CV−SOC) | CV entre rep. VDD_IN (%) |")
    L.append("|---|---|---|---|---|---|---|")
    for d in resumen:
        L.append(f"| {d['perfil']} | {d['n_repeticiones']} | {d['VDD_IN_media_mw']:.1f} ± {d['VDD_IN_std_mw']:.1f} | "
                 f"{d['VDD_CPU_GPU_CV_media_mw']:.1f} ± {d['VDD_CPU_GPU_CV_std_mw']:.1f} | "
                 f"{d['VDD_SOC_media_mw']:.1f} ± {d['VDD_SOC_std_mw']:.1f} | {d['resto_mw']:.1f} | "
                 f"{d['VDD_IN_cv_entre_rep_pct']:.2f} |")
    L.append("\n## Tabla 2. Condiciones durante la medida\n")
    L.append("| Perfil | tj media (°C) | tj máx (°C) | RAM usada (MB) | EMC tegrastats (MHz) | GPU tegrastats (MHz) | muestras mín. | carga 1 min máx. | válidas inicio y fin |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for d in resumen:
        L.append(f"| {d['perfil']} | {d['tj_media_c']} | {d['tj_max_c']} | {d['ram_media_mb']} | {d['emc_mhz']} | "
                 f"{d['gpu_mhz']} | {d['n_muestras_min']} | {d['carga_1min_max']} | {d['validas']}/{d['n_repeticiones']} |")
    L.append("\n## Tabla 3. Prueba del ventilador en VDD_IN (perfil 7W, fases de 40 s en orden 255, 0, 255, 0)\n")
    L.append("| Fase | pwm1 | VDD_IN (mW) | tj media (°C) |")
    L.append("|---|---|---|---|")
    for r in vent:
        L.append(f"| {r['repeticion']} | {r['pwm1']} | {num(r['vdd_in_media_mw']):.1f} ± {num(r['vdd_in_std_mw']):.1f} | {r['temp_tj_media_c']} |")
    if v255 and v0:
        L.append(f"\nMedia pwm 255: {statistics.mean(v255):.1f} mW · media pwm 0: {statistics.mean(v0):.1f} mW · "
                 f"diferencia (0 − 255): {statistics.mean(v0) - statistics.mean(v255):+.1f} mW\n")
    L.append("## Diferencias entre perfiles (VDD_IN medio, mW)\n")
    pares = [("MAXN", "25W"), ("25W", "15W"), ("15W", "7W"), ("7W", "NANO_EMU")]
    for x, y in pares:
        dx = R[x]["VDD_IN_media_mw"] - R[y]["VDD_IN_media_mw"]
        dc = R[x]["VDD_CPU_GPU_CV_media_mw"] - R[y]["VDD_CPU_GPU_CV_media_mw"]
        ds = R[x]["VDD_SOC_media_mw"] - R[y]["VDD_SOC_media_mw"]
        L.append(f"- {x} − {y}: VDD_IN {dx:+.1f} | CPU_GPU_CV {dc:+.1f} | SOC {ds:+.1f}")
    L.append("\n## Criterios de aceptación\n")
    L.append(f"- C1 · 5 perfiles aplicados y verificados en todas las medidas: {'CUMPLE' if c1 else 'NO CUMPLE'}")
    L.append(f"- C2 · CV de VDD_IN entre repeticiones < {a.umbral_cv:g} % en todos los perfiles "
             f"(máximo {max(d['VDD_IN_cv_entre_rep_pct'] for d in resumen):.2f} %): {'CUMPLE' if c2 else 'NO CUMPLE'}")
    L.append(f"- C3 · Orden MAXN ≥ 25W ≥ 15W ≥ 7W en reposo ({' ≥ '.join(f'{v:.1f}' for v in seq)} mW): "
             f"{'CUMPLE' if c3 else 'NO CUMPLE'}")
    texto = "\n".join(L) + "\n"
    (raiz / "analisis" / "EXP-P1_resultados.md").write_text(texto)
    print(texto)

    # ---- Gráfico
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        x = range(len(resumen))
        cpu = [d["VDD_CPU_GPU_CV_media_mw"] / 1000 for d in resumen]
        soc = [d["VDD_SOC_media_mw"] / 1000 for d in resumen]
        resto = [d["resto_mw"] / 1000 for d in resumen]
        ax.bar(x, cpu, label="VDD_CPU_GPU_CV", color="#4C78A8")
        ax.bar(x, soc, bottom=cpu, label="VDD_SOC", color="#72B7B2")
        ax.bar(x, resto, bottom=[c + s for c, s in zip(cpu, soc)], label="Resto (VDD_IN − raíles)", color="#BAB0AC")
        ax.errorbar(x, [d["VDD_IN_media_mw"] / 1000 for d in resumen],
                    yerr=[d["VDD_IN_std_mw"] / 1000 for d in resumen], fmt="none", ecolor="black", capsize=4)
        for i, d in enumerate(resumen):
            ax.text(i, d["VDD_IN_media_mw"] / 1000 + 0.15, f"{d['VDD_IN_media_mw'] / 1000:.2f} W",
                    ha="center", fontsize=9)
        ax.set_xticks(list(x), [d["perfil"] for d in resumen])
        ax.set_ylabel("Potencia en reposo (W)")
        ax.set_title("EXP-P1 · Potencia en reposo por perfil (VDD_IN, media de 3 repeticiones)")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(raiz / "analisis" / "EXP-P1_reposo.png", dpi=200)
        print(f"Gráfico: {raiz / 'analisis' / 'EXP-P1_reposo.png'}")
    except ImportError:
        print("matplotlib no disponible: no se genera el gráfico.")
    return 0 if (c1 and c2 and c3) else 1


if __name__ == "__main__":
    sys.exit(main())
