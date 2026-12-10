#!/usr/bin/env python3
"""
EXP-P3 · Paso 9 · Figuras a partir de los CSV de resultados (no necesita la Jetson ni los datos .npy).
Marcador de versión: EXP-P3-paso9-v1

Lee de P3/resultados/:  P3_paso7_calidad_agregada.csv, P3_paso7_diferencias_kd.csv, P3_paso6_resumen.csv
Escribe en P3/resultados/figuras/:  P3_fig1..fig4 en PNG (200 dpi) y PDF (vectorial).
  fig1  Mejora de SNR en test según el SNR de entrada (absoluta y relativa al Wiener ciego)
  fig2  Efecto del KD por semilla (mejora con KD menos sin KD, mismo ancho y semilla), test global
  fig3  Barrido de alfa y beta en validación (ancho 4, semilla 1)
  fig4  Mejora global en test frente al número de parámetros
Colores: ancho de la red (azul w64, naranja w16, turquesa w4; gris = Wiener); tipo de KD (violeta = respuesta, verde = AKD).
Paleta validada con el validador de dataviz (adyacentes, CVD y visión normal: PASS).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

VERSION = "EXP-P3-paso9-v1"
DIR_P3 = Path(__file__).resolve().parent
RES = DIR_P3 / "resultados"
OUT = RES / "figuras"

C_W64, C_W16, C_W4 = "#257de0", "#f47230", "#00b894"
C_RESP, C_AKD = "#6a4ce2", "#008a17"
GRIS = "#666666"
GRIS_CLARO = "#e3e3e3"
TEXTO = "#191919"
PARAMS = {"unet4": 67_566, "unet16": 1_070_898, "unet64": 17_093_826}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": TEXTO, "axes.labelcolor": GRIS,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.edgecolor": GRIS_CLARO, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIS_CLARO,
    "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.facecolor": "white", "legend.frameon": False, "axes.titlesize": 10.5, "axes.titleweight": "normal",
    "axes.titlelocation": "left", "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})
LW, MS = 1.6, 6.5   # 2 px de línea y marcadores >= 8 px aprox.


def leer(nombre):
    ruta = RES / nombre
    if not ruta.exists():
        print(f"ERROR: falta {ruta}. PARA.")
        sys.exit(2)
    with open(ruta, newline="") as fh:
        return list(csv.DictReader(fh))


def guardar(fig, nombre):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{nombre}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"escrito {OUT / nombre}.png / .pdf")


def tabla_calidad(filas):
    d = {}
    for r in filas:
        d[(r["modelo"], r["kd"], r["snr_grupo"])] = (float(r["mejora_snr_media_db"]), float(r["mejora_snr_std_semillas_db"]))
    return d


SNRS = ["0", "5", "10", "15", "20"]


def fig1(q):
    series = [("Wiener ciego", ("clasico", "no"), GRIS, "--", "x"),
              ("w4 sin KD", ("unet4", "no"), C_W4, "-", "o"),
              ("w16 sin KD", ("unet16", "no"), C_W16, "-", "o"),
              ("w64 (teacher)", ("unet64", "no"), C_W64, "-", "o")]
    x = [int(s) for s in SNRS]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    wi = [q[("clasico", "no", s)][0] for s in SNRS]
    for nombre, (m, kd), col, ls, mk in series:
        y = [q[(m, kd, s)][0] for s in SNRS]
        sd = [q[(m, kd, s)][1] for s in SNRS]
        ax[0].plot(x, y, color=col, ls=ls, lw=LW, marker=mk, ms=MS, mec="white", mew=1.2, label=nombre)
        dif = [a - b for a, b in zip(y, wi)]
        if m == "clasico":
            ax[1].axhline(0, color=GRIS, ls="--", lw=LW)
        else:
            ax[1].errorbar(x, dif, yerr=sd, color=col, lw=LW, marker=mk, ms=MS, mec="white", mew=1.2, capsize=3,
                           elinewidth=1, label=nombre)
    ax[0].set_title("Mejora de SNR en test según el SNR de entrada")
    ax[1].set_title("Diferencia con el Wiener ciego")
    ax[0].set_ylabel("Mejora de SNR (dB)")
    ax[1].set_ylabel("Mejora de SNR menos la del Wiener (dB)")
    for a in ax:
        a.set_xlabel("SNR de entrada (dB)")
        a.set_xticks(x)
    ax[0].legend(loc="upper right", fontsize=8.5)
    fig.text(0.01, -0.03, "Media de 3 semillas por modelo; barras en el panel derecho = desviación típica entre semillas. "
             "5000 ejemplos de test (1000 por SNR).", fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar(fig, "P3_fig1_mejora_snr")


def fig2(dif):
    filas = [r for r in dif if r["snr_grupo"] == "todos"]
    orden = [("16", "resp"), ("16", "akd"), ("4", "resp"), ("4", "akd")]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axhline(0, color=GRIS, lw=1.2)
    for i, (w, kd) in enumerate(orden):
        r = next(r for r in filas if r["ancho"] == w and r["kd"] == kd)
        col = C_RESP if kd == "resp" else C_AKD
        vals = [float(v) for v in r["dif_por_semilla_db"].split()]
        media = float(r["dif_media_db"])
        ax.scatter([i - 0.06 + 0.06 * k for k in range(3)], vals, s=46, color=col, edgecolor="white", linewidth=1.3, zorder=3)
        ax.plot([i - 0.22, i + 0.22], [media, media], color=TEXTO, lw=1.6, zorder=4)
        ax.text(i, 0.185, f"{r['semillas_con_mejora']} semillas\ncon mejora", ha="center", va="top", fontsize=8.5, color=GRIS)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"w{w}\n{'KD respuesta' if kd == 'resp' else 'AKD'}" for w, kd in orden])
    ax.set_ylim(-0.14, 0.2)
    ax.set_ylabel("Mejora con KD menos sin KD (dB)")
    ax.set_title("Efecto del KD en test (SNR de entrada 0 a 20 dB, global)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C_RESP, mec="white", ms=7, label="KD de respuesta (alfa 0,3)"),
                       Line2D([], [], marker="o", ls="", color=C_AKD, mec="white", ms=7, label="AKD (beta 0,03)"),
                       Line2D([], [], color=TEXTO, lw=1.6, label="media de las 3 semillas")],
              loc="lower left", fontsize=8.5)
    fig.text(0.01, -0.03, "Un punto por semilla (misma semilla con y sin KD). Con 3 semillas no se declara significativo ningún efecto.",
             fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar(fig, "P3_fig2_efecto_kd")


def fig3(res):
    def val(ancho, kd, alfa=None, beta=None):
        for r in res:
            if r["ancho"] == ancho and r["kd"] == kd and r["seed"] == "1":
                if kd == "resp" and abs(float(r["alfa"]) - alfa) > 1e-9:
                    continue
                if kd == "akd" and abs(float(r["beta"]) - beta) > 1e-9:
                    continue
                return float(r["mejor_mse_val"])
        return None
    base = val("4", "no")
    alfas = [0.3, 0.5, 0.7]
    betas = [0.03, 0.1, 0.3]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for a, xs, ys, col, tit, xl in ((ax[0], alfas, [val("4", "resp", alfa=x) for x in alfas], C_RESP, "KD de respuesta", "alfa (peso del teacher)"),
                                   (ax[1], betas, [val("4", "akd", beta=x) for x in betas], C_AKD, "AKD", "beta (peso de los mapas de atención)")):
        a.plot(xs, ys, color=col, lw=LW, marker="o", ms=MS, mec="white", mew=1.2)
        a.axhline(base, color=GRIS, ls="--", lw=LW)
        a.set_title(tit)
        a.set_xlabel(xl)
        a.set_xticks(xs)
        a.text(xs[0], base, "sin KD ", ha="left", va="bottom", fontsize=8.5, color=GRIS)
    ax[0].set_ylabel("MSE de validación (mejor época)")
    fig.suptitle("Barrido de hiperparámetros del KD (ancho 4, semilla 1, validación)", x=0.01, ha="left", fontsize=10.5)
    fig.text(0.01, -0.03, "Una sola semilla por punto; los valores elegidos (alfa 0,3 y beta 0,03) están en el borde de la rejilla.",
             fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar(fig, "P3_fig3_barrido_kd")


def fig4(q):
    cfg = [("unet64", "no", C_W64, "o"), ("unet16", "no", C_W16, "o"), ("unet16", "resp", C_W16, "^"), ("unet16", "akd", C_W16, "s"),
           ("unet4", "no", C_W4, "o"), ("unet4", "resp", C_W4, "^"), ("unet4", "akd", C_W4, "s")]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    wi = q[("clasico", "no", "todos")][0]
    ax.axhline(wi, color=GRIS, ls="--", lw=LW)
    ax.text(2.8e7, wi + 0.03, "Wiener ciego", fontsize=8.5, color=GRIS, va="bottom", ha="right")
    for m, kd, col, mk in cfg:
        y, sd = q[(m, kd, "todos")]
        despl = {"no": 0.86, "resp": 1.0, "akd": 1.16}[kd] if m != "unet64" else 1.0
        ax.errorbar(PARAMS[m] * despl, y, yerr=sd, color=col, marker=mk, ms=MS + 1, mec="white", mew=1.2, capsize=3, elinewidth=1, ls="")
    ax.set_xscale("log")
    ax.set_xlabel("Parámetros (escala logarítmica)")
    ax.set_ylabel("Mejora de SNR global en test (dB)")
    ax.set_title("Mejora global en test según el tamaño del modelo")
    ax.set_xlim(4e4, 3e7)
    for m, txt in (("unet4", "w4"), ("unet16", "w16"), ("unet64", "w64")):
        ax.annotate(txt, (PARAMS[m], 6.18), ha="center", fontsize=9, color=GRIS)
    ax.set_ylim(5.1, 6.28)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GRIS, mec="white", ms=7, label="sin KD"),
                       Line2D([], [], marker="^", ls="", color=GRIS, mec="white", ms=7, label="KD de respuesta"),
                       Line2D([], [], marker="s", ls="", color=GRIS, mec="white", ms=7, label="AKD")], loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=8.5)
    fig.text(0.01, -0.03, "Media de 3 semillas; barras = desviación típica entre semillas. Color = ancho (como en la figura 1).",
             fontsize=8, color=GRIS)
    fig.tight_layout()
    guardar(fig, "P3_fig4_calidad_vs_parametros")


def main():
    print(f"[{VERSION}] matplotlib {matplotlib.__version__}")
    q = tabla_calidad(leer("P3_paso7_calidad_agregada.csv"))
    fig1(q)
    fig2(leer("P3_paso7_diferencias_kd.csv"))
    fig3(leer("P3_paso6_resumen.csv"))
    fig4(q)
    print(f"[{VERSION}] OK: 4 figuras en {OUT}")


if __name__ == "__main__":
    main()
