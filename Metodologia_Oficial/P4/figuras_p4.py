#!/usr/bin/env python3
# VERSION: EXP-P4-paso10-v1
"""
EXP-P4 - Paso 10: figuras de P4 a partir de los CSV (ningún número escrito a mano).

Se ejecuta en el PC, dentro del repositorio: python3 Metodologia_Oficial/P4/figuras_p4.py
Entradas (Metodologia_Oficial/...):
  modelos/modelos_onnx.json                 runs representativos de P3
  P4/resultados/P4_calidad_variantes.csv    calidad en test (Paso 6)
  P4/resultados/P4_diag_sensibilidad.csv    diagnóstico por capa en validación (D95)
  engines/calib/<run>_mixto.json            capas excluidas en la cuantización mixta (D96), si existen
  P4/resultados/P4_paso8_memoria.csv        memoria de los engines (Paso 8)
  P4/resultados/P4_paso7_latencia.csv       latencia indicativa MAXN / 7W (Paso 7)
  P4/resultados/P4_paso8_medir.csv          medir_inferencia GPU y CPU (Paso 8)
Salidas: P4/figuras/F1..F6_*.png (150 ppp) y .pdf (vectorial, para la memoria).
Solo necesita matplotlib (sin numpy obligatorio).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

VERSION = "EXP-P4-paso10-v1"
MO = Path(__file__).resolve().parents[1]
RES = MO / "P4" / "resultados"
FIG = MO / "P4" / "figuras"

# Paleta categórica de referencia (orden fijo, validada en modo claro) y tintas de texto
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
COMA = FuncFormatter(lambda v, _: (f"{v:.10g}").replace(".", ","))


def num(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def leer(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def guardar(fig, nombre):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{nombre}.png")
    fig.savefig(FIG / f"{nombre}.pdf")
    plt.close(fig)
    print(f"  {nombre}.png / .pdf")


def representativos():
    j = json.loads((MO / "modelos" / "modelos_onnx.json").read_text(encoding="utf-8"))
    runs = [d["run"] for d in j["modelos"].values()]
    orden = {"unet64": 0, "unet16": 1, "unet4": 2}
    kd = {"no": 0, "resp": 1, "akd": 2}
    return sorted(runs, key=lambda r: (orden[r.split("_")[0]], kd[r.split("_")[1]]))


def etiqueta(run):
    ancho, kd = run.split("_")[0], run.split("_")[1]
    nombre = {"unet64": "w64 (teacher)", "unet16": "w16", "unet4": "w4"}[ancho]
    return nombre if ancho == "unet64" else f"{nombre} {({'no': 'sin KD', 'resp': 'KD resp.', 'akd': 'AKD'})[kd]}"


def L_test(filas, engine, grupo="todos"):
    for f in filas:
        if f["particion"] == "test" and f["engine"] == engine and f["snr_grupo"] == grupo:
            return float(f["perdida_db"])
    return None


# ---------------------------------------------------------------------------
def f1_perdida_por_precision(var, runs):
    """F1: L global en test por modelo y precisión (engines candidatos)."""
    series = [("FP32", "fp32"), ("TF32", "tf32"), ("FP16", "fp16"), ("INT8 implícito", "int8-entropia"),
              ("INT8 mixto (D96)", "qdq-mixto")]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    h = 0.15
    for k, (nom, suf) in enumerate(series):
        ys, xs = [], []
        for i, run in enumerate(runs):
            L = L_test(var, f"{run}_{suf}")
            if L is not None:
                ys.append(i + (k - 2) * h)
                xs.append(L)
        ax.barh(ys, xs, height=h * 0.86, color=C[k], label=nom)
        for y, x in zip(ys, xs):
            if abs(x) >= 0.05:
                ax.text(x + 0.008, y, num(x), va="center", fontsize=7, color=TXT)
    ax.axvline(0.5, color=TXT2, lw=1, ls="--")
    ax.text(0.495, -0.75, "límite INT8 (R2): 0,5 dB", ha="right", va="center", fontsize=7, color=TXT2)
    ax.axvline(0.1, color=TXT2, lw=0.8, ls=":")
    ax.text(0.105, -0.75, "límite FP16: 0,1 dB", ha="left", va="center", fontsize=7, color=TXT2)
    ax.axvline(0, color=TXT2, lw=0.8)
    ax.set_yticks(range(len(runs)), [etiqueta(r) for r in runs])
    ax.invert_yaxis()
    ax.set_ylim(len(runs) - 0.5, -1.0)
    ax.set_xlabel("Pérdida L de mejora de SNR frente a PyTorch FP32 (dB, test)")
    ax.xaxis.set_major_formatter(COMA)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=1)
    ax.set_title("Pérdida de calidad por precisión (test, 5000 señales)", loc="left")
    guardar(fig, "F1_perdida_por_precision")


def f2_perdida_por_snr(var, runs):
    """F2: L por grupo de SNR (test) de los INT8 candidatos con pérdida apreciable y de un INT8 implícito w16."""
    grupos = ["0", "5", "10", "15", "20"]
    w64 = next(r for r in runs if r.startswith("unet64"))
    w16 = next(r for r in runs if r.startswith("unet16_resp"))
    w4 = next(r for r in runs if r.startswith("unet4_no"))
    lineas = [(f"{etiqueta(w64)}, INT8 implícito", f"{w64}_int8-entropia"),
              (f"{etiqueta(w64)}, INT8 mixto", f"{w64}_qdq-mixto"),
              (f"{etiqueta(w16)}, INT8 mixto", f"{w16}_qdq-mixto"),
              (f"{etiqueta(w4)}, INT8 mixto", f"{w4}_qdq-mixto"),
              (f"{etiqueta(w16)}, INT8 implícito", f"{w16}_int8-entropia")]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = [int(g) for g in grupos]
    for k, (nom, eng) in enumerate(lineas):
        ys = [L_test(var, eng, g) for g in grupos]
        if None in ys:
            continue
        ax.plot(x, ys, color=C[k], lw=2, marker="o", ms=4.5, label=nom,
                markeredgecolor="white", markeredgewidth=1)
        if k in (0, 2, 3):
            ax.annotate(num(ys[-1]), (x[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7, color=TXT)
    ax.axhline(0.5, color=TXT2, lw=1, ls="--")
    ax.text(0.2, 0.52, "0,5 dB", fontsize=7, color=TXT2, va="bottom")
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.set_xticks(x, [f"{g} dB" for g in grupos])
    ax.set_xlim(-1, 22.5)
    ax.set_xlabel("SNR de entrada (grupo de test, 1000 señales cada uno)")
    ax.set_ylabel("Pérdida L (dB)")
    ax.yaxis.set_major_formatter(COMA)
    ax.legend(loc="upper left")
    ax.set_title("La pérdida de INT8 se concentra en SNR alta (test)", loc="left")
    guardar(fig, "F2_perdida_por_snr")


def f3_pesos_activaciones(sens, runs_diag):
    """F3: diagnóstico D95 en validación: cuantizar solo pesos, solo activaciones o todo (Q/DQ simulado en CPU)."""
    confs = [("Solo pesos", "solo_pesos"), ("Solo activaciones", "solo_activaciones"), ("Pesos y activaciones", "todas")]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    w = 0.26
    for k, (nom, cfg) in enumerate(confs):
        vals = [float(next(f["L_db"] for f in sens if f["run"] == r and f["config"] == cfg)) for r in runs_diag]
        xs = [i + (k - 1) * w for i in range(len(runs_diag))]
        ax.bar(xs, vals, width=w * 0.88, color=C[k], label=nom)
        for xv, v in zip(xs, vals):
            ax.text(xv, max(v, 0) + 0.05, num(v), ha="center", va="bottom", fontsize=7, color=TXT)
    ax.set_xticks(range(len(runs_diag)), [etiqueta(r) for r in runs_diag])
    ax.set_ylabel("Pérdida L (dB, validación)")
    ax.yaxis.set_major_formatter(COMA)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_ylim(0, max(float(f["L_db"]) for f in sens if f["config"] == "todas") * 1.35)
    ax.set_title("Todas las capas en INT8: la pérdida viene de las activaciones", loc="left")
    guardar(fig, "F3_pesos_frente_a_activaciones")


def nombre_capa(nodo):
    n = nodo.replace("solo_/", "").replace("/ConvTranspose", "").replace("/Conv", "").replace("/red/red", "")
    return n.replace("encoders.", "enc").replace("decoders.", "dec").replace("bottleneck", "bott") \
            .replace("subidas.", "sub").replace("cabeza", "cabeza")


def f4_sensibilidad_capas(sens, runs_diag):
    """F4: L de cuantizar UNA sola capa (resto en FP32), por capa en el orden de la red; excluidas de D96 en naranja."""
    fig, axs = plt.subplots(len(runs_diag), 1, figsize=(7.0, 2.1 * len(runs_diag)), sharex=True)
    capas = [f["config"] for f in sens if f["run"] == runs_diag[0] and f["config"].startswith("solo_/")]
    for ax, run in zip(axs, runs_diag):
        excl = set()
        rj = MO / "engines" / "calib" / f"{run}_mixto.json"
        if rj.is_file():
            excl = set(json.loads(rj.read_text(encoding="utf-8")).get("excluidas_fp16", []))
        d = {f["config"]: float(f["L_db"]) for f in sens if f["run"] == run}
        vals = [d[c] for c in capas]
        cols = [C[1] if c.replace("solo_", "") in excl else C[0] for c in capas]
        ax.bar(range(len(capas)), vals, color=cols, width=0.78)
        ax.set_ylabel("L (dB)")
        ax.yaxis.set_major_formatter(COMA)
        ax.grid(axis="x", visible=False)
        txt = f"{etiqueta(run)}" + ("" if rj.is_file() else " (sin fichero de D96)")
        ax.set_title(txt, loc="left", fontsize=8.5)
    axs[-1].set_xticks(range(len(capas)), [nombre_capa(c) for c in capas], rotation=60, ha="right", fontsize=7)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C[0], label="queda en INT8"),
                        Patch(color=C[1], label="excluida a FP16 en la cuantización mixta (D96)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Sensibilidad de cada capa a INT8 (solo esa capa cuantizada, validación)", x=0.01, ha="left",
                 fontsize=10)
    fig.align_ylabels(axs)
    fig.tight_layout()
    guardar(fig, "F4_sensibilidad_por_capa")


def f5_memoria(mem, runs_mem):
    """F5: memoria de cada engine según TensorRT: pesos (plan) + activaciones (perfil de batch hasta 32)."""
    precs = [("FP32", "fp32"), ("TF32", "tf32"), ("FP16", "fp16"), ("INT8 impl.", "int8-entropia"),
             ("INT8 mixto", "qdq-mixto")]
    fig, axs = plt.subplots(1, len(runs_mem), figsize=(7.6, 3.1))
    for ax, run in zip(axs, runs_mem):
        d = {f["engine"]: f for f in mem}
        xs, plan, act, labs = [], [], [], []
        for i, (nom, suf) in enumerate(precs):
            f = d.get(f"{run}_{suf}")
            if f is None:
                continue
            xs.append(len(xs))
            plan.append(float(f["plan_mb"]))
            act.append(float(f["activaciones_mb"]))
            labs.append(nom)
        ax.bar(xs, plan, color=C[0], width=0.7, label="pesos (plan)")
        ax.bar(xs, act, bottom=plan, color=C[1], width=0.7, label="activaciones", edgecolor="white", linewidth=1)
        for xv, p, a in zip(xs, plan, act):
            ax.text(xv, p + a, num(p + a, 1), ha="center", va="bottom", fontsize=7, color=TXT)
        ax.set_xticks(xs, labs, rotation=45, ha="right")
        ax.set_title(etiqueta(run), fontsize=9)
        ax.yaxis.set_major_formatter(COMA)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(p + a for p, a in zip(plan, act)) * 1.15)
    axs[0].set_ylabel("Memoria de GPU (MB)")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper right", ncol=2)
    fig.suptitle("Memoria de los engines (escala propia en cada panel)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    guardar(fig, "F5_memoria_engines")


def f6_latencia(lat7, med8):
    """F6: (a) engine oficial en MAXN y en 7W (Paso 7, indicativa); (b, c) w16 batch 1: CPU frente a GPU (Paso 8)."""
    fig, axs = plt.subplots(1, 3, figsize=(8.0, 3.0), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    ax = axs[0]
    batches = ["1", "8", "32"]
    for k, (fase, nom) in enumerate((("fase1", "MAXN"), ("fase2", "7W"))):
        vals = [float(next(f["mediana_ms"] for f in lat7 if f["fase"] == fase and f["engine"] == "A"
                           and f["batch"] == b)) for b in batches]
        xs = [i + (k - 0.5) * 0.36 for i in range(3)]
        ax.bar(xs, vals, width=0.32, color=C[k], label=nom)
        for xv, v in zip(xs, vals):
            ax.text(xv, v, num(v), ha="center", va="bottom", fontsize=7, color=TXT)
    ax.set_xticks(range(3), [f"batch {b}" for b in batches])
    ax.set_ylabel("Latencia mediana (ms)")
    ax.set_title("(a) Mismo engine FP16, MAXN y 7W", fontsize=9, loc="left")
    ax.legend(loc="upper left")
    d = {f["etiqueta"]: f for f in med8}
    filas = [("GPU TensorRT\nFP16", next(k for k in d if k.startswith("trt_") and k.endswith("_b1"))),
             ("CPU ONNX Runtime\nFP32", next(k for k in d if k.startswith("ortcpu_") and "_fp32_" in k))]
    for ax, col, ylab, tit in ((axs[1], "lat_p50_ms", "Latencia p50 (ms)", "(b) Latencia, batch 1"),
                               (axs[2], "energia_neta_muestra_mj", "Energía neta por señal (mJ)",
                                "(c) Energía, batch 1")):
        vals = [float(d[k][col]) for _, k in filas]
        ax.bar(range(2), vals, width=0.6, color=[C[0], C[2]])
        for xv, v in enumerate(vals):
            ax.text(xv, v, num(v), ha="center", va="bottom", fontsize=7, color=TXT)
        ax.set_xticks(range(2), [n for n, _ in filas], fontsize=7.5)
        ax.set_ylabel(ylab)
        ax.set_title(tit, fontsize=9, loc="left")
    for ax in axs:
        ax.yaxis.set_major_formatter(COMA)
        ax.grid(axis="x", visible=False)
    fig.suptitle("w16 KD resp.: modo de energía (a, Paso 7, indicativa) y CPU frente a GPU en MAXN (b, c, Paso 8)", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    guardar(fig, "F6_latencia_energia")


def main():
    print(f"[{VERSION}] figuras en {FIG}")
    runs = representativos()
    var = leer(RES / "P4_calidad_variantes.csv")
    sens = leer(RES / "P4_diag_sensibilidad.csv")
    runs_diag = [r for r in runs if r in {f["run"] for f in sens}]
    f1_perdida_por_precision(var, runs)
    f2_perdida_por_snr(var, runs)
    f3_pesos_activaciones(sens, runs_diag)
    f4_sensibilidad_capas(sens, runs_diag)
    f5_memoria(leer(RES / "P4_paso8_memoria.csv"), runs_diag)
    f6_latencia(leer(RES / "P4_paso7_latencia.csv"), leer(RES / "P4_paso8_medir.csv"))
    print(f"[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
