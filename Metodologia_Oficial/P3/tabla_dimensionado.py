#!/usr/bin/env python3
"""
EXP-P3 · Paso 5 · Tabla y figura del dimensionado, construidas SOLO desde resultados/mediciones.csv.
Marcador de versión: EXP-P3-paso5-v1

Filtra las filas del dimensionado (fase=infer, pytorch, fp32, kd=no, seed=0 = sin entrenar, perfil indicado,
repeticion indicada, estado OK/AVISO). Los parámetros y las MACs se CALCULAN con modelos.py (no se teclean).
Salidas: CSV en P3/resultados/, tabla en pantalla y figura en P3/analisis/figuras/.

Uso (desde Metodologia_Oficial/):
    python3 P3/tabla_dimensionado.py
"""
import argparse
import csv
import sys
from pathlib import Path

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent
sys.path.insert(0, str(DIR_P3))

import modelos  # noqa: E402

VERSION = "EXP-P3-paso5-v1"
CAMPOS = ["batch", "modelo", "ancho", "parametros", "mb_fp32", "macs_batch1_m", "lat_media_ms", "lat_p50_ms",
          "lat_p95_ms", "ratio_p50_identidad", "ratio_p95_identidad", "lat_p50_vs_anterior", "params_vs_anterior",
          "cuda_max_alloc_mb", "n_iter", "temp_ini_c", "temp_max_c", "estado"]


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def cargar(ruta, perfil, repeticion):
    """{(modelo, batch): fila} con las medidas del dimensionado (la última si hay varias)."""
    filas = {}
    with open(ruta, newline="") as fh:
        for r in csv.DictReader(fh):
            if (r["fase"] == "infer" and r["runtime"] == "pytorch" and r["precision"] == "fp32"
                    and r["kd"] == "no" and r["seed"] == "0" and r["perfil"] == perfil
                    and r["repeticion"] == str(repeticion) and r["estado"].startswith(("OK", "AVISO"))
                    and (r["modelo"] == "identidad" or r["modelo"].startswith("unet"))):
                filas[(r["modelo"], int(r["batch"]))] = r
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3 paso 5: tabla y figura del dimensionado.")
    ap.add_argument("--mediciones", type=Path, default=DIR_BASE / "resultados" / "mediciones.csv")
    ap.add_argument("--perfil", default="MAXN")
    ap.add_argument("--repeticion", type=int, default=1)
    ap.add_argument("--salida-csv", type=Path, default=DIR_P3 / "resultados" / "P3_paso5_dimensionado.csv")
    ap.add_argument("--figura", type=Path, default=DIR_P3 / "analisis" / "figuras" / "P3_paso5_dimensionado.png")
    ap.add_argument("--sin-figura", action="store_true")
    args = ap.parse_args(argv)

    filas = cargar(args.mediciones, args.perfil, args.repeticion)
    batches = sorted({b for (_, b) in filas})
    anchos = sorted({int(m[4:]) for (m, _) in filas if m.startswith("unet")})
    if not filas or not anchos:
        print(f"ERROR: no hay filas del dimensionado en {args.mediciones} (perfil={args.perfil}, rep={args.repeticion}).")
        return 1

    # parámetros y MACs: se calculan, no se teclean
    info = {}
    for a in anchos:
        m = modelos.UNet1D(a).eval()
        info[a] = (modelos.contar_parametros(m), modelos.contar_macs(m))

    salida = []
    for b in batches:
        ident = filas.get(("identidad", b))
        if ident is None:
            print(f"ERROR: falta la medida de la identidad en batch {b}.")
            return 1
        li50, li95 = f(ident["lat_p50_ms"]), f(ident["lat_p95_ms"])
        salida.append({"batch": b, "modelo": "identidad", "ancho": "", "parametros": 0, "mb_fp32": 0.0,
                       "macs_batch1_m": 0.0, "lat_media_ms": f(ident["lat_media_ms"]), "lat_p50_ms": li50,
                       "lat_p95_ms": li95, "ratio_p50_identidad": 1.0, "ratio_p95_identidad": 1.0,
                       "lat_p50_vs_anterior": "", "params_vs_anterior": "",
                       "cuda_max_alloc_mb": f(ident["cuda_max_alloc_mb"]), "n_iter": ident["n_iter"],
                       "temp_ini_c": ident["temp_ini_c"], "temp_max_c": ident["temp_max_c"], "estado": ident["estado"]})
        previo = None
        for a in anchos:
            r = filas.get((f"unet{a}", b))
            if r is None:
                print(f"AVISO: falta unet{a} batch {b}")
                continue
            p, macs = info[a]
            p50, p95 = f(r["lat_p50_ms"]), f(r["lat_p95_ms"])
            salida.append({"batch": b, "modelo": f"unet{a}", "ancho": a, "parametros": p,
                           "mb_fp32": p * 4 / 1e6, "macs_batch1_m": macs / 1e6, "lat_media_ms": f(r["lat_media_ms"]),
                           "lat_p50_ms": p50, "lat_p95_ms": p95, "ratio_p50_identidad": p50 / li50,
                           "ratio_p95_identidad": p95 / li95,
                           "lat_p50_vs_anterior": p50 / previo[0] if previo else "",
                           "params_vs_anterior": p / previo[1] if previo else "",
                           "cuda_max_alloc_mb": f(r["cuda_max_alloc_mb"]), "n_iter": r["n_iter"],
                           "temp_ini_c": r["temp_ini_c"], "temp_max_c": r["temp_max_c"], "estado": r["estado"]})
            previo = (p50, p)

    args.salida_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.salida_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS)
        w.writeheader()
        for s in salida:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in s.items()})

    print(f"[{VERSION}] perfil {args.perfil}, repeticion {args.repeticion}, fuente {args.mediciones}")
    for b in batches:
        print(f"\n--- batch {b} ---")
        print(f"{'modelo':10s} {'params':>10s} {'MACs b1 (M)':>12s} {'p50 ms':>9s} {'p95 ms':>9s} "
              f"{'x identidad':>11s} {'p50/ant':>8s} {'par/ant':>8s} {'CUDA MB':>8s} {'T max':>6s}")
        for s in (x for x in salida if x["batch"] == b):
            ant = f"{s['lat_p50_vs_anterior']:.2f}" if s["lat_p50_vs_anterior"] != "" else "-"
            pa = f"{s['params_vs_anterior']:.2f}" if s["params_vs_anterior"] != "" else "-"
            print(f"{s['modelo']:10s} {s['parametros']:10d} {s['macs_batch1_m']:12.1f} {s['lat_p50_ms']:9.4f} "
                  f"{s['lat_p95_ms']:9.4f} {s['ratio_p50_identidad']:11.1f} {ant:>8s} {pa:>8s} "
                  f"{s['cuda_max_alloc_mb']:8.1f} {s['temp_max_c']:>6s}")
    if 1 in batches:
        ok5 = [s["modelo"] for s in salida if s["batch"] == 1 and s["modelo"] != "identidad"
               and s["ratio_p50_identidad"] >= 5.0]
        print(f"\nBatch 1, anchos con latencia p50 >= 5 x identidad: {ok5 or 'ninguno'}")
    print(f"CSV: {args.salida_csv}")

    if not args.sin_figura:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for i, b in enumerate(batches):
            pts = [s for s in salida if s["batch"] == b and s["modelo"] != "identidad"]
            xs = [s["macs_batch1_m"] * b for s in pts]
            ys = [s["lat_p50_ms"] for s in pts]
            ax.plot(xs, ys, "o-", color=f"C{i}", label=f"p50, batch {b}")
            ax.fill_between(xs, ys, [s["lat_p95_ms"] for s in pts], color=f"C{i}", alpha=0.2)
            for s, x_, y_ in zip(pts, xs, ys):
                ax.annotate(f"w{s['ancho']}", (x_, y_), textcoords="offset points", xytext=(4, -10), fontsize=7)
            li = next(s["lat_p50_ms"] for s in salida if s["batch"] == b and s["modelo"] == "identidad")
            ax.axhline(li, color=f"C{i}", ls="--", lw=0.8, label=f"identidad, batch {b}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("operaciones por inferencia (MACs de convolución)")
        ax.set_ylabel("latencia p50 (ms); banda hasta p95")
        ax.set_title(f"EXP-P3 · Dimensionado de la UNet1D ({args.perfil}, PyTorch fp32)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        args.figura.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figura, dpi=120)
        print(f"figura: {args.figura}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
