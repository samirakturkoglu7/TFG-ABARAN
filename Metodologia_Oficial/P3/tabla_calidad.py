#!/usr/bin/env python3
"""
EXP-P3 · Paso 7 · Agregación de calidad.csv (test): media ± desviación entre semillas y diferencias con y sin KD.
Marcador de versión: EXP-P3-paso7-v1

Entradas: modelos/calidad.csv (particion=test). Salidas (P3/resultados/):
  P3_paso7_calidad_agregada.csv   por modelo (ancho, kd) y grupo de SNR: media y desviación entre las 3 semillas de la
                                  mejora de SNR y del MSE. Las referencias (identidad, Wiener) no tienen semillas.
  P3_paso7_diferencias_kd.csv     por ancho, tipo de KD y grupo de SNR: mejora(con KD) - mejora(sin KD) de la MISMA semilla,
                                  su media y desviación entre semillas, y en cuántas de las 3 semillas el KD mejora.
La desviación es la muestral (n-1) entre semillas, con solo 3 semillas: es orientativa. Las diferencias por semilla
son las que se interpretan; no se declara significativo nada con 3 semillas sin enseñar las 3 diferencias.
"""
import argparse
import csv
import statistics as st
import sys
from pathlib import Path

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent
VERSION = "EXP-P3-paso7-v1"
GRUPOS = ["todos", "0", "5", "10", "15", "20"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calidad", type=Path, default=DIR_BASE / "modelos" / "calidad.csv")
    ap.add_argument("--dir-resultados", type=Path, default=DIR_P3 / "resultados")
    args = ap.parse_args(argv)

    with open(args.calidad, newline="") as fh:
        filas = [r for r in csv.DictReader(fh) if r["particion"] == "test"]
    # por (modelo, tamano_bc, kd, grupo) -> {semilla: (mejora, mse)}
    datos = {}
    for r in filas:
        k = (r["modelo"], r["tamano_bc"], r["kd"], r["snr_grupo"])
        datos.setdefault(k, {})[r["seed"]] = (float(r["mejora_snr_media_db"]), float(r["mse_media"]))

    def ms(v):
        return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)

    agreg = []
    for (modelo, bc, kd, grupo), por_seed in datos.items():
        mej, mse = [v[0] for v in por_seed.values()], [v[1] for v in por_seed.values()]
        (m1, s1), (m2, s2) = ms(mej), ms(mse)
        agreg.append({"modelo": modelo, "tamano_bc": bc, "kd": kd, "snr_grupo": grupo, "n_semillas": len(por_seed),
                      "mejora_snr_media_db": f"{m1:.4f}", "mejora_snr_std_semillas_db": f"{s1:.4f}",
                      "mse_media": f"{m2:.6e}", "mse_std_semillas": f"{s2:.6e}"})
    orden = {g: i for i, g in enumerate(GRUPOS)}
    agreg.sort(key=lambda f: (f["modelo"] != "identidad", f["modelo"], f["kd"], orden.get(f["snr_grupo"], 9)))
    args.dir_resultados.mkdir(parents=True, exist_ok=True)
    ruta1 = args.dir_resultados / "P3_paso7_calidad_agregada.csv"
    with open(ruta1, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agreg[0].keys()))
        w.writeheader()
        w.writerows(agreg)

    difs = []
    for ancho in ("16", "4"):
        for kd in ("resp", "akd"):
            for grupo in GRUPOS:
                a = datos.get((f"unet{ancho}", ancho, kd, grupo))
                b = datos.get((f"unet{ancho}", ancho, "no", grupo))
                if not a or not b:
                    continue
                semillas = sorted(set(a) & set(b))
                d = [a[s][0] - b[s][0] for s in semillas]
                m, s = ms(d)
                difs.append({"ancho": ancho, "kd": kd, "snr_grupo": grupo, "n_semillas": len(semillas),
                             "dif_por_semilla_db": " ".join(f"{x:+.4f}" for x in d),
                             "dif_media_db": f"{m:+.4f}", "dif_std_semillas_db": f"{s:.4f}",
                             "semillas_con_mejora": f"{sum(x > 0 for x in d)}/{len(d)}"})
    ruta2 = args.dir_resultados / "P3_paso7_diferencias_kd.csv"
    with open(ruta2, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(difs[0].keys()))
        w.writeheader()
        w.writerows(difs)

    print("MEJORA DE SNR EN TEST (dB), media ± std entre semillas")
    print(f"{'modelo':22s} " + " ".join(f"{g:>14s}" for g in GRUPOS))
    por_modelo = {}
    for f in agreg:
        por_modelo.setdefault((f["modelo"], f["kd"]), {})[f["snr_grupo"]] = f
    for (modelo, kd), gs in por_modelo.items():
        nombre = f"{modelo} {kd}" if kd != "no" or modelo.startswith("unet") else modelo
        celdas = []
        for g in GRUPOS:
            f = gs.get(g)
            celdas.append(f"{float(f['mejora_snr_media_db']):6.3f}±{float(f['mejora_snr_std_semillas_db']):5.3f}" if f else " " * 14)
        print(f"{nombre:22s} " + " ".join(f"{c:>14s}" for c in celdas))
    print("\nDIFERENCIA CON KD - SIN KD (dB, misma semilla)")
    print(f"{'ancho kd':12s} {'grupo':>6s} {'por semilla':>26s} {'media':>9s} {'semillas mejor':>15s}")
    for f in difs:
        if f["snr_grupo"] == "todos":
            print(f"{f['ancho'] + ' ' + f['kd']:12s} {f['snr_grupo']:>6s} {f['dif_por_semilla_db']:>26s} "
                  f"{f['dif_media_db']:>9s} {f['semillas_con_mejora']:>15s}")
    print(f"escrito {ruta1}\nescrito {ruta2}\n[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
