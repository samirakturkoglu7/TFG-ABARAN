#!/usr/bin/env python3
"""
EXP-P3 · Paso 2 · Verificación del dataset generado por generar_datos.py.
Marcador de versión: EXP-P3-paso2-v1

Comprueba:
  1. Hashes SHA-256 frente a datos/hashes.txt.
  2. Formas, tipos, ausencia de NaN/inf.
  3. SNR medido frente a nominal. Criterio (D35): |media del grupo| <= 0,2 dB.
  4. Potencias: entrada normalizada = 1; limpia normalizada frente a 1/(1+10^(-SNR/10)).
  5. Fracción de potencia de la señal limpia dentro de la banda ocupada del RRC.
Escribe un CSV resumen y figuras (ejemplos I/Q, espectros, histograma del error de SNR).

Uso (desde la raíz del repo):
    python3 Metodologia_Oficial/P3/verificar_datos.py
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

VERSION = "EXP-P3-paso2-v1"
DIR_BASE = Path(__file__).resolve().parent.parent      # Metodologia_Oficial/
DIR_P3 = Path(__file__).resolve().parent               # Metodologia_Oficial/P3/

TOL_SNR_DB = 0.2
SNR_TEST = (0.0, 5.0, 10.0, 15.0, 20.0)
BANDA_MEDIA = (1 + 0.35) / (2 * 4)                     # semiancho de banda ocupada / fs = 0,16875


def sha256_fichero(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def a_complejo(x):
    """float32 (N, 2, L) -> complex128 (N, L)"""
    return x[:, 0, :].astype(np.float64) + 1j * x[:, 1, :].astype(np.float64)


def snr_medido_db(ruidosa, limpia):
    """SNR medido por ejemplo: potencia de la limpia / potencia de (ruidosa - limpia).
    La escala de normalización se cancela en el cociente."""
    s = a_complejo(limpia)
    n = a_complejo(ruidosa) - s
    return 10 * np.log10(np.mean(np.abs(s) ** 2, axis=1) / np.mean(np.abs(n) ** 2, axis=1))


def fila_resumen(part, grupo, nominal, medido, p_limpia_n):
    dif = medido - nominal
    teor = np.mean(1.0 / (1.0 + 10 ** (-nominal / 10.0)))
    return {
        "particion": part, "grupo": grupo, "n": len(nominal),
        "snr_nominal_media": f"{np.mean(nominal):.4f}",
        "snr_medido_media": f"{np.mean(medido):.4f}",
        "dif_media_db": f"{np.mean(dif):.4f}",
        "dif_std_db": f"{np.std(dif):.4f}",
        "dif_max_abs_db": f"{np.max(np.abs(dif)):.4f}",
        "frac_ejemplos_fuera_0p2": f"{np.mean(np.abs(dif) > TOL_SNR_DB):.4f}",
        "p_limpia_norm_media": f"{np.mean(p_limpia_n):.4f}",
        "p_limpia_norm_teorica": f"{teor:.4f}",
        "ok_snr": "SI" if abs(np.mean(dif)) <= TOL_SNR_DB else "NO",
    }


def psd_media(z):
    """Periodograma medio (ventana de Hann) de un conjunto de ventanas complejas (N, L), centrado."""
    L = z.shape[1]
    win = np.hanning(L)
    Z = np.fft.fftshift(np.fft.fft(z * win, axis=1), axes=1)
    psd = np.mean(np.abs(Z) ** 2, axis=0) / np.sum(win ** 2)
    f = np.fft.fftshift(np.fft.fftfreq(L))
    return f, psd


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3: verifica el dataset sintético.")
    ap.add_argument("--dir-datos", type=Path, default=DIR_BASE / "datos")
    ap.add_argument("--dir-resultados", type=Path, default=DIR_P3 / "resultados")
    ap.add_argument("--dir-figuras", type=Path, default=DIR_P3 / "analisis" / "figuras")
    ap.add_argument("--sin-figuras", action="store_true")
    args = ap.parse_args(argv)
    d = args.dir_datos
    fallos = []

    # 1. Hashes
    print("===== 1. Hashes =====")
    ruta_h = d / "hashes.txt"
    if not ruta_h.exists():
        fallos.append("no existe hashes.txt")
    else:
        for linea in ruta_h.read_text().splitlines():
            esperado, nombre = linea.split(maxsplit=1)
            real = sha256_fichero(d / nombre)
            estado = "OK" if real == esperado else "DISTINTO"
            if estado != "OK":
                fallos.append(f"hash {nombre}")
            print(f"{estado:9s} {nombre}  {real[:16]}...")

    # 2-4. Por partición
    filas = []
    errores_snr = {}
    for part in ("train", "val", "test"):
        print(f"===== 2-4. {part} =====")
        r = np.load(d / f"{part}_ruidosa.npy")
        l = np.load(d / f"{part}_limpia.npy")
        snr = np.load(d / f"{part}_snr_db.npy").astype(np.float64)
        esc = np.load(d / f"{part}_escala.npy").astype(np.float64)
        can = np.load(d / f"{part}_canal.npy")
        print(f"formas: ruidosa {r.shape} {r.dtype}, limpia {l.shape} {l.dtype}, "
              f"snr {snr.shape}, escala {esc.shape}, canal {can.shape} {can.dtype}")
        if r.shape != l.shape or r.shape[1:] != (2, 1024) or r.dtype != np.float32:
            fallos.append(f"forma/tipo {part}")
        if not (np.isfinite(r).all() and np.isfinite(l).all()):
            fallos.append(f"NaN/inf {part}")

        med = snr_medido_db(r, l)
        errores_snr[part] = med - snr
        p_r = np.mean(np.abs(a_complejo(r)) ** 2, axis=1)
        p_l = np.mean(np.abs(a_complejo(l)) ** 2, axis=1)
        p_l_cruda = p_l * esc ** 2                       # potencia limpia antes de normalizar
        print(f"potencia entrada normalizada: media {p_r.mean():.6f}, min {p_r.min():.6f}, max {p_r.max():.6f}")
        print(f"potencia limpia sin normalizar (fading): media {p_l_cruda.mean():.4f}, "
              f"p5 {np.percentile(p_l_cruda, 5):.4f}, p95 {np.percentile(p_l_cruda, 95):.4f}")
        print(f"potencia media del canal sum|h|^2: {np.mean(np.sum(np.abs(can) ** 2, axis=1)):.4f}")
        if not np.allclose(p_r, 1.0, atol=1e-4):
            fallos.append(f"entrada no normalizada {part}")

        if part == "test":
            for s in SNR_TEST:
                m = np.isclose(snr, s)
                filas.append(fila_resumen(part, f"{s:g}dB", snr[m], med[m], p_l[m]))
        else:
            for a in range(0, 20, 5):
                m = (snr >= a) & (snr < a + 5)
                filas.append(fila_resumen(part, f"[{a},{a + 5})dB", snr[m], med[m], p_l[m]))
        filas.append(fila_resumen(part, "todos", snr, med, p_l))

    print("===== 3. SNR medido frente a nominal =====")
    cols = list(filas[0].keys())
    print(" | ".join(cols))
    for f in filas:
        print(" | ".join(str(f[c]) for c in cols))
        if f["ok_snr"] != "SI":
            fallos.append(f"SNR {f['particion']} {f['grupo']}")
    args.dir_resultados.mkdir(parents=True, exist_ok=True)
    ruta_csv = args.dir_resultados / "P3_paso2_verificacion_snr.csv"
    with open(ruta_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(filas)
    print(f"CSV: {ruta_csv}")

    # 5. Banda ocupada (sobre el test a 20 dB; la limpia no depende del SNR salvo por la escala)
    print("===== 5. Banda ocupada =====")
    l_test = np.load(d / "test_limpia.npy")
    r_test = np.load(d / "test_ruidosa.npy")
    snr_test = np.load(d / "test_snr_db.npy")
    zl = a_complejo(l_test)
    f, psd_l = psd_media(zl)
    en_banda = np.abs(f) <= BANDA_MEDIA
    frac = psd_l[en_banda].sum() / psd_l.sum()
    print(f"fracción de potencia limpia en |f| <= {BANDA_MEDIA:.5f} fs: {frac:.5f}")
    print(f"fracción del ancho de banda que ocupa la señal: {en_banda.mean():.4f}")

    # Figuras
    if not args.sin_figuras:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            print(f"AVISO: no se pudo importar matplotlib ({e}); sin figuras")
            fallos.append("matplotlib")
        else:
            args.dir_figuras.mkdir(parents=True, exist_ok=True)
            # Ejemplos a 0, 10 y 20 dB: I, Q (primeras 200 muestras) y espectro medio del grupo
            fig, ax = plt.subplots(3, 3, figsize=(13, 9))
            for fila_i, s in enumerate((0.0, 10.0, 20.0)):
                idx = np.where(np.isclose(snr_test, s))[0]
                k = idx[0]
                tt = np.arange(200)
                for c, nombre in ((0, "I"), (1, "Q")):
                    a = ax[fila_i, c]
                    a.plot(tt, r_test[k, c, :200], lw=0.8, color="0.6", label="ruidosa")
                    a.plot(tt, l_test[k, c, :200], lw=1.2, color="C0", label="limpia")
                    a.set_title(f"{nombre}, SNR {s:g} dB (test #{k})")
                    a.set_xlabel("muestra")
                    if fila_i == 0:
                        a.legend(loc="upper right", fontsize=8)
                ff, p_r = psd_media(a_complejo(r_test[idx]))
                _, p_l = psd_media(a_complejo(l_test[idx]))
                a = ax[fila_i, 2]
                a.plot(ff, 10 * np.log10(p_r), color="0.6", lw=0.8, label="ruidosa")
                a.plot(ff, 10 * np.log10(p_l), color="C0", lw=1.2, label="limpia")
                for x in (-BANDA_MEDIA, BANDA_MEDIA):
                    a.axvline(x, color="C3", ls="--", lw=0.8)
                a.set_title(f"Espectro medio (n={len(idx)}), SNR {s:g} dB")
                a.set_xlabel("frecuencia normalizada (f/fs)")
                a.set_ylabel("dB")
                if fila_i == 0:
                    a.legend(loc="lower center", fontsize=8)
            fig.suptitle("EXP-P3 · Ejemplos del conjunto de test (normalizados)")
            fig.tight_layout()
            ruta = args.dir_figuras / "P3_paso2_ejemplos_iq_espectro.png"
            fig.savefig(ruta, dpi=120)
            plt.close(fig)
            print(f"figura: {ruta}")

            # Histograma del error de SNR por partición
            fig, ax = plt.subplots(figsize=(7, 4))
            for part, e in errores_snr.items():
                ax.hist(e, bins=80, histtype="step", density=True, label=f"{part} (n={len(e)})")
            for x in (-TOL_SNR_DB, TOL_SNR_DB):
                ax.axvline(x, color="C3", ls="--", lw=0.8)
            ax.set_xlabel("SNR medido - SNR nominal (dB), por ejemplo")
            ax.set_ylabel("densidad")
            ax.set_title("EXP-P3 · Error de SNR por ejemplo (criterio ±0,2 dB sobre la media)")
            ax.legend()
            fig.tight_layout()
            ruta = args.dir_figuras / "P3_paso2_error_snr.png"
            fig.savefig(ruta, dpi=120)
            plt.close(fig)
            print(f"figura: {ruta}")

    print("===== Resultado =====")
    if fallos:
        print("FALLOS: " + "; ".join(fallos))
        return 1
    print(f"[{VERSION}] VERIFICACIÓN OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
