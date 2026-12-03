#!/usr/bin/env python3
"""
EXP-P3 · Paso 3 · Referencia clásica sin red: filtro de Wiener en frecuencia.
Marcador de versión: EXP-P3-paso3-v1

Tres filas de referencia en modelos/calidad.csv (D46):
  - "identidad": sin filtrar (salida = entrada). Mejora de SNR = 0 por definición.
  - "clasico": Wiener CIEGO por ejemplo. Solo usa la propia señal ruidosa, igual que la red:
        1. Y(f) = FFT de la ventana compleja.
        2. Ruido N: potencia media de |Y(f)|^2 fuera de la banda de la señal (|f| > F_RUIDO).
        3. Potencia de la entrada P(f): |Y(f)|^2 suavizado con media móvil de W bins.
        4. H(f) = max(P(f) - N, 0) / P(f)   (estimación de S/(S+N)).
        5. salida = IFFT(H · Y).
     W se elige en VALIDACIÓN (nunca en test) entre ANCHOS_W.
  - "clasico_oraculo": Wiener con el SNR verdadero y el espectro medio de train. Usa información
     que la red no tiene; solo sirve de cota de lo que da un filtro lineal fijo bien informado.

Uso (desde la raíz del repo):
    python3 Metodologia_Oficial/P3/referencia_clasica.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calidad  # noqa: E402

VERSION = "EXP-P3-paso3-v1"
DIR_BASE = Path(__file__).resolve().parent.parent
DIR_P3 = Path(__file__).resolve().parent

F_RUIDO = 0.20                    # por encima de esta frecuencia (|f|/fs) solo hay ruido (banda señal 0,169)
ANCHOS_W = (1, 3, 5, 9, 17, 33, 65)


def suavizar_circular(p, w):
    """Media móvil circular de anchura w (impar) a lo largo del eje de frecuencia. p: (N, L)."""
    if w <= 1:
        return p
    m = w // 2
    ext = np.concatenate([p[:, -m:], p, p[:, :m]], axis=1)
    c = np.cumsum(ext, axis=1)
    c = np.concatenate([np.zeros((p.shape[0], 1)), c], axis=1)
    return (c[:, w:] - c[:, :-w]) / w


def wiener_ciego(x, w):
    """x: float32 (N, 2, L) normalizada. Devuelve float32 (N, 2, L)."""
    z = calidad.a_complejo(x)
    L = z.shape[1]
    f = np.fft.fftfreq(L)
    fuera = np.abs(f) > F_RUIDO
    Y = np.fft.fft(z, axis=1)
    py = np.abs(Y) ** 2
    ruido = py[:, fuera].mean(axis=1, keepdims=True)
    p = suavizar_circular(py, w)
    H = np.maximum(p - ruido, 0.0) / np.maximum(p, 1e-30)
    s = np.fft.ifft(H * Y, axis=1)
    return np.stack([s.real, s.imag], axis=1).astype(np.float32)


def espectro_medio_limpio(limpia):
    """Forma media |S(f)|^2 de la señal limpia de train, normalizada a media 1 sobre frecuencia."""
    z = calidad.a_complejo(limpia)
    S = np.mean(np.abs(np.fft.fft(z, axis=1)) ** 2, axis=0)
    return S / S.mean()


def wiener_oraculo(x, snr_db, forma):
    """Wiener con SNR conocido. En el dominio normalizado: P_limpia = 1/(1+10^(-SNR/10)),
    sigma^2 = 1 - P_limpia (la entrada tiene potencia 1). H(f) = Ps·S(f) / (Ps·S(f) + sigma^2)."""
    z = calidad.a_complejo(x)
    ps = 1.0 / (1.0 + 10 ** (-snr_db / 10.0))
    s2 = 1.0 - ps
    H = (ps[:, None] * forma[None, :]) / (ps[:, None] * forma[None, :] + s2[:, None])
    s = np.fft.ifft(H * np.fft.fft(z, axis=1), axis=1)
    return np.stack([s.real, s.imag], axis=1).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3: referencia clásica (Wiener) en val y test.")
    ap.add_argument("--dir-datos", type=Path, default=DIR_BASE / "datos")
    ap.add_argument("--calidad", type=Path, default=DIR_BASE / "modelos" / "calidad.csv")
    ap.add_argument("--dir-resultados", type=Path, default=DIR_P3 / "resultados")
    args = ap.parse_args(argv)
    d = args.dir_datos

    # ---- 1. Ajuste de W en validación ----
    print(f"[{VERSION}] ===== 1. Ajuste del suavizado W en VALIDACIÓN =====")
    xv = np.load(d / "val_ruidosa.npy")
    yv = np.load(d / "val_limpia.npy")
    filas_aj = []
    for w in ANCHOS_W:
        m = calidad.metricas_por_ejemplo(wiener_ciego(xv, w), yv, xv)
        filas_aj.append({"W": w, "mse_media": f"{m['mse'].mean():.6e}",
                         "mejora_snr_media_db": f"{m['mejora_snr_db'].mean():.4f}"})
        print(f"W={w:3d}  MSE={m['mse'].mean():.6e}  mejora SNR={m['mejora_snr_db'].mean():.3f} dB")
    w_opt = min(filas_aj, key=lambda r: float(r["mse_media"]))["W"]
    print(f"W elegido (mínimo MSE en val): {w_opt}")
    args.dir_resultados.mkdir(parents=True, exist_ok=True)
    with open(args.dir_resultados / "P3_paso3_ajuste_val.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["W", "mse_media", "mejora_snr_media_db"])
        wr.writeheader()
        wr.writerows(filas_aj)
    del xv, yv

    # ---- 2. Evaluación en test (una sola vez, con W ya fijado) ----
    print(f"[{VERSION}] ===== 2. Evaluación en TEST =====")
    xt = np.load(d / "test_ruidosa.npy")
    yt = np.load(d / "test_limpia.npy")
    st = np.load(d / "test_snr_db.npy").astype(np.float64)
    forma = espectro_medio_limpio(np.load(d / "train_limpia.npy", mmap_mode="r")[:5000])

    base = {"tamano_bc": "na", "kd": "no", "runtime": "numpy", "precision": "fp64",
            "seed": "na", "particion": "test"}
    salidas = {
        "identidad": xt,
        "clasico": wiener_ciego(xt, w_opt),
        "clasico_oraculo": wiener_oraculo(xt, st, forma),
    }
    todas = []
    for nombre, sal in salidas.items():
        m = calidad.metricas_por_ejemplo(sal, yt, xt)
        todas += calidad.filas_calidad(dict(base, modelo=nombre), m, st)
    calidad.escribir_calidad(todas, args.calidad)

    cols = ["modelo", "snr_grupo", "n", "mse_media", "psnr_media_db",
            "snr_entrada_db", "snr_salida_db", "mejora_snr_media_db", "mejora_snr_std_db"]
    print(" | ".join(cols))
    for f in todas:
        print(" | ".join(str(f[c]) for c in cols))
    print(f"calidad.csv: {args.calidad}")
    print(f"[{VERSION}] OK (W={w_opt}, F_RUIDO={F_RUIDO})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
