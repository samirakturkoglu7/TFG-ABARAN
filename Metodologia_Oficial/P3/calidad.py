#!/usr/bin/env python3
"""
EXP-P3 · Métricas de calidad comunes (P3-P8) y escritura de modelos/calidad.csv.
Marcador de versión: EXP-P3-paso3-v1

Definiciones (D45), todas por ejemplo y en el dominio normalizado; luego media y desviación:
  - MSE: media de (salida - limpia)^2 sobre los 2 x 1024 valores reales (I y Q).
  - SNR de entrada / salida (dB): 10·log10( P_limpia / mean|x - limpia|^2 ), con x = ruidosa o salida.
  - Mejora de SNR (dB): SNR_salida - SNR_entrada = 10·log10( mean|ruidosa-limpia|^2 / mean|salida-limpia|^2 ).
  - PSNR (dB): 10·log10( max_n |limpia_n|^2 / mean|salida - limpia|^2 ), pico del módulo complejo
    de la propia ventana limpia. Equivale a SNR_salida + PAPR de la ventana.
"""
import csv
import time
from pathlib import Path

import numpy as np

VERSION = "EXP-P3-paso3-v1"

COLUMNAS_CALIDAD = [
    "modelo", "tamano_bc", "kd", "runtime", "precision", "seed", "particion", "snr_grupo", "n",
    "mse_media", "mse_std", "psnr_media_db", "psnr_std_db",
    "snr_entrada_db", "snr_salida_db", "mejora_snr_media_db", "mejora_snr_std_db",
    "version", "fecha",
]
# Columnas que identifican un modelo: al reescribir, se sustituyen sus filas anteriores
CLAVE = ("modelo", "tamano_bc", "kd", "runtime", "precision", "seed", "particion")


def a_complejo(x):
    """float (N, 2, L) -> complex128 (N, L)"""
    return x[:, 0, :].astype(np.float64) + 1j * x[:, 1, :].astype(np.float64)


def metricas_por_ejemplo(salida, limpia, ruidosa):
    """Devuelve un dict de arrays (N,) con mse, psnr_db, snr_entrada_db, snr_salida_db, mejora_snr_db."""
    s = a_complejo(limpia)
    e_sal = np.mean(np.abs(a_complejo(salida) - s) ** 2, axis=1)     # error complejo medio
    e_ent = np.mean(np.abs(a_complejo(ruidosa) - s) ** 2, axis=1)
    p_s = np.mean(np.abs(s) ** 2, axis=1)
    pico = np.max(np.abs(s) ** 2, axis=1)
    mse = e_sal / 2.0                                                # por valor real (I o Q)
    return {
        "mse": mse,
        "psnr_db": 10 * np.log10(pico / e_sal),
        "snr_entrada_db": 10 * np.log10(p_s / e_ent),
        "snr_salida_db": 10 * np.log10(p_s / e_sal),
        "mejora_snr_db": 10 * np.log10(e_ent / e_sal),
    }


def resumir(m, mascara=None):
    """Media y desviación de las métricas por ejemplo (opcionalmente sobre un subconjunto)."""
    if mascara is None:
        mascara = np.ones_like(m["mse"], dtype=bool)
    sel = {k: v[mascara] for k, v in m.items()}
    return {
        "n": int(mascara.sum()),
        "mse_media": f"{sel['mse'].mean():.6e}",
        "mse_std": f"{sel['mse'].std():.6e}",
        "psnr_media_db": f"{sel['psnr_db'].mean():.4f}",
        "psnr_std_db": f"{sel['psnr_db'].std():.4f}",
        "snr_entrada_db": f"{sel['snr_entrada_db'].mean():.4f}",
        "snr_salida_db": f"{sel['snr_salida_db'].mean():.4f}",
        "mejora_snr_media_db": f"{sel['mejora_snr_db'].mean():.4f}",
        "mejora_snr_std_db": f"{sel['mejora_snr_db'].std():.4f}",
    }


def filas_calidad(ident, m, snr_db, grupos=(0.0, 5.0, 10.0, 15.0, 20.0)):
    """Filas para calidad.csv: una global ('todos') y una por grupo de SNR.
    ident: dict con modelo, tamano_bc, kd, runtime, precision, seed, particion."""
    fecha = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    filas = []
    for etiqueta, masc in [("todos", None)] + [(f"{g:g}", np.isclose(snr_db, g)) for g in grupos]:
        f = dict(ident)
        f["snr_grupo"] = etiqueta
        f.update(resumir(m, masc))
        f["version"] = VERSION
        f["fecha"] = fecha
        filas.append(f)
    return filas


def escribir_calidad(filas, ruta):
    """Añade filas a calidad.csv sustituyendo las que tengan la misma CLAVE (reejecutar no duplica)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    previas = []
    if ruta.exists():
        with open(ruta, newline="") as fh:
            r = csv.DictReader(fh)
            if r.fieldnames != COLUMNAS_CALIDAD:
                raise RuntimeError(f"{ruta}: columnas distintas de las esperadas; no se toca")
            previas = list(r)
    nuevas = {tuple(str(f[c]) for c in CLAVE) for f in filas}
    conservar = [p for p in previas if tuple(p[c] for c in CLAVE) not in nuevas]
    tmp = ruta.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNAS_CALIDAD)
        w.writeheader()
        w.writerows(conservar + filas)
    tmp.replace(ruta)       # sustitución atómica: nunca queda un CSV a medias
