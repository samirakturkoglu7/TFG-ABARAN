#!/usr/bin/env python3
"""
EXP-P3 · Paso 2 · Generador del dataset sintético de denoising.
Marcador de versión: EXP-P3-paso2-v1

Señal 16-QAM con filtro RRC (beta 0,35, 4 muestras/símbolo) -> canal Rayleigh de 8 caminos
con perfil de retardo exponencial (tau = 2 muestras) -> AWGN con SNR por ventana.
Entrada de la red: señal ruidosa. Objetivo: señal tras el canal SIN ruido (D32).
Normalización por muestra con la RMS de la entrada ruidosa (D36).

Solo usa numpy (D41: scipy 1.8.0 no es compatible con el numpy 1.26.4 de la Jetson).
Los datos de referencia se generan SOLO en la Jetson (A7): los SHA-256 dependen de la plataforma.

Uso (desde la raíz del repo):
    python3 Metodologia_Oficial/P3/generar_datos.py
    python3 Metodologia_Oficial/P3/generar_datos.py --n-train 200 --n-val 50 --n-test-por-snr 20 --dir-salida /tmp/prueba
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

VERSION = "EXP-P3-paso2-v1"

# ---------------- Parámetros fijos del diseño (D33-D37) ----------------
N_MUESTRAS = 1024              # muestras complejas por ventana
SPS = 4                        # muestras por símbolo
BETA = 0.35                    # roll-off del RRC
SPAN = 8                       # duración del RRC en símbolos -> SPAN*SPS+1 = 33 coeficientes
L_CANAL = 8                    # número de caminos del canal
TAU_CANAL = 2.0                # constante del perfil exponencial, en muestras
SNR_MIN, SNR_MAX = 0.0, 20.0   # rango de SNR para train y val (dB)
SNR_TEST = (0.0, 5.0, 10.0, 15.0, 20.0)
SEMILLA_MAESTRA = 2026
BLOQUE = 2000                  # ejemplos por bloque. CONSTANTE: cambiarlo cambia los datos y los hashes.

# Símbolos extra a cada lado para recortar fuera de los transitorios del filtro y del canal
N_SIMB = N_MUESTRAS // SPS + 2 * SPAN          # 256 + 16 = 272 símbolos
INICIO = 48                                    # primera muestra del recorte (zona estacionaria: [39, 1087])

DIR_BASE = Path(__file__).resolve().parent.parent   # Metodologia_Oficial/


def filtro_rrc(beta=BETA, sps=SPS, span=SPAN):
    """Respuesta al impulso del coseno alzado raíz (RRC), normalizada para que la señal
    filtrada tenga potencia media 1 cuando los símbolos tienen potencia 1 (suma h^2 = sps)."""
    n = np.arange(-span * sps // 2, span * sps // 2 + 1)
    t = n / sps                                   # tiempo en unidades de símbolo
    h = np.empty_like(t, dtype=np.float64)
    for i, ti in enumerate(t):
        if np.isclose(ti, 0.0):
            h[i] = 1.0 - beta + 4.0 * beta / np.pi
        elif np.isclose(abs(ti), 1.0 / (4.0 * beta)):
            h[i] = (beta / np.sqrt(2.0)) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                            + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            num = np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den
    return h * np.sqrt(sps / np.sum(h ** 2))


def perfil_retardo(l=L_CANAL, tau=TAU_CANAL):
    """Potencia media de cada camino: exp(-k/tau), normalizada a suma 1."""
    p = np.exp(-np.arange(l) / tau)
    return p / p.sum()


# Constelación 16-QAM con potencia media 1: niveles {-3,-1,1,3}/sqrt(10)
NIVELES = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10.0)


def generar_bloque(rng, n, snr_db, h_rrc, p_canal):
    """Genera n ejemplos. snr_db: array (n,) ya sorteado.
    El orden de los sorteos es fijo: símbolos, canal, ruido."""
    # 1) Símbolos 16-QAM i.i.d. uniformes
    idx = rng.integers(0, 16, size=(n, N_SIMB))
    simb = NIVELES[idx % 4] + 1j * NIVELES[idx // 4]
    # 2) Coeficientes del canal: CN(0, p_k) -> amplitud Rayleigh, fase uniforme
    g = rng.standard_normal((n, L_CANAL)) + 1j * rng.standard_normal((n, L_CANAL))
    canal = g * np.sqrt(p_canal / 2.0)
    # 3) Ruido gaussiano complejo de varianza 1 (se escala después con la potencia de cada ventana)
    w = rng.standard_normal((n, N_MUESTRAS)) + 1j * rng.standard_normal((n, N_MUESTRAS))
    w /= np.sqrt(2.0)

    limpia = np.empty((n, N_MUESTRAS), dtype=np.complex128)
    for i in range(n):
        up = np.zeros(N_SIMB * SPS, dtype=np.complex128)
        up[::SPS] = simb[i]                          # sobremuestreo por inserción de ceros
        tx = np.convolve(up, h_rrc)                  # conformado RRC
        rx = np.convolve(tx, canal[i])               # canal multitrayecto
        limpia[i] = rx[INICIO:INICIO + N_MUESTRAS]   # recorte en zona estacionaria

    p_limpia = np.mean(np.abs(limpia) ** 2, axis=1)            # potencia de cada ventana
    sigma2 = p_limpia / (10.0 ** (snr_db / 10.0))              # SNR = P_limpia / sigma^2 (D35)
    ruidosa = limpia + w * np.sqrt(sigma2)[:, None]

    escala = np.sqrt(np.mean(np.abs(ruidosa) ** 2, axis=1))    # RMS de la entrada ruidosa (D36)
    ruidosa_n = ruidosa / escala[:, None]
    limpia_n = limpia / escala[:, None]

    def a_iq(z):  # complejo (n, 1024) -> float32 (n, 2, 1024): canal 0 = I, canal 1 = Q
        return np.stack([z.real, z.imag], axis=1).astype(np.float32)

    return a_iq(ruidosa_n), a_iq(limpia_n), escala.astype(np.float32), canal.astype(np.complex64)


def generar_particion(semilla, n, snr_fijo, h_rrc, p_canal):
    """Genera una partición completa por bloques de tamaño BLOQUE con un único generador.
    snr_fijo=None -> SNR uniforme en [SNR_MIN, SNR_MAX]."""
    rng = np.random.Generator(np.random.PCG64(semilla))
    partes = {"ruidosa": [], "limpia": [], "snr_db": [], "escala": [], "canal": []}
    hechos = 0
    while hechos < n:
        m = min(BLOQUE, n - hechos)
        if snr_fijo is None:
            snr = rng.uniform(SNR_MIN, SNR_MAX, size=m)
        else:
            snr = np.full(m, snr_fijo, dtype=np.float64)
        r, l, e, c = generar_bloque(rng, m, snr, h_rrc, p_canal)
        partes["ruidosa"].append(r)
        partes["limpia"].append(l)
        partes["snr_db"].append(snr.astype(np.float32))
        partes["escala"].append(e)
        partes["canal"].append(c)
        hechos += m
    return {k: np.concatenate(v) for k, v in partes.items()}


def sha256_fichero(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3: genera el dataset sintético de denoising I/Q.")
    ap.add_argument("--dir-salida", type=Path, default=DIR_BASE / "datos",
                    help="carpeta de salida (por defecto Metodologia_Oficial/datos)")
    ap.add_argument("--n-train", type=int, default=40000)
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--n-test-por-snr", type=int, default=1000)
    ap.add_argument("--sobrescribir", action="store_true",
                    help="permite sobrescribir .npy existentes")
    args = ap.parse_args(argv)

    salida = args.dir_salida
    salida.mkdir(parents=True, exist_ok=True)
    existentes = sorted(salida.glob("*.npy"))
    if existentes and not args.sobrescribir:
        print(f"ERROR: ya hay {len(existentes)} .npy en {salida}. Usa --sobrescribir si es intencionado.")
        return 2

    h_rrc = filtro_rrc()
    p_canal = perfil_retardo()

    # Flujos independientes: hijo 0 = train, 1 = val, 2..6 = grupos de test (D37)
    hijos = np.random.SeedSequence(SEMILLA_MAESTRA).spawn(2 + len(SNR_TEST))

    t0 = time.time()
    datos = {}
    print(f"[{VERSION}] generando train ({args.n_train})...", flush=True)
    datos["train"] = generar_particion(hijos[0], args.n_train, None, h_rrc, p_canal)
    print(f"[{VERSION}] generando val ({args.n_val})...", flush=True)
    datos["val"] = generar_particion(hijos[1], args.n_val, None, h_rrc, p_canal)
    grupos = []
    for j, snr in enumerate(SNR_TEST):
        print(f"[{VERSION}] generando test SNR={snr:g} dB ({args.n_test_por_snr})...", flush=True)
        grupos.append(generar_particion(hijos[2 + j], args.n_test_por_snr, snr, h_rrc, p_canal))
    datos["test"] = {k: np.concatenate([g[k] for g in grupos]) for k in grupos[0]}
    t_gen = time.time() - t0

    # Guardado y hashes
    lineas_hash = []
    for part in ("train", "val", "test"):
        for campo in ("ruidosa", "limpia", "snr_db", "escala", "canal"):
            nombre = f"{part}_{campo}.npy"
            np.save(salida / nombre, datos[part][campo])
    for ruta in sorted(salida.glob("*.npy")):
        lineas_hash.append(f"{sha256_fichero(ruta)}  {ruta.name}")
    # Formato compatible con sha256sum -c
    (salida / "hashes.txt").write_text("\n".join(lineas_hash) + "\n")

    meta = {
        "version": VERSION,
        "semilla_maestra": SEMILLA_MAESTRA,
        "bloque": BLOQUE,
        "n_muestras": N_MUESTRAS, "sps": SPS, "beta": BETA, "span_simbolos": SPAN,
        "modulacion": "16-QAM", "l_canal": L_CANAL, "tau_canal_muestras": TAU_CANAL,
        "perfil_retardo": [round(float(x), 6) for x in p_canal],
        "snr_train_val_db": [SNR_MIN, SNR_MAX], "snr_test_db": list(SNR_TEST),
        "n_train": args.n_train, "n_val": args.n_val, "n_test_por_snr": args.n_test_por_snr,
        "formato": "float32 (N, 2, 1024); canal 0 = I, canal 1 = Q; normalizado por RMS de la ruidosa",
        "sha256_generador": sha256_fichero(Path(__file__).resolve()),
        "numpy": np.__version__, "python": platform.python_version(),
        "plataforma": platform.platform(), "maquina": platform.machine(),
        "segundos_generacion": round(t_gen, 1),
        "fecha": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (salida / "metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    total_mb = sum(r.stat().st_size for r in salida.glob("*.npy")) / 1e6
    print(f"[{VERSION}] OK: {len(lineas_hash)} ficheros, {total_mb:.1f} MB, generación {t_gen:.1f} s")
    print(f"[{VERSION}] hashes en {salida / 'hashes.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
