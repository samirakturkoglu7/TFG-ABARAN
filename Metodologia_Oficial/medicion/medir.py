#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/medir.py · Librería común de medida (latencia, energía y memoria).

Este fichero crece por partes. Contenido de esta versión (VERSION = "P2-3c-v1"):
  3a - parsear_linea / leer_log : convierten texto de tegrastats en objetos Muestra.
       integrar_trapecio        : energía de una ventana a partir de potencia y tiempo.
       TegrastatsSampler        : lanza tegrastats en segundo plano y lo lee línea a línea.
  3b - ContextoMedida, ResultadoMedicion y medir_inferencia (modos latencia, throughput y ambos).
  3c - Etapas / medir_etapas: cronómetro por etapas con sincronización CUDA en 1 de cada N llamadas.
  CLI: `version`, `probar-sampler`, `demo-inferencia`, `demo-etapas`.

Parser, trapecio y sampler usan solo la librería estándar (se prueban en un PC sin GPU).
torch se importa la primera vez que hace falta (medir_inferencia).
Las rutas se calculan respecto a este fichero (nunca rutas absolutas fijas).
"""
from __future__ import annotations

import argparse
import atexit
import gzip
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

VERSION = "P2-3c-v1"

# medicion/medir.py -> parents[1] = Metodologia_Oficial
RAIZ = Path(__file__).resolve().parents[1]


class SamplerError(RuntimeError):
    """El lector de tegrastats no pudo arrancar o murió."""


# =============================================================================
# 1. Parser de líneas de tegrastats
# =============================================================================
# Se extrae por NOMBRE de campo, no por posición: sin sudo faltan campos
# (EMC_FREQ, la frecuencia de GR3D, NVDEC...) y el parser debe tolerarlo.
_RE_FECHA = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})\s+")
_RE_RAM = re.compile(r"\bRAM (\d+)/(\d+)MB")
_RE_SWAP = re.compile(r"\bSWAP (\d+)/(\d+)MB")
_RE_CPU = re.compile(r"\bCPU \[([^\]]*)\]")
_RE_NUCLEO = re.compile(r"^(\d+)%@(\d+)$")
_RE_EMC = re.compile(r"\bEMC_FREQ (\d+)%(?:@(\d+))?")
_RE_GR3D = re.compile(r"\bGR3D_FREQ (\d+)%(?:@\[(\d+)(?:,\d+)*\])?")
_RE_TEMP = re.compile(r"\b([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C\b")
_RE_RAIL = re.compile(r"\b(VDD_[A-Z0-9_]+) (\d+)mW/(\d+)mW")
_RE_PREFIJO = re.compile(r"^(\d+(?:\.\d+)?)\t(.*)$")   # "<t_monotónico>\t<línea cruda>"


@dataclass
class Muestra:
    """Una línea de tegrastats interpretada."""
    t: float | None                 # time.monotonic() al LEER la línea (s). None en logs sin prefijo
    fecha_txt: str                  # fecha de tegrastats (resolución de 1 s: NO sirve para alinear)
    ram_usada_mb: int
    ram_total_mb: int
    swap_usada_mb: int
    cpu: list = field(default_factory=list)        # (uso %, MHz) por núcleo; None si "off"
    emc_pct: float | None = None                   # solo con sudo
    emc_mhz: int | None = None                     # solo con sudo
    gr3d_pct: float | None = None
    gr3d_mhz: int | None = None                    # solo con sudo
    temp_c: dict = field(default_factory=dict)     # cpu, gpu, tj, soc0, soc1, soc2
    p_mw: dict = field(default_factory=dict)       # VALOR INSTANTÁNEO por raíl (el que se usa)
    p_media_acum_mw: dict = field(default_factory=dict)  # segundo valor (media acumulada): NO se usa

    def temp_max_c(self) -> float | None:
        return max(self.temp_c.values()) if self.temp_c else None


def parsear_linea(texto: str) -> Muestra | None:
    """Interpreta UNA línea de tegrastats. Devuelve None si no es una línea de datos
    (vacía, comentario '#', mensaje de error) o si no trae el raíl VDD_IN."""
    s = texto.strip()
    if not s or s.startswith("#"):
        return None
    m_fecha = _RE_FECHA.match(s)
    m_ram = _RE_RAM.search(s)
    if not m_fecha or not m_ram:
        return None

    p_inst, p_media = {}, {}
    for nombre, inst, media in _RE_RAIL.findall(s):
        p_inst[nombre] = int(inst)       # primer valor = instantáneo
        p_media[nombre] = int(media)     # segundo valor = media acumulada desde el arranque
    if "VDD_IN" not in p_inst:
        return None

    m_swap = _RE_SWAP.search(s)
    cpu = []
    m_cpu = _RE_CPU.search(s)
    if m_cpu:
        for item in m_cpu.group(1).split(","):
            mn = _RE_NUCLEO.match(item.strip())
            cpu.append((float(mn.group(1)), int(mn.group(2))) if mn else None)

    m_emc = _RE_EMC.search(s)
    m_gr = _RE_GR3D.search(s)
    return Muestra(
        t=None,
        fecha_txt=m_fecha.group(1),
        ram_usada_mb=int(m_ram.group(1)),
        ram_total_mb=int(m_ram.group(2)),
        swap_usada_mb=int(m_swap.group(1)) if m_swap else 0,
        cpu=cpu,
        emc_pct=float(m_emc.group(1)) if m_emc else None,
        emc_mhz=int(m_emc.group(2)) if (m_emc and m_emc.group(2)) else None,
        gr3d_pct=float(m_gr.group(1)) if m_gr else None,
        gr3d_mhz=int(m_gr.group(2)) if (m_gr and m_gr.group(2)) else None,
        temp_c={n: float(v) for n, v in _RE_TEMP.findall(s)},
        p_mw=p_inst,
        p_media_acum_mw=p_media,
    )


def leer_log(ruta) -> list:
    """Lee un log (también .gz). Acepta dos formatos:
      - crudo de tegrastats (p. ej. los de P1, con cabecera '#'): t = None
      - propio de TegrastatsSampler: '<t_monotónico>\\t<línea cruda>' -> t relleno"""
    ruta = str(ruta)
    abrir = gzip.open if ruta.endswith(".gz") else open
    salida = []
    with abrir(ruta, "rt", encoding="utf-8", errors="replace") as fh:
        for linea in fh:
            linea = linea.rstrip("\n")
            t = None
            m = _RE_PREFIJO.match(linea)
            if m:
                t, linea = float(m.group(1)), m.group(2)
            mu = parsear_linea(linea)
            if mu is not None:
                mu.t = t
                salida.append(mu)
    return salida


# =============================================================================
# 2. Estadística mínima (sin numpy, para poder probar en cualquier PC)
# =============================================================================
def _mediana(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _percentil(xs, q):
    """Percentil q (0-100) con interpolación lineal (igual que numpy por defecto)."""
    xs = sorted(xs)
    if not xs:
        return float("nan")
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


# =============================================================================
# 3. Energía: integral trapezoidal
# =============================================================================
def integrar_trapecio(t, p_mw, t0, t1, desfase_s=0.0, hueco_factor=3.0):
    """Energía (mJ) entre t0 y t1 integrando la potencia con la regla del trapecio.

    t        : marcas de tiempo monotónicas (s), no decrecientes
    p_mw     : potencia instantánea (mW) en cada marca
    t0, t1   : ventana de medida (s, mismo reloj que t)
    desfase_s: se integra en [t0+desfase, t1+desfase] (compensa el retardo del sensor; 0 por defecto)
    Devuelve (energia_mj, cobertura). cobertura = fracción de la ventana NO afectada por huecos
    (huecos = intervalos entre muestras mayores que hueco_factor x la mediana).

    Los bordes se interpolan linealmente. Exige una muestra anterior a la ventana y otra
    posterior: por eso el sampler se arranca antes y se para después de medir.
    mW x s = mJ."""
    if len(t) != len(p_mw) or len(t) < 2:
        raise ValueError("hacen falta al menos 2 muestras y t y p_mw de la misma longitud")
    a, b = t0 + desfase_s, t1 + desfase_s
    if not b > a:
        raise ValueError("ventana vacía o invertida")
    if t[0] > a or t[-1] < b:
        raise ValueError(
            f"la ventana [{a:.3f}, {b:.3f}] se sale de las muestras [{t[0]:.3f}, {t[-1]:.3f}]: "
            "arranca el sampler antes y páralo después de la ventana")
    dts = [y - x for x, y in zip(t, t[1:])]
    if any(d < 0 for d in dts):
        raise ValueError("las marcas de tiempo no son crecientes")
    positivos = [d for d in dts if d > 0]
    umbral = hueco_factor * _mediana(positivos) if positivos else float("inf")

    energia, t_hueco = 0.0, 0.0
    for i in range(len(t) - 1):
        x0, x1 = t[i], t[i + 1]
        if x1 <= a or x0 >= b:
            continue
        lo, hi = max(x0, a), min(x1, b)
        if hi <= lo:
            continue
        p0, p1 = p_mw[i], p_mw[i + 1]
        plo = p0 + (p1 - p0) * (lo - x0) / (x1 - x0)
        phi = p0 + (p1 - p0) * (hi - x0) / (x1 - x0)
        energia += 0.5 * (plo + phi) * (hi - lo)
        if (x1 - x0) > umbral:
            t_hueco += hi - lo
    return energia, 1.0 - t_hueco / (b - a)


# =============================================================================
# 4. TegrastatsSampler
# =============================================================================
def _pids_tegrastats() -> list:
    """PIDs de tegrastats ya en marcha ([] si no hay o no se puede comprobar)."""
    try:
        r = subprocess.run(["pgrep", "-x", "tegrastats"], capture_output=True, text=True, timeout=3)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    return [int(x) for x in r.stdout.split() if x.isdigit()]


class TegrastatsSampler:
    """Lanza tegrastats en segundo plano, lo lee línea a línea y guarda cada muestra con una
    marca time.monotonic() tomada AL LEER la línea (el reloj propio de tegrastats tiene
    resolución de 1 s y no sirve para alinear).

    Log propio: '<t_monotónico>\\t<línea cruda>' (si ruta_log no es None). leer_log() lo relee.

    Uso:
        with TegrastatsSampler(ruta_log="x.log") as s:
            ...
            e_mj, cob = s.energia_mj(t0, t1)
    """

    def __init__(self, intervalo_ms=100, ruta_log=None, usar_sudo=False,
                 hueco_factor=3.0, binario="tegrastats"):
        self.intervalo_ms = int(intervalo_ms)
        self.ruta_log = str(ruta_log) if ruta_log else None
        self.usar_sudo = bool(usar_sudo)
        self.hueco_factor = float(hueco_factor)
        self.binario = binario
        self.muestras: list = []       # crece mientras corre (append atómico por el GIL)
        self.errores: list = []        # líneas que no son datos (mensajes de error de tegrastats/sudo)
        self._proc = None
        self._hilo = None
        self._log = None
        self._fin = threading.Event()  # el hilo lector llegó al final del flujo

    # ---------- ciclo de vida ----------
    def start(self, timeout_s=5.0):
        if self._proc is not None:
            raise SamplerError("el sampler ya está iniciado")
        exe = shutil.which(self.binario)
        if exe is None:
            raise SamplerError(f"no se encuentra '{self.binario}' en el PATH")
        ajenos = _pids_tegrastats()
        if ajenos:
            raise SamplerError(
                f"ya hay un tegrastats en marcha (PID {ajenos}). Dos a la vez falsean la medida: "
                "páralo antes (sudo tegrastats --stop, o kill <PID>)")
        cmd = ([ "sudo", "-n"] if self.usar_sudo else []) + [exe, "--interval", str(self.intervalo_ms)]
        if self.ruta_log:
            Path(self.ruta_log).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.ruta_log, "w", encoding="utf-8", buffering=1)
            self._log.write(f"# EXP-P2 {VERSION} tegrastats intervalo={self.intervalo_ms}ms "
                            f"sudo={int(self.usar_sudo)} formato='<t_mono>\\t<linea>'\n")
        self._fin.clear()
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
        self._hilo = threading.Thread(target=self._leer, name="tegrastats-lector", daemon=True)
        self._hilo.start()
        atexit.register(self.stop)

        # Esperar a la primera muestra: si no llega, casi siempre es un error de sudo/permisos.
        limite = time.monotonic() + timeout_s
        while not self.muestras and time.monotonic() < limite and self._proc.poll() is None:
            time.sleep(0.02)
        if not self.muestras:
            detalle = " | ".join(self.errores[-3:]) or "sin salida"
            self.stop()
            raise SamplerError(f"tegrastats no produjo datos en {timeout_s:.0f} s ({detalle})")
        return self

    def _leer(self):
        """Hilo lector: bloqueado en read() casi todo el tiempo (coste de CPU despreciable)."""
        fd = self._proc.stdout.fileno()
        buf = b""
        while True:
            try:
                trozo = os.read(fd, 65536)
            except OSError:
                break
            if not trozo:
                break
            ahora = time.monotonic()          # UNA marca por lectura; hoy llega una línea por lectura
            buf += trozo
            *lineas, buf = buf.split(b"\n")
            for raw in lineas:
                texto = raw.decode("utf-8", "replace").rstrip("\r")
                mu = parsear_linea(texto)
                if mu is None:
                    if texto.strip() and len(self.errores) < 50:
                        self.errores.append(texto[:200])
                    continue
                mu.t = ahora
                self.muestras.append(mu)
                if self._log is not None:
                    self._log.write(f"{ahora:.6f}\t{texto}\n")
        self._fin.set()

    def stop(self):
        """Para tegrastats y cierra el log. Se puede llamar varias veces."""
        p, self._proc = self._proc, None
        if p is None:
            return
        try:
            atexit.unregister(self.stop)
        except Exception:
            pass
        try:
            p.terminate()                     # con sudo, sudo reenvía la señal a tegrastats
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=3)
        except ProcessLookupError:
            pass
        if self._hilo is not None:
            self._hilo.join(timeout=2)
        try:
            p.stdout.close()
        except Exception:
            pass
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    # ---------- consultas ----------
    def vivo(self) -> bool:
        """False si tegrastats murió (o no se ha iniciado)."""
        return self._proc is not None and self._proc.poll() is None and not self._fin.is_set()

    def ultima(self):
        return self.muestras[-1] if self.muestras else None

    def _tiempos(self):
        return [m.t for m in list(self.muestras)]

    def tasa_efectiva(self) -> float:
        """Muestras por segundo medidas con el reloj monotónico."""
        ts = self._tiempos()
        if len(ts) < 2 or ts[-1] <= ts[0]:
            return 0.0
        return (len(ts) - 1) / (ts[-1] - ts[0])

    def huecos(self) -> list:
        """Intervalos (t_ini, t_fin) entre muestras mayores que hueco_factor x la mediana."""
        ts = self._tiempos()
        dts = [b - a for a, b in zip(ts, ts[1:])]
        pos = [d for d in dts if d > 0]
        if not pos:
            return []
        umbral = self.hueco_factor * _mediana(pos)
        return [(a, b) for a, b in zip(ts, ts[1:]) if (b - a) > umbral]

    def serie(self, rail="VDD_IN"):
        """(tiempos, potencias en mW) del raíl indicado (valor instantáneo)."""
        ms = [m for m in list(self.muestras) if rail in m.p_mw]
        return [m.t for m in ms], [m.p_mw[rail] for m in ms]

    def energia_mj(self, t0, t1, rail="VDD_IN", desfase_s=0.0):
        t, p = self.serie(rail)
        return integrar_trapecio(t, p, t0, t1, desfase_s=desfase_s, hueco_factor=self.hueco_factor)

    def resumen(self) -> dict:
        ts = self._tiempos()
        dts = [(b - a) * 1000 for a, b in zip(ts, ts[1:])]
        return {
            "n_muestras": len(ts),
            "duracion_s": (ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
            "tasa_muestras_s": self.tasa_efectiva(),
            "intervalo_mediana_ms": _mediana(dts),
            "intervalo_p95_ms": _percentil(dts, 95),
            "intervalo_max_ms": max(dts) if dts else float("nan"),
            "n_huecos": len(self.huecos()),
        }


# =============================================================================
# 5. Medición de inferencia: latencia y throughput
# =============================================================================
_TORCH = None


def _torch():
    """Importa torch la primera vez que se necesita (el parser debe funcionar sin torch)."""
    global _TORCH
    if _TORCH is None:
        import torch
        _TORCH = torch
    return _TORCH


def _exigir_cuda():
    torch = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible: medir_inferencia necesita la GPU")
    return torch


@dataclass
class ContextoMedida:
    """Metadatos de una medición (van a las columnas de mediciones.csv)."""
    fase: str                          # "train" | "infer"
    modelo: str
    tamano_bc: int | None
    kd: int | None
    runtime: str                       # "pytorch" | "tensorrt"
    precision: str                     # "fp32" | "fp16" | "int8"
    batch: int
    repeticion: int
    seed: int
    engine_mb: float | None = None
    cuda_extra_mb: float = 0.0         # memoria de GPU que PyTorch no ve (contexto de TensorRT)


@dataclass
class ResultadoMedicion:
    """Resultado de medir_inferencia. Los campos de energía, memoria y estado se añaden en 3d."""
    ctx: ContextoMedida
    modo: str
    calentamiento: int = 0
    # --- pasada de latencia (eventos CUDA, sincronizando cada iteración)
    n_iter: int | None = None
    dur_lat_s: float | None = None
    t_lat: tuple | None = None                 # (t0, t1) con time.monotonic(): ventana de esa pasada
    lat_media_ms: float | None = None
    lat_std_ms: float | None = None            # desviación típica muestral (ddof = 1)
    lat_p50_ms: float | None = None
    lat_p95_ms: float | None = None
    lat_p99_ms: float | None = None
    lat_min_ms: float | None = None
    lat_max_ms: float | None = None
    lat_wall_p50_ms: float | None = None       # control: perf_counter alrededor de cada iteración
    lat_wall_p99_ms: float | None = None
    sobrecoste_wall_ms: float | None = None    # mediana(wall) - mediana(eventos)
    lat_ms: list | None = None                 # latencias crudas (solo con guardar_lat=True)
    # --- pasada de throughput (sincroniza solo al final de cada bloque)
    n_iter_thr: int | None = None
    dur_thr_s: float | None = None
    t_thr: tuple | None = None
    throughput_mps: float | None = None        # muestras por segundo = n_iter_thr x batch / dur_thr_s
    # --- banderas: "iter_insuficientes_lat", "ventana_corta_lat", "iter_insuficientes_thr", "ventana_corta_thr"
    avisos: list = field(default_factory=list)


def _estadisticas(xs) -> dict:
    n = len(xs)
    return {
        "media": sum(xs) / n,
        "std": statistics.stdev(xs) if n > 1 else 0.0,
        "p50": _percentil(xs, 50), "p95": _percentil(xs, 95), "p99": _percentil(xs, 99),
        "min": min(xs), "max": max(xs),
    }


def _pasada_latencia(infer_fn, min_iter, min_seg, max_seg) -> dict:
    """Cronometra CADA iteración con eventos CUDA y sincroniza al acabarla.
    Sigue hasta cumplir a la vez min_iter iteraciones y min_seg segundos (o hasta max_seg)."""
    torch = _exigir_cuda()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    lat, wall = [], []
    torch.cuda.synchronize()
    t0 = time.monotonic()
    while True:
        w0 = time.perf_counter()
        e0.record()
        infer_fn()
        e1.record()
        e1.synchronize()                  # espera a que la GPU llegue al evento final
        w1 = time.perf_counter()
        lat.append(e0.elapsed_time(e1))   # ms entre los dos eventos (reloj de la GPU)
        wall.append((w1 - w0) * 1000.0)   # ms medidos por la CPU: solo como control
        dur = time.monotonic() - t0
        if len(lat) >= min_iter and dur >= min_seg:
            break
        if dur >= max_seg:
            break
    t1 = time.monotonic()
    return {"lat": lat, "wall": wall, "t0": t0, "t1": t1, "n": len(lat), "dur": t1 - t0,
            "completa": len(lat) >= min_iter and (t1 - t0) >= min_seg}


def _pasada_throughput(infer_fn, min_iter, min_seg, max_seg) -> dict:
    """Lanza iteraciones seguidas y sincroniza solo al final de cada bloque.
    Un piloto de 20 iteraciones estima el tiempo por iteración para dimensionar el bloque."""
    torch = _exigir_cuda()
    torch.cuda.synchronize()
    p0 = time.perf_counter()
    for _ in range(20):
        infer_fn()
    torch.cuda.synchronize()
    t_iter = max((time.perf_counter() - p0) / 20.0, 1e-9)
    n_bloque = max(min_iter, math.ceil(1.05 * min_seg / t_iter))
    n_bloque = min(n_bloque, max(1, int(max_seg / t_iter)))
    n_tot = 0
    t0 = time.monotonic()
    while True:
        for _ in range(n_bloque):
            infer_fn()
        torch.cuda.synchronize()
        n_tot += n_bloque
        dur = time.monotonic() - t0
        if (n_tot >= min_iter and dur >= min_seg) or dur >= max_seg:
            break
        # otro bloque con lo que falta, usando la velocidad ya medida
        t_it = dur / n_tot
        falta = max(min_iter - n_tot, math.ceil(1.05 * (min_seg - dur) / t_it) if dur < min_seg else 0)
        cabe = max(1, int((max_seg - dur) / t_it))        # sin pasarse del tope de tiempo
        n_bloque = min(max(1, falta), cabe)
    t1 = time.monotonic()
    return {"n": n_tot, "t0": t0, "t1": t1, "dur": t1 - t0,
            "completa": n_tot >= min_iter and (t1 - t0) >= min_seg}


def medir_inferencia(infer_fn, ctx, modo="ambos", calentamiento=50, min_iter=500, min_seg=10.0,
                     max_seg=600.0, guardar_lat=False) -> ResultadoMedicion:
    """Mide una inferencia.

    infer_fn(): sin argumentos; ejecuta UNA inferencia de un batch ya preparado, en el stream
                actual de CUDA (para TensorRT: torch.cuda.current_stream().cuda_stream).
    ctx       : ContextoMedida (el batch se usa para el throughput).
    modo      : "latencia" | "throughput" | "ambos" (por defecto: dos pasadas, ver D11).
    Primero `calentamiento` iteraciones sin medir; después cada pasada sigue hasta cumplir a la vez
    min_iter iteraciones y min_seg segundos (o hasta max_seg: entonces se avisa).
    En esta versión (3b) no hay energía, memoria ni comprobación del perfil: llegan en 3d."""
    if modo not in ("latencia", "throughput", "ambos"):
        raise ValueError("modo debe ser 'latencia', 'throughput' o 'ambos'")
    torch = _exigir_cuda()
    r = ResultadoMedicion(ctx=ctx, modo=modo, calentamiento=calentamiento)

    for _ in range(calentamiento):        # calentamiento: no se mide
        infer_fn()
    torch.cuda.synchronize()

    if modo in ("latencia", "ambos"):
        p = _pasada_latencia(infer_fn, min_iter, min_seg, max_seg)
        est = _estadisticas(p["lat"])
        est_w = _estadisticas(p["wall"])
        r.n_iter, r.dur_lat_s, r.t_lat = p["n"], p["dur"], (p["t0"], p["t1"])
        r.lat_media_ms, r.lat_std_ms = est["media"], est["std"]
        r.lat_p50_ms, r.lat_p95_ms, r.lat_p99_ms = est["p50"], est["p95"], est["p99"]
        r.lat_min_ms, r.lat_max_ms = est["min"], est["max"]
        r.lat_wall_p50_ms, r.lat_wall_p99_ms = est_w["p50"], est_w["p99"]
        r.sobrecoste_wall_ms = est_w["p50"] - est["p50"]
        if guardar_lat:
            r.lat_ms = p["lat"]
        if p["n"] < min_iter:
            r.avisos.append("iter_insuficientes_lat")
        if p["dur"] < min_seg:
            r.avisos.append("ventana_corta_lat")
        torch.cuda.synchronize()

    if modo in ("throughput", "ambos"):
        p = _pasada_throughput(infer_fn, min_iter, min_seg, max_seg)
        r.n_iter_thr, r.dur_thr_s, r.t_thr = p["n"], p["dur"], (p["t0"], p["t1"])
        r.throughput_mps = p["n"] * ctx.batch / p["dur"]
        if p["n"] < min_iter:
            r.avisos.append("iter_insuficientes_thr")
        if p["dur"] < min_seg:
            r.avisos.append("ventana_corta_thr")
    return r


# =============================================================================
# 6. Cronómetro por etapas (entrenamiento e inferencia)
# =============================================================================
ETAPAS_CANONICAS = {
    "train": ("carga_datos", "forward", "forward_teacher", "backward", "optim_step", "validacion"),
    "infer": ("preproceso", "inferencia", "postproceso"),
}
ETAPA_TOTAL = "total_extremo_a_extremo"
COLUMNAS_ETAPAS = ["run_id", "fase", "etapa", "n", "media_ms", "p50_ms", "p95_ms", "total_s", "porcentaje_total"]


class _Etapa:
    """Context manager de UNA llamada a una etapa (clase propia: más barata que contextlib)."""
    __slots__ = ("_e", "_nombre", "_medir", "_t0")

    def __init__(self, e, nombre, medir):
        self._e, self._nombre, self._medir, self._t0 = e, nombre, medir, 0.0

    def __enter__(self):
        e = self._e
        if e._dentro is not None:
            raise RuntimeError(f"etapa '{self._nombre}' dentro de '{e._dentro}': no se pueden anidar")
        e._dentro = self._nombre
        if self._medir:
            e._sync()                      # vacía el trabajo pendiente de la etapa anterior
            self._t0 = time.perf_counter()
        return self

    def __exit__(self, tipo, valor, tb):
        e = self._e
        e._dentro = None
        if self._medir and tipo is None:
            e._sync()                      # espera a que la GPU acabe lo lanzado en esta etapa
            e._tiempos[self._nombre].append((time.perf_counter() - self._t0) * 1000.0)
        return False


class Etapas:
    """Cronometra las etapas de un bucle de entrenamiento o de inferencia.

    Solo 1 de cada `sync_cada` llamadas a cada etapa se cronometra (con torch.cuda.synchronize() al
    entrar y al salir). El resto solo se cuenta, para no romper el solapamiento CPU-GPU en todos los
    pasos. El tiempo de principio a fin sí cubre todas las llamadas.

        with Etapas("train", sync_cada=10) as et:
            for ...:
                with et.etapa("forward"):
                    ...
        filas = et.filas_etapas(run_id)

    Con sync_cada = 1 todo es exacto. Con sync_cada > 1, `total_s` de cada etapa es una EXTRAPOLACIÓN:
    media de las llamadas cronometradas x número total de llamadas.
    Sin CUDA (p. ej. en un PC) no se sincroniza: solo se mide tiempo de CPU."""

    def __init__(self, fase, sync_cada=10):
        if fase not in ETAPAS_CANONICAS:
            raise ValueError("fase debe ser 'train' o 'infer'")
        if int(sync_cada) < 1:
            raise ValueError("sync_cada debe ser >= 1")
        self.fase = fase
        self.sync_cada = int(sync_cada)
        self.avisos: list = []
        self.total_s: float | None = None
        self._llamadas: dict = {}          # etapa -> número de llamadas (todas)
        self._tiempos: dict = {}           # etapa -> [ms] de las llamadas cronometradas
        self._dentro = None
        self._cuda = None
        self._t_ini = None

    def _sync(self):
        if self._cuda is not None:
            self._cuda.synchronize()

    def __enter__(self):
        try:
            torch = _torch()
            self._cuda = torch.cuda if torch.cuda.is_available() else None
        except ImportError:
            self._cuda = None
        self._sync()
        self._t_ini = time.perf_counter()
        return self

    def __exit__(self, tipo, valor, tb):
        self._sync()
        self.total_s = time.perf_counter() - self._t_ini
        return False

    def etapa(self, nombre):
        k = self._llamadas.get(nombre, 0)
        self._llamadas[nombre] = k + 1
        if nombre not in self._tiempos:
            self._tiempos[nombre] = []
            if nombre not in ETAPAS_CANONICAS[self.fase]:
                self.avisos.append(f"etapa_no_canonica:{nombre}")
        return _Etapa(self, nombre, (k % self.sync_cada) == 0)

    def llamadas(self) -> dict:
        """Número total de llamadas de cada etapa (cronometradas o no)."""
        return dict(self._llamadas)

    def resumen(self) -> list:
        """Filas con las columnas de etapas.csv (sin run_id) y, al final, el tiempo de principio a fin."""
        if self.total_s is None:
            raise RuntimeError("usa Etapas como context manager (with ...) antes de pedir el resumen")
        filas = []
        for nombre, ms in self._tiempos.items():
            if not ms:
                continue
            media = sum(ms) / len(ms)
            total = media * self._llamadas[nombre] / 1000.0
            filas.append({"fase": self.fase, "etapa": nombre, "n": len(ms), "media_ms": media,
                          "p50_ms": _percentil(ms, 50), "p95_ms": _percentil(ms, 95),
                          "total_s": total, "porcentaje_total": 100.0 * total / self.total_s})
        t_ms = self.total_s * 1000.0
        filas.append({"fase": self.fase, "etapa": ETAPA_TOTAL, "n": 1, "media_ms": t_ms,
                      "p50_ms": t_ms, "p95_ms": t_ms, "total_s": self.total_s, "porcentaje_total": 100.0})
        return filas

    def filas_etapas(self, run_id) -> list:
        return [{"run_id": run_id, **f} for f in self.resumen()]

    def cuadre(self) -> dict:
        """Suma de las etapas frente al tiempo de principio a fin (validación g)."""
        filas = [f for f in self.resumen() if f["etapa"] != ETAPA_TOTAL]
        suma = sum(f["total_s"] for f in filas)
        return {"suma_etapas_s": suma, "total_s": self.total_s,
                "desviacion_pct": 100.0 * (suma - self.total_s) / self.total_s}


def medir_etapas(fase, sync_cada=10) -> Etapas:
    """Atajo: `with medir_etapas('train', 10) as et: ... with et.etapa('forward'): ...`"""
    return Etapas(fase, sync_cada)


# =============================================================================
# 7. CLI
# =============================================================================
def _cmd_probar_sampler(args) -> int:
    ruta_log = args.log or (RAIZ / "P2" / "resultados" / "paso3a" /
                            f"probar_sampler_{datetime.now():%Y%m%d_%H%M%S}.log")
    print(f"medir.py {VERSION} · probar-sampler · {args.segundos:.0f} s · sudo={args.sudo}")
    with TegrastatsSampler(ruta_log=ruta_log, usar_sudo=args.sudo) as s:
        time.sleep(args.segundos)
        ts, ps = s.serie("VDD_IN")
        # ventana = todo menos 0,5 s en cada borde (el trapecio necesita muestras a ambos lados)
        t0, t1 = ts[0] + 0.5, ts[-1] - 0.5
        e_mj, cob = s.energia_mj(t0, t1)
        dur = t1 - t0
        ult = s.ultima()
        res = s.resumen()
    media_aritm = sum(ps) / len(ps)
    print(f"  muestras: {res['n_muestras']}  duración: {res['duracion_s']:.2f} s  "
          f"tasa: {res['tasa_muestras_s']:.2f} muestras/s")
    print(f"  intervalo entre muestras (ms): mediana {res['intervalo_mediana_ms']:.1f}  "
          f"p95 {res['intervalo_p95_ms']:.1f}  máx {res['intervalo_max_ms']:.1f}  huecos: {res['n_huecos']}")
    print(f"  VDD_IN: media aritmética {media_aritm:.1f} mW | media ponderada por tiempo "
          f"(trapecio) {e_mj / dur:.1f} mW | energía en {dur:.2f} s = {e_mj / 1000:.3f} J | cobertura {cob:.3f}")
    print(f"  última muestra: RAM {ult.ram_usada_mb}/{ult.ram_total_mb} MB, temp máx {ult.temp_max_c()} C, "
          f"EMC {ult.emc_mhz}, GPU {ult.gr3d_mhz}, núcleos {sum(1 for c in ult.cpu if c)} activos")
    print(f"  log: {ruta_log}")
    releido = leer_log(ruta_log)
    print(f"  releído con leer_log(): {len(releido)} muestras (deben ser {res['n_muestras']}) -> "
          f"{'OK' if len(releido) == res['n_muestras'] else 'MAL'}")
    return 0 if len(releido) == res['n_muestras'] else 1


def _cmd_demo_inferencia(args) -> int:
    """Demo didáctica: una red de `capas` multiplicaciones (batch x d) @ (d x d)."""
    torch = _exigir_cuda()
    torch.manual_seed(args.seed)
    x = torch.randn(args.batch, args.d, device="cuda")
    pesos = [torch.randn(args.d, args.d, device="cuda") / math.sqrt(args.d) for _ in range(args.capas)]

    def infer():
        with torch.no_grad():
            y = x
            for w in pesos:
                y = y @ w

    print(f"medir.py {VERSION} · demo-inferencia · batch={args.batch} d={args.d} capas={args.capas}")
    print("  AVISO: demo. No es una medida válida: no se comprueba el perfil ni las condiciones (llega en 3d).")

    # 1) Por qué hay que sincronizar: 20 inferencias sin y con sincronización
    for _ in range(10):
        infer()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    for _ in range(20):
        infer()
    ev1.record()
    t_sin = (time.perf_counter() - t0) * 1000
    torch.cuda.synchronize()
    t_con = (time.perf_counter() - t0) * 1000
    print(f"  20 inferencias -> perf_counter SIN sync: {t_sin:.2f} ms | CON sync: {t_con:.2f} ms | "
          f"eventos CUDA: {ev0.elapsed_time(ev1):.2f} ms")

    # 2) La medida
    ctx = ContextoMedida(fase="infer", modelo=f"demo_mlp_d{args.d}x{args.capas}", tamano_bc=None, kd=None,
                         runtime="pytorch", precision="fp32", batch=args.batch, repeticion=1, seed=args.seed)
    r = medir_inferencia(infer, ctx, modo=args.modo, min_iter=args.min_iter, min_seg=args.min_seg)
    if r.lat_media_ms is not None:
        print(f"  LATENCIA ({r.n_iter} iteraciones en {r.dur_lat_s:.1f} s): media {r.lat_media_ms:.3f} ms  "
              f"std {r.lat_std_ms:.3f}  p50 {r.lat_p50_ms:.3f}  p95 {r.lat_p95_ms:.3f}  "
              f"p99 {r.lat_p99_ms:.3f}  máx {r.lat_max_ms:.3f}")
        print(f"    control con perf_counter: p50 {r.lat_wall_p50_ms:.3f} ms  p99 {r.lat_wall_p99_ms:.3f} ms  "
              f"(sobrecoste p50 = {r.sobrecoste_wall_ms:+.3f} ms)")
    if r.throughput_mps is not None:
        por_lat = f" | 1000·batch/lat_media = {1000 * args.batch / r.lat_media_ms:.1f}" if r.lat_media_ms else ""
        print(f"  THROUGHPUT ({r.n_iter_thr} iteraciones en {r.dur_thr_s:.1f} s): "
              f"{r.throughput_mps:.1f} muestras/s{por_lat}")
    print(f"  avisos: {r.avisos or 'ninguno'}")
    return 0


def _cmd_demo_etapas(args) -> int:
    """Bucle de entrenamiento de juguete (Conv1d pequeña, datos aleatorios) medido con Etapas."""
    torch = _exigir_cuda()
    nn = torch.nn
    torch.manual_seed(args.seed)
    modelo = nn.Sequential(nn.Conv1d(2, 16, 9, padding=4), nn.ReLU(), nn.Conv1d(16, 2, 9, padding=4)).cuda()
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    B = args.batch
    for _ in range(20):                   # calentamiento (fuera de la medida)
        x = torch.randn(B, 2, 1024, device="cuda")
        opt.zero_grad(set_to_none=True)
        crit(modelo(x), x).backward()
        opt.step()
    torch.cuda.synchronize()

    print(f"medir.py {VERSION} · demo-etapas · sync_cada={args.sync_cada} · {args.epocas} épocas x {args.pasos} pasos, batch {B}")
    print("  AVISO: demo. No es una medida válida: no se comprueba el perfil ni las condiciones (llega en 3d).")
    with Etapas("train", sync_cada=args.sync_cada) as et:
        for _ in range(args.epocas):
            for _ in range(args.pasos):
                with et.etapa("carga_datos"):
                    x = torch.randn(B, 2, 1024).cuda()           # datos aleatorios generados en CPU
                    y = torch.randn(B, 2, 1024).cuda()
                with et.etapa("forward"):
                    perdida = crit(modelo(x), y)
                with et.etapa("backward"):
                    opt.zero_grad(set_to_none=True)
                    perdida.backward()
                with et.etapa("optim_step"):
                    opt.step()
            with et.etapa("validacion"):
                with torch.no_grad():
                    for _ in range(20):
                        crit(modelo(x), y)
    print(f"  {'etapa':26s} {'llamadas':>8s} {'n medidas':>9s} {'media ms':>9s} {'p50 ms':>8s} "
          f"{'p95 ms':>8s} {'total s':>8s} {'% total':>8s}")
    llam = et.llamadas()
    for f in et.resumen():
        print(f"  {f['etapa']:26s} {llam.get(f['etapa'], 1):8d} {f['n']:9d} {f['media_ms']:9.3f} {f['p50_ms']:8.3f} "
              f"{f['p95_ms']:8.3f} {f['total_s']:8.3f} {f['porcentaje_total']:8.1f}")
    c = et.cuadre()
    print(f"  suma de etapas {c['suma_etapas_s']:.3f} s frente a tiempo de principio a fin {c['total_s']:.3f} s "
          f"-> desviación {c['desviacion_pct']:+.2f} %  ({'exacto' if args.sync_cada == 1 else 'total_s por etapa extrapolado'})")
    print(f"  avisos: {et.avisos or 'ninguno'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"medir.py {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version", help="imprime la versión")
    p = sub.add_parser("probar-sampler", help="lanza tegrastats unos segundos y resume lo leído")
    p.add_argument("--segundos", type=float, default=5.0)
    p.add_argument("--sudo", action="store_true", help="lanzar tegrastats con sudo (necesita sudo en caché)")
    p.add_argument("--log", default=None, help="ruta del log (por defecto, P2/resultados/paso3a/)")
    d = sub.add_parser("demo-inferencia", help="demo de medir_inferencia con una red de matmul (necesita GPU)")
    d.add_argument("--batch", type=int, default=1)
    d.add_argument("--d", type=int, default=2048)
    d.add_argument("--capas", type=int, default=8)
    d.add_argument("--modo", default="ambos", choices=["latencia", "throughput", "ambos"])
    d.add_argument("--min-iter", type=int, default=500)
    d.add_argument("--min-seg", type=float, default=10.0)
    d.add_argument("--seed", type=int, default=123)
    e = sub.add_parser("demo-etapas", help="bucle de entrenamiento de juguete medido por etapas (necesita GPU)")
    e.add_argument("--sync-cada", type=int, default=10)
    e.add_argument("--epocas", type=int, default=2)
    e.add_argument("--pasos", type=int, default=300)
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--seed", type=int, default=123)
    a = ap.parse_args(argv)
    if a.cmd == "version":
        print(VERSION)
        return 0
    if a.cmd == "probar-sampler":
        return _cmd_probar_sampler(a)
    if a.cmd == "demo-inferencia":
        return _cmd_demo_inferencia(a)
    if a.cmd == "demo-etapas":
        return _cmd_demo_etapas(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
