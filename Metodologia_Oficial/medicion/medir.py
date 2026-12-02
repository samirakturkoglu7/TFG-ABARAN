#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/medir.py · Librería común de medida (latencia, energía y memoria).

Este fichero crece por partes. Contenido de esta versión (VERSION = "P2-4c-v1"):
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
import _thread
import glob
import gzip
import hashlib
import io
import json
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

VERSION = "P2-4c-v1"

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
# 4b. Perfil, condiciones, enfriamiento y vigilante (paso 3d)
# =============================================================================
class CondicionInvalida(RuntimeError):
    """Las condiciones de medida no son válidas al empezar. `.causas` son las banderas de D15."""

    def __init__(self, causas, detalle=""):
        self.causas = list(causas)
        self.detalle = detalle
        super().__init__("condiciones inválidas: " + ";".join(self.causas) + (f" ({detalle})" if detalle else ""))


class ParadaSeguridad(RuntimeError):
    """La temperatura superó T_PARADA_C: se interrumpe la medida para proteger la placa."""


RUTA_PERFILES_JSON = RAIZ / "P1" / "perfiles" / "perfiles.json"
RUTA_ESTADO_PERFIL = RAIZ / "P1" / "perfiles" / "estado_perfil.py"
RUTA_REPOSO_CSV = RAIZ / "P1" / "resultados" / "reposo_resumen.csv"
# D33: reposo medido con ESTE instrumento (validación h). Si existe para el perfil, es la referencia de la energía neta.
RUTA_REPOSO_PROPIO = RAIZ / "P2" / "resultados" / "reposo_medir.csv"
RUTA_THERMAL = "/sys/class/thermal"
RUTA_GPU = "/sys/class/devfreq/17000000.gpu"
RUTA_CPU = "/sys/devices/system/cpu"

T_AVISO_C = 85.0            # por encima: bandera throttling (el SoC empieza a limitar por temperatura)
T_PARADA_C = 95.0           # por encima: parada de seguridad
FRAC_THROTTLING = 0.98      # frecuencia actual < 98 % de la esperada: bandera throttling
MIN_VENTANA_ENERGIA_S = 10.0    # el enunciado exige >= 10 s de ventana de energía; menos: INVALIDA
COBERTURA_MIN = 0.95            # cobertura de la integral por debajo de esto: AVISO huecos_tegrastats
DESFASE_S_DEFECTO = 0.0         # D19: se fija tras la validación d2 (retardo del sensor)

# Lecturas de estado_perfil.leer_estado() que solo funcionan con sudo (H9)
_CAMPOS_SUDO = ("nvpmodel_id", "emc.rate_hz (real, debugfs)", "tpc_activos")


def _importar_estado_perfil(ruta=None):
    """Importa P1/perfiles/estado_perfil.py por su ruta (D4). Al importarlo NO se ejecuta su main()."""
    import importlib.util
    ruta = Path(ruta or RUTA_ESTADO_PERFIL)
    if not ruta.is_file():
        raise FileNotFoundError(f"no existe {ruta} (¿se ha hecho git pull de P1?)")
    spec = importlib.util.spec_from_file_location("estado_perfil_p1", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _expandir_cpus(lista) -> list:
    res = []
    for trozo in (lista or "").split(","):
        if "-" in trozo:
            a, b = trozo.split("-")
            res += list(range(int(a), int(b) + 1))
        elif trozo.strip():
            res.append(int(trozo))
    return res


def _leer_txt(ruta):
    try:
        return Path(ruta).read_text().strip()
    except Exception:
        return None


def _leer_int(ruta):
    try:
        return int(_leer_txt(ruta))
    except (TypeError, ValueError):
        return None


@dataclass
class Perfil:
    """Resultado de comprobar el estado efectivo de la placa contra perfiles.json."""
    base: str | None              # "7W", "MAXN"... (None si ningún perfil cuadra y no hay TFG_PERFIL)
    cadena: str                   # lo que va a la columna `perfil`: "7W" o "7W|cores=2|mem=2g"
    restricciones: dict           # {"cores": 2, "mem": "2g", "gpufrac": 0.5}
    esperado: dict                # fila de perfiles.json
    efectivo: dict                # salida de estado_perfil.leer_estado()
    comprobaciones: list          # [{campo, esperado, efectivo, ok}]
    valido: bool
    p_reposo_w: float | None      # de reposo_resumen.csv
    sudo: bool                    # ¿se pudieron leer las 4 cosas que exigen sudo?
    avisos: list = field(default_factory=list)
    reposo_fuente: str = "P1"        # "propio" (reposo_medir.csv) o "P1" (reposo_resumen.csv)

    def malas(self) -> list:
        return [c["campo"] for c in self.comprobaciones if not c["ok"]]

    def cpu_cores(self) -> int | None:
        return len(_expandir_cpus(self.esperado.get("cpus_online"))) or None


def _parsear_tfg_perfil(texto):
    """'7W|cores=2|mem=2g|gpufrac=0.5' -> ('7W', {'cores': 2, 'mem': '2g', 'gpufrac': 0.5})"""
    partes = [p.strip() for p in texto.split("|") if p.strip()]
    if not partes:
        raise ValueError("TFG_PERFIL vacío")
    restr = {}
    for p in partes[1:]:
        if "=" not in p:
            raise ValueError(f"TFG_PERFIL: restricción mal formada '{p}' (esperado clave=valor)")
        k, v = p.split("=", 1)
        if k == "cores":
            restr[k] = int(v)
        elif k == "gpufrac":
            restr[k] = float(v)
        elif k == "mem":
            restr[k] = v
        else:
            raise ValueError(f"TFG_PERFIL: restricción desconocida '{k}' (válidas: cores, mem, gpufrac)")
    return partes[0], restr


def _bytes_de(txt) -> int | None:
    """'2g' -> 2147483648; '512m'; '1048576'; 'max' -> None."""
    m = re.match(r"^(\d+(?:\.\d+)?)([kmg]?)$", str(txt).strip().lower())
    if not m:
        return None
    mult = {"": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3}[m.group(2)]
    return int(float(m.group(1)) * mult)


def _memory_max_cgroup() -> int | None:
    """Límite de memoria del cgroup (v2) en el que corre este proceso. None si no hay límite o no se lee."""
    try:
        for linea in Path("/proc/self/cgroup").read_text().splitlines():
            if linea.startswith("0::"):
                ruta = Path("/sys/fs/cgroup") / linea[3:].lstrip("/") / "memory.max"
                v = ruta.read_text().strip()
                return None if v == "max" else int(v)
    except Exception:
        pass
    return None


def _p_reposo_w(base, ruta=None):
    try:
        import csv
        with open(ruta or RUTA_REPOSO_CSV, newline="") as f:
            for fila in csv.DictReader(f):
                if fila["perfil"] == base:
                    return float(fila["VDD_IN_media_mw"]) / 1000.0
    except Exception:
        pass
    return None


def _p_reposo_propio(base, ruta=None):
    """Reposo (W) de `base` medido con medir.py (validación h), o None si no existe."""
    try:
        import csv
        with open(ruta or RUTA_REPOSO_PROPIO, newline="") as f:
            for fila in csv.DictReader(f):
                if fila["perfil"] == base:
                    return float(fila["p_reposo_w"])
    except Exception:
        pass
    return None


def registrar_reposo_propio(base, p_w, n_muestras, ruta=None) -> None:
    """Crea o actualiza la fila de `base` en reposo_medir.csv (escritura atómica: fichero temporal + replace)."""
    import csv
    ruta = Path(ruta or RUTA_REPOSO_PROPIO)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    cols = ["perfil", "p_reposo_w", "n_muestras", "timestamp", "fuente"]
    filas = []
    if ruta.is_file():
        with open(ruta, newline="") as f:
            filas = [x for x in csv.DictReader(f) if x["perfil"] != base]
    filas.append({"perfil": base, "p_reposo_w": f"{p_w:.6f}", "n_muestras": n_muestras,
                  "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), "fuente": "validar_p2.py h"})
    tmp = ruta.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(filas, key=lambda x: x["perfil"]))
    os.replace(tmp, ruta)


def resolver_perfil(estricto=True, base=None, leer_estado_fn=None, ruta_perfiles=None,
                    ruta_estado_perfil=None, ruta_reposo=None, env=None, ruta_reposo_propio=None) -> Perfil:
    """Averigua en qué perfil está la placa de verdad (D10) y lo valida.

    1) Lee el estado efectivo con estado_perfil.leer_estado() (mismo método que P1, D4).
    2) Lo compara con CADA perfil de perfiles.json: el perfil base es el que sale todo OK.
       Sin sudo no se pueden comprobar nvpmodel, el EMC real ni los TPC activos: se descartan esas
       comprobaciones y, si quedan varios candidatos (7W y NANO_EMU), TFG_PERFIL desempata.
    3) TFG_PERFIL ('7W|cores=2|mem=2g|gpufrac=0.5'): su primer campo debe coincidir con el base.
       Las restricciones se comprueban contra lo que el proceso tiene de verdad.
    `base`: fuerza la comparación con ese perfil (se usa para la comprobación final de la ventana).
    estricto=True: si no es válido lanza CondicionInvalida. estricto=False: lo devuelve con valido=False."""
    env = os.environ if env is None else env
    mod = _importar_estado_perfil(ruta_estado_perfil)
    datos = json.loads(Path(ruta_perfiles or RUTA_PERFILES_JSON).read_text())
    efectivo = (leer_estado_fn or mod.leer_estado)()
    if isinstance(efectivo, tuple):          # leer_estado() devuelve (estado, texto de jetson_clocks --show)
        efectivo = efectivo[0]
    sudo = efectivo.get("nvpmodel_id") is not None and efectivo.get("emc", {}).get("rate_hz") is not None
    avisos = [] if sudo else ["sin_sudo"]

    declarado, restr = (None, {})
    if env.get("TFG_PERFIL"):
        declarado, restr = _parsear_tfg_perfil(env["TFG_PERFIL"])
        if declarado not in datos["perfiles"]:
            raise ValueError(f"TFG_PERFIL: el perfil '{declarado}' no existe. Opciones: {', '.join(datos['perfiles'])}")

    def comprobar(nombre):
        c = mod.comparar_perfil(efectivo, datos["perfiles"][nombre], datos["comun"])
        return c if sudo else [x for x in c if x["campo"] not in _CAMPOS_SUDO]

    if base is not None:
        elegido = base
    else:
        candidatos = [n for n in datos["perfiles"] if all(x["ok"] for x in comprobar(n))]
        if declarado and declarado in candidatos:
            elegido = declarado
        elif declarado and not candidatos:
            elegido = declarado                       # se informa de por qué no cuadra
        elif declarado:
            raise ValueError(f"TFG_PERFIL dice '{declarado}' pero el estado efectivo es {candidatos}")
        elif len(candidatos) == 1:
            elegido = candidatos[0]
        elif len(candidatos) > 1:
            raise ValueError(f"sin sudo no se distingue entre {candidatos}: define TFG_PERFIL")
        else:
            elegido = None
    if elegido is None:
        # para poder diagnosticar: qué falla respecto al perfil MÁS CERCANO (el que tiene menos fallos)
        fallos = {n: [x for x in comprobar(n) if not x["ok"]] for n in datos["perfiles"]}
        cercano = min(fallos, key=lambda n: len(fallos[n]))
        comps_ = [{"campo": "perfil_base", "esperado": "alguno de perfiles.json",
                   "efectivo": f"ninguno cuadra; el más cercano es {cercano} ({len(fallos[cercano])} fallos)", "ok": False}]
        comps_ += [dict(x, campo=f"[{cercano}] {x['campo']}") for x in fallos[cercano]]
        p = Perfil(None, "desconocido", {}, {}, efectivo, comps_, False, None, sudo, avisos)
        if estricto:
            raise CondicionInvalida(["perfil_no_valido_ini"], "ningún perfil de perfiles.json cuadra con el estado efectivo")
        return p

    comps = list(comprobar(elegido))
    # --- restricciones declaradas
    if "cores" in restr:
        n = len(os.sched_getaffinity(0))
        comprobar_c = {"campo": "restriccion.cores", "esperado": restr["cores"], "efectivo": n, "ok": n == restr["cores"]}
        comps.append(comprobar_c)
    if "mem" in restr:
        lim = _memory_max_cgroup()
        esp = _bytes_de(restr["mem"])
        if lim is None:
            avisos.append("restriccion_no_verificada:mem")
        else:
            comps.append({"campo": "restriccion.mem", "esperado": esp, "efectivo": lim, "ok": lim == esp})
    if "gpufrac" in restr:
        f = env.get("TFG_GPU_FRAC")
        ok = f is not None and abs(float(f) - restr["gpufrac"]) < 1e-9
        comps.append({"campo": "restriccion.gpufrac", "esperado": restr["gpufrac"], "efectivo": f, "ok": ok})
    cadena = env.get("TFG_PERFIL", elegido) if declarado else elegido
    valido = all(x["ok"] for x in comps)
    p_rep = _p_reposo_propio(elegido, ruta_reposo_propio)
    fuente = "propio" if p_rep is not None else "P1"
    if p_rep is None:
        p_rep = _p_reposo_w(elegido, ruta_reposo)
    perfil = Perfil(elegido, cadena, restr, datos["perfiles"][elegido], efectivo, comps, valido, p_rep, sudo, avisos)
    perfil.reposo_fuente = fuente
    if perfil.p_reposo_w is None:
        perfil.avisos.append("sin_p_reposo")
    if estricto and not valido:
        raise CondicionInvalida(["perfil_no_valido_ini"], "falla: " + ", ".join(perfil.malas()))
    return perfil


def comprobar_condiciones(perfil, escritorio_fn=None):
    """Condiciones que no están en perfiles.json. Devuelve (invalidas, avisos) con las banderas de D15."""
    invalidas, avisos = [], list(getattr(perfil, "avisos", []) or [])
    if escritorio_fn is None:
        def escritorio_fn():
            r = subprocess.run(["systemctl", "is-active", "display-manager"], capture_output=True, text=True)
            return r.stdout.strip()
    try:
        estado = escritorio_fn()
    except OSError:
        estado = ""                                  # sin systemctl (p. ej. un PC de pruebas): no se puede saber
    if estado == "active":
        invalidas.append("escritorio_activo")
    if perfil is not None and not perfil.sudo and "sin_sudo" not in avisos:
        avisos.append("sin_sudo")
    return invalidas, avisos


def _temp_max_zonas(ruta=RUTA_THERMAL):
    """Máximo (°C) de las zonas térmicas legibles. None si no se lee ninguna."""
    ts = []
    for z in glob.glob(f"{ruta}/thermal_zone*"):
        v = _leer_int(f"{z}/temp")
        if v is not None and -20_000 < v < 150_000:
            ts.append(v / 1000.0)
    return max(ts) if ts else None


def esperar_enfriamiento(umbral_c=50.0, timeout_s=600.0, sampler=None, intervalo_s=2.0,
                         ruta_thermal=RUTA_THERMAL) -> dict:
    """Espera a que la temperatura máxima de las zonas térmicas baje de umbral_c.
    Devuelve {"temp_ini_c", "espera_s", "ok"}. Con ok=False (tiempo agotado) la medida sigue,
    pero con la bandera temp_ini_alta."""
    t0 = time.monotonic()

    def leer():
        t = _temp_max_zonas(ruta_thermal)
        if t is None and sampler is not None and sampler.ultima() is not None:
            t = sampler.ultima().temp_max_c()
        return t

    t = leer()
    while t is not None and t > umbral_c and (time.monotonic() - t0) < timeout_s:
        time.sleep(min(intervalo_s, max(0.0, timeout_s - (time.monotonic() - t0))))
        t = leer()
    return {"temp_ini_c": t, "espera_s": time.monotonic() - t0, "ok": t is not None and t <= umbral_c}


def _rss_mb():
    """RSS actual de este proceso (MB), de /proc/self/status."""
    try:
        for linea in Path("/proc/self/status").read_text().splitlines():
            if linea.startswith("VmRSS:"):
                return int(linea.split()[1]) / 1024.0
    except Exception:
        pass
    return None


class Vigilante:
    """Hilo que mira cada `intervalo_s` (por defecto 0,5 s, D8):
      - frecuencia actual de cada CPU online y de la GPU (sysfs, sin sudo) frente a la esperada
      - temperatura (última muestra del sampler) frente a T_AVISO_C y T_PARADA_C
      - RSS del proceso
    Marca `throttling` si alguna lectura baja de FRAC_THROTTLING x esperado o T > T_AVISO_C.
    Si T > T_PARADA_C llama a `parar_fn` (por defecto _thread.interrupt_main) una sola vez."""

    def __init__(self, sampler=None, esperado=None, intervalo_s=0.5, parar_fn=None,
                 ruta_cpu=RUTA_CPU, ruta_gpu=RUTA_GPU, t_aviso_c=T_AVISO_C, t_parada_c=T_PARADA_C):
        self.sampler, self.esperado = sampler, esperado or {}
        self.intervalo_s = intervalo_s
        self.parar_fn = parar_fn
        self.ruta_cpu, self.ruta_gpu = ruta_cpu, ruta_gpu
        self.t_aviso_c, self.t_parada_c = t_aviso_c, t_parada_c
        self.throttling = False
        self.motivos: set = set()
        self.parada = False
        self.rss_pico_mb: float | None = None
        self.temp_max_c: float | None = None
        self.n_lecturas = 0
        self._stop = threading.Event()
        self._hilo = None

    def start(self):
        self._hilo = threading.Thread(target=self._bucle, name="Vigilante", daemon=True)
        self._hilo.start()
        return self

    def stop(self):
        self._stop.set()
        if self._hilo is not None:
            self._hilo.join(timeout=5.0)

    def _bucle(self):
        while not self._stop.is_set():
            try:
                self.paso()
            except Exception:
                pass                                   # el vigilante nunca debe tumbar la medida
            self._stop.wait(self.intervalo_s)

    def paso(self):
        """Una lectura. Se llama también directamente en las pruebas."""
        self.n_lecturas += 1
        cpu_khz, gpu_hz = self.esperado.get("cpu_khz"), self.esperado.get("gpu_hz")
        if cpu_khz:
            for c in _expandir_cpus(self.esperado.get("cpus_online")):
                cur = _leer_int(f"{self.ruta_cpu}/cpu{c}/cpufreq/scaling_cur_freq")
                if cur is not None and cur < FRAC_THROTTLING * cpu_khz:
                    self.motivos.add("cpu_frecuencia")
        if gpu_hz:
            cur = _leer_int(f"{self.ruta_gpu}/cur_freq")
            if cur is not None and cur < FRAC_THROTTLING * gpu_hz:
                self.motivos.add("gpu_frecuencia")
        rss = _rss_mb()
        if rss is not None and (self.rss_pico_mb is None or rss > self.rss_pico_mb):
            self.rss_pico_mb = rss
        m = self.sampler.ultima() if self.sampler is not None else None
        t = m.temp_max_c() if m is not None else None
        if t is not None:
            self.temp_max_c = t if self.temp_max_c is None else max(self.temp_max_c, t)
            if t > self.t_aviso_c:
                self.motivos.add("temperatura")
            if t > self.t_parada_c and not self.parada:
                self.parada = True
                self.motivos.add("parada_seguridad")
                (self.parar_fn or _thread.interrupt_main)()
        self.throttling = bool(self.motivos - {"parada_seguridad"})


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


COLUMNAS_MEDICIONES = [
    "run_id", "timestamp", "perfil", "fase", "nvpmodel_id", "cpu_cores", "cpu_mhz", "gpu_mhz", "emc_mhz",
    "modelo", "tamano_bc", "kd", "runtime", "precision", "batch", "repeticion", "seed", "n_iter",
    "lat_media_ms", "lat_std_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "throughput_mps", "p_media_w",
    "p_reposo_w", "energia_muestra_mj", "energia_neta_muestra_mj", "ram_pico_mb", "cuda_max_alloc_mb",
    "engine_mb", "temp_ini_c", "temp_max_c", "throttling", "estado", "error"]
COLUMNAS_SESIONES = ["sesion_id", "timestamp", "host", "perfil", "temp_ambiente_c", "escritorio", "kernel",
                     "l4t", "torch", "tensorrt", "git_commit", "git_sucio", "notas"]


@dataclass
class ResultadoMedicion:
    """Resultado de medir_inferencia (latencia, throughput, energía, memoria, condiciones y estado)."""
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
    # --- energía (3d): integral trapezoidal de VDD_IN en la ventana de la pasada de throughput
    t_energia: tuple | None = None             # (t0, t1) monotónicos de la ventana integrada
    energia_mj: float | None = None
    cobertura_energia: float | None = None     # 0-1: fracción de la ventana sin huecos del sensor
    p_media_w: float | None = None
    p_reposo_w: float | None = None
    energia_muestra_mj: float | None = None
    energia_neta_muestra_mj: float | None = None
    # --- memoria
    ram_ini_mb: float | None = None            # RAM usada justo antes de la ventana (tegrastats)
    ram_pico_mb: float | None = None           # máximo de RAM usada en la ventana (tegrastats, bruto)
    cuda_max_alloc_mb: float | None = None     # pico de PyTorch + cuda_extra_mb
    rss_pico_mb: float | None = None           # RSS del proceso (Vigilante, 2 Hz)
    # --- condiciones
    timestamp: str | None = None
    temp_ini_c: float | None = None
    temp_max_c: float | None = None
    espera_enfriamiento_s: float | None = None
    throttling: int = 0
    motivos_throttling: list = field(default_factory=list)
    n_huecos: int = 0
    perfil: object = None                      # Perfil (None si no se verificó)
    estado: str = "OK"                         # OK | AVISO:... | INVALIDA:... | ABORTADA:...
    error: str = ""

    def fila_mediciones(self, run_id) -> dict:
        """Las 36 columnas de mediciones.csv. Lo que no se midió queda en None (celda vacía)."""
        p, c = self.perfil, self.ctx
        esp = p.esperado if p is not None else {}
        return {
            "run_id": run_id, "timestamp": self.timestamp,
            "perfil": p.cadena if p is not None else None, "fase": c.fase,
            "nvpmodel_id": esp.get("nvpmodel_id"), "cpu_cores": p.cpu_cores() if p is not None else None,
            "cpu_mhz": esp["cpu_khz"] / 1000.0 if "cpu_khz" in esp else None,
            "gpu_mhz": esp["gpu_hz"] / 1e6 if "gpu_hz" in esp else None,
            "emc_mhz": esp["emc_hz"] / 1e6 if "emc_hz" in esp else None,
            "modelo": c.modelo, "tamano_bc": c.tamano_bc, "kd": c.kd, "runtime": c.runtime,
            "precision": c.precision, "batch": c.batch, "repeticion": c.repeticion, "seed": c.seed,
            "n_iter": self.n_iter if self.n_iter is not None else self.n_iter_thr,
            "lat_media_ms": self.lat_media_ms, "lat_std_ms": self.lat_std_ms, "lat_p50_ms": self.lat_p50_ms,
            "lat_p95_ms": self.lat_p95_ms, "lat_p99_ms": self.lat_p99_ms,
            "throughput_mps": self.throughput_mps, "p_media_w": self.p_media_w, "p_reposo_w": self.p_reposo_w,
            "energia_muestra_mj": self.energia_muestra_mj, "energia_neta_muestra_mj": self.energia_neta_muestra_mj,
            "ram_pico_mb": self.ram_pico_mb, "cuda_max_alloc_mb": self.cuda_max_alloc_mb, "engine_mb": c.engine_mb,
            "temp_ini_c": self.temp_ini_c, "temp_max_c": self.temp_max_c, "throttling": int(self.throttling),
            "estado": self.estado, "error": self.error,
        }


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


# =============================================================================
# 5b. Ventana de medida: energía, memoria, temperatura, estado (paso 3d)
# =============================================================================
def _torch_opcional():
    try:
        return _torch()
    except ImportError:
        return None


class Ventana:
    """Núcleo común de inferencia y entrenamiento. Todo lo que no es el cronómetro de la carga.

        with Ventana(ctx, resultado) as v:
            ... carga de trabajo ...
            v.ventana_energia = (t0, t1)     # (opcional) tramo sobre el que se integra la energía
            v.n_muestras = n_iter * batch    # muestras procesadas en ese tramo

    __enter__: perfil y condiciones (si no son válidos: CondicionInvalida y NO se mide) -> enfriamiento
               -> sampler (con colchón) -> Vigilante -> reset de la memoria pico -> t0.
    __exit__ : sync -> t1 -> espera una muestra posterior -> perfil otra vez (¿sigue igual?) ->
               energía, memoria, temperatura, throttling y `estado` en `resultado`.
    Si la carga lanza una excepción: estado = ABORTADA:<tipo> y la excepción sigue su camino."""

    def __init__(self, ctx, resultado=None, sampler=None, enfriar=True, umbral_c=50.0, desfase_s=None,
                 verificar_perfil=True, perfil=None, colchon_s=2.0, timeout_enfriar_s=600.0, ruta_log=None,
                 intervalo_vigilante_s=0.5, parar_fn=None, leer_estado_fn=None, escritorio_fn=None,
                 vigilante_kw=None):
        self.ctx = ctx
        self.leer_estado_fn, self.escritorio_fn, self.vigilante_kw = leer_estado_fn, escritorio_fn, vigilante_kw or {}
        self.resultado = resultado if resultado is not None else ResultadoMedicion(ctx=ctx, modo="ventana")
        self._sampler_dado = sampler
        self.sampler = sampler
        self.enfriar, self.umbral_c, self.timeout_enfriar_s = enfriar, umbral_c, timeout_enfriar_s
        self.desfase_s = DESFASE_S_DEFECTO if desfase_s is None else desfase_s
        self.verificar_perfil = verificar_perfil
        self.perfil = perfil
        self.colchon_s, self.ruta_log = colchon_s, ruta_log
        self.intervalo_vigilante_s, self.parar_fn = intervalo_vigilante_s, parar_fn
        self.ventana_energia = None
        self.n_muestras = None
        self.t0 = self.t1 = None
        self.vigilante = None
        self._torch = None

    # ---------- entrada ----------
    def __enter__(self):
        r = self.resultado
        try:
            if self.verificar_perfil:
                self.perfil = self.perfil or resolver_perfil(estricto=False, leer_estado_fn=self.leer_estado_fn)
                r.perfil, r.p_reposo_w = self.perfil, self.perfil.p_reposo_w
                invalidas, avisos = comprobar_condiciones(self.perfil, self.escritorio_fn)
                if not self.perfil.valido:
                    invalidas.insert(0, "perfil_no_valido_ini")
                r.avisos.extend(a for a in avisos if a not in r.avisos)
                if invalidas:
                    raise CondicionInvalida(invalidas, "falla: " + ", ".join(self.perfil.malas()) if not self.perfil.valido else "")
            if self.enfriar:
                e = esperar_enfriamiento(self.umbral_c, self.timeout_enfriar_s)
                r.temp_ini_c, r.espera_enfriamiento_s = e["temp_ini_c"], e["espera_s"]
                if not e["ok"]:
                    r.avisos.append("temp_ini_alta")
            if self.sampler is None:
                self.sampler = TegrastatsSampler(ruta_log=self.ruta_log)
            if not self.sampler.vivo():
                self.sampler.start()
            if self.colchon_s > 0:
                time.sleep(self.colchon_s)                 # muestras de antes de t0 para interpolar el borde
            esperado = self.perfil.esperado if self.perfil is not None else {}
            self.vigilante = Vigilante(self.sampler, esperado, self.intervalo_vigilante_s, self.parar_fn,
                                       **self.vigilante_kw).start()
            self._torch = _torch_opcional()
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.reset_peak_memory_stats()
                self._torch.cuda.synchronize()
            m = self.sampler.ultima()
            r.ram_ini_mb = float(m.ram_usada_mb) if m is not None else None
            self.t0 = time.monotonic()
            r.timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            return self
        except BaseException:
            self._limpiar()
            raise

    def _limpiar(self):
        if self.vigilante is not None:
            self.vigilante.stop()
        if self._sampler_dado is None and self.sampler is not None:
            self.sampler.stop()

    # ---------- salida ----------
    def __exit__(self, tipo, valor, tb):
        r = self.resultado
        invalidas, avisos = [], r.avisos
        parada = False
        try:
            if self._torch is not None and self._torch.cuda.is_available():
                try:
                    self._torch.cuda.synchronize()
                except Exception:
                    pass
            self.t1 = time.monotonic()
            # una muestra posterior a t1 (+ desfase) para poder interpolar el borde final
            limite = time.monotonic() + 2.0
            while time.monotonic() < limite:
                m = self.sampler.ultima()
                if m is not None and m.t >= self.t1 + max(0.0, self.desfase_s):
                    break
                time.sleep(0.02)
            self.vigilante.stop()
            parada = self.vigilante.parada
            self._metricas(invalidas, avisos)
        except Exception as e:                       # un fallo al medir no debe esconder el error de la carga
            r.error = r.error or f"{type(e).__name__}: {e}"
            invalidas.append("fallo_metricas")
        finally:
            self._limpiar()
        if tipo is not None:
            if parada and issubclass(tipo, KeyboardInterrupt):
                r.estado = "ABORTADA:parada_seguridad"
                r.error = f"temperatura > {T_PARADA_C} C"
                raise ParadaSeguridad(r.error)
            r.estado = f"ABORTADA:{tipo.__name__}"
            r.error = f"{tipo.__name__}: {valor}"
            return False
        r.estado = ("INVALIDA:" + ";".join(dict.fromkeys(invalidas))) if invalidas else (
            ("AVISO:" + ";".join(dict.fromkeys(avisos))) if avisos else "OK")
        return False

    def _metricas(self, invalidas, avisos):
        r, s = self.resultado, self.sampler
        # --- estado de la placa al final
        if self.verificar_perfil and self.perfil is not None and self.perfil.base is not None:
            fin = resolver_perfil(estricto=False, base=self.perfil.base, leer_estado_fn=self.leer_estado_fn)
            if not fin.valido:
                invalidas.append("perfil_no_valido_fin")
                r.error = r.error or "falla al final: " + ", ".join(fin.malas())
        elif not self.verificar_perfil:
            invalidas.append("perfil_no_verificado")
        if not s.vivo():
            invalidas.append("tegrastats_caido")
        r.n_huecos = len(s.huecos())
        if r.n_huecos:
            avisos.append("huecos_tegrastats")
        # --- energía
        t0e, t1e = self.ventana_energia or (self.t0, self.t1)
        r.t_energia = (t0e, t1e)
        if (t1e - t0e) < MIN_VENTANA_ENERGIA_S:
            invalidas.append("ventana_corta")
        try:
            e_mj, cob = s.energia_mj(t0e, t1e, desfase_s=self.desfase_s)
            r.energia_mj, r.cobertura_energia = e_mj, cob
            r.p_media_w = e_mj / (t1e - t0e) / 1000.0           # mJ/s = mW -> W
            if cob < COBERTURA_MIN and "huecos_tegrastats" not in avisos:
                avisos.append("huecos_tegrastats")
            if self.n_muestras:
                r.energia_muestra_mj = e_mj / self.n_muestras
                if r.p_reposo_w is not None:
                    r.energia_neta_muestra_mj = (e_mj - r.p_reposo_w * 1000.0 * (t1e - t0e)) / self.n_muestras
        except ValueError as e:
            invalidas.append("energia_no_integrable")
            r.error = r.error or f"energía: {e}"
        # --- memoria y temperatura en la ventana [t0, t1]
        ms = [m for m in list(s.muestras) if self.t0 <= m.t <= self.t1]
        if ms:
            r.ram_pico_mb = float(max(m.ram_usada_mb for m in ms))
            temps = [m.temp_max_c() for m in ms if m.temp_max_c() is not None]
            r.temp_max_c = max(temps) if temps else None
        v = self.vigilante
        r.rss_pico_mb = v.rss_pico_mb
        if v.temp_max_c is not None:
            r.temp_max_c = v.temp_max_c if r.temp_max_c is None else max(r.temp_max_c, v.temp_max_c)
        if self._torch is not None and self._torch.cuda.is_available():
            r.cuda_max_alloc_mb = self._torch.cuda.max_memory_allocated() / 2 ** 20 + self.ctx.cuda_extra_mb
        r.throttling = int(v.throttling)
        r.motivos_throttling = sorted(v.motivos - {"parada_seguridad"})
        if v.throttling:
            avisos.append("throttling")


# ---------- sesión ----------
_SESION: dict = {}


def _git(*args):
    try:
        r = subprocess.run(["git", "-C", str(RAIZ), *args], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def iniciar_sesion(temp_ambiente_c=None, notas="", aplicar_gpu_frac=True, estricto=True) -> Perfil:
    """Una vez por proceso, antes de medir. Comprueba perfil y condiciones, aplica TFG_GPU_FRAC y deja
    los datos de la sesión en `fila_sesion()` (columnas de sesiones.csv, D13). El fichero se escribe en 3e.
    Imprime los avisos. Con estricto=True un perfil o unas condiciones inválidos paran con CondicionInvalida."""
    import platform
    import socket
    if temp_ambiente_c is None and os.environ.get("TFG_TEMP_AMBIENTE"):
        temp_ambiente_c = float(os.environ["TFG_TEMP_AMBIENTE"].replace(",", "."))   # lo pone el lanzador
    perfil = resolver_perfil(estricto=estricto)
    invalidas, avisos = comprobar_condiciones(perfil)
    if invalidas and estricto:
        raise CondicionInvalida(invalidas)
    torch = _torch_opcional()
    if aplicar_gpu_frac and os.environ.get("TFG_GPU_FRAC") and torch is not None and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ["TFG_GPU_FRAC"]))
    try:
        import tensorrt
        trt = tensorrt.__version__
    except Exception:
        trt = ""
    l4t = (_leer_txt("/etc/nv_tegra_release") or "").splitlines()
    escritorio = subprocess.run(["systemctl", "is-active", "display-manager"], capture_output=True, text=True).stdout.strip()
    ahora = datetime.now().astimezone()
    _SESION.clear()
    _SESION.update({
        "sesion_id": f"{ahora:%Y%m%d_%H%M%S}_{perfil.base}", "timestamp": ahora.isoformat(timespec="seconds"),
        "host": socket.gethostname(), "perfil": perfil.cadena, "temp_ambiente_c": temp_ambiente_c,
        "escritorio": escritorio, "kernel": platform.release(), "l4t": l4t[0][:60] if l4t else "",
        "torch": torch.__version__ if torch is not None else "", "tensorrt": trt,
        "git_commit": _git("rev-parse", "--short", "HEAD") or "",
        # solo cambios en el código de medición (los resultados cambian siempre durante una campaña)
        "git_sucio": 1 if (_git("status", "--porcelain", "--untracked-files=no", "--", "medicion") or "") else 0,
        "notas": notas})
    for a in list(invalidas) + list(avisos):
        print(f"  AVISO de sesión: {a}")
    return perfil


def fila_sesion() -> dict:
    return dict(_SESION)


def medir_inferencia(infer_fn, ctx, modo="ambos", calentamiento=50, min_calent_s=3.0, min_iter=500, min_seg=10.0,
                     max_seg=600.0, guardar_lat=False, sampler=None, enfriar=True, umbral_c=50.0,
                     desfase_s=None, verificar_perfil=True, ruta_log=None, perfil=None,
                     colchon_s=2.0, **inyecciones) -> ResultadoMedicion:
    """Mide una inferencia completa: latencia, throughput, energía, memoria y estado.

    infer_fn(): sin argumentos; ejecuta UNA inferencia de un batch ya preparado, en el stream
                actual de CUDA (para TensorRT: torch.cuda.current_stream().cuda_stream).
    ctx       : ContextoMedida (el batch se usa para el throughput y la energía por muestra).
    modo      : "latencia" | "throughput" | "ambos" (por defecto: dos pasadas, D11).
    La energía se integra sobre la pasada de throughput (en "latencia" se usa esa pasada y se avisa).
    Nunca lanza por condiciones malas: devuelve el resultado con `estado` INVALIDA:... y sin medir.
    Las excepciones de la carga devuelven estado ABORTADA:...; ParadaSeguridad y Ctrl-C sí se propagan
    (con la excepción de seguridad, `exc.resultado` lleva lo medido).
    verificar_perfil=False es SOLO para demos: el resultado sale INVALIDA:perfil_no_verificado.
    **inyecciones: leer_estado_fn, escritorio_fn, vigilante_kw, parar_fn (solo para pruebas)."""
    if modo not in ("latencia", "throughput", "ambos"):
        raise ValueError("modo debe ser 'latencia', 'throughput' o 'ambos'")
    torch = _exigir_cuda()
    r = ResultadoMedicion(ctx=ctx, modo=modo, calentamiento=calentamiento)
    v = Ventana(ctx, r, sampler=sampler, enfriar=enfriar, umbral_c=umbral_c, desfase_s=desfase_s,
                verificar_perfil=verificar_perfil, perfil=perfil, ruta_log=ruta_log, colchon_s=colchon_s, **inyecciones)
    try:
        with v:
            t_cal = time.monotonic()
            for _ in range(calentamiento):        # calentamiento: no se mide
                infer_fn()
            torch.cuda.synchronize()
            # D30: el sensor tarda ~0,3 s (tau50) en reflejar un cambio de carga (validacion d2). Si la ventana de
            # energia empezase con la carga recien encendida, se perderia parte del escalon. Se sigue calentando
            # hasta llevar `min_calent_s` con la carga puesta, para que la ventana arranque en regimen estable.
            while time.monotonic() - t_cal < min_calent_s:
                for _ in range(10):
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
                v.ventana_energia, v.n_muestras = r.t_lat, p["n"] * ctx.batch

            if modo in ("throughput", "ambos"):
                p = _pasada_throughput(infer_fn, min_iter, min_seg, max_seg)
                r.n_iter_thr, r.dur_thr_s, r.t_thr = p["n"], p["dur"], (p["t0"], p["t1"])
                r.throughput_mps = p["n"] * ctx.batch / p["dur"]
                if p["n"] < min_iter:
                    r.avisos.append("iter_insuficientes_thr")
                if p["dur"] < min_seg:
                    r.avisos.append("ventana_corta_thr")
                v.ventana_energia, v.n_muestras = r.t_thr, p["n"] * ctx.batch
            if modo == "latencia":
                r.avisos.append("energia_en_modo_latencia")
    except CondicionInvalida as e:
        r.estado = "INVALIDA:" + ";".join(e.causas)
        r.error = e.detalle
    except ParadaSeguridad as e:
        e.resultado = r
        raise
    except Exception as e:                         # Ventana ya anotó ABORTADA si falló la carga; si falló al entrar, aquí
        if not r.estado.startswith(("ABORTADA", "INVALIDA")):
            r.estado, r.error = f"ABORTADA:{type(e).__name__}", f"{type(e).__name__}: {e}"
    return r


def medir_entrenamiento(bucle, ctx, n_muestras, n_pasos=None, calentar_fn=None, min_calent_s=3.0, sync_cada=1,
                        desglose=True, enfriar=True, umbral_c=50.0, desfase_s=None, verificar_perfil=True,
                        ruta_log=None, perfil=None, colchon_s=2.0, sampler=None, **inyecciones):
    """Mide un entrenamiento (o una parte) con el protocolo D20. Devuelve (ResultadoMedicion, Etapas | None).

    bucle(et)   : ejecuta el entrenamiento a medir. `et` es un Etapas (usa `with et.etapa("forward"):`...) o None
                  (pasada sin cronometrar). Debe hacer el mismo trabajo en las dos pasadas.
    n_muestras  : muestras procesadas por UNA ejecución de bucle (pasos x batch x épocas); divide la energía.
    n_pasos     : pasos de optimización de una ejecución (opcional): rellena lat_media_ms = tiempo medio por paso.
    calentar_fn : opcional; trabajo real (p. ej. 20 pasos) que se repite hasta llevar `min_calent_s` con la GPU cargada
                  ANTES de integrar energía (D30). Sin él, la ventana empieza con la carga recién encendida y la energía
                  sale ~0,4 s x ΔP más baja (validación d2): aviso `sin_precalentamiento`.
    Pasada 1 (si desglose): bucle(Etapas) fuera de la ventana de energía; da el desglose por etapa (N = sync_cada).
    Pasada 2: bucle(None) dentro de una Ventana: tiempo real, energía, memoria, estado.
    Necesita una duración >= 10 s (si no, estado INVALIDA:ventana_corta). No lanza por condiciones malas ni por
    errores de la carga (estado INVALIDA/ABORTADA); ParadaSeguridad y Ctrl-C se propagan."""
    torch = _exigir_cuda()
    r = ResultadoMedicion(ctx=ctx, modo="entrenamiento")
    et = None
    try:
        if desglose:
            with Etapas(ctx.fase, sync_cada=sync_cada) as et:
                bucle(et)
    except Exception as e:
        r.estado, r.error = f"ABORTADA:{type(e).__name__}", f"pasada de desglose: {type(e).__name__}: {e}"
        return r, et
    v = Ventana(ctx, r, sampler=sampler, enfriar=enfriar, umbral_c=umbral_c, desfase_s=desfase_s,
                verificar_perfil=verificar_perfil, perfil=perfil, ruta_log=ruta_log, colchon_s=colchon_s, **inyecciones)
    try:
        with v:
            if calentar_fn is not None:
                t_cal = time.monotonic()
                while True:
                    calentar_fn()
                    torch.cuda.synchronize()
                    if time.monotonic() - t_cal >= min_calent_s:
                        break
            else:
                r.avisos.append("sin_precalentamiento")
            torch.cuda.synchronize()
            t0 = time.monotonic()
            bucle(None)
            torch.cuda.synchronize()
            t1 = time.monotonic()
            r.dur_thr_s, r.t_thr, r.n_iter_thr = t1 - t0, (t0, t1), n_pasos
            r.throughput_mps = n_muestras / (t1 - t0)
            if n_pasos:
                r.lat_media_ms = (t1 - t0) * 1000.0 / n_pasos
            v.ventana_energia, v.n_muestras = (t0, t1), n_muestras
    except CondicionInvalida as e:
        r.estado = "INVALIDA:" + ";".join(e.causas)
        r.error = e.detalle
    except ParadaSeguridad as e:
        e.resultado = r
        raise
    except Exception as e:
        if not r.estado.startswith(("ABORTADA", "INVALIDA")):
            r.estado, r.error = f"ABORTADA:{type(e).__name__}", f"{type(e).__name__}: {e}"
    return r, et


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

        with Etapas("train", sync_cada=1) as et:
            for ...:
                with et.etapa("forward"):
                    ...
        filas = et.filas_etapas(run_id)

    Con sync_cada = 1 todo es exacto: la suma de etapas cuadra con el total (3c: -1,7 %). Con sync_cada > 1,
    `total_s` de cada etapa es una EXTRAPOLACIÓN SESGADA al alza (3c: +37 % con N = 10), porque las llamadas
    sincronizadas pierden el solapamiento CPU-GPU y las demás no (D20). Protocolo oficial:
      1) desglose por etapa con sync_cada = 1 (distribución exacta de la ejecución instrumentada);
      2) tiempo total REAL en una pasada aparte sin instrumentar (o con N grande, solo para el total).
    La razón total(1) / total(2) es el coste de medir.
    Sin CUDA (p. ej. en un PC) no se sincroniza: solo se mide tiempo de CPU."""

    def __init__(self, fase, sync_cada=1):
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
        """Suma de las etapas frente al tiempo de principio a fin (validación g).
        Solo es comparable con sync_cada = 1 (D20): con N > 1 las llamadas sin sincronizar se solapan
        CPU-GPU y la media de las sincronizadas sobreestima el total (medido en 3c: +37 % con N = 10)."""
        filas = [f for f in self.resumen() if f["etapa"] != ETAPA_TOTAL]
        suma = sum(f["total_s"] for f in filas)
        return {"suma_etapas_s": suma, "total_s": self.total_s,
                "desviacion_pct": 100.0 * (suma - self.total_s) / self.total_s,
                "comparable": self.sync_cada == 1}


def medir_etapas(fase, sync_cada=1) -> Etapas:
    """Atajo: `with medir_etapas('train', 10) as et: ... with et.etapa('forward'): ...`"""
    return Etapas(fase, sync_cada)


# =============================================================================
# 6b. Escritura de los CSV compartidos (paso 3e)
# =============================================================================
RUTA_RESULTADOS = RAIZ / "resultados"            # Metodologia_Oficial/resultados/ (compartido)
_RE_ESTADO = re.compile(r"^(OK|AVISO:.+|INVALIDA:.+|ABORTADA:.+)$")


class CsvError(RuntimeError):
    """El CSV no se escribe: esquema distinto, clave desconocida, duplicado o fichero dañado."""


def generar_run_id(perfil, fase, modelo, tamano_bc, kd, runtime, precision, batch, repeticion) -> str:
    """Identificador determinista de una medida (D12). `perfil` es la cadena completa
    ('7W|cores=2|...'), o un Perfil. Mismos campos -> mismo run_id; cualquier cambio -> otro.
        <fase>_<modelo>_<runtime>_<precision>_b<batch>_r<rep>_<sha1 de TODOS los campos [:8]>"""
    cadena = getattr(perfil, "cadena", perfil)
    campos = [cadena, fase, modelo, tamano_bc, kd, runtime, precision, batch, repeticion]
    h = hashlib.sha1(json.dumps(campos, ensure_ascii=False, default=str).encode()).hexdigest()[:8]
    limpio = re.sub(r"[^A-Za-z0-9._-]+", "-", str(modelo))
    return f"{fase}_{limpio}_{runtime}_{precision}_b{batch}_r{repeticion}_{h}"


def _celda(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return "" if (math.isnan(v) or math.isinf(v)) else repr(v)      # repr: ida y vuelta sin pérdida
    return str(v)


def _leer_fd(fd) -> bytes:
    partes, pos = [], 0
    while True:
        b = os.pread(fd, 1 << 20, pos)
        if not b:
            return b"".join(partes)
        partes.append(b)
        pos += len(b)


def _escribir_csv(filas, ruta, columnas, validar=None):
    """Añade filas a un CSV con el esquema EXACTO `columnas`.
    flock exclusivo sobre el propio fichero (dos procesos no se pisan); la cabecera se crea DENTRO del
    bloqueo; una sola write() con todas las filas + fsync; cabecera distinta, clave desconocida o fichero
    truncado -> CsvError sin tocar nada. None/NaN -> celda vacía."""
    import fcntl
    filas = list(filas)
    for f in filas:
        raras = set(f) - set(columnas)
        if raras:
            raise CsvError(f"claves desconocidas {sorted(raras)}; el esquema es {columnas}")
    buf = io.StringIO()
    w = __import__("csv").writer(buf, lineterminator="\n")
    for f in filas:
        w.writerow([_celda(f.get(c)) for c in columnas])
    datos = buf.getvalue().encode("utf-8")
    cab = (",".join(columnas) + "\n").encode("utf-8")
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(ruta), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if os.fstat(fd).st_size == 0:
            existentes, datos = [], cab + datos
        else:
            cont = _leer_fd(fd)
            if cont.split(b"\n", 1)[0].decode("utf-8", "replace").rstrip("\r") != ",".join(columnas):
                raise CsvError(f"{ruta}: la cabecera no coincide con el esquema. No se escribe nada.")
            if not cont.endswith(b"\n"):
                raise CsvError(f"{ruta}: no acaba en salto de línea (escritura anterior truncada). No se escribe nada.")
            existentes = list(__import__("csv").DictReader(io.StringIO(cont.decode("utf-8"))))
        if validar is not None:
            validar(filas, existentes)
        mv, escrito = memoryview(datos), 0
        while escrito < len(datos):
            escrito += os.write(fd, mv[escrito:])
        os.fsync(fd)
    finally:
        os.close(fd)                                 # cerrar el descriptor libera el flock


def escribir_medicion(fila: dict, ruta=None, duplicados="error") -> None:
    """Añade una fila a mediciones.csv (por defecto Metodologia_Oficial/resultados/mediciones.csv).
    D12: si ya hay una fila OK/AVISO con ese run_id es un error (duplicados="error"); tras INVALIDA o
    ABORTADA se puede repetir. `ruta`: las validaciones usan su propio CSV."""
    def validar(nuevas, existentes):
        for f in nuevas:
            if not f.get("run_id"):
                raise CsvError("falta run_id")
            if not _RE_ESTADO.match(str(f.get("estado") or "")):
                raise CsvError(f"estado '{f.get('estado')}' fuera del vocabulario (OK, AVISO:, INVALIDA:, ABORTADA:)")
            if f.get("fase") not in ("train", "infer"):
                raise CsvError(f"fase debe ser 'train' o 'infer', no '{f.get('fase')}'")
            if duplicados == "error":
                previas = [e for e in existentes if e["run_id"] == f["run_id"] and e["estado"].startswith(("OK", "AVISO"))]
                if previas:
                    raise CsvError(f"run_id duplicado {f['run_id']}: ya existe una medida {previas[0]['estado']}")
    _escribir_csv([fila], ruta or RUTA_RESULTADOS / "mediciones.csv", COLUMNAS_MEDICIONES, validar)


def escribir_etapas(filas: list, ruta=None) -> None:
    """Añade filas a etapas.csv. Un (run_id, etapa) repetido es un error: solo se escriben las etapas
    de medidas OK/AVISO (registrar_medicion lo hace así)."""
    def validar(nuevas, existentes):
        vistos = {(e["run_id"], e["etapa"]) for e in existentes}
        for f in nuevas:
            if not f.get("run_id") or not f.get("etapa"):
                raise CsvError("falta run_id o etapa")
            k = (f["run_id"], f["etapa"])
            if k in vistos:
                raise CsvError(f"etapa duplicada {k}")
            vistos.add(k)
    _escribir_csv(filas, ruta or RUTA_RESULTADOS / "etapas.csv", COLUMNAS_ETAPAS, validar)


def escribir_sesion(fila: dict, ruta=None) -> None:
    """Añade una fila a sesiones.csv (D13)."""
    _escribir_csv([fila], ruta or RUTA_RESULTADOS / "sesiones.csv", COLUMNAS_SESIONES)


def registrar_medicion(r, etapas=None, ruta_mediciones=None, ruta_etapas=None, duplicados="error") -> str:
    """Atajo de los lanzadores: run_id a partir del contexto y el perfil, fila en mediciones.csv y, si la
    medida es OK/AVISO y se da `etapas` (un Etapas), su desglose en etapas.csv. Devuelve el run_id."""
    c = r.ctx
    run_id = generar_run_id(r.perfil.cadena if r.perfil is not None else "sin_perfil", c.fase, c.modelo,
                            c.tamano_bc, c.kd, c.runtime, c.precision, c.batch, c.repeticion)
    escribir_medicion(r.fila_mediciones(run_id), ruta_mediciones, duplicados=duplicados)
    if etapas is not None and r.estado.startswith(("OK", "AVISO")):
        escribir_etapas(etapas.filas_etapas(run_id), ruta_etapas)
    return run_id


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
    if args.sin_verificar:
        print("  AVISO: --sin-verificar: no se comprueba el perfil. El resultado saldrá INVALIDA (solo demo).")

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
                         runtime="pytorch", precision="fp32", batch=args.batch, repeticion=args.repeticion, seed=args.seed)
    if not args.sin_verificar:
        try:
            p = iniciar_sesion(notas=f"demo-inferencia batch={args.batch}")
        except CondicionInvalida as e:
            print(f"  NO SE MIDE: {e}")
            return 1
        if args.csv_sesion:
            escribir_sesion(fila_sesion(), args.csv_sesion)
    r = medir_inferencia(infer, ctx, modo=args.modo, min_iter=args.min_iter, min_seg=args.min_seg,
                         enfriar=not args.sin_enfriar, umbral_c=args.umbral,
                         verificar_perfil=not args.sin_verificar, ruta_log=args.log)
    _imprimir_resultado(r, args.batch)
    if args.csv:
        try:
            print(f"  run_id: {registrar_medicion(r, ruta_mediciones=args.csv)} -> {args.csv}")
        except CsvError as e:
            print(f"  NO SE ESCRIBE EN EL CSV: {e}")
            return 1
    return 0 if r.estado.startswith(("OK", "AVISO")) or args.sin_verificar else 1


def _imprimir_resultado(r, batch):
    """Resumen legible de un ResultadoMedicion."""
    print(f"  ESTADO: {r.estado}" + (f"   error: {r.error}" if r.error else ""))
    if r.perfil is not None:
        print(f"  perfil: {r.perfil.cadena} (válido={r.perfil.valido}, sudo={r.perfil.sudo}, "
              f"p_reposo={r.perfil.p_reposo_w} W)")
    if r.lat_media_ms is not None:
        print(f"  LATENCIA ({r.n_iter} iteraciones en {r.dur_lat_s:.1f} s): media {r.lat_media_ms:.3f} ms  "
              f"std {r.lat_std_ms:.3f}  p50 {r.lat_p50_ms:.3f}  p95 {r.lat_p95_ms:.3f}  "
              f"p99 {r.lat_p99_ms:.3f}  máx {r.lat_max_ms:.3f}")
        print(f"    control con perf_counter: p50 {r.lat_wall_p50_ms:.3f} ms  p99 {r.lat_wall_p99_ms:.3f} ms  "
              f"(sobrecoste p50 = {r.sobrecoste_wall_ms:+.3f} ms)")
    if r.throughput_mps is not None:
        por_lat = f" | 1000·batch/lat_media = {1000 * batch / r.lat_media_ms:.1f}" if r.lat_media_ms else ""
        print(f"  THROUGHPUT ({r.n_iter_thr} iteraciones en {r.dur_thr_s:.1f} s): "
              f"{r.throughput_mps:.1f} muestras/s{por_lat}")
    if r.energia_mj is not None:
        print(f"  ENERGÍA: ventana {r.t_energia[1] - r.t_energia[0]:.1f} s, cobertura {r.cobertura_energia:.3f}, "
              f"E = {r.energia_mj / 1000:.2f} J, P media = {r.p_media_w:.3f} W (reposo {r.p_reposo_w} W)")
        if r.energia_muestra_mj is not None:
            neta = f"{r.energia_neta_muestra_mj:.4f}" if r.energia_neta_muestra_mj is not None else "-"
            print(f"    por muestra: total {r.energia_muestra_mj:.4f} mJ | neta {neta} mJ")
    if r.ram_pico_mb is not None:
        print(f"  MEMORIA: RAM pico {r.ram_pico_mb:.0f} MB (antes de la ventana {r.ram_ini_mb:.0f}) | "
              f"CUDA máx asignada {r.cuda_max_alloc_mb} MB | RSS pico del proceso {r.rss_pico_mb}")
    print(f"  TEMPERATURA: inicio {r.temp_ini_c} °C (espera {r.espera_enfriamiento_s}) | máx {r.temp_max_c} °C | "
          f"throttling={r.throttling} {r.motivos_throttling or ''} | huecos del sensor: {r.n_huecos}")
    print(f"  avisos: {r.avisos or 'ninguno'}")


def _cmd_escritor_csv(args) -> int:
    """Subproceso de probar-csv: escribe `filas` filas en el CSV de prueba."""
    for i in range(args.filas):
        f = {c: None for c in COLUMNAS_MEDICIONES}
        f.update({"run_id": f"prueba_p{args.id}_f{i}", "fase": "infer", "estado": "OK", "modelo": "x",
                  "batch": i, "lat_media_ms": 1.5 + i / 7.0, "error": ""})
        escribir_medicion(f, args.ruta)
    return 0


def _cmd_probar_csv(args) -> int:
    """Prueba de escritura concurrente: N procesos escriben a la vez en el mismo CSV."""
    import csv as _csv
    ruta = Path(args.ruta)
    if ruta.exists():
        ruta.unlink()
    t0 = time.monotonic()
    ps = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "escritor-csv", "--ruta", str(ruta),
                            "--id", str(k), "--filas", str(args.filas)]) for k in range(args.procesos)]
    codigos = [p.wait() for p in ps]
    dur = time.monotonic() - t0
    texto = ruta.read_text()
    lineas = texto.splitlines()
    filas = list(_csv.DictReader(io.StringIO(texto)))
    ids = [f["run_id"] for f in filas]
    esperado = args.procesos * args.filas
    ok = (all(c == 0 for c in codigos) and len(filas) == esperado and len(set(ids)) == esperado
          and lineas.count(",".join(COLUMNAS_MEDICIONES)) == 1
          and all(len(f) == len(COLUMNAS_MEDICIONES) and None not in f.values() for f in filas))
    print(f"medir.py {VERSION} · probar-csv · {args.procesos} procesos x {args.filas} filas en {dur:.2f} s")
    print(f"  códigos de salida: {codigos} | filas leídas {len(filas)} de {esperado} | run_id únicos {len(set(ids))} | "
          f"cabeceras {lineas.count(','.join(COLUMNAS_MEDICIONES))}")
    print(f"  RESULTADO: {'OK' if ok else 'FALLO'}")
    return 0 if ok else 1


def _cmd_estado(args) -> int:
    """Muestra qué perfil detecta medir.py y por qué (solo lee)."""
    p = resolver_perfil(estricto=False)
    print(f"medir.py {VERSION} · estado")
    print(f"  perfil base: {p.base} | cadena: {p.cadena} | válido: {p.valido} | sudo: {p.sudo} | "
          f"p_reposo: {p.p_reposo_w} W | cpu_cores: {p.cpu_cores()}")
    for c in p.comprobaciones:
        print(f"    [{'OK ' if c['ok'] else 'MAL'}] {c['campo']:45s} esperado={c['esperado']} efectivo={c['efectivo']}")
    inv, av = comprobar_condiciones(p)
    print(f"  condiciones: inválidas={inv or 'ninguna'} avisos={av or 'ninguno'}")
    print(f"  temperatura máx. de las zonas: {_temp_max_zonas()} °C")
    return 0 if p.valido and not inv else 1


def _cmd_enfriar(args) -> int:
    e = esperar_enfriamiento(args.umbral, args.timeout)
    print(f"medir.py {VERSION} · enfriar -> {e}")
    return 0 if e["ok"] else 1


def crear_bucle_juguete(batch=32, epocas=2, pasos=300, seed=123):
    """Bucle de entrenamiento de juguete (Conv1d pequeña, datos aleatorios) para las demos y la validación.
    Devuelve bucle(et): `et` es un Etapas, o None para ejecutarlo sin cronometrar."""
    import contextlib
    torch = _exigir_cuda()
    nn = torch.nn
    torch.manual_seed(seed)
    modelo = nn.Sequential(nn.Conv1d(2, 16, 9, padding=4), nn.ReLU(), nn.Conv1d(16, 2, 9, padding=4)).cuda()
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    B = batch
    for _ in range(20):                   # calentamiento (fuera de la medida)
        x = torch.randn(B, 2, 1024, device="cuda")
        opt.zero_grad(set_to_none=True)
        crit(modelo(x), x).backward()
        opt.step()
    torch.cuda.synchronize()

    def bucle(et):
        nada = contextlib.nullcontext()
        e = (lambda n: et.etapa(n)) if et is not None else (lambda n: nada)
        for _ in range(epocas):
            for _ in range(pasos):
                with e("carga_datos"):
                    x = torch.randn(B, 2, 1024).cuda()           # datos aleatorios generados en CPU
                    y = torch.randn(B, 2, 1024).cuda()
                with e("forward"):
                    perdida = crit(modelo(x), y)
                with e("backward"):
                    opt.zero_grad(set_to_none=True)
                    perdida.backward()
                with e("optim_step"):
                    opt.step()
            with e("validacion"):
                with torch.no_grad():
                    for _ in range(20):
                        crit(modelo(x), y)
    return bucle


def _cmd_demo_etapas(args) -> int:
    """Bucle de entrenamiento de juguete medido con Etapas (ver crear_bucle_juguete)."""
    torch = _exigir_cuda()
    B = args.batch
    bucle = crear_bucle_juguete(B, args.epocas, args.pasos, args.seed)

    print(f"medir.py {VERSION} · demo-etapas · sync_cada={args.sync_cada} · {args.epocas} épocas x {args.pasos} pasos, batch {B}")
    with Etapas("train", sync_cada=args.sync_cada) as et:
        bucle(et)
    print(f"  {'etapa':26s} {'llamadas':>8s} {'n medidas':>9s} {'media ms':>9s} {'p50 ms':>8s} "
          f"{'p95 ms':>8s} {'total s':>8s} {'% total':>8s}")
    llam = et.llamadas()
    for f in et.resumen():
        print(f"  {f['etapa']:26s} {llam.get(f['etapa'], 1):8d} {f['n']:9d} {f['media_ms']:9.3f} {f['p50_ms']:8.3f} "
              f"{f['p95_ms']:8.3f} {f['total_s']:8.3f} {f['porcentaje_total']:8.1f}")
    c = et.cuadre()
    print(f"  suma de etapas {c['suma_etapas_s']:.3f} s frente a tiempo de principio a fin {c['total_s']:.3f} s "
          f"-> desviación {c['desviacion_pct']:+.2f} %  "
          f"({'exacto' if c['comparable'] else 'NO comparable con N>1: total_s extrapolado y sesgado, ver D20'})")
    print(f"  avisos: {et.avisos or 'ninguno'}")

    if args.protocolo:
        # D20: pasada 2 = tiempo real SIN cronometrar, dentro de una Ventana (energía, memoria, estado)
        ctx = ContextoMedida(fase="train", modelo="demo_conv1d", tamano_bc=None, kd=None, runtime="pytorch",
                             precision="fp32", batch=B, repeticion=1, seed=args.seed)
        v = Ventana(ctx, enfriar=not args.sin_enfriar, umbral_c=args.umbral, verificar_perfil=not args.sin_verificar)
        try:
            with v:
                t0 = time.monotonic()
                bucle(None)
                torch.cuda.synchronize()
                t1 = time.monotonic()
                v.ventana_energia, v.n_muestras = (t0, t1), args.epocas * args.pasos * B
        except CondicionInvalida as e:
            print(f"  ESTADO: INVALIDA:{';'.join(e.causas)} ({e.detalle})")
            return 1
        real = t1 - t0
        print(f"  PASADA SIN CRONOMETRAR: {real:.3f} s. Coste de medir (con N={args.sync_cada}): "
              f"x{et.total_s / real:.2f} ({100 * (et.total_s / real - 1):+.1f} %)")
        _imprimir_resultado(v.resultado, B)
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
    d.add_argument("--sin-verificar", action="store_true", help="no comprobar el perfil (resultado INVALIDA)")
    d.add_argument("--sin-enfriar", action="store_true", help="no esperar a que la placa se enfríe")
    d.add_argument("--repeticion", type=int, default=1)
    d.add_argument("--csv", default=None, help="añadir la medida a este mediciones.csv (propio, no el compartido)")
    d.add_argument("--csv-sesion", default=None, help="añadir la sesión a este sesiones.csv")
    d.add_argument("--umbral", type=float, default=50.0, help="°C: temperatura de salida del enfriamiento")
    d.add_argument("--log", default=None, help="guardar el log crudo de tegrastats en esta ruta")
    sub.add_parser("estado", help="perfil detectado y comprobaciones (solo lee)")
    pc = sub.add_parser("probar-csv", help="prueba de escritura concurrente en un CSV propio")
    pc.add_argument("--ruta", default=str(RAIZ / "P2" / "resultados" / "paso3e" / "prueba_concurrente.csv"))
    pc.add_argument("--procesos", type=int, default=6)
    pc.add_argument("--filas", type=int, default=100)
    ec = sub.add_parser("escritor-csv", help="(interno de probar-csv)")
    ec.add_argument("--ruta", required=True)
    ec.add_argument("--id", type=int, required=True)
    ec.add_argument("--filas", type=int, required=True)
    en = sub.add_parser("enfriar", help="espera a que la temperatura baje del umbral")
    en.add_argument("--umbral", type=float, default=50.0)
    en.add_argument("--timeout", type=float, default=600.0)
    e = sub.add_parser("demo-etapas", help="bucle de entrenamiento de juguete medido por etapas (necesita GPU)")
    e.add_argument("--sync-cada", type=int, default=10)
    e.add_argument("--epocas", type=int, default=2)
    e.add_argument("--pasos", type=int, default=300)
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--seed", type=int, default=123)
    e.add_argument("--protocolo", action="store_true",
                   help="D20: añade la pasada sin cronometrar dentro de una Ventana (energía, memoria, estado)")
    e.add_argument("--sin-verificar", action="store_true", help="no comprobar el perfil (resultado INVALIDA)")
    e.add_argument("--sin-enfriar", action="store_true")
    e.add_argument("--umbral", type=float, default=50.0)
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
    if a.cmd == "estado":
        return _cmd_estado(a)
    if a.cmd == "probar-csv":
        return _cmd_probar_csv(a)
    if a.cmd == "escritor-csv":
        return _cmd_escritor_csv(a)
    if a.cmd == "enfriar":
        return _cmd_enfriar(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
