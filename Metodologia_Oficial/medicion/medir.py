#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/medir.py · Librería común de medida (latencia, energía y memoria).

Este fichero crece por partes. Contenido de esta versión (VERSION = "P2-3a-v1"):
  - parsear_linea / leer_log : convierten texto de tegrastats en objetos Muestra.
  - integrar_trapecio        : energía de una ventana a partir de potencia y tiempo.
  - TegrastatsSampler        : lanza tegrastats en segundo plano y lo lee línea a línea.
  - CLI mínima               : `python3 medir.py version` y `python3 medir.py probar-sampler`.

Todo lo de esta parte usa solo la librería estándar: se puede probar en un PC sin GPU.
Las rutas se calculan respecto a este fichero (nunca rutas absolutas fijas).
"""
from __future__ import annotations

import argparse
import atexit
import gzip
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

VERSION = "P2-3a-v1"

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
# 5. CLI mínima de esta parte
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=f"medir.py {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version", help="imprime la versión")
    p = sub.add_parser("probar-sampler", help="lanza tegrastats unos segundos y resume lo leído")
    p.add_argument("--segundos", type=float, default=5.0)
    p.add_argument("--sudo", action="store_true", help="lanzar tegrastats con sudo (necesita sudo en caché)")
    p.add_argument("--log", default=None, help="ruta del log (por defecto, P2/resultados/paso3a/)")
    a = ap.parse_args(argv)
    if a.cmd == "version":
        print(VERSION)
        return 0
    if a.cmd == "probar-sampler":
        return _cmd_probar_sampler(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
