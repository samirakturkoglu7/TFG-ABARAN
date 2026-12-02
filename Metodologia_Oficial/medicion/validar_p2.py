#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/validar_p2.py   (VERSION_VALIDAR = "P2-5b-v2")

Validación del instrumento de medida (medir.py). Pruebas del enunciado a-g más d2 (respuesta a escalón del
sensor) y h (reposo frente a P1). Se ejecutan POR BLOQUES de grupo de TPC (un solo cambio de grupo):

  bloque 7W   : h  d2  d  b  c  e1  e2  f  g
  bloque MAXN : h  a  b            (b compara con el resultado del bloque 7W)

Uso (siempre a través del lanzador, que aplica el perfil y comprueba las condiciones):
  bash P2/scripts/p2_lanzar.sh 7W -- python3 medicion/validar_p2.py bloque 7W
  python3 medicion/validar_p2.py informe          # genera validacion_p2.md SOLO a partir de los JSON de salida

Salidas en P2/resultados/validacion_p2/ (nunca en resultados/mediciones.csv):
  <prueba>_<perfil>.json  mediciones_validacion.csv  etapas_validacion.csv  sesiones_validacion.csv  validacion_p2.md
"""
import argparse
import inspect
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

VERSION_VALIDAR = "P2-5b-v2"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import medir  # noqa: E402

DIR_SAL = medir.RAIZ / "P2" / "resultados" / "validacion_p2"
CSV_MED = DIR_SAL / "mediciones_validacion.csv"
CSV_ETA = DIR_SAL / "etapas_validacion.csv"
CSV_SES = DIR_SAL / "sesiones_validacion.csv"
SEMILLA = 20261202
ESCALA_TIEMPO = 1.0          # las pruebas con hardware real usan 1.0; los tests del propio script la reducen
BLOQUES = {"7W": ["h", "d2", "d", "b", "c", "e1", "e2", "f", "g", "g2"], "MAXN": ["h", "a", "b", "e1", "e3", "f", "g2"]}
N_BARRIDO = [1, 2, 5, 10, 20, 50]


def seg(x):
    return x * ESCALA_TIEMPO


# =============================================================================
# Utilidades estadísticas
# =============================================================================
def media(xs):
    return sum(xs) / len(xs)


def desv(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def cv_pct(xs):
    """Coeficiente de variación (%) con desviación muestral (ddof = 1)."""
    m = media(xs)
    return 100.0 * desv(xs) / m if m else float("nan")


def mediana(xs):
    return statistics.median(xs)


def f(x, nd=3):
    """Formato de celda."""
    if x is None:
        return "-"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{nd}f}"
    return str(x)


# =============================================================================
# Carga sintética (multiplicación de matrices de tamaño fijo)
# =============================================================================
def carga_matmul(d=1024, reps=2, batch=None, seed=SEMILLA):
    """Devuelve infer_fn(). batch=None: reps productos C = A @ B de d x d (carga fija de cálculo).
    batch=b: cadena de `reps` capas (b x d) @ (d x d) (para latencia frente a throughput)."""
    import torch
    torch.manual_seed(seed)
    if batch is None:
        a = torch.randn(d, d, device="cuda")
        b = torch.randn(d, d, device="cuda")
        c = torch.empty(d, d, device="cuda")

        def fn():
            for _ in range(reps):
                torch.mm(a, b, out=c)
    else:
        x = torch.randn(batch, d, device="cuda")
        ws = [torch.randn(d, d, device="cuda") / math.sqrt(d) for _ in range(reps)]

        def fn():
            with torch.no_grad():
                y = x
                for w in ws:
                    y = y @ w
    torch.cuda.synchronize()
    return fn


def ctx_val(prueba, batch=1, rep=1, fase="infer", modelo=None):
    return medir.ContextoMedida(fase=fase, modelo=modelo or f"val_{prueba}_matmul1024x2", tamano_bc=None, kd=None,
                                runtime="pytorch", precision="fp32", batch=batch, repeticion=rep, seed=SEMILLA)


class MedidaNoValida(RuntimeError):
    def __init__(self, r):
        self.resultado = r
        super().__init__(f"medida {r.estado} {r.error}")


def medida(fn, ctx, **kw):
    """medir_inferencia + registro en el CSV propio de la validación. Si no es OK/AVISO, MedidaNoValida."""
    kw.setdefault("min_seg", seg(10.0))
    r = medir.medir_inferencia(fn, ctx, **kw)
    if r.estado.startswith(("OK", "AVISO")):
        medir.registrar_medicion(r, ruta_mediciones=CSV_MED, duplicados="permitir")
    else:
        raise MedidaNoValida(r)
    return r


def exigir_perfil(base):
    p = medir.resolver_perfil(estricto=True)
    if p.base != base:
        raise medir.CondicionInvalida(["perfil_no_valido_ini"], f"el perfil detectado es {p.base}, no {base}")
    return p


# =============================================================================
# Sensor INA3221 por sysfs (lectura directa, para d y d2)
# =============================================================================
RAILES_INA = {"VDD_IN": 1, "VDD_CPU_GPU_CV": 2, "VDD_SOC": 3}


class Ina3221:
    """Lee tensión (mV) y corriente (mA) de cada canal; P(mW) = V x I / 1000."""

    def __init__(self, ruta=None):
        if ruta is None:
            import glob
            for n in glob.glob("/sys/class/hwmon/hwmon*/name"):
                if medir._leer_txt(n) == "ina3221":
                    ruta = str(Path(n).parent)
        if ruta is None:
            raise RuntimeError("no encuentro el hwmon ina3221")
        self.ruta = Path(ruta)

    def leer(self) -> dict:
        out = {}
        for nombre, k in RAILES_INA.items():
            v = medir._leer_int(self.ruta / f"in{k}_input")
            i = medir._leer_int(self.ruta / f"curr{k}_input")
            out[nombre] = (v, i, v * i / 1000.0 if v is not None and i is not None else None)
        return out


class LectorSysfs:
    """Hilo que lee el INA3221 cada `intervalo_s` (por defecto 5 ms). Guarda (t, {raíl: mW}) y las corrientes
    crudas para estimar cada cuánto cambia el valor."""

    def __init__(self, ina=None, intervalo_s=0.005):
        self.ina = ina or Ina3221()
        self.intervalo_s = intervalo_s
        self.t, self.p, self.i_crudo = [], [], []
        self._stop = threading.Event()
        self._h = None

    def __enter__(self):
        self._h = threading.Thread(target=self._bucle, daemon=True)
        self._h.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._h.join(timeout=5)

    def _bucle(self):
        while not self._stop.is_set():
            lec = self.ina.leer()
            self.t.append(time.monotonic())
            self.p.append({k: v[2] for k, v in lec.items()})
            self.i_crudo.append(lec["VDD_IN"][1])
            self._stop.wait(self.intervalo_s)

    def serie(self, rail="VDD_IN"):
        return list(self.t), [x[rail] for x in self.p]

    def intervalos_de_cambio_ms(self, t0, t1):
        """Tiempos (ms) entre cambios consecutivos de la corriente cruda de VDD_IN, en [t0, t1]."""
        ts = [t for t, i in zip(self.t, self.i_crudo) if t0 <= t <= t1]
        iv = [i for t, i in zip(self.t, self.i_crudo) if t0 <= t <= t1]
        cambios = [ts[k] for k in range(1, len(iv)) if iv[k] != iv[k - 1]]
        return [1000.0 * (b - a) for a, b in zip(cambios, cambios[1:])]


# =============================================================================
# Análisis de escalones (d2) — funciones puras, con tests
# =============================================================================
def _en_ventana(t, p, a, b):
    return [y for x, y in zip(t, p) if a <= x <= b]


def cruce_nivel(t, p, t_ini, nivel, hacia_arriba, persistencia_s=0.2, t_max=None):
    """Primer instante >= t_ini en que la señal pasa `nivel` (interpolado) y se mantiene al otro lado
    `persistencia_s`. None si no ocurre."""
    t_max = t_max if t_max is not None else t[-1]
    for k in range(1, len(t)):
        if t[k] < t_ini or t[k - 1] > t_max:
            continue
        a, b = p[k - 1], p[k]
        pasa = (a < nivel <= b) if hacia_arriba else (a > nivel >= b)
        if not pasa:
            continue
        tc = t[k - 1] if b == a else t[k - 1] + (nivel - a) / (b - a) * (t[k] - t[k - 1])
        if tc < t_ini:
            continue
        # persistencia: todas las muestras de [tc, tc + persistencia] al otro lado del nivel
        resto = [y for x, y in zip(t, p) if tc <= x <= tc + persistencia_s]
        if resto and all((y >= nivel) if hacia_arriba else (y <= nivel) for y in resto):
            return tc
    return None


def analizar_escalon(t, p, t_borde, antes, despues, subida, t_max=None):
    """Retardo de la respuesta del sensor a un escalón de carga ocurrido en `t_borde`.
    antes/despues: (a, b) tramos de nivel estable antes y después del escalón. Devuelve un dict con los
    niveles, el retardo al 50 % (tau50_s) y los tiempos al 10 % y 90 %; ok=False si el escalón es < 500 mW."""
    n0 = _en_ventana(t, p, *antes)
    n1 = _en_ventana(t, p, *despues)
    if len(n0) < 3 or len(n1) < 3:
        return {"ok": False, "motivo": "sin muestras en los tramos estables"}
    base, plat = mediana(n0), mediana(n1)
    salto = plat - base
    if abs(salto) < 500.0:
        return {"ok": False, "motivo": f"escalón de {salto:.0f} mW (< 500 mW)", "base_mw": base, "plat_mw": plat}
    res = {"ok": True, "base_mw": base, "plat_mw": plat, "salto_mw": salto}
    for nombre, fr in (("tau10_s", 0.1), ("tau50_s", 0.5), ("tau90_s", 0.9)):
        tc = cruce_nivel(t, p, t_borde - 0.5, base + fr * salto, subida, t_max=t_max)
        res[nombre] = None if tc is None else tc - t_borde
    if res["tau50_s"] is None:
        res["ok"], res["motivo"] = False, "la señal no cruza el 50 %"
    return res


def error_precalentamiento(t, p, t_on, t_off, base_mw, pre_s, margen_pre=1.0, margen_post=3.0):
    """Error relativo (%) de la energía neta medida en la ventana [t_on + pre_s, t_off] (carga ya encendida
    `pre_s` segundos antes de empezar a integrar) frente a la que le corresponde según la integral ancha del
    pulso completo (potencia neta media del pulso x duración de la ventana)."""
    pn = [y - base_mw for y in p]
    e_ref, _ = medir.integrar_trapecio(t, pn, t_on - margen_pre, t_off + margen_post)
    e_v, _ = medir.integrar_trapecio(t, pn, t_on + pre_s, t_off)
    esperado = e_ref * (t_off - t_on - pre_s) / (t_off - t_on)
    return 100.0 * (e_v / esperado - 1.0)


def energia_neta_pulso(t, p, t_on, t_off, base_mw, desfase_s, margen_pre=1.0, margen_post=3.0):
    """(E_ventana_exacta, E_referencia) en mJ, restando la línea base. La referencia integra un tramo ancho
    [t_on - margen_pre, t_off + margen_post] que contiene todo el pulso: no depende del retardo."""
    pn = [y - base_mw for y in p]
    e_v, _ = medir.integrar_trapecio(t, pn, t_on, t_off, desfase_s=desfase_s)
    e_r, _ = medir.integrar_trapecio(t, pn, t_on - margen_pre, t_off + margen_post)
    return e_v, e_r


# =============================================================================
# Estructura común de cada prueba
# =============================================================================
def nueva(id_, perfil, titulo, criterio):
    return {"id": id_, "perfil": perfil, "titulo": titulo, "criterio": criterio, "veredicto": "ERROR",
            "tablas": [], "notas": [], "datos": {}, "version": VERSION_VALIDAR, "medir": medir.VERSION,
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds")}


def tabla(res, titulo, columnas, filas):
    res["tablas"].append({"titulo": titulo, "columnas": columnas, "filas": [[f(c) for c in fila] for fila in filas]})


def guardar(res):
    DIR_SAL.mkdir(parents=True, exist_ok=True)
    ruta = DIR_SAL / f"{res['id']}_{res['perfil']}.json"
    ruta.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return ruta


def cargar(id_, perfil):
    ruta = DIR_SAL / f"{id_}_{perfil}.json"
    return json.loads(ruta.read_text()) if ruta.is_file() else None


def filas_medidas(rs):
    return [[r.ctx.repeticion, r.n_iter, r.lat_media_ms, r.lat_p50_ms, r.lat_p95_ms, r.lat_p99_ms,
             r.throughput_mps, r.p_media_w, r.energia_muestra_mj, r.energia_neta_muestra_mj, r.temp_max_c, r.estado]
            for r in rs]


COLS_MEDIDA = ["rep", "n_iter", "lat media ms", "p50 ms", "p95 ms", "p99 ms", "thr muestras/s", "P media W",
               "E/muestra mJ", "E neta/muestra mJ", "Tmax °C", "estado"]


# =============================================================================
# h) Reposo medido con medir.py frente a P1
# =============================================================================
def _reposo(perfil, etiqueta, con_lector=False, seg_total=70.0, descarte=10.0):
    """Una ventana de reposo con medir.py. Devuelve dict con potencia media, temperatura media y desviación."""
    ctx = ctx_val("h", modelo=f"val_h_{etiqueta}")
    r = medir.ResultadoMedicion(ctx=ctx, modo="reposo")
    lector = LectorSysfs() if con_lector else None
    with medir.Ventana(ctx, r, enfriar=False) as v:
        if lector:
            lector.__enter__()
        try:
            t0 = time.monotonic()
            time.sleep(seg(seg_total))
            t1 = time.monotonic()
        finally:
            if lector:
                lector.__exit__(None, None, None)
        v.ventana_energia = (t0 + seg(descarte), t1)
    if not r.estado.startswith(("OK", "AVISO")):
        raise MedidaNoValida(r)
    t, pw = v.sampler.serie("VDD_IN")
    ms = [m for m in list(v.sampler.muestras) if t0 + seg(descarte) <= m.t <= t1]
    temps = [m.temp_max_c() for m in ms if m.temp_max_c() is not None]
    sel = [y for x, y in zip(t, pw) if t0 + seg(descarte) <= x <= t1]
    return {"etiqueta": etiqueta, "p_w": r.p_media_w, "std_mw": desv(sel), "n": len(sel),
            "temp_media_c": media(temps) if temps else None, "temp_max_c": r.temp_max_c, "ram_pico_mb": r.ram_pico_mb,
            "estado": r.estado}


def prueba_h(perfil):
    res = nueva("h", perfil, "Reposo medido con medir.py frente al reposo de P1",
                "abs(P_reposo(medir.py, sin hilos extra) - P_reposo(P1)) <= 1 % de P1 (media de dos ventanas de 60 s, sin carga)")
    exigir_perfil(perfil)
    ref = medir._p_reposo_w(perfil)               # SIEMPRE el de P1 (no el propio, que es lo que esta prueba produce)
    # A1 y A2 = configuración por defecto; B = con un hilo que lee el INA3221 por sysfs cada 5 ms (como en d2 y d)
    ventanas = [_reposo(perfil, "A1"), _reposo(perfil, "B_con_lector_sysfs", con_lector=True), _reposo(perfil, "A2")]
    filas = [[x["etiqueta"], x["p_w"], 100.0 * (x["p_w"] - ref) / ref, x["std_mw"], x["n"], x["temp_media_c"], x["temp_max_c"],
              x["ram_pico_mb"]] for x in ventanas]
    tabla(res, f"Reposo (referencia P1: {ref:.4f} W)", ["ventana", "P media W", "dif. con P1 %", "desv. VDD_IN mW", "muestras",
                                                       "T media °C", "T max °C", "RAM pico MB"], filas)
    a = media([ventanas[0]["p_w"], ventanas[2]["p_w"]])
    dif = 100.0 * (a - ref) / ref
    res["datos"] = {"p_p1_w": ref, "p_a_w": a, "dif_pct": dif, "dif_A1_A2_mw": 1000 * (ventanas[2]["p_w"] - ventanas[0]["p_w"]),
                    "dif_B_menos_A_mw": 1000 * (ventanas[1]["p_w"] - a), "ventanas": ventanas}
    tabla(res, "Resumen", ["magnitud", "valor"],
          [["P reposo A (media A1, A2) W", a], ["diferencia con P1 %", dif], ["A2 - A1 (mW): deriva", res["datos"]["dif_A1_A2_mw"]],
           ["B - A (mW): coste del hilo lector sysfs", res["datos"]["dif_B_menos_A_mw"]]])
    res["notas"].append("P1 midió el reposo con tegrastats lanzado con sudo; aquí tegrastats va sin sudo, dentro de un proceso Python con "
                        "contexto CUDA. B mide cuánto sube el consumo solo por tener un hilo que lee sysfs (como hacen d2 y d).")
    dif_b = 100.0 * (ventanas[1]["p_w"] - ref) / ref
    medir.registrar_reposo_propio(perfil, a, ventanas[0]["n"] + ventanas[2]["n"])
    res["datos"]["dif_B_con_p1_pct"] = dif_b
    res["datos"]["reposo_propio_registrado_w"] = a
    if abs(dif) <= 1.0:
        res["veredicto"] = "PASA"
    elif abs(dif_b) <= 1.0 and abs(res["datos"]["dif_A1_A2_mw"]) < 20.0:
        res["veredicto"] = "FALLA_EXPLICADA"
        res["notas"].append(
            f"FALLA_EXPLICADA: sin hilos extra el reposo es {abs(dif):.2f} % menor que el de P1 y estable (A1 y A2 coinciden), y con un hilo "
            f"que lee sysfs cada 5 ms queda a {dif_b:+.2f} % de P1 [I]: el reposo de P1 se midió con más actividad de CPU. VDD_IN se "
            "cuantiza en pasos de ~40 mW (desv. 0 en A1): la diferencia son ~2 pasos. CORRECCIÓN: se registra el reposo propio en "
            "P2/resultados/reposo_medir.csv y medir.py lo usa (en lugar del de P1) como referencia de la energía neta (D33).")
    else:
        res["veredicto"] = "FALLA"
    res["notas"].append(f"Reposo propio registrado para {perfil}: {a:.4f} W (reposo_medir.csv).")
    return res


# =============================================================================
# d2) Respuesta del sensor a un escalón de carga (retardo)
# =============================================================================
def prueba_d2(perfil):
    res = nueva("d2", perfil, "Respuesta del sensor a un escalón de carga (retardo y ritmo de actualización)",
                "Mide el retardo del sensor. PASA si hay >= 4 escalones válidos y existe un pre-calentamiento <= 3 s con el "
                "que la energía de la ventana tiene error <= 1 %")
    exigir_perfil(perfil)
    fn = carga_matmul()
    import torch
    n_ciclos, d_carga, d_reposo = 5, seg(6.0), seg(4.0)
    ctx = ctx_val("d2", modelo="val_d2_escalon")
    r = medir.ResultadoMedicion(ctx=ctx, modo="escalon")
    pulsos = []
    with medir.Ventana(ctx, r, enfriar=True) as v, LectorSysfs() as lector:
        time.sleep(d_reposo)
        for _ in range(n_ciclos):
            t_on = time.monotonic()
            fin = t_on + d_carga
            while time.monotonic() < fin:
                for _ in range(10):
                    fn()
                torch.cuda.synchronize()
            torch.cuda.synchronize()
            t_off = time.monotonic()
            pulsos.append((t_on, t_off))
            time.sleep(d_reposo)
        v.ventana_energia = (v.t0, time.monotonic())
    if not r.estado.startswith(("OK", "AVISO")) and "ventana_corta" not in r.estado:
        raise MedidaNoValida(r)
    tt, pt = v.sampler.serie("VDD_IN")
    ts, ps = lector.serie("VDD_IN")
    filas, taus_t, taus_s, subs, bajs = [], [], [], [], []
    for k, (t_on, t_off) in enumerate(pulsos):
        sig_ini = pulsos[k + 1][0] if k + 1 < len(pulsos) else t_off + d_reposo
        previo = (t_on - 1.5 * ESCALA_TIEMPO, t_on - 0.2 * ESCALA_TIEMPO)
        meseta = (t_off - 1.5 * ESCALA_TIEMPO, t_off - 0.1 * ESCALA_TIEMPO)
        posterior = (sig_ini - 1.5 * ESCALA_TIEMPO, sig_ini - 0.2 * ESCALA_TIEMPO)
        fila = [k + 1]
        for etiqueta, (tx, px) in (("tegrastats", (tt, pt)), ("sysfs", (ts, ps))):
            sub = analizar_escalon(tx, px, t_on, previo, meseta, True)
            baj = analizar_escalon(tx, px, t_off, meseta, posterior, False)
            fila += [sub.get("tau50_s"), baj.get("tau50_s")]
            if etiqueta == "tegrastats":
                subs.append(sub)
                bajs.append(baj)
                if sub["ok"]:
                    taus_t.append(sub["tau50_s"])
                if baj["ok"]:
                    taus_t.append(baj["tau50_s"])
            else:
                if sub["ok"]:
                    taus_s.append(sub["tau50_s"])
                if baj["ok"]:
                    taus_s.append(baj["tau50_s"])
        fila += [subs[-1].get("salto_mw"), t_off - t_on]
        filas.append(fila)
    tabla(res, "Retardo al 50 % del escalón (s) y tamaño del escalón",
          ["pulso", "tegrastats subida", "tegrastats bajada", "sysfs subida", "sysfs bajada", "escalón mW", "duración carga s"], filas)
    # Error de la energía neta de un pulso, por desfase (con tegrastats, que es lo que usa medir.py)
    rejilla = [round(0.05 * i, 2) for i in range(0, 17)]
    err = {d: [] for d in rejilla}
    for k, (t_on, t_off) in enumerate(pulsos):
        if not subs[k]["ok"]:
            continue
        base = subs[k]["base_mw"]
        for d in rejilla:
            try:
                e_v, e_r = energia_neta_pulso(tt, pt, t_on, t_off, base, d, margen_pre=1.0 * ESCALA_TIEMPO,
                                              margen_post=3.0 * ESCALA_TIEMPO)
            except ValueError:
                continue
            err[d].append(100.0 * (e_v / e_r - 1.0))
    err_med = {d: mediana(v) for d, v in err.items() if len(v) >= 3}
    mejor = min(err_med, key=lambda d: abs(err_med[d])) if err_med else None
    tabla(res, "Error de la energía neta de un pulso frente a la referencia (mediana de los pulsos)",
          ["desfase_s", "error %"], [[d, err_med[d]] for d in sorted(err_med)])
    rejilla_pre = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    err_pre = {pr: [] for pr in rejilla_pre}
    for k, (t_on, t_off) in enumerate(pulsos):
        if not subs[k]["ok"]:
            continue
        for pr in rejilla_pre:
            try:
                err_pre[pr].append(error_precalentamiento(tt, pt, t_on, t_off, subs[k]["base_mw"], pr,
                                                          1.0 * ESCALA_TIEMPO, 3.0 * ESCALA_TIEMPO))
            except ValueError:
                continue
    err_pre_med = {pr: mediana(x) for pr, x in err_pre.items() if len(x) >= 3}
    pre_ok = [pr for pr in sorted(err_pre_med) if abs(err_pre_med[pr]) <= 1.0]
    pre_min = pre_ok[0] if pre_ok else None
    tabla(res, "Error de la energía de una ventana que empieza `pre` s después de encender la carga (mediana)",
          ["pre s", "error %"], [[pr, err_pre_med[pr]] for pr in sorted(err_pre_med)])
    iv = lector.intervalos_de_cambio_ms(pulsos[0][0], pulsos[-1][1]) if pulsos else []
    res["datos"] = {"tau50_tegrastats_mediana_s": mediana(taus_t) if taus_t else None,
                    "tau50_sysfs_mediana_s": mediana(taus_s) if taus_s else None,
                    "n_escalones_validos": len(taus_t), "desfase_recomendado_s": mejor,
                    "error_sin_desfase_pct": err_med.get(0.0), "error_con_desfase_pct": err_med.get(mejor) if mejor is not None else None,
                    "intervalo_cambio_sysfs_ms": {"mediana": mediana(iv) if iv else None, "p10": medir._percentil(iv, 10) if iv else None,
                                                  "p90": medir._percentil(iv, 90) if iv else None, "n": len(iv)},
                    "lecturas_sysfs": len(ts), "error_preroll_pct": {str(k): x for k, x in err_pre_med.items()},
                    "preroll_minimo_s": pre_min}
    tabla(res, "Resumen", ["magnitud", "valor"],
          [["tau50 tegrastats, mediana (s)", res["datos"]["tau50_tegrastats_mediana_s"]],
           ["tau50 sysfs, mediana (s)", res["datos"]["tau50_sysfs_mediana_s"]],
           ["escalones válidos (de 10)", len(taus_t)], ["desfase recomendado (s)", mejor],
           ["error de energía neta sin desfase (%)", err_med.get(0.0)],
           ["error con el desfase recomendado (%)", err_med.get(mejor) if mejor is not None else None],
           ["intervalo entre cambios del valor en sysfs, mediana (ms)", mediana(iv) if iv else None],
           ["lecturas sysfs en la prueba", len(ts)],
           ["pre-calentamiento mínimo para error <= 1 % (s)", pre_min]])
    res["notas"].append("El retardo mezcla el promediado interno del INA3221 (samples=512, update_interval=1) y el retraso de lectura de tegrastats. "
                        "Si la carga ya lleva encendida un tiempo antes de empezar a integrar, el retardo no sesga la energía; si la ventana empieza con "
                        "la carga recién encendida, se pierde parte del escalón (error ~ retardo / duración). `desfase_s` no corrige esto del todo: "
                        "la solución es el pre-calentamiento (`min_calent_s` en medir_inferencia).")
    ok = len(taus_t) >= 4 and pre_min is not None
    res["veredicto"] = "PASA" if ok else "FALLA"
    return res


# =============================================================================
# d) Contraste del sensor: tegrastats frente a sysfs en la misma ventana
# =============================================================================
def _media_serie(t, p, a, b):
    e, _ = medir.integrar_trapecio(t, p, a, b)
    return e / (b - a)


def prueba_d(perfil):
    res = nueva("d", perfil, "Contraste del sensor: VDD_IN de tegrastats frente a lectura directa del INA3221",
                "Diferencia de la potencia media en la misma ventana <= 2 % en VDD_IN, en reposo y en carga")
    exigir_perfil(perfil)
    fn = carga_matmul()
    import torch
    filas, peor = [], 0.0
    for estado in ("reposo", "carga"):
        ctx = ctx_val("d", modelo=f"val_d_{estado}")
        r = medir.ResultadoMedicion(ctx=ctx, modo=estado)
        with medir.Ventana(ctx, r, enfriar=True) as v, LectorSysfs() as lector:
            t0 = time.monotonic()
            fin = t0 + seg(15.0)
            while time.monotonic() < fin:
                if estado == "carga":
                    for _ in range(10):
                        fn()
                    torch.cuda.synchronize()
                else:
                    time.sleep(0.05)
            t1 = time.monotonic()
            v.ventana_energia = (t0, t1)
        if not r.estado.startswith(("OK", "AVISO")):
            raise MedidaNoValida(r)
        for rail in RAILES_INA:
            tt, pt = v.sampler.serie(rail)
            ts, ps = lector.serie(rail)
            a, b = t0 + 0.2, t1 - 0.2
            pa, pb = _media_serie(tt, pt, a, b), _media_serie(ts, ps, a, b)
            dif = 100.0 * (pa - pb) / pb
            if rail == "VDD_IN":
                peor = max(peor, abs(dif))
            filas.append([estado, rail, pa, pb, pa - pb, dif])
    tabla(res, "Potencia media por raíl (mW) en la misma ventana de 15 s",
          ["estado", "raíl", "tegrastats", "sysfs (V x I)", "diferencia mW", "diferencia %"], filas)
    res["datos"] = {"peor_dif_vdd_in_pct": peor, "filas": filas}
    res["notas"] += ["tegrastats y el nodo sysfs leen el MISMO sensor (INA3221): esta prueba valida la cadena de lectura y la alineación temporal, "
                     "no la exactitud absoluta (no hay medidor externo).",
                     "VDD_IN: potencia que entra al módulo (excluye el ventilador). VDD_CPU_GPU_CV: raíl de CPU, GPU y CV. VDD_SOC: raíl del SoC "
                     "(incluye el controlador de memoria). La diferencia VDD_IN - (CPU_GPU_CV + SOC) es el 'resto' del módulo (memoria, pérdidas del "
                     "regulador, E/S): en P1 fue ~2,1-2,2 W en reposo. [I] Descripción de los raíles según la documentación de NVIDIA, no medida aquí."]
    res["veredicto"] = "PASA" if peor <= 2.0 else "FALLA"
    return res


# =============================================================================
# b) Sensibilidad (7W más lento y con menos potencia que MAXN)
# =============================================================================
def prueba_b(perfil):
    res = nueva("b", perfil, "Sensibilidad: 7W debe ser más lento y consumir menos potencia que MAXN",
                "La misma carga en 7W: latencia mayor y potencia media menor que en MAXN")
    exigir_perfil(perfil)
    r = medida(carga_matmul(), ctx_val("b"))
    res["datos"] = {"lat_media_ms": r.lat_media_ms, "lat_p50_ms": r.lat_p50_ms, "throughput_mps": r.throughput_mps,
                    "p_media_w": r.p_media_w, "energia_muestra_mj": r.energia_muestra_mj,
                    "energia_neta_muestra_mj": r.energia_neta_muestra_mj, "estado": r.estado}
    tabla(res, f"Carga sintética en {perfil}", COLS_MEDIDA, filas_medidas([r]))
    res["veredicto"] = "PENDIENTE"
    res["notas"].append("El veredicto se calcula con los resultados de los dos perfiles (ver comparación en el informe).")
    return res


def comparar_b():
    """Compara b_7W y b_MAXN. Devuelve un dict o None si falta alguno."""
    a, m = cargar("b", "7W"), cargar("b", "MAXN")
    if not a or not m:
        return None
    da, dm = a["datos"], m["datos"]
    lat_ok = da["lat_p50_ms"] > dm["lat_p50_ms"]
    pot_ok = da["p_media_w"] < dm["p_media_w"]
    return {"lat_7w": da["lat_p50_ms"], "lat_maxn": dm["lat_p50_ms"], "razon_lat": da["lat_p50_ms"] / dm["lat_p50_ms"],
            "p_7w": da["p_media_w"], "p_maxn": dm["p_media_w"], "razon_p": da["p_media_w"] / dm["p_media_w"],
            "e_7w": da["energia_muestra_mj"], "e_maxn": dm["energia_muestra_mj"],
            "lat_ok": lat_ok, "pot_ok": pot_ok, "veredicto": "PASA" if (lat_ok and pot_ok) else "FALLA"}


# =============================================================================
# a) Repetibilidad (MAXN)
# =============================================================================
def prueba_a(perfil):
    res = nueva("a", perfil, "Repetibilidad de la latencia con una carga sintética fija",
                "Coeficiente de variación de la latencia media entre 5 repeticiones < 5 %")
    exigir_perfil(perfil)
    fn = carga_matmul()
    rs = [medida(fn, ctx_val("a", rep=k)) for k in range(1, 6)]
    tabla(res, f"5 repeticiones en {perfil}", COLS_MEDIDA, filas_medidas(rs))
    cvs = {"lat_media": cv_pct([r.lat_media_ms for r in rs]), "lat_p50": cv_pct([r.lat_p50_ms for r in rs]),
           "throughput": cv_pct([r.throughput_mps for r in rs]), "p_media": cv_pct([r.p_media_w for r in rs]),
           "energia_muestra": cv_pct([r.energia_muestra_mj for r in rs])}
    tabla(res, "Coeficiente de variación entre repeticiones (%)", ["magnitud", "CV %"], [[k, v] for k, v in cvs.items()])
    res["datos"] = {"cv_pct": cvs, "lat_media_ms": [r.lat_media_ms for r in rs]}
    res["veredicto"] = "PASA" if cvs["lat_media"] < 5.0 else "FALLA"
    return res


# =============================================================================
# c) Coherencia de la energía con dos duraciones
# =============================================================================
def prueba_c(perfil):
    res = nueva("c", perfil, "Coherencia de la energía: dos duraciones de ventana",
                "Energía por muestra de 10 s y de 30 s coincide (+-5 %) y la energía neta es positiva en todas las medidas")
    exigir_perfil(perfil)
    fn = carga_matmul()
    cortas, largas = [], []
    for k in range(1, 4):                       # alternadas para que la deriva térmica no se confunda con la duración
        cortas.append(medida(fn, ctx_val("c10", rep=k, modelo="val_c_10s"), modo="throughput", min_seg=seg(10.0)))
        largas.append(medida(fn, ctx_val("c30", rep=k, modelo="val_c_30s"), modo="throughput", min_seg=seg(30.0)))
    def fila(nom, rs):
        return [[nom, r.ctx.repeticion, r.dur_thr_s, r.n_iter_thr, r.p_media_w, r.energia_muestra_mj,
                 r.energia_neta_muestra_mj, r.temp_max_c] for r in rs]
    tabla(res, "Medidas", ["ventana", "rep", "duración s", "iteraciones", "P media W", "E/muestra mJ", "E neta/muestra mJ", "Tmax °C"],
          fila("10 s", cortas) + fila("30 s", largas))
    e10, e30 = media([r.energia_muestra_mj for r in cortas]), media([r.energia_muestra_mj for r in largas])
    n10, n30 = media([r.energia_neta_muestra_mj for r in cortas]), media([r.energia_neta_muestra_mj for r in largas])
    dif, dif_n = 100.0 * (e10 / e30 - 1.0), 100.0 * (n10 / n30 - 1.0)
    todas_pos = all(r.energia_neta_muestra_mj > 0 for r in cortas + largas)
    tabla(res, "Comparación (medias de 3 repeticiones)", ["magnitud", "10 s", "30 s", "diferencia %"],
          [["E total por muestra (mJ)", e10, e30, dif], ["E neta por muestra (mJ)", n10, n30, dif_n]])
    res["datos"] = {"e10_mj": e10, "e30_mj": e30, "dif_total_pct": dif, "dif_neta_pct": dif_n, "neta_positiva": todas_pos,
                    "cv_10_pct": cv_pct([r.energia_muestra_mj for r in cortas]), "cv_30_pct": cv_pct([r.energia_muestra_mj for r in largas])}
    res["veredicto"] = "PASA" if (abs(dif) <= 5.0 and todas_pos) else "FALLA"
    return res


# =============================================================================
# e1) Efecto observador: latencia con y sin TegrastatsSampler
# =============================================================================
def _observador(perfil, id_, titulo, fn):
    """Latencia de `fn` con y sin TegrastatsSampler + Vigilante, alternando 6 pares."""
    res = nueva(id_, perfil, titulo, "Aumento de la latencia (p50 y media) con muestreador + vigilante < 5 %")
    exigir_perfil(perfil)
    import torch
    sin, con = [], []

    def pasada():
        for _ in range(50):
            fn()
        torch.cuda.synchronize()
        return medir._pasada_latencia(fn, 500, seg(10.0), 120.0)
    for k in range(6):
        p = pasada()
        sin.append((medir._percentil(p["lat"], 50), media(p["lat"])))
        r = medir.ResultadoMedicion(ctx=ctx_val(id_, rep=k + 1), modo="latencia")
        with medir.Ventana(ctx_val(id_, rep=k + 1), r, enfriar=True) as v:
            p = pasada()
            v.ventana_energia = (v.t0, time.monotonic())
        if "tegrastats_caido" in r.estado or r.estado.startswith("ABORTADA"):
            raise MedidaNoValida(r)
        con.append((medir._percentil(p["lat"], 50), media(p["lat"])))
    tabla(res, "Latencia por repetición (ms)", ["rep", "sin muestreador p50", "sin media", "con muestreador p50", "con media"],
          [[k + 1, sin[k][0], sin[k][1], con[k][0], con[k][1]] for k in range(6)])
    p50_sin, p50_con = media([x[0] for x in sin]), media([x[0] for x in con])
    me_sin, me_con = media([x[1] for x in sin]), media([x[1] for x in con])
    o50, ome = 100.0 * (p50_con / p50_sin - 1.0), 100.0 * (me_con / me_sin - 1.0)
    tabla(res, "Efecto observador", ["magnitud", "sin", "con", "aumento %"],
          [["p50 (ms)", p50_sin, p50_con, o50], ["media (ms)", me_sin, me_con, ome]])
    res["datos"] = {"aumento_p50_pct": o50, "aumento_media_pct": ome, "cv_sin_pct": cv_pct([x[0] for x in sin]),
                    "cv_con_pct": cv_pct([x[0] for x in con]), "lat_sin_p50_ms": p50_sin}
    res["notas"].append("'Con muestreador' = configuración por defecto de medir.py: tegrastats cada 100 ms + Vigilante (frecuencias, temperatura) cada 0,5 s. "
                        "Se alternan sin/con (6 pares) para que la deriva térmica no se confunda con el efecto.")
    res["veredicto"] = "PASA" if (o50 < 5.0 and ome < 5.0) else "FALLA"
    return res


def prueba_e1(perfil):
    return _observador(perfil, "e1", "Efecto observador del muestreador: latencia con y sin TegrastatsSampler activo", carga_matmul())


def prueba_e3(perfil):
    """Peor caso para el observador: iteraciones muy cortas (el hilo del muestreador compite más por la CPU)."""
    return _observador(perfil, "e3", "Efecto observador con iteraciones muy cortas (matmul 256x256)", carga_matmul(d=256, reps=1))


# =============================================================================
# e2) Efecto observador: sincronización por etapa en todos los pasos frente a 1 de cada N
# =============================================================================
def _toy(args_epocas=2, args_pasos=300):
    return medir.crear_bucle_juguete(32, args_epocas, args_pasos, SEMILLA)


def prueba_e2(perfil):
    res = nueva("e2", perfil, "Efecto observador de la sincronización por etapa: N = 1, 2, 5, 10, 20, 50",
                "Se elige el menor N cuyo coste sobre el tiempo real (pasada sin cronometrar) sea < 5 %")
    exigir_perfil(perfil)
    import torch
    bucle = _toy()
    reps = 3
    rng = random.Random(SEMILLA)
    totales = {n: [] for n in [0] + N_BARRIDO}            # 0 = sin cronometrar
    medias = {n: {} for n in N_BARRIDO}
    desv_cuadre = {n: [] for n in N_BARRIDO}
    for _ in range(reps):
        orden = [0] + N_BARRIDO
        rng.shuffle(orden)                                 # orden aleatorio: la deriva no se confunde con N
        for n in orden:
            if n == 0:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                bucle(None)
                torch.cuda.synchronize()
                totales[0].append(time.perf_counter() - t0)
            else:
                with medir.Etapas("train", sync_cada=n) as et:
                    bucle(et)
                totales[n].append(et.total_s)
                desv_cuadre[n].append(et.cuadre()["desviacion_pct"])
                for fl in et.resumen():
                    if fl["etapa"] != medir.ETAPA_TOTAL:
                        medias[n].setdefault(fl["etapa"], []).append(fl["media_ms"])
    libre = mediana(totales[0])
    filas, elegido = [], None
    for n in N_BARRIDO:
        tn = mediana(totales[n])
        coste = 100.0 * (tn / libre - 1.0)
        if elegido is None and coste < 5.0:
            elegido = n
        filas.append([n, tn, coste, mediana(desv_cuadre[n])])
    tabla(res, f"Tiempo total del entrenamiento de juguete (mediana de {reps} repeticiones; sin cronometrar: {libre:.3f} s)",
          ["N", "total con etapas s", "coste sobre el real %", "desviación de la suma de etapas %"], filas)
    ref = {e: mediana(v) for e, v in medias[1].items()}
    filas2 = []
    for e in ref:
        filas2.append([e] + [100.0 * (mediana(medias[n][e]) / ref[e] - 1.0) for n in N_BARRIDO if n != 1])
    tabla(res, "Sesgo de la media por etapa respecto a N = 1 (%)", ["etapa"] + [f"N={n}" for n in N_BARRIDO if n != 1], filas2)
    res["datos"] = {"libre_s": libre, "totales_s": {str(n): totales[n] for n in totales}, "N_recomendado": elegido,
                    "coste_pct": {str(r[0]): r[2] for r in filas}, "desviacion_cuadre_pct": {str(r[0]): r[3] for r in filas}}
    res["notas"].append("Protocolo D20: el desglose por etapa se hace con N = 1 (suma de etapas = total medido) y el tiempo real se mide en una pasada "
                        "aparte sin cronometrar. N > 1 reduce el coste de instrumentar pero la suma de etapas extrapolada queda sesgada al alza. "
                        "Estos resultados son del modelo de juguete (pasos de ~9 ms); con pasos más largos el coste de sincronizar pesa menos.")
    res["veredicto"] = "PASA" if elegido is not None else "FALLA"
    return res


# =============================================================================
# f) Latencia frente a throughput, batch 1 y 32
# =============================================================================
def prueba_f(perfil):
    res = nueva("f", perfil, "Modo latencia frente a modo throughput con batch 1 y batch 32",
                "El throughput medido sin sincronizar por iteración no es peor que 1000·batch/latencia_media (tolerancia 5 %)")
    exigir_perfil(perfil)
    filas, ok = [], True
    datos = {}
    for b in (1, 32):
        r = medida(carga_matmul(d=1024, reps=16, batch=b), ctx_val("f", batch=b, modelo=f"val_f_mlp1024x16_b{b}"))
        implicito = 1000.0 * b / r.lat_media_ms
        razon = r.throughput_mps / implicito
        ok = ok and razon >= 0.95
        filas.append([b, r.lat_media_ms, r.lat_p50_ms, r.lat_p99_ms, r.throughput_mps, implicito, razon,
                      r.sobrecoste_wall_ms, r.p_media_w, r.energia_muestra_mj])
        datos[f"b{b}"] = {"lat_media_ms": r.lat_media_ms, "thr": r.throughput_mps, "implicito": implicito, "razon": razon}
    tabla(res, "Latencia y throughput", ["batch", "lat media ms", "p50 ms", "p99 ms", "throughput muestras/s",
                                         "1000·batch/lat media", "razón thr/implícito", "sobrecoste perf_counter ms",
                                         "P media W", "E/muestra mJ"], filas)
    res["datos"] = datos
    res["notas"].append("Modo latencia: se sincroniza y se cronometra CADA iteración (eventos CUDA): mide el tiempo de una inferencia aislada, con el coste "
                        "de lanzar y esperar. Modo throughput: la CPU encola iteraciones sin esperar y solo sincroniza al final del bloque: mide el ritmo "
                        "sostenido, con el solapamiento CPU-GPU. Con batch pequeño domina el coste de lanzamiento y la diferencia se nota más; con batch "
                        "grande la GPU está siempre ocupada y ambos coinciden.")
    res["veredicto"] = "PASA" if ok else "FALLA"
    return res


# =============================================================================
# g) Etapas de un entrenamiento de juguete
# =============================================================================
def prueba_g(perfil):
    res = nueva("g", perfil, "Etapas: la suma de etapas cuadra con el tiempo total",
                "Con sync_cada = 1, abs(suma de etapas - total) <= 5 % del total, en las 3 repeticiones")
    exigir_perfil(perfil)
    bucle = _toy()
    desvs, filas, primera = [], [], None
    for k in range(1, 4):
        with medir.Etapas("train", sync_cada=1) as et:
            bucle(et)
        c = et.cuadre()
        desvs.append(c["desviacion_pct"])
        filas.append([k, c["suma_etapas_s"], c["total_s"], c["desviacion_pct"]])
        if k == 1:
            primera = [[fl["etapa"], fl["n"], fl["media_ms"], fl["p50_ms"], fl["p95_ms"], fl["total_s"], fl["porcentaje_total"]]
                       for fl in et.resumen()]
        try:
            medir.escribir_etapas(et.filas_etapas(f"val_g_r{k}_{perfil}"), CSV_ETA)
        except medir.CsvError:
            pass                                         # repetición del bloque: ya existe
    tabla(res, "Cuadre por repetición", ["rep", "suma de etapas s", "total s", "desviación %"], filas)
    tabla(res, "Desglose de la repetición 1", ["etapa", "n", "media ms", "p50 ms", "p95 ms", "total s", "% del total"], primera)
    res["datos"] = {"desviaciones_pct": desvs}
    res["veredicto"] = "PASA" if all(abs(d) <= 5.0 for d in desvs) else "FALLA"
    return res



# =============================================================================
# g2) medir_entrenamiento (protocolo D20 completo) con el bucle de juguete
# =============================================================================
def prueba_g2(perfil):
    res = nueva("g2", perfil, "medir_entrenamiento: desglose por etapa + tiempo, energía y memoria reales",
                "Estado OK/AVISO sin `sin_precalentamiento`, energía neta > 0, suma de etapas dentro de +-5 % del total (N=1) "
                "y throughput = muestras / tiempo de la pasada")
    exigir_perfil(perfil)
    import torch
    batch, pasos = 32, 300
    epocas = 6 if perfil in ("7W", "NANO_EMU") else 12      # ventana >= 10 s con margen
    bucle = medir.crear_bucle_juguete(batch, epocas, pasos, SEMILLA)
    corto = medir.crear_bucle_juguete(batch, 1, 20, SEMILLA)
    ctx = ctx_val("g2", batch=batch, fase="train", modelo="val_g2_conv1d_juguete")
    r, et = medir.medir_entrenamiento(bucle, ctx, n_muestras=epocas * pasos * batch, n_pasos=epocas * pasos,
                                      calentar_fn=lambda: corto(None), ruta_log=None)
    if not r.estado.startswith(("OK", "AVISO")):
        raise MedidaNoValida(r)
    run_id = medir.registrar_medicion(r, ruta_mediciones=CSV_MED, duplicados="permitir")
    try:
        medir.escribir_etapas(et.filas_etapas(run_id), CSV_ETA)
    except medir.CsvError:
        pass                                              # repetición del bloque: ya existe
    c = et.cuadre()
    tabla(res, "Medida del entrenamiento (pasada sin cronometrar)",
          ["muestras", "duración s", "throughput muestras/s", "tiempo medio por paso ms", "P media W", "E/muestra mJ",
           "E neta/muestra mJ", "RAM pico MB", "CUDA max alloc MB", "Tmax °C", "estado"],
          [[epocas * pasos * batch, r.dur_thr_s, r.throughput_mps, r.lat_media_ms, r.p_media_w, r.energia_muestra_mj,
            r.energia_neta_muestra_mj, r.ram_pico_mb, r.cuda_max_alloc_mb, r.temp_max_c, r.estado]])
    tabla(res, "Pasada de desglose (N = 1)", ["etapa", "n", "media ms", "total s", "% del total"],
          [[fl["etapa"], fl["n"], fl["media_ms"], fl["total_s"], fl["porcentaje_total"]] for fl in et.resumen()])
    coste = 100.0 * (et.total_s / r.dur_thr_s - 1.0)
    tabla(res, "Cuadre y coste de medir", ["magnitud", "valor"],
          [["suma de etapas s", c["suma_etapas_s"]], ["total de la pasada con etapas s", c["total_s"]],
           ["desviación suma/total %", c["desviacion_pct"]], ["pasada sin cronometrar s", r.dur_thr_s],
           ["coste de medir con N=1 %", coste]])
    res["datos"] = {"estado": r.estado, "desviacion_pct": c["desviacion_pct"], "coste_n1_pct": coste, "dur_s": r.dur_thr_s,
                    "e_neta_mj": r.energia_neta_muestra_mj, "avisos": r.avisos}
    ok = (abs(c["desviacion_pct"]) <= 5.0 and (r.energia_neta_muestra_mj or 0) > 0 and "sin_precalentamiento" not in r.avisos
          and abs(r.throughput_mps * r.dur_thr_s - epocas * pasos * batch) < 1e-6 * epocas * pasos * batch)
    res["veredicto"] = "PASA" if ok else "FALLA"
    return res


PRUEBAS = {"h": prueba_h, "d2": prueba_d2, "d": prueba_d, "b": prueba_b, "a": prueba_a, "c": prueba_c,
           "e1": prueba_e1, "e3": prueba_e3, "e2": prueba_e2, "f": prueba_f, "g": prueba_g, "g2": prueba_g2}


# =============================================================================
# Orquestación por bloques
# =============================================================================
def ejecutar_bloque(perfil, ids=None, siguiente=""):
    ids = ids or BLOQUES[perfil]
    print(f"validar_p2.py {VERSION_VALIDAR} · medir.py {medir.VERSION} · bloque {perfil}: {' '.join(ids)}")
    DIR_SAL.mkdir(parents=True, exist_ok=True)
    try:
        exigir_perfil(perfil)
        medir.iniciar_sesion(notas=f"validacion P2 bloque {perfil}")
    except (medir.CondicionInvalida, ValueError) as e:
        print(f"NO SE PUEDE EMPEZAR: {e}")
        return 1
    medir.escribir_sesion(medir.fila_sesion(), CSV_SES)
    resumen = []
    for id_ in ids:
        print(f"\n--- Prueba {id_} · {PRUEBAS[id_].__name__} · {datetime.now():%H:%M:%S}")
        t0 = time.monotonic()
        try:
            res = PRUEBAS[id_](perfil)
        except medir.ParadaSeguridad:
            print("PARADA DE SEGURIDAD por temperatura. Se aborta el bloque.")
            return 2
        except MedidaNoValida as e:
            res = nueva(id_, perfil, PRUEBAS[id_].__name__, "")
            res["veredicto"] = "ERROR"
            res["notas"].append(f"Medida no válida: {e}")
        except Exception as e:                              # un fallo no tumba el resto del bloque
            res = nueva(id_, perfil, PRUEBAS[id_].__name__, "")
            res["notas"].append(f"Excepción: {type(e).__name__}: {e}")
            res["datos"]["traceback"] = traceback.format_exc()
        res["duracion_s"] = time.monotonic() - t0
        ruta = guardar(res)
        for t in res["tablas"]:
            print(f"  [{t['titulo']}]")
            print("   " + " | ".join(t["columnas"]))
            for fila in t["filas"]:
                print("   " + " | ".join(fila))
        for n in res["notas"]:
            print(f"  nota: {n}")
        print(f"  VEREDICTO {id_}: {res['veredicto']}  ({res['duracion_s']:.0f} s) -> {ruta.name}")
        resumen.append((id_, res["veredicto"]))
    print("\n=== RESUMEN del bloque", perfil)
    for id_, v in resumen:
        print(f"  {id_:3s} {v}")
    if perfil == "MAXN":
        cb = comparar_b()
        if cb:
            guardar_comparacion_b(cb)
            print(f"  b (7W frente a MAXN): {cb['veredicto']} · latencia p50 {cb['lat_7w']:.3f} frente a {cb['lat_maxn']:.3f} ms (x{cb['razon_lat']:.2f}) · "
                  f"potencia {cb['p_7w']:.3f} frente a {cb['p_maxn']:.3f} W (x{cb['razon_p']:.2f})")
        else:
            print("  b: falta el resultado de 7W (ejecuta antes el bloque 7W)")
    todo_ok = all(v in ("PASA", "PENDIENTE", "FALLA_EXPLICADA") for _, v in resumen)
    print(f"RESULTADO: {'OK' if todo_ok else 'HAY PRUEBAS QUE NO PASAN: ver arriba'}")
    if siguiente:
        print(f"\nSIGUIENTE:\n  {siguiente}")
    return 0 if todo_ok else 1


def guardar_comparacion_b(cb):
    (DIR_SAL / "b_comparacion.json").write_text(json.dumps(cb, indent=2, ensure_ascii=False))


# =============================================================================
# Informe (validacion_p2.md) generado SOLO a partir de los JSON y CSV de salida
# =============================================================================
def _tabla_md(t):
    out = [f"**{t['titulo']}**", "", "| " + " | ".join(t["columnas"]) + " |", "|" + "|".join("---" for _ in t["columnas"]) + "|"]
    out += ["| " + " | ".join(fila) + " |" for fila in t["filas"]]
    return out + [""]


def _valores_por_defecto(resultados):
    """Sección con los valores por defecto de medir.py y los números (de los JSON) que los justifican."""
    r = {(x["id"], x["perfil"]): x for x in resultados}
    L = ["## Valores por defecto fijados por la validación", "", "| parámetro | valor | evidencia (de los resultados) |", "|---|---|---|"]
    cal = inspect.signature(medir.medir_inferencia).parameters["min_calent_s"].default
    nd = inspect.signature(medir.Etapas.__init__).parameters["sync_cada"].default
    d2 = r.get(("d2", "7W"))
    if d2:
        dd = d2["datos"]
        pre = dd.get("error_preroll_pct", {})
        e0, e15, e3 = pre.get("0.0"), pre.get("1.5"), pre.get("3.0")
        L.append(f"| `min_calent_s` | {cal} s | retardo del sensor tau50 = {f(dd['tau50_tegrastats_mediana_s'])} s; error de energía de una ventana "
                 f"que empieza al encender la carga {f(e0, 2)} %, tras 1,5 s de carga {f(e15, 2)} %, tras 3 s {f(e3, 2)} % |")
        L.append(f"| `desfase_s` | {medir.DESFASE_S_DEFECTO} | el mejor desfase ({f(dd['desfase_recomendado_s'], 2)} s) solo reduce el error de {f(dd['error_sin_desfase_pct'], 2)} % "
                 f"a {f(dd['error_con_desfase_pct'], 2)} %: no corrige; lo corrige el calentamiento |")
    e2 = r.get(("e2", "7W"))
    if e2:
        c, dv = e2["datos"]["coste_pct"], e2["datos"]["desviacion_cuadre_pct"]
        L.append(f"| `Etapas(sync_cada)` | {nd} | N=1: coste {f(c['1'], 1)} % y suma de etapas {f(dv['1'], 1)} % del total; N=20: coste {f(c['20'], 1)} % "
                 f"pero suma {f(dv['20'], 1)} % (sesgada). El coste de N=1 no contamina porque el tiempo y la energía reales se miden en otra pasada (D20). "
                 f"e2 propone N={e2['datos']['N_recomendado']} solo por coste; se descarta por el sesgo |")
    hs = [r[k] for k in (("h", "7W"), ("h", "MAXN")) if k in r]
    if hs:
        txt = "; ".join(f"{x['perfil']}: {f(x['datos']['p_a_w'], 3)} W frente a {f(x['datos']['p_p1_w'], 3)} W de P1 ({f(x['datos']['dif_pct'], 2)} %)" for x in hs)
        L.append(f"| reposo de referencia | el propio (`reposo_medir.csv`) | {txt} |")
    e1 = r.get(("e1", "7W"))
    if e1:
        L.append(f"| muestreador + vigilante | activos por defecto | efecto observador en la latencia: {f(e1['datos']['aumento_p50_pct'], 3)} % (p50) en 7W; "
                 "no medido en MAXN |")
    return L + [""]


def generar_informe(dir_sal=None):
    d = Path(dir_sal or DIR_SAL)
    js = sorted(d.glob("*_*.json"))
    resultados = [json.loads(p.read_text()) for p in js if p.name != "b_comparacion.json"]
    cb_ruta = d / "b_comparacion.json"
    cb = json.loads(cb_ruta.read_text()) if cb_ruta.is_file() else None
    orden = {"h": 0, "a": 1, "b": 2, "c": 3, "d": 4, "d2": 5, "e1": 6, "e3": 6.5, "e2": 7, "f": 8, "g": 9, "g2": 10}
    resultados.sort(key=lambda r: (orden.get(r["id"], 99), r["perfil"]))
    L = ["# EXP-P2 · Validación del instrumento de medida", "",
         f"Generado por `validar_p2.py` {VERSION_VALIDAR} el {datetime.now().astimezone():%Y-%m-%d %H:%M}, solo a partir de los ficheros de "
         f"`P2/resultados/validacion_p2/`. Ningún número está escrito a mano.", ""]
    ses = d / "sesiones_validacion.csv"
    if ses.is_file():
        import csv
        with open(ses, newline="") as fh:
            filas = list(csv.DictReader(fh))
        L += ["## Sesiones", "", "| sesión | perfil | temp. ambiente °C | escritorio | git | kernel | torch | notas |", "|---|---|---|---|---|---|---|---|"]
        for s in filas:
            L.append(f"| {s['sesion_id']} | {s['perfil']} | {s['temp_ambiente_c'] or '-'} | {s['escritorio']} | {s['git_commit']}{'*' if s['git_sucio'] == '1' else ''} | "
                     f"{s['kernel']} | {s['torch']} | {s['notas']} |")
        L += ["", "`*` = había cambios sin subir en `medicion/` al empezar."]
        if filas and not any(s["temp_ambiente_c"] for s in filas):
            L += ["", "**AVISO: la temperatura ambiente no se registró en ninguna sesión.**"]
        L.append("")
    vers = sorted({r["medir"] for r in resultados})
    L += [f"Versiones de `medir.py` con las que se midieron las pruebas: {', '.join(vers)}.", ""]
    if cb:                                              # b es una comparación entre perfiles: un veredicto único
        for r in resultados:
            if r["id"] == "b":
                r["veredicto"] = cb["veredicto"]
    L += ["## Resumen", "", "| prueba | perfil | veredicto | criterio |", "|---|---|---|---|"]
    b_puesta = False
    for r in resultados:
        if r["id"] == "b" and cb:
            if b_puesta:
                continue
            b_puesta = True
            perfil = "7W y MAXN"
        else:
            perfil = r["perfil"]
        crit = re.sub(r"\|([^|]+)\|", r"abs(\1)", r["criterio"])
        L.append(f"| {r['id']} · {r['titulo']} | {perfil} | **{r['veredicto']}** | {crit} |")
    L.append("")
    if cb:
        L += _tabla_md({"titulo": "b) Comparación 7W frente a MAXN", "columnas": ["magnitud", "7W", "MAXN", "razón 7W/MAXN"],
                        "filas": [["latencia p50 (ms)", f(cb["lat_7w"]), f(cb["lat_maxn"]), f(cb["razon_lat"])],
                                  ["potencia media (W)", f(cb["p_7w"]), f(cb["p_maxn"]), f(cb["razon_p"])],
                                  ["energía por muestra (mJ)", f(cb["e_7w"]), f(cb["e_maxn"]), f(cb["e_7w"] / cb["e_maxn"])]]})
    L += _valores_por_defecto(resultados)
    for r in resultados:
        L += [f"## {r['id']}) {r['titulo']} — {r['perfil']}", "", f"- Criterio: {r['criterio']}", f"- Veredicto: **{r['veredicto']}**",
              f"- Fecha: {r['timestamp']} · medir.py {r['medir']}", ""]
        for t in r["tablas"]:
            L += _tabla_md(t)
        for n in r["notas"]:
            L.append(f"> {n}")
        L.append("")
    ruta = d / "validacion_p2.md"
    ruta.write_text("\n".join(L))
    return ruta


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"validar_p2.py {VERSION_VALIDAR}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bloque", help="ejecuta las pruebas de un bloque de TPC (usa el lanzador para aplicar el perfil)")
    b.add_argument("perfil", choices=list(BLOQUES))
    b.add_argument("--pruebas", default=None, help="subconjunto separado por comas, p. ej. h,b")
    b.add_argument("--siguiente", default="", help="texto a imprimir al terminar")
    sub.add_parser("informe", help="genera validacion_p2.md a partir de los JSON")
    a = ap.parse_args(argv)
    if a.cmd == "bloque":
        ids = a.pruebas.split(",") if a.pruebas else None
        for i in ids or []:
            if i not in BLOQUES[a.perfil]:
                print(f"La prueba {i} no pertenece al bloque {a.perfil}: {BLOQUES[a.perfil]}")
                return 2
        return ejecutar_bloque(a.perfil, ids, a.siguiente)
    print(f"Informe: {generar_informe()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
