#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P1 · Lee el estado EFECTIVO de la Jetson (lo que la placa está haciendo de verdad,
no lo que se le pidió) y lo compara con lo esperado.

Dos modos:
  --perfil <NOMBRE>  compara con perfiles/perfiles.json   -> escribe perfiles/estado_<NOMBRE>.json
  --original         compara con perfiles/estado_original/ -> escribe perfiles/estado_RESTAURADO.json
En ambos casos guarda además una copia con fecha en perfiles/historial_estados/.

Código de salida: 0 = todo coincide, 1 = hay discrepancias, 2 = error de uso.
Necesita sudo sin contraseña en ese momento (lo garantiza el "sudo -v" de los scripts que lo llaman).
Solo LEE el sistema.
"""
import argparse
import datetime
import glob
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

DIR_PERFILES = Path(__file__).resolve().parent          # .../P1/perfiles
GPU = Path("/sys/class/devfreq/17000000.gpu")
EMC_CAP = Path("/sys/kernel/nvpmodel_clk_cap/emc")
EMC_DEBUG = "/sys/kernel/debug/bpmp/debug/clk/emc"      # solo legible con sudo
TPC_MASK = Path("/sys/devices/platform/gpu.0/tpc_pg_mask")
ZONA_TJ_ORIGINAL = "enabled"   # modo de la zona tj-thermal antes de tocar nada (verificado en el diagnóstico 4b)


def zona_tj():
    """Carpeta de la zona térmica tj-thermal (la que controla el ventilador desde el kernel)."""
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if leer(f"{z}/type") == "tj-thermal":
            return Path(z)
    return None


# ---------- utilidades de lectura ----------
def leer(ruta):
    """Lee un fichero de sysfs; devuelve None si no se puede."""
    try:
        return Path(ruta).read_text().strip()
    except Exception:
        return None


def sudo_salida(*cmd):
    """Ejecuta un comando con sudo sin pedir contraseña y devuelve su salida de texto."""
    r = subprocess.run(["sudo", "-n", *cmd], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def a_int(x):
    try:
        return int(x)
    except Exception:
        return None


def expandir_cpus(lista):
    """'0-3,5' -> [0, 1, 2, 3, 5]"""
    res = []
    for trozo in (lista or "").split(","):
        if "-" in trozo:
            a, b = trozo.split("-")
            res += list(range(int(a), int(b) + 1))
        elif trozo.strip():
            res.append(int(trozo))
    return res


def hwmon_por_nombre(nombre):
    """Busca la carpeta hwmon por su nombre (el número hwmonN puede cambiar entre arranques)."""
    for f in glob.glob("/sys/class/hwmon/hwmon*/name"):
        if leer(f) == nombre:
            return Path(f).parent
    return None


def parsear_show(texto):
    """Convierte la salida de 'jetson_clocks --show' en un diccionario plano comparable."""
    d = {}
    for linea in texto.splitlines():
        m = re.match(r"\s*(cpu\d+):\s+(.*)", linea)
        if m:
            for k, v in re.findall(r"(Online|Governor|MinFreq|MaxFreq)=(\S+)", m.group(2)):
                d[f"{m.group(1)}.{k}"] = v
            continue
        for pref in ("GPU", "EMC"):
            if linea.startswith(pref + " "):
                for k, v in re.findall(r"(MinFreq|MaxFreq|FreqOverride)=(\S+)", linea):
                    d[f"{pref}.{k}"] = v
        m = re.match(r"Active GPU TPCs:\s*(\d+)", linea)
        if m:
            d["GPU.TPCs"] = m.group(1)
        m = re.match(r"NV Power Mode:\s*(\S+)", linea)
        if m:
            d["NVPowerMode"] = m.group(1)
    return d


# ---------- lectura del estado efectivo ----------
def leer_estado():
    e = {}
    q = sudo_salida("nvpmodel", "-q")
    m = re.search(r"NV Power Mode:\s*(\S+)\s*\n\s*(\d+)", q)
    e["nvpmodel_nombre"], e["nvpmodel_id"] = (m.group(1), int(m.group(2))) if m else (None, None)

    e["cpus_online"] = leer("/sys/devices/system/cpu/online")
    e["cpu"] = {}
    for c in expandir_cpus(e["cpus_online"]):
        base = f"/sys/devices/system/cpu/cpu{c}/cpufreq/"
        e["cpu"][str(c)] = {k: a_int(leer(base + k)) for k in
                            ("scaling_min_freq", "scaling_max_freq", "scaling_cur_freq")}
        e["cpu"][str(c)]["governor"] = leer(base + "scaling_governor")

    e["gpu"] = {k: a_int(leer(GPU / k)) for k in ("min_freq", "max_freq", "cur_freq")}
    e["gpu"]["governor"] = leer(GPU / "governor")

    e["emc"] = {
        "cap_hz": a_int(leer(EMC_CAP)),
        "rate_hz": a_int(sudo_salida("cat", f"{EMC_DEBUG}/rate")),
        "mrq_rate_locked": sudo_salida("cat", f"{EMC_DEBUG}/mrq_rate_locked"),
    }
    e["tpc_pg_mask"] = a_int(leer(TPC_MASK))

    show = sudo_salida("jetson_clocks", "--show")
    e["jetson_clocks_show"] = parsear_show(show)
    e["tpc_activos"] = a_int(e["jetson_clocks_show"].get("GPU.TPCs"))

    pwm_dir, tach_dir = hwmon_por_nombre("pwmfan"), hwmon_por_nombre("pwm_tach")
    tj = zona_tj()
    e["ventilador"] = {
        "zona_tj_mode": leer(tj / "mode") if tj else None,
        "zona_tj_policy": leer(tj / "policy") if tj else None,
        "nvfancontrol_activo": subprocess.run(["systemctl", "is-active", "nvfancontrol"],
                                              capture_output=True, text=True).stdout.strip(),
        "pwm1": a_int(leer(pwm_dir / "pwm1")) if pwm_dir else None,
        "rpm": a_int(leer(tach_dir / "rpm")) if tach_dir else None,
    }

    e["temperaturas_c"] = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        t = a_int(leer(f"{z}/temp"))
        if t is not None:
            e["temperaturas_c"][leer(f"{z}/type")] = round(t / 1000, 2)
    return e, show


# ---------- comparaciones ----------
def comprobar(lista, campo, esperado, efectivo, ok=None):
    lista.append({"campo": campo, "esperado": esperado, "efectivo": efectivo,
                  "ok": (esperado == efectivo) if ok is None else bool(ok)})


def comparar_perfil(e, p, comun):
    c = []
    tol = comun["tolerancias"]
    comprobar(c, "nvpmodel_id", p["nvpmodel_id"], e["nvpmodel_id"])
    comprobar(c, "cpus_online", p["cpus_online"], e["cpus_online"])
    for n, cpu in e["cpu"].items():
        comprobar(c, f"cpu{n}.scaling_max_freq", p["cpu_khz"], cpu["scaling_max_freq"])
        comprobar(c, f"cpu{n}.scaling_min_freq (jetson_clocks)", p["cpu_khz"], cpu["scaling_min_freq"])
        cur = cpu["scaling_cur_freq"]
        dif = abs(cur - p["cpu_khz"]) / p["cpu_khz"] * 100 if cur else None
        comprobar(c, f"cpu{n}.scaling_cur_freq (±{tol['cpu_cur_pct']} %)", p["cpu_khz"], cur,
                  dif is not None and dif <= tol["cpu_cur_pct"])
    comprobar(c, "gpu.max_freq", p["gpu_hz"], e["gpu"]["max_freq"])
    comprobar(c, "gpu.min_freq (jetson_clocks)", p["gpu_hz"], e["gpu"]["min_freq"])
    comprobar(c, "gpu.cur_freq", p["gpu_hz"], e["gpu"]["cur_freq"])
    comprobar(c, "emc.rate_hz (real, debugfs)", p["emc_hz"], e["emc"]["rate_hz"])
    if "emc_cap_hz" in p["limites_sysfs"]:
        comprobar(c, "emc.cap_hz (límite sysfs)", p["limites_sysfs"]["emc_cap_hz"], e["emc"]["cap_hz"])
    comprobar(c, "tpc_pg_mask", p["tpc_pg_mask"], e["tpc_pg_mask"])
    comprobar(c, "tpc_activos", p["tpc_activos"], e["tpc_activos"])
    comprobar(c, "ventilador.nvfancontrol", "inactive", e["ventilador"]["nvfancontrol_activo"])
    comprobar(c, "ventilador.zona_tj_mode", comun["ventilador"]["zona_tj_mode"], e["ventilador"]["zona_tj_mode"])
    comprobar(c, "ventilador.pwm1", comun["ventilador"]["pwm1"], e["ventilador"]["pwm1"])
    return c


def comparar_original(e, orig, show_orig):
    c = []
    comprobar(c, "nvpmodel_id", orig["nvpmodel"]["id"], e["nvpmodel_id"])
    comprobar(c, "cpus_online", orig["cpus_online"], e["cpus_online"])
    comprobar(c, "emc.cap_hz", orig["emc_cap_hz"], e["emc"]["cap_hz"])
    comprobar(c, "tpc_pg_mask", int(orig["tpc_pg_mask"]), e["tpc_pg_mask"])
    comprobar(c, "ventilador.nvfancontrol", orig["ventilador"]["nvfancontrol_activo"],
              e["ventilador"]["nvfancontrol_activo"])
    comprobar(c, "ventilador.zona_tj_mode", ZONA_TJ_ORIGINAL, e["ventilador"]["zona_tj_mode"])
    # Límites y gobernadores de jetson_clocks --show (las frecuencias actuales no se comparan: varían)
    for k, v in sorted(show_orig.items()):
        comprobar(c, f"jetson_clocks_show.{k}", v, e["jetson_clocks_show"].get(k))
    return c


def main():
    ap = argparse.ArgumentParser(description="Lee el estado efectivo y lo compara con lo esperado.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--perfil", help="nombre del perfil en perfiles.json")
    g.add_argument("--original", action="store_true", help="comparar con el estado original guardado")
    ap.add_argument("--perfiles", default=str(DIR_PERFILES / "perfiles.json"))
    ap.add_argument("--extra", action="append", default=[], metavar="CLAVE=VALOR",
                    help="dato adicional que se guarda en el JSON (repetible)")
    a = ap.parse_args()

    efectivo, show_txt = leer_estado()
    ahora = datetime.datetime.now().astimezone()

    if a.perfil:
        d = json.load(open(a.perfiles))
        if a.perfil not in d["perfiles"]:
            print(f"ERROR: perfil '{a.perfil}' no existe. Opciones: {', '.join(d['perfiles'])}")
            return 2
        esperado = d["perfiles"][a.perfil]
        comps = comparar_perfil(efectivo, esperado, d["comun"])
        nombre = a.perfil
    else:
        dir_o = DIR_PERFILES / "estado_original"
        esperado = json.load(open(dir_o / "estado_original.json"))
        show_orig = parsear_show((dir_o / "jetson_clocks_show.txt").read_text())
        comps = comparar_original(efectivo, esperado, show_orig)
        nombre = "RESTAURADO"

    valido = all(x["ok"] for x in comps)
    salida = {
        "experimento": "EXP-P1",
        "perfil": nombre,
        "fecha": ahora.isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "valido": valido,
        "comprobaciones": comps,
        "efectivo": efectivo,
        "esperado": esperado,
        "extra": dict(x.split("=", 1) for x in a.extra),
        "jetson_clocks_show_texto": show_txt,
    }
    hist = DIR_PERFILES / "historial_estados"
    hist.mkdir(exist_ok=True)
    for ruta in (DIR_PERFILES / f"estado_{nombre}.json",
                 hist / f"estado_{nombre}_{ahora:%Y%m%d_%H%M%S}.json"):
        ruta.write_text(json.dumps(salida, indent=2, ensure_ascii=False))

    # Resumen legible
    print(f"\n=== Verificación: {nombre}  ({salida['fecha']}) ===")
    for x in comps:
        marca = "OK " if x["ok"] else "MAL"
        print(f"  [{marca}] {x['campo']:45s} esperado={x['esperado']}  efectivo={x['efectivo']}")
    print(f"  Ventilador: pwm1={efectivo['ventilador']['pwm1']}  rpm={efectivo['ventilador']['rpm']}")
    print(f"  Temperaturas (°C): {efectivo['temperaturas_c']}")
    if salida["extra"]:
        print(f"  Extra: {salida['extra']}")
    malos = [x["campo"] for x in comps if not x["ok"]]
    print(f"\nRESULTADO: {'VÁLIDO' if valido else 'NO VÁLIDO -> ' + ', '.join(malos)}")
    print(f"Guardado en {DIR_PERFILES / f'estado_{nombre}.json'}")
    return 0 if valido else 1


if __name__ == "__main__":
    sys.exit(main())
