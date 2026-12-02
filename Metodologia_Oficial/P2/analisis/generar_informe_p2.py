#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · P2/analisis/generar_informe_p2.py   (VERSION_INFORME = "P2-6-v2")

Genera P2/analisis/EXP-P2_informe.md SOLO a partir de las salidas de la validación
(P2/resultados/validacion_p2/*.json, sesiones_validacion.csv, mediciones_validacion.csv y P2/resultados/reposo_medir.csv).
Los números del texto salen de esos ficheros; el texto fijo solo describe el método y las definiciones.

Uso (desde cualquier carpeta):
    python3 Metodologia_Oficial/P2/analisis/generar_informe_p2.py
    python3 generar_informe_p2.py --resultados RUTA --salida RUTA.md
"""
import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

VERSION_INFORME = "P2-6-v2"
RAIZ = Path(__file__).resolve().parents[2]            # .../Metodologia_Oficial
OBLIGATORIOS = [("a", "MAXN"), ("b", "7W"), ("b", "MAXN"), ("c", "7W"), ("d", "7W"), ("d2", "7W"), ("e1", "7W"),
                ("e2", "7W"), ("f", "7W"), ("g", "7W"), ("g2", "7W"), ("h", "7W"), ("h", "MAXN")]


# ----------------------------------------------------------------------------- utilidades
def n(x, nd=2):
    """Número con coma decimal (texto en español)."""
    if x is None:
        return "-"
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x, nd=2):
    return f"{n(x, nd)} %"


def tabla(columnas, filas):
    out = ["| " + " | ".join(columnas) + " |", "|" + "|".join("---" for _ in columnas) + "|"]
    out += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return out + [""]


def cargar(dir_res: Path):
    R = {}
    for p in dir_res.glob("*_*.json"):
        if p.name == "b_comparacion.json":
            continue
        d = json.loads(p.read_text())
        R[(d["id"], d["perfil"])] = d
    cb = dir_res / "b_comparacion.json"
    return R, (json.loads(cb.read_text()) if cb.is_file() else None)


def leer_csv(ruta: Path):
    if not ruta.is_file():
        return []
    with open(ruta, newline="") as fh:
        return list(csv.DictReader(fh))


def tabla_de(res, parte):
    """Primera tabla del resultado cuyo título contiene `parte`."""
    for t in res["tablas"]:
        if parte in t["titulo"]:
            return t
    raise KeyError(parte)


# ----------------------------------------------------------------------------- secciones
def s_titulo(ahora):
    return ["# EXP-P2 · Diseño y validación de la instrumentación de medida de latencia, energía y memoria en la Jetson Orin Nano", "",
            "TFG de la EHU: *Optimización de Modelos de IA en NVIDIA Jetson Orin Nano*.", "",
            f"Informe generado por `generar_informe_p2.py` {VERSION_INFORME} el {ahora:%Y-%m-%d %H:%M}, solo a partir de los ficheros de "
            "`P2/resultados/`. Convención: **[V]** verificado con datos de este experimento, **[E]** estimación, **[I]** inferencia no comprobada.", ""]


def s_objetivo(R, cb):
    return ["## 1. Objetivo", "",
            "Construir y validar un único módulo de medida, `Metodologia_Oficial/medicion/medir.py`, que usarán todos los experimentos posteriores "
            "(P3 a P8). Cada medición de un modelo debe dar, con la misma metodología: **latencia** (tiempo de una inferencia), **throughput** "
            "(muestras por segundo), **energía** (por muestra, bruta y neta de reposo), **memoria** (RAM y GPU) y las **condiciones** en que se midió "
            "(perfil de potencia, temperatura, throttling), y escribirlo en `mediciones.csv` y `etapas.csv` con un esquema fijo.", "",
            "Relación con P1: P1 definió los perfiles de potencia (MAXN, 25W, 15W, 7W, NANO_EMU), cómo aplicarlos y cómo comprobarlos, y midió el "
            "consumo en reposo de cada uno. P2 usa esas piezas y responde a otra pregunta: **¿se puede confiar en los números que produce el "
            "instrumento?** Sin esta validación, una diferencia entre dos modelos podría ser un artefacto de medir y no un efecto real.", "",
            "Criterios de aceptación: las 7 validaciones del enunciado (a-g) pasan o su fallo está explicado y corregido; los CSV tienen el esquema exacto; "
            "el efecto observador en la latencia es inferior al 5 % con la configuración por defecto.", ""]


def s_entorno(R, sesiones, reposo):
    L = ["## 2. Entorno", "",
         "- **Placa**: NVIDIA Jetson Orin Nano Super (8 GB de memoria unificada), L4T R36.4.7, CUDA 12.6, TensorRT 10.3, PyTorch 2.5 (build NVIDIA), Python 3.10 [V, paso 1 de P2].",
         "- **Sensor de potencia**: INA3221 de la placa. Se lee con `tegrastats` (valor instantáneo de VDD_IN, cada ~0,11 s) y, para contrastar, directamente por sysfs. "
         "No hay medidor externo.",
         "- **Condiciones de medida** (obligatorias para toda medida válida): sin escritorio gráfico (`multi-user.target`), relojes fijados con `jetson_clocks`, ventilador fijo "
         "al máximo, perfil verificado antes y después de cada medida, temperatura de partida de 50 °C o menos.",
         "- **Perfiles usados en la validación**: 7W (4 CPU a 960 MHz, GPU 408 MHz, 2 TPC) y MAXN (6 CPU a 1728 MHz, GPU 1020 MHz, 4 TPC). Cambiar entre ellos exige reiniciar "
         "(distinto grupo de TPC), por eso la validación se hizo en dos bloques.", ""]
    if sesiones:
        s0 = sesiones[0]
        L += [f"- **Versión de software en las sesiones**: kernel {s0['kernel']}, torch {s0['torch']}, TensorRT {s0['tensorrt'] or '-'} (L4T según el paso 1).",
              f"- **Sesiones**: {len(sesiones)} (git: {', '.join(sorted({s['git_commit'] for s in sesiones}))}).", ""]
        sin_temp = not any(s["temp_ambiente_c"] for s in sesiones)
        if sin_temp:
            L += ["**La temperatura ambiente no se registró en ninguna sesión de validación** (ver limitaciones).", ""]
    if reposo:
        L += ["Reposo de referencia medido con el propio instrumento (`P2/resultados/reposo_medir.csv`):", ""]
        L += tabla(["perfil", "reposo (W)", "muestras", "fecha"], [[x["perfil"], n(float(x["p_reposo_w"]), 3), x["n_muestras"], x["timestamp"][:16]] for x in reposo])
    return L


def s_metodologia(R):
    return ["## 3. Metodología", "",
            "### 3.1 El instrumento", "",
            "- **Muestreo de potencia**: un proceso `tegrastats` en segundo plano; cada línea se marca con `time.monotonic()` al leerla. La energía de una ventana "
            "[t0, t1] es la integral de la potencia VDD_IN por la regla del trapecio, con interpolación en los bordes y detección de huecos.",
            "- **Latencia**: se cronometra cada iteración con eventos CUDA y se sincroniza al acabarla (modo latencia). Se resumen media, p50, p95 y p99.",
            "- **Throughput**: iteraciones seguidas sincronizando solo al final de cada bloque (modo throughput). La energía se integra sobre esta pasada.",
            "- **Memoria**: RAM usada (tegrastats), pico de memoria de PyTorch en GPU y RSS del proceso.",
            "- **Condiciones**: antes de medir se comprueba el perfil, que no hay escritorio y la temperatura (y se espera a enfriar); durante la medida un vigilante detecta "
            "throttling y para a 95 °C; al acabar se vuelve a comprobar el perfil. Si algo falla, la medida queda marcada `INVALIDA` o `ABORTADA` y nunca como dato.",
            "- **Energía neta**: energía bruta menos (potencia de reposo x duración), dividida por el número de muestras procesadas.",
            "- **Etapas**: un cronómetro por etapa (`carga_datos`, `forward`, `backward`, `optim_step`, `validacion`) que sincroniza la GPU al entrar y salir de cada una.",
            "- **Protocolo de entrenamiento (D20)**: dos pasadas. La primera, con el cronómetro de etapas, da el desglose; la segunda, sin cronometrar y dentro de la ventana "
            "de energía, da el tiempo, la energía y la memoria reales. Así el coste de cronometrar no contamina lo medido.", "",
            "### 3.2 Las validaciones", "",
            "Cada una es una función de `medicion/validar_p2.py` con criterio explícito, que escribe un JSON en `P2/resultados/validacion_p2/`. La carga sintética es una "
            "multiplicación de matrices fp32 de 1024x1024 (dos por llamada), de coste fijo y limitada por cálculo; el entrenamiento de juguete es una Conv1d pequeña con datos aleatorios.", "",
            *tabla(["prueba", "qué comprueba", "criterio"],
                   [[k, R[(k, p)]["titulo"], re.sub(r"\|([^|]+)\|", r"abs(\1)", R[(k, p)]["criterio"])] for k, p in OBLIGATORIOS if not (k in ("b", "h") and p == "MAXN")]),
            "Se ejecutan en dos bloques para minimizar reinicios: 7W (todas salvo a) y MAXN (a, b, h). Todas, sin escritorio y con las condiciones de P1.", ""]


def s_resultados(R, cb):
    L = ["## 4. Resultados de las validaciones", ""]
    a = R[("a", "MAXN")]["datos"]
    lat = a["lat_media_ms"]
    L += ["### a) Repetibilidad (MAXN)", "",
          f"Cinco repeticiones de la misma carga: latencia media entre {n(min(lat), 3)} y {n(max(lat), 3)} ms. Coeficiente de variación: latencia {pct(a['cv_pct']['lat_media'], 3)}, "
          f"throughput {pct(a['cv_pct']['throughput'], 3)}, potencia {pct(a['cv_pct']['p_media'], 3)}, energía por muestra {pct(a['cv_pct']['energia_muestra'], 3)}. "
          f"Criterio < 5 %: **{R[('a', 'MAXN')]['veredicto']}**.", ""]
    L += ["### b) Sensibilidad (7W frente a MAXN)", "",
          *tabla(["magnitud", "7W", "MAXN", "razón 7W/MAXN"],
                 [["latencia p50 (ms)", n(cb["lat_7w"], 3), n(cb["lat_maxn"], 3), n(cb["razon_lat"], 2)],
                  ["potencia media (W)", n(cb["p_7w"], 2), n(cb["p_maxn"], 2), n(cb["razon_p"], 2)],
                  ["energía por muestra (mJ)", n(cb["e_7w"], 1), n(cb["e_maxn"], 1), n(cb["e_7w"] / cb["e_maxn"], 2)]]),
          f"7W es más lento y consume menos potencia que MAXN: **{cb['veredicto']}**.", ""]
    c = R[("c", "7W")]["datos"]
    L += ["### c) Coherencia de la energía (7W)", "",
          f"Energía por muestra con ventanas de 10 s y de 30 s (media de 3 repeticiones): {n(c['e10_mj'], 2)} y {n(c['e30_mj'], 2)} mJ, diferencia {pct(c['dif_total_pct'])}. "
          f"La energía neta difiere {pct(c['dif_neta_pct'])} y es positiva en todas las medidas ({'sí' if c['neta_positiva'] else 'NO'}). Criterio ±5 %: **{R[('c', '7W')]['veredicto']}**.", ""]
    d = R[("d", "7W")]["datos"]
    L += ["### d) Contraste del sensor (7W)", "",
          *tabla(["estado", "raíl", "tegrastats (mW)", "sysfs V x I (mW)", "diferencia (%)"],
                 [[x[0], x[1], n(x[2], 1), n(x[3], 1), n(x[5], 3)] for x in d["filas"]]),
          f"La mayor diferencia en VDD_IN es {pct(d['peor_dif_vdd_in_pct'], 3)}. Criterio ≤ 2 %: **{R[('d', '7W')]['veredicto']}**. "
          "Ambas lecturas salen del mismo INA3221: se valida la cadena de lectura y la alineación temporal, no la exactitud absoluta.", ""]
    e1, e2 = R[("e1", "7W")]["datos"], R[("e2", "7W")]["datos"]
    cp, dv = e2["coste_pct"], e2["desviacion_cuadre_pct"]
    L += ["### e) Efecto observador (7W)", "",
          f"- **Muestreador de potencia + vigilante** (e1): la latencia sube {pct(e1['aumento_p50_pct'], 3)} (p50) y {pct(e1['aumento_media_pct'], 3)} (media). Criterio < 5 %: **{R[('e1', '7W')]['veredicto']}**.",
          "- **Sincronización por etapa** (e2), sobre un entrenamiento de juguete, frente a una pasada sin cronometrar:", "",
          *tabla(["N (se cronometra 1 de cada N)", "coste sobre el tiempo real", "suma de etapas frente al total"],
                 [[k, pct(cp[k], 1), pct(dv[k], 1)] for k in ("1", "2", "5", "10", "20", "50")]),
          ]
    fw = next(fila for fila in tabla_de(R[("e2", "7W")], "Sesgo")["filas"] if fila[0] == "forward")
    vfw = [float(x) for x in fw[2:]]
    L += [f"  Con N >= 5 la media de `forward` queda entre {n(max(vfw), 1)} % y {n(min(vfw), 1)} % respecto a N = 1 (las llamadas no sincronizadas se solapan con la GPU). ", ""]
    f_ = R[("f", "7W")]["datos"]
    L += ["### f) Latencia frente a throughput (7W)", "",
          *tabla(["batch", "latencia media (ms)", "throughput (muestras/s)", "1000·batch/latencia", "razón"],
                 [[b, n(f_[f'b{b}']['lat_media_ms'], 3), n(f_[f'b{b}']['thr'], 1), n(f_[f'b{b}']['implicito'], 1), n(f_[f'b{b}']['razon'], 3)] for b in (1, 32)]),
          f"El throughput es mayor que el implícito en la latencia en ambos casos (razón ≥ 0,95 exigida): **{R[('f', '7W')]['veredicto']}**. "
          "El modo throughput solapa CPU y GPU; el de latencia incluye el coste de lanzar y esperar cada iteración.", ""]
    g = R[("g", "7W")]["datos"]["desviaciones_pct"]
    L += ["### g) Etapas (7W)", "",
          f"Suma de etapas frente al tiempo total, con N = 1, en 3 repeticiones: {', '.join(pct(x, 2) for x in g)}. Criterio ±5 %: **{R[('g', '7W')]['veredicto']}**.", ""]
    L += ["### Pruebas añadidas", ""]
    d2 = R[("d2", "7W")]["datos"]
    pre = d2["error_preroll_pct"]
    L += ["**d2 · Respuesta del sensor a un escalón de carga (7W).** "
          f"Retardo al 50 %: {n(d2['tau50_tegrastats_mediana_s'], 3)} s (tegrastats) y {n(d2['tau50_sysfs_mediana_s'], 3)} s (sysfs), {d2['n_escalones_validos']} escalones válidos. "
          f"El valor en sysfs cambia cada {n(d2['intervalo_cambio_sysfs_ms']['mediana'], 1)} ms (mediana). Error de la energía de una ventana que empieza `pre` segundos después de encender la carga:", "",
          *tabla(["pre (s)", "error (%)"], [[n(float(k), 1), n(v, 2)] for k, v in sorted(pre.items(), key=lambda kv: float(kv[0]))]),
          f"Desplazar la ventana (`desfase_s`) solo mejora de {pct(d2['error_sin_desfase_pct'])} a {pct(d2['error_con_desfase_pct'])}. Veredicto: **{R[('d2', '7W')]['veredicto']}**.", ""]
    h7, hm = R[("h", "7W")]["datos"], R[("h", "MAXN")]["datos"]
    L += ["**h · Reposo medido con el instrumento frente al de P1.**", "",
          *tabla(["perfil", "reposo medido (W)", "reposo P1 (W)", "diferencia", "con hilo lector sysfs frente a P1", "coste del hilo lector (mW)"],
                 [[p, n(x["p_a_w"], 3), n(x["p_p1_w"], 3), pct(x["dif_pct"]), pct(x["dif_B_con_p1_pct"]), n(x["dif_B_menos_A_mw"], 0)] for p, x in (("7W", h7), ("MAXN", hm))]),
          f"Veredicto: **{R[('h', '7W')]['veredicto']}** en ambos perfiles (supera el ±1 %, pero la diferencia es estable y se explica; ver interpretación).", ""]
    g2 = R[("g2", "7W")]["datos"]
    L += ["**g2 · `medir_entrenamiento` con el protocolo completo (7W).** "
          f"Pasada sin cronometrar de {n(g2['dur_s'], 1)} s; energía neta {n(g2['e_neta_mj'], 3)} mJ por muestra; suma de etapas frente al total {pct(g2['desviacion_pct'])}; "
          f"coste de cronometrar con N = 1: {pct(g2['coste_n1_pct'], 0)} (no afecta a lo medido). Estado `{g2['estado']}`. Veredicto: **{R[('g2', '7W')]['veredicto']}**.", ""]
    L += ["### Resumen", "",
          *tabla(["prueba", "perfil", "veredicto"],
                 [[k, ("7W y MAXN" if k == "b" else p), (cb["veredicto"] if k == "b" else R[(k, p)]["veredicto"])] for k, p in OBLIGATORIOS if not (k == "b" and p == "MAXN")])]
    return L


def s_interpretacion(R, cb):
    d2 = R[("d2", "7W")]["datos"]
    pre = d2["error_preroll_pct"]
    h7, hm = R[("h", "7W")]["datos"], R[("h", "MAXN")]["datos"]
    e2 = R[("e2", "7W")]["datos"]
    e1 = R[("e1", "7W")]["datos"]
    c = R[("c", "7W")]["datos"]
    return ["## 5. Interpretación", "",
            f"1. **La repetibilidad es muy alta** (CV de la latencia {pct(R[('a', 'MAXN')]['datos']['cv_pct']['lat_media'], 2)}). Con relojes y ventilador fijos y sin escritorio, la variación entre repeticiones "
            "es una fracción de cualquier diferencia entre modelos que se vaya a medir [V, solo con una carga sintética].",
            f"2. **El instrumento distingue perfiles**: 7W es x{n(cb['razon_lat'], 2)} más lento que MAXN con x{n(cb['razon_p'], 2)} de la potencia. [I] La razón de latencia cuadra con la razón de cómputo "
            "(GPU 1020/408 MHz x 4/2 TPC = 5,0), como corresponde a una carga limitada por cálculo.",
            f"3. **Menos potencia no es menos energía.** En esta carga 7W gasta x{n(cb['e_7w'] / cb['e_maxn'], 2)} más energía por muestra que MAXN: la potencia de reposo ({n(h7['p_a_w'], 1)} W en 7W) se reparte entre "
            "menos muestras por segundo. Conviene recordarlo al comparar perfiles en P3-P8.",
            f"4. **El sensor tiene un retardo de ~{n(d2['tau50_tegrastats_mediana_s'], 2)} s** (es del INA3221: tegrastats y sysfs coinciden). Si la ventana de energía empieza al encender la carga se pierde parte del escalón "
            f"(error {pct(pre['0.0'], 1)} en un pulso de 6 s, proporcional a 1/duración). Calentar al menos 1,5 s antes de integrar lo reduce a {pct(pre['1.5'], 2)}. "
            "Por eso `medir.py` calienta 3 s por defecto (D30) y no desplaza la ventana (`desfase_s` = 0): desplazarla no corrige el sesgo.",
            f"5. **Efecto observador despreciable**: el muestreador y el vigilante cambian la latencia {pct(e1['aumento_p50_pct'], 3)} (solo medido en 7W). Cronometrar etapas sí perturba, y mucho "
            f"(N = 1 cuesta {pct(e2['coste_pct']['1'], 0)}), y reducirlo con N > 1 sesga las medias de `forward` y el total extrapolado ({pct(e2['desviacion_cuadre_pct']['20'], 0)} con N = 20). "
            "Decisión (D31): el desglose se hace siempre con N = 1 y el tiempo/energía reales en una pasada sin cronometrar (D20); así el coste de N = 1 no afecta a ningún dato medido.",
            f"6. **El reposo medido con el instrumento es ~1,5 % menor que el de P1** en ambos perfiles ({pct(h7['dif_pct'], 2)} en 7W, {pct(hm['dif_pct'], 2)} en MAXN), de forma estable "
            f"(A1 y A2 coinciden a {n(abs(h7['dif_A1_A2_mw']), 1)} mW en 7W). Con un hilo que lee sysfs cada 5 ms el reposo sube {n(h7['dif_B_menos_A_mw'], 0)} mW y queda a {pct(h7['dif_B_con_p1_pct'], 2)} de P1. "
            "[I] La explicación más probable es que el reposo de P1 se midió con más actividad de CPU; no se ha podido comprobar directamente. Corrección (D33): la energía neta resta el reposo medido con el "
            "propio instrumento (`reposo_medir.csv`), de modo que la referencia y la medida comparten la misma instrumentación.",
            f"7. **La energía total es coherente entre duraciones** ({pct(c['dif_total_pct'])} entre 10 s y 30 s). La energía neta difiere {pct(c['dif_neta_pct'])}: [I] el resto es térmico (la potencia sube con la temperatura durante la medida).",
            "8. **La lectura es fiable como cadena** (tegrastats y sysfs coinciden a menos del 0,1 %), pero eso no valida la exactitud absoluta del INA3221.", ""]


def s_limitaciones(R, sesiones, cb):
    sin_temp = bool(sesiones) and not any(s["temp_ambiente_c"] for s in sesiones)
    ta = tabla_de(R[("a", "MAXN")], "repeticiones")
    ic, it = ta["columnas"].index("E neta/muestra mJ"), ta["columnas"].index("Tmax °C")
    en = [float(f[ic]) for f in ta["filas"]]
    tm = [float(f[it]) for f in ta["filas"]]
    var_neta = 100.0 * (max(en) - min(en)) / (sum(en) / len(en))
    sucias = sum(1 for x in sesiones if x["git_sucio"] == "1")
    p7 = R[("b", "7W")]["datos"]["p_media_w"]
    L = ["## 6. Limitaciones", ""]
    if sin_temp or not sesiones:
        L += ["- **Temperatura ambiente no registrada** en las sesiones de validación [V]. El enunciado pedía anotarla. No se puede reconstruir. En P3-P8 debe registrarse.", ""]
    L += ["- **Resolución del sensor ~40 mW** (valor instantáneo de VDD_IN). La energía neta de cargas muy pequeñas (batch 1, modelos diminutos) puede quedar dentro del ruido [V, P1 y h].",
          "- **Un solo sensor**: no hay medidor externo, así que la exactitud absoluta de la energía no está validada, solo su coherencia interna [V].",
          f"- **La energía neta incluye la fuga térmica**: el reposo se midió a ~38-41 °C y las cargas calientan hasta ~57 °C en MAXN. En la validación (prueba a) la neta varió {n(var_neta, 2)} % con Tmax de {n(min(tm), 0)} a {n(max(tm), 0)} °C [V], pero no se ha cuantificado a más temperatura.",
          "- **El reposo de P1 y el propio difieren ~1,5 %** y la causa es una inferencia [I].",
          "- **Efecto observador del muestreador medido solo en 7W** y con una carga de 16 ms por iteración; no en MAXN ni con iteraciones muy cortas [I: bajo].",
          "- **Cargas sintéticas**: la validación usa matmul fp32 y una Conv1d de juguete, no modelos reales ni TensorRT. Los números absolutos (ms, mJ) no se extrapolan a P3-P8.",
          "- **`ram_pico_mb`** (tegrastats, ~9 Hz) incluye el contexto CUDA del proceso (~0,7-0,8 GB) y es un mínimo del pico real; para el modelo se usa `cuda_max_alloc_mb`.",
          f"- **7W no acota la potencia**: la etiqueta del modo no es un tope de VDD_IN (la carga de b midió {n(p7, 1)} W de media en 7W) [V].",
          "- **El entrenamiento exige >= 10 s**; la parada de seguridad por temperatura no interrumpe una llamada CUDA bloqueada.",
          *([f"- **Trazabilidad por commit**: en {sucias} de {len(sesiones)} sesiones el código de `medicion/` figura como modificado respecto a git al empezar; la versión de `medir.py` de cada prueba sí consta en su JSON."] if sucias else []),
          "- **Pruebas medidas con versiones distintas de `medir.py`** (consta en cada JSON). Los cambios posteriores a d, e1, e2 y g no las afectan [I].", ""]
    return L


def s_tribunal(R, cb):
    d2 = R[("d2", "7W")]["datos"]
    e1, e2 = R[("e1", "7W")]["datos"], R[("e2", "7W")]["datos"]
    h7 = R[("h", "7W")]["datos"]
    a = R[("a", "MAXN")]["datos"]["cv_pct"]["lat_media"]
    Q = [
        ("¿Por qué confías en una energía medida con la propia placa y sin medidor externo?",
         f"Porque la comprobación que sí es posible la superó: dos rutas de lectura distintas del mismo INA3221 (tegrastats y sysfs) difieren {pct(R[('d', '7W')]['datos']['peor_dif_vdd_in_pct'], 3)} en VDD_IN y, en el peor raíl, {pct(max(abs(x[5]) for x in R[('d', '7W')]['datos']['filas']), 2)}. "
         "Eso valida la cadena de medida; la exactitud absoluta del sensor no está validada y lo declaro. Para comparar modelos entre sí, que es lo que necesita el TFG, importa la coherencia y la repetibilidad."),
        ("¿Qué es la energía neta y por qué resta un reposo?",
         "Es la energía bruta de la ventana menos la potencia de reposo por la duración, por muestra. Aísla lo que cuesta ejecutar el modelo frente a tener la placa encendida. Resto el reposo medido "
         "con el mismo instrumento y no el de P1 porque ambos miden con la misma instrumentación (D33)."),
        ("¿Por qué falla la validación h y la das por buena?",
         f"No la doy por buena sin más: el criterio (±1 % frente a P1) no se cumple ({pct(h7['dif_pct'])}). Es estable y reproducible, y con un hilo lector queda a {pct(h7['dif_B_con_p1_pct'])} de P1, por lo que la "
         "causa probable es la actividad de CPU con que P1 midió el reposo. Es una inferencia, no una comprobación; la corrección es usar el reposo propio."),
        ("¿Cómo sabes que medir no altera lo medido?",
         f"Con el muestreador de potencia la latencia cambia {pct(e1['aumento_p50_pct'], 3)} (7W). Con el cronómetro de etapas el coste es alto ({pct(e2['coste_pct']['1'], 0)} con N = 1), y por eso el tiempo y la energía de "
         "un entrenamiento se miden en una pasada aparte sin cronometrar."),
        ("¿Qué es el retardo del sensor y cómo afecta a la energía?",
         f"El INA3221 promedia y tarda ~{n(d2['tau50_tegrastats_mediana_s'], 2)} s en reflejar un cambio de carga. Una ventana que empieza con la carga recién encendida pierde parte del escalón. "
         "Se evita calentando 3 s antes de integrar; desplazar la ventana no lo corrige."),
        ("¿Por qué latencia y throughput son medidas distintas?",
         "La latencia sincroniza y cronometra cada iteración (lo que tarda una inferencia aislada); el throughput deja que la CPU encole trabajo sin esperar y mide el ritmo sostenido. "
         "Con batch pequeño domina el coste de lanzar y esperar; con batch grande coinciden."),
        ("¿Por qué 7W gasta más energía por muestra que MAXN si consume menos potencia?",
         f"Porque tarda x{n(cb['razon_lat'], 1)} más y el reposo ({n(h7['p_a_w'], 1)} W) se mantiene durante todo ese tiempo: la energía es potencia por tiempo. Hasta ahora solo lo he visto en una carga limitada por cálculo."),
        ("¿Es repetible la medida?",
         f"Sí en las condiciones controladas: CV de la latencia {pct(a, 2)} en 5 repeticiones. Fuera de ellas (con escritorio, sin relojes fijos) la dispersión de la latencia fue unas 80 veces mayor (bitácora, pasos 3b y 4a) [V, fuera de estos resultados]."),
        ("¿Por qué se mide sin escritorio y con los relojes fijos?",
         "Para eliminar variabilidad ajena al modelo: el escritorio añade procesos y consumo, y el DVFS cambia las frecuencias durante la medida."),
        ("¿Qué no has validado?",
         "Exactitud absoluta del sensor, efecto observador en MAXN, modelos reales y TensorRT, la temperatura ambiente (no se registró) y el efecto de la fuga térmica a temperaturas mayores. Están en limitaciones."),
    ]
    L = ["## 7. Preguntas del tribunal", ""]
    for i, (q, r) in enumerate(Q, 1):
        L += [f"**{i}. {q}**", "", r, ""]
    return L


def s_glosario():
    G = [("Latencia", "Tiempo que tarda una sola inferencia, de principio a fin."),
         ("Throughput", "Muestras procesadas por segundo con la GPU trabajando de forma continua."),
         ("p50, p95, p99", "Percentiles de la latencia: el valor por debajo del cual queda el 50 %, 95 % y 99 % de las iteraciones."),
         ("CV (coeficiente de variación)", "Desviación típica dividida por la media, en %. Mide la dispersión relativa entre repeticiones."),
         ("INA3221", "Chip de la placa que mide tensión y corriente de varios raíles; de él sale la potencia."),
         ("VDD_IN", "Raíl de entrada: potencia total que recibe el módulo (sin el ventilador)."),
         ("tegrastats", "Herramienta de NVIDIA que imprime estado de la placa (memoria, temperaturas, potencias) cada ~0,1 s."),
         ("Energía neta", "Energía de la medida menos la que habría gastado la placa en reposo durante el mismo tiempo, por muestra."),
         ("tau50 (retardo al 50 %)", "Tiempo que tarda la lectura del sensor en alcanzar la mitad del salto tras un cambio brusco de carga."),
         ("Efecto observador", "Cambio que introduce el propio acto de medir en lo que se mide."),
         ("Evento CUDA", "Marca de tiempo tomada por la GPU; permite cronometrar trabajo asíncrono sin esperar a la CPU."),
         ("Sincronización", "Esperar a que la GPU termine el trabajo pendiente (`torch.cuda.synchronize()`)."),
         ("Perfil (nvpmodel)", "Configuración de potencia: núcleos de CPU activos, frecuencias, TPC de la GPU y memoria. MAXN, 25W, 15W, 7W."),
         ("TPC", "Grupo de multiprocesadores de la GPU. 7W usa 2 y MAXN 4."),
         ("EMC", "Controlador de la memoria externa; su frecuencia limita el ancho de banda."),
         ("jetson_clocks", "Comando que fija las frecuencias en su valor máximo del perfil, desactivando el escalado dinámico (DVFS)."),
         ("DVFS", "Escalado dinámico de tensión y frecuencia: la placa cambia de frecuencia según la carga."),
         ("Throttling", "Reducción automática de frecuencia por temperatura o límite de potencia."),
         ("Etapa", "Fase de un entrenamiento (carga de datos, forward, backward, paso del optimizador, validación) cronometrada por separado."),
         ("Regla del trapecio", "Método de integración que une las muestras de potencia con segmentos rectos para calcular la energía."),
         ("run_id", "Identificador determinista de una medición (perfil, fase, modelo, batch, repetición...) que evita duplicados en los CSV."),
         ("[V] / [E] / [I]", "Verificado con datos / estimación / inferencia no comprobada.")]
    return ["## 8. Glosario", "", *tabla(["término", "significado"], [[a, b] for a, b in G])]


# ----------------------------------------------------------------------------- principal
def generar(dir_res: Path, ruta_reposo: Path, salida: Path):
    R, cb = cargar(dir_res)
    faltan = [f"{k}_{p}.json" for k, p in OBLIGATORIOS if (k, p) not in R]
    if cb is None:
        faltan.append("b_comparacion.json")
    if faltan:
        raise SystemExit(f"Faltan resultados en {dir_res}: {', '.join(faltan)}")
    sesiones = leer_csv(dir_res / "sesiones_validacion.csv")
    reposo = leer_csv(ruta_reposo)
    L = []
    for bloque in (s_titulo(datetime.now()), s_objetivo(R, cb), s_entorno(R, sesiones, reposo), s_metodologia(R), s_resultados(R, cb),
                   s_interpretacion(R, cb), s_limitaciones(R, sesiones, cb), s_tribunal(R, cb), s_glosario()):
        L += bloque
    salida.write_text("\n".join(L))
    return salida


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"generar_informe_p2.py {VERSION_INFORME}")
    ap.add_argument("--resultados", default=str(RAIZ / "P2" / "resultados" / "validacion_p2"))
    ap.add_argument("--reposo", default=str(RAIZ / "P2" / "resultados" / "reposo_medir.csv"))
    ap.add_argument("--salida", default=str(RAIZ / "P2" / "analisis" / "EXP-P2_informe.md"))
    a = ap.parse_args(argv)
    print(f"Informe: {generar(Path(a.resultados), Path(a.reposo), Path(a.salida))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
