#!/usr/bin/env python3
"""
EXP-P3 · Paso 6 · Rebanadas medidas de entrenamiento (protocolo D20 de medir.py P2-4c-v1).
Marcador de versión: EXP-P3-paso6-v2

Para cada configuración (ancho, kd) y semilla se mide UNA REBANADA representativa del entrenamiento: un número fijo
de pasos de optimización con la misma clase Entrenador que entrena de verdad. No se mide el entrenamiento entero.
  - Modelo recién inicializado y desechable: no toca ni modelos/ ni el entrenamiento real. El coste por paso no
    depende de los valores de los pesos; la potencia podría depender un poco [I]. Por eso el teacher de KD es
    ALEATORIO (ancho 64) y está EN VIVO (forward_teacher se ejecuta de verdad en cada paso): se mide el coste real
    del KD, aunque el entrenamiento final use el teacher precalculado (D60).
  - Nº de pasos n: se calibra (≈ --seg-ventana / tiempo por paso) para que la ventana de energía dure >= 10 s.
  - medir.medir_entrenamiento: calentamiento (min 3 s, con la GPU cargada) + pasada 1 con Etapas (sync_cada=1, fuera
    de la ventana de energía) + pasada 2 sin cronometrar dentro de la ventana de energía (esperar_enfriamiento a
    <= 50 °C antes).
Columnas de mediciones.csv (D61): fase=train, runtime=pytorch, precision=fp32, modelo=unet<ancho>, tamano_bc=<ancho>,
  kd=no|resp|akd, batch=64, seed=<semilla>, repeticion=<semilla> (el run_id no incluye la semilla),
  n_iter = n pasos, lat_media_ms = ms POR PASO, throughput_mps = muestras/s (n*64 / ventana),
  energia_muestra_mj / energia_neta_muestra_mj = mJ por muestra procesada, cuda_max_alloc_mb = pico de memoria de la GPU.
etapas.csv: carga_datos, forward, forward_teacher (solo con KD), backward, optim_step y total_extremo_a_extremo de la
  pasada 1; validacion = 1 pasada de validación (5000 muestras; media de 3), con n=3 y porcentaje_total vacío.
La energía total de un entrenamiento es una EXTRAPOLACIÓN: mJ/muestra x muestras vistas (épocas x 40000).

Se lanza dentro del lanzador de P2 (aplica y verifica el perfil):
    bash P2/scripts/p2_lanzar.sh MAXN -- python3 P3/rebanadas.py
Exige la temperatura ambiente (export TFG_TEMP_AMBIENTE o --temp-ambiente). Es reanudable (salta lo ya medido).
--seco: no usa el protocolo, solo el desglose de etapas (para probar sin Jetson).
"""
import argparse
import gc
import math
import os
import sys
import time
from pathlib import Path

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent                      # Metodologia_Oficial/
sys.path.insert(0, str(DIR_BASE / "medicion"))
sys.path.insert(0, str(DIR_P3))

import medir        # noqa: E402
import dimensionado # noqa: E402
import entrenar     # noqa: E402
import modelos      # noqa: E402
import torch        # noqa: E402

VERSION = "EXP-P3-paso6-v2"
VERSION_MEDIR_ESPERADA = "P2-4c-v1"
CONFIGS = [(64, "no"), (4, "no"), (4, "resp"), (4, "akd"), (16, "no"), (16, "resp"), (16, "akd")]
SEMILLAS = (1, 2, 3)
PASOS_CALENTAR = 20
PASOS_CALIBRAR = 30
N_MIN, N_MAX = 30, 3000


def crear_entrenador(ancho, kd, seed, dev, ds, xv, yv, teacher):
    args = entrenar.construir_parser().parse_args(
        ["--ancho", str(ancho), "--kd", kd, "--seed", str(seed), "--teacher-vivo", "--teacher-aleatorio", "--prueba"])
    return entrenar.Entrenador(args, dev, ds, xv, yv, teacher if kd != "no" else None)


def calibrar(ent, seg_ventana, dev):
    """Calienta y mide el tiempo por paso para fijar n (la ventana de energía debe durar >= 10 s)."""
    ent.pasos(PASOS_CALENTAR)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ent.pasos(PASOS_CALIBRAR)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_paso = (time.perf_counter() - t0) / PASOS_CALIBRAR
    return max(N_MIN, min(N_MAX, math.ceil(seg_ventana / t_paso))), t_paso


def tiempo_validacion(ent, repeticiones=3):
    """Filas de etapas.csv (sin run_id) con la etapa 'validacion': media de una pasada de validación."""
    with medir.Etapas("train", sync_cada=1) as ev:
        for _ in range(repeticiones):
            with ev.etapa("validacion"):
                ent.validar()
    fila = next(f for f in ev.resumen() if f["etapa"] == "validacion")
    fila["porcentaje_total"] = None
    return fila


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3 paso 6: rebanadas medidas del entrenamiento (D20).")
    ap.add_argument("--semillas", type=int, nargs="+", default=list(SEMILLAS))
    ap.add_argument("--solo", nargs="+", default=None, help="solo estas configuraciones, p. ej. 4:no 16:akd")
    ap.add_argument("--seg-ventana", type=float, default=15.0, help="duración objetivo de la ventana de energía (>= 10 s)")
    ap.add_argument("--temp-ambiente", type=float, default=None, help="°C de la sala (o TFG_TEMP_AMBIENTE); obligatoria")
    ap.add_argument("--dir-datos", default=str(DIR_BASE / "datos"))
    ap.add_argument("--seco", action="store_true", help="solo desglose de etapas, sin protocolo ni CSV (pruebas)")
    args = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{VERSION}] medir.py {medir.VERSION} · torch {torch.__version__} · {dimensionado.flags_pytorch()} · {dev}")
    if args.seg_ventana < 10.0:
        print("ERROR: --seg-ventana debe ser >= 10 s (ventana mínima del protocolo). PARA.")
        return 2
    if not args.seco:
        if medir.VERSION != VERSION_MEDIR_ESPERADA:
            print(f"ERROR: medir.py es {medir.VERSION} y se esperaba {VERSION_MEDIR_ESPERADA}. PARA.")
            return 2
        temp = args.temp_ambiente
        if temp is None and os.environ.get("TFG_TEMP_AMBIENTE"):
            temp = float(os.environ["TFG_TEMP_AMBIENTE"].replace(",", "."))
        if temp is None:
            print("ERROR: falta la temperatura ambiente (--temp-ambiente o export TFG_TEMP_AMBIENTE). PARA.")
            return 2
        nvp = dimensionado.nombre_nvpmodel()
        notas = (f"EXP-P3 paso6 rebanadas D20; nvpmodel={nvp}; {dimensionado.flags_pytorch()}; "
                 f"teacher aleatorio en vivo; ventana objetivo {args.seg_ventana:g} s")
        try:
            perfil = medir.iniciar_sesion(temp_ambiente_c=temp, notas=notas)
        except medir.CondicionInvalida as e:
            print(f"NO SE MIDE: {e}")
            return 1
        medir.escribir_sesion(medir.fila_sesion())
        print(f"perfil: {perfil.cadena} | nvpmodel: {nvp} | reposo: {perfil.p_reposo_w} W ({perfil.reposo_fuente}) | "
              f"T ambiente: {temp} °C")

    ds, xv, yv = entrenar.cargar_datos(args.dir_datos)
    configs = CONFIGS
    if args.solo:
        pedidas = {tuple([int(a.split(":")[0]), a.split(":")[1]]) for a in args.solo}
        configs = [c for c in CONFIGS if c in pedidas]
    teacher = None
    if any(kd != "no" for _, kd in configs):
        a_t = entrenar.construir_parser().parse_args(["--ancho", "4", "--kd", "resp", "--teacher-aleatorio"])
        teacher = entrenar.cargar_teacher(a_t, dev)

    ruta_med = medir.RUTA_RESULTADOS / "mediciones.csv"
    total = len(configs) * len(args.semillas)
    cuenta = {"ok": 0, "saltadas": 0, "mal": 0}
    n_slice = 0
    for ancho, kd in configs:
        for seed in args.semillas:
            n_slice += 1
            etiqueta = f"[{n_slice}/{total}] unet{ancho} kd={kd} s{seed}"
            ctx = None
            if not args.seco:
                ctx = medir.ContextoMedida(fase="train", modelo=f"unet{ancho}", tamano_bc=ancho, kd=kd,
                                           runtime="pytorch", precision="fp32", batch=entrenar.BATCH,
                                           repeticion=seed, seed=seed)
                run_id = medir.generar_run_id(perfil.cadena, ctx.fase, ctx.modelo, ctx.tamano_bc, ctx.kd,
                                              ctx.runtime, ctx.precision, ctx.batch, ctx.repeticion)
                if run_id in dimensionado.run_ids_validos(ruta_med):
                    print(f"{etiqueta}: ya medido (run_id {run_id}); se salta.")
                    cuenta["saltadas"] += 1
                    continue
            ent = crear_entrenador(ancho, kd, seed, dev, ds, xv, yv, teacher)
            n, t_paso = calibrar(ent, args.seg_ventana, dev)
            print(f"{etiqueta}: calibración {t_paso * 1000:.1f} ms/paso -> n = {n} pasos "
                  f"(ventana ≈ {n * t_paso:.1f} s)", flush=True)

            def bucle(et, ent=ent, n=n):
                ent.pasos(n, et)

            if args.seco:
                with medir.Etapas("train", sync_cada=1) as et:
                    bucle(et)
                c = et.cuadre()
                print("   " + " | ".join(f"{f['etapa']} {f['media_ms']:.2f} ms ({f['porcentaje_total']:.1f} %)"
                                         for f in et.resumen()))
                print(f"   suma de etapas {c['suma_etapas_s']:.3f} s frente a total {c['total_s']:.3f} s "
                      f"-> {c['desviacion_pct']:+.2f} %")
            else:
                try:
                    r, et = medir.medir_entrenamiento(bucle, ctx, n_muestras=n * entrenar.BATCH, n_pasos=n,
                                                      calentar_fn=lambda ent=ent: ent.pasos(PASOS_CALENTAR, None),
                                                      sync_cada=1)
                except medir.ParadaSeguridad as e:
                    medir.registrar_medicion(e.resultado)
                    print(f"{etiqueta}: PARADA DE SEGURIDAD por temperatura. Se registra y se para todo.")
                    return 3
                run_id = medir.registrar_medicion(r, et)
                if r.estado.startswith(("OK", "AVISO")):
                    fv = tiempo_validacion(ent)
                    medir.escribir_etapas([{"run_id": run_id, **fv}])
                    cuenta["ok"] += 1
                    c = et.cuadre()
                    coste = et.total_s / r.dur_thr_s if r.dur_thr_s else float("nan")
                    print(f"{etiqueta}: {r.estado} | {r.lat_media_ms:.2f} ms/paso · {r.throughput_mps:.0f} muestras/s · "
                          f"ventana {r.dur_thr_s:.1f} s | E {r.energia_muestra_mj:.4f} mJ/muestra "
                          f"(neta {r.energia_neta_muestra_mj:.4f}) · P media {r.p_media_w:.2f} W | "
                          f"T ini {r.temp_ini_c} max {r.temp_max_c} °C | CUDA max {r.cuda_max_alloc_mb:.0f} MB | "
                          f"suma etapas {c['desviacion_pct']:+.1f} % · coste de medir x{coste:.2f} | "
                          f"validación {fv['media_ms']:.0f} ms", flush=True)
                else:
                    cuenta["mal"] += 1
                    print(f"{etiqueta}: {r.estado}  {r.error}", flush=True)
            del ent, bucle
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    print(f"RESUMEN: ok {cuenta['ok']} · saltadas {cuenta['saltadas']} · fallidas {cuenta['mal']} de {total}")
    return 0 if cuenta["mal"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
