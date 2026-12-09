#!/usr/bin/env python3
"""
EXP-P3 · Paso 6 · Cola de entrenamientos desatendida (secuencial, reanudable).
Marcador de versión: EXP-P3-paso6-v3

    python3 P3/cola.py --fase noche              # estudiantes sin KD, teacher s1, barrido alfa/beta (w4, s1), teacher s2 y s3
    python3 P3/cola.py --fase barrido_ext --epocas-max 60    # continúa hasta N épocas los runs del barrido que pararon por el tope
    python3 P3/cola.py --fase kd_final --alfa A --beta B    # 12 KD finales: w4 y w16 x {resp, akd} x 3 semillas
    python3 P3/cola.py --fase kd_final --auto --epocas-max 60    # alfa y beta = los de menor MSE de val del barrido (regla de D62)
    python3 P3/cola.py --fase resumen            # tabla de lo entrenado (no entrena nada)
    --lista: solo enseña los trabajos y cuáles están hechos.

Cada trabajo es un proceso `entrenar.py --reanudar` (si se corta, al relanzar la cola continúa desde el último
checkpoint; los terminados se saltan). Un trabajo que falla o al que le falta el teacher se anota y se sigue con el
siguiente. Salida de cada entrenamiento: P3/resultados/entrenamiento/<run>.log (no se versiona).
Lanzar siempre desacoplado de la terminal:  setsid nohup python3 P3/cola.py --fase noche > ...cola_noche.log 2>&1 &
No espera enfriamiento: el entrenamiento real no se mide en energía (eso lo hace rebanadas.py).
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent
sys.path.insert(0, str(DIR_P3))
import entrenar  # noqa: E402

VERSION = "EXP-P3-paso6-v3"
ALFAS = (0.3, 0.5, 0.7)          # barrido KD de respuesta (provisional, D62)
BETAS = (0.03, 0.1, 0.3)         # barrido AKD (provisional, D62)
SEMILLAS = (1, 2, 3)


def ruta_teacher(dir_modelos, seed):
    return Path(dir_modelos) / f"unet64_no_s{seed}.pth"


def trabajos_barrido(dm):
    """Barrido de alfa y beta: ancho 4, semilla 1, teacher de semilla 1."""
    t = []
    th = ruta_teacher(dm, 1)
    for a in ALFAS:
        t.append((["--ancho", "4", "--kd", "resp", "--alfa", f"{a:g}", "--seed", "1", "--teacher", str(th)], th))
    for b in BETAS:
        t.append((["--ancho", "4", "--kd", "akd", "--beta", f"{b:g}", "--seed", "1", "--teacher", str(th)], th))
    return t


def elegir_barrido(dir_res):
    """alfa y beta con menor MSE de val en el barrido (ancho 4, semilla 1). Devuelve (alfa, beta, filas)."""
    filas = []
    for j in sorted(Path(dir_res).glob("unet4_*_s1.json")):
        d = json.loads(j.read_text())
        if d.get("prueba") or d["kd"] not in ("resp", "akd"):
            continue
        filas.append(d)
    mejor = {}
    for d in filas:
        if d["kd"] not in mejor or d["mejor_mse_val"] < mejor[d["kd"]]["mejor_mse_val"]:
            mejor[d["kd"]] = d
    if "resp" not in mejor or "akd" not in mejor:
        raise SystemExit("ERROR: faltan runs del barrido (resp o akd) para elegir alfa y beta.")
    return mejor["resp"]["alfa"], mejor["akd"]["beta"], filas


def construir_trabajos(args):
    """Lista de (argv de entrenar.py, ruta del teacher requerido o None). Sin --prueba."""
    t = []
    dm = args.dir_modelos
    if args.fase == "noche":
        for ancho in (4, 16):
            for s in SEMILLAS:
                t.append((["--ancho", str(ancho), "--kd", "no", "--seed", str(s)], None))
        t.append((["--ancho", "64", "--kd", "no", "--seed", "1"], None))
        t.extend(trabajos_barrido(dm))
        for s in (2, 3):
            t.append((["--ancho", "64", "--kd", "no", "--seed", str(s)], None))
    elif args.fase == "barrido_ext":
        t.extend(trabajos_barrido(dm))
    elif args.fase == "kd_final":
        if args.auto:
            args.alfa, args.beta, filas = elegir_barrido(args.dir_resultados)
            print("ELECCIÓN AUTOMÁTICA (menor MSE de val, ancho 4, semilla 1):")
            for d in sorted(filas, key=lambda d: (d["kd"], d["mejor_mse_val"])):
                print(f"   {d['run']:24s} épocas {d['epocas_hechas']:3d} · mejor val {d['mejor_mse_val']:.6e} · {d['parada'][:14]}")
            print(f"   -> alfa = {args.alfa:g} · beta = {args.beta:g}")
        if args.alfa is None or args.beta is None:
            raise SystemExit("ERROR: --fase kd_final exige --alfa y --beta, o --auto.")
        for s in SEMILLAS:
            for ancho in (4, 16):
                th = ruta_teacher(dm, s)
                t.append((["--ancho", str(ancho), "--kd", "resp", "--alfa", f"{args.alfa:g}", "--seed", str(s),
                           "--teacher", str(th)], th))
                t.append((["--ancho", str(ancho), "--kd", "akd", "--beta", f"{args.beta:g}", "--seed", str(s),
                           "--teacher", str(th)], th))
    return t


def pasar_comunes(argv, args):
    extra = ["--dir-datos", args.dir_datos, "--dir-modelos", args.dir_modelos,
             "--dir-resultados", args.dir_resultados]
    if args.epocas_max is not None:
        extra += ["--epocas-max", str(args.epocas_max)]
    return argv + extra


def hecho(run, dir_res):
    j = Path(dir_res) / f"{run}.json"
    if not j.is_file():
        return False
    try:
        return not json.loads(j.read_text()).get("prueba", False)
    except Exception:
        return False


def temp_gpu():
    try:
        import medir
        return medir._temp_max_zonas()
    except Exception:
        return None


def resumen(dir_res):
    filas = []
    for j in sorted(Path(dir_res).glob("*.json")):
        d = json.loads(j.read_text())
        if d.get("prueba"):
            continue
        filas.append(d)
    cab = f"{'run':28s} {'épocas':>6s} {'mejor':>5s} {'mejor val mse':>14s} {'parada':>26s} {'s/época':>8s} {'horas':>6s}"
    print(cab)
    for d in filas:
        print(f"{d['run']:28s} {d['epocas_hechas']:6d} {d['mejor_epoca']:5d} {d['mejor_mse_val']:14.6e} "
              f"{d['parada'][:26]:>26s} {d['segundos_por_epoca_media']:8.1f} {d['segundos_reloj_total'] / 3600:6.2f}")
    print(f"total: {len(filas)} entrenamientos, {sum(d['segundos_reloj_total'] for d in filas) / 3600:.2f} h de reloj")
    return filas


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3 paso 6: cola de entrenamientos.")
    ap.add_argument("--fase", choices=("noche", "barrido_ext", "kd_final", "resumen"), required=True)
    ap.add_argument("--auto", action="store_true", help="kd_final: alfa y beta del barrido por la regla de D62")
    ap.add_argument("--alfa", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--lista", action="store_true")
    ap.add_argument("--epocas-max", type=int, default=None, help="solo para pruebas; por defecto el de entrenar.py")
    ap.add_argument("--dir-datos", default=str(DIR_BASE / "datos"))
    ap.add_argument("--dir-modelos", default=str(DIR_BASE / "modelos"))
    ap.add_argument("--dir-resultados", default=str(DIR_P3 / "resultados" / "entrenamiento"))
    args = ap.parse_args(argv)

    if args.fase == "resumen":
        filas = resumen(args.dir_resultados)
        if filas:
            ruta = Path(args.dir_resultados).parent / "P3_paso6_resumen.csv"
            campos = ["run", "ancho", "kd", "alfa", "beta", "seed", "epocas_hechas", "mejor_epoca", "mejor_mse_val",
                      "parada", "segundos_por_epoca_media", "segundos_reloj_total", "teacher_cache"]
            with open(ruta, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
                w.writeheader()
                w.writerows(filas)
            print(f"escrito {ruta}")
        return 0

    trabajos = construir_trabajos(args)
    parser = entrenar.construir_parser()
    plan = []
    for argv_t, th in trabajos:
        argv_t = pasar_comunes(argv_t, args)
        run = entrenar.nombre_run(parser.parse_args(argv_t))
        plan.append((run, argv_t, th))
    print(f"[{VERSION}] cola fase={args.fase} · {len(plan)} trabajos · {datetime.now().astimezone():%Y-%m-%d %H:%M:%S}")
    for i, (run, _, th) in enumerate(plan, 1):
        print(f"  {i:2d}. {run:28s} {'HECHO' if hecho(run, args.dir_resultados) else 'pendiente'}"
              + (f"  (necesita {th.name})" if th else ""))
    if args.lista:
        return 0

    if args.fase == "barrido_ext" and args.epocas_max is None:
        raise SystemExit("ERROR: --fase barrido_ext exige --epocas-max N (p. ej. 60).")

    def terminado(run):
        """barrido_ext: terminado si no paró por el tope de épocas o si ya llegó a N."""
        j = Path(args.dir_resultados) / f"{run}.json"
        if not j.is_file():
            return False
        d = json.loads(j.read_text())
        return d.get("prueba", False) or not d["parada"].startswith("epocas_max") or d["epocas_hechas"] >= args.epocas_max

    t0, fallos, saltados = time.monotonic(), [], []
    for i, (run, argv_t, th) in enumerate(plan, 1):
        marca = f"[{i}/{len(plan)}] {run}"
        if args.fase == "barrido_ext":
            if terminado(run):
                print(f"{marca}: no hace falta extender (paró por early stopping o ya tiene {args.epocas_max} épocas).", flush=True)
                continue
        elif hecho(run, args.dir_resultados):
            print(f"{marca}: ya hecho, se salta.", flush=True)
            continue
        if th is not None and not Path(th).is_file():
            print(f"{marca}: SALTADO, falta el teacher {th}.", flush=True)
            saltados.append(run)
            continue
        T = temp_gpu()
        print(f"{marca}: empieza {datetime.now().astimezone():%H:%M:%S} · T {T} °C", flush=True)
        log = Path(args.dir_resultados) / f"{run}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        ts = time.monotonic()
        with open(log, "a") as fh:
            rc = subprocess.run([sys.executable, str(DIR_P3 / "entrenar.py"), "--reanudar"] + argv_t,
                                stdout=fh, stderr=subprocess.STDOUT).returncode
        dur = (time.monotonic() - ts) / 60
        if rc == 0 and (hecho(run, args.dir_resultados) or args.fase == "barrido_ext"):
            ultimo = [l for l in log.read_text().splitlines() if l.startswith("RESUMEN")]
            print(f"{marca}: OK en {dur:.1f} min · {ultimo[-1] if ultimo else ''}", flush=True)
        else:
            print(f"{marca}: FALLO (código {rc}) tras {dur:.1f} min; ver {log}", flush=True)
            fallos.append(run)
    print(f"COLA TERMINADA en {(time.monotonic() - t0) / 3600:.2f} h · fallos {fallos or 'ninguno'} "
          f"· saltados {saltados or 'ninguno'} · {datetime.now().astimezone():%Y-%m-%d %H:%M:%S}")
    return 0 if not fallos and not saltados else 1


if __name__ == "__main__":
    sys.exit(main())
