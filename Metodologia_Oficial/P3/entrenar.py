#!/usr/bin/env python3
"""
EXP-P3 · Paso 6 · Entrenamiento de la UNet1D (teacher, students sin KD, KD de respuesta y AKD).
Marcador de versión: EXP-P3-paso6-v2

Un proceso = un entrenamiento (un modelo, un tipo de KD, una semilla):
    python3 Metodologia_Oficial/P3/entrenar.py --ancho 64 --kd no   --seed 1                  # teacher
    python3 Metodologia_Oficial/P3/entrenar.py --ancho 4  --kd no   --seed 1                  # student sin KD
    python3 Metodologia_Oficial/P3/entrenar.py --ancho 4  --kd resp --alfa 0.5 --seed 1 --teacher Metodologia_Oficial/modelos/unet64_no_s1.pth
    python3 Metodologia_Oficial/P3/entrenar.py --ancho 4  --kd akd  --beta 10  --seed 1 --teacher ...
    --prueba: 1 época, no escribe en modelos/ (sirve para estimar la duración; KD usa un teacher aleatorio si no se da).

Nombres (A9): kd = no | resp | akd. Run: unet<ancho>_<kd>[_a<alfa>|_b<beta>]_s<semilla>.
Salidas: modelos/<run>.pth (mejores pesos en val), modelos/<run>.last.pt (para --reanudar; no se versiona),
         P3/resultados/entrenamiento/<run>.csv (curvas por época) y <run>.json (resumen y tiempo de reloj real).

v2 (D60): con KD, las salidas (resp) o los mapas de atención normalizados (akd) del teacher se PRECALCULAN una vez
sobre el conjunto de train (fijo; el teacher está congelado y en eval, así que es equivalente a calcularlas en cada
paso) y se sirven desde RAM. --teacher-vivo desactiva la caché (teacher calculado en cada paso, que es el coste real
del KD y lo que usa rebanadas.py para medir). Este fichero NO mide con medir.py: registra el tiempo de reloj real
de cada época (A4). La rebanada medida con el protocolo D20 está en P3/rebanadas.py y usa la misma clase Entrenador.
"""
import argparse
import contextlib
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

DIR_P3 = Path(__file__).resolve().parent
DIR_BASE = DIR_P3.parent                      # Metodologia_Oficial/
sys.path.insert(0, str(DIR_P3))
import modelos  # noqa: E402

VERSION = "EXP-P3-paso6-v2"

# ---- Configuración FIJA de carga de datos (D56). Es la misma que se usará en P8 ----
NUM_WORKERS = 2
PIN_MEMORY = True
PREFETCH_FACTOR = 2
# ---- Hiperparámetros por defecto (D57) ----
BATCH = 64
LR = 1e-3
EPOCAS_MAX = 40
PACIENCIA = 5                                 # épocas sin mejorar la val antes de parar
MEJORA_MIN = 1e-3                             # mejora relativa mínima para contar como mejora
KD_VALORES = modelos.KD_VALORES


# =============================================================================
# Datos
# =============================================================================
class DatosEnRam(Dataset):
    """Todo el conjunto en RAM de CPU (A4). __getitem__ recibe una LISTA de índices y devuelve el lote entero:
    así el trabajo de los workers es un index_select por lote y no un bucle de Python por muestra."""

    def __init__(self, ruidosa, limpia):
        self.x = torch.from_numpy(ruidosa)
        self.y = torch.from_numpy(limpia)
        self.extras = ()                           # tensores (N, ...) servidos junto al lote (caché del teacher)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long)
        return (self.x[idx], self.y[idx]) + tuple(e[idx] for e in self.extras)


class LotesAleatorios(Sampler):
    """Rinde listas de índices (un lote). Orden reproducible: depende de (semilla, época). drop_last: lotes de tamaño fijo."""

    def __init__(self, n, batch, seed):
        self.n, self.batch, self.seed, self.epoca = n, batch, seed, 0

    def set_epoch(self, e):
        self.epoca = e

    def __len__(self):
        return self.n // self.batch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 100003 + self.epoca)
        perm = torch.randperm(self.n, generator=g)
        for i in range(len(self)):
            yield perm[i * self.batch:(i + 1) * self.batch].tolist()


def cargar_datos(dir_datos):
    d = Path(dir_datos)
    tr = DatosEnRam(np.load(d / "train_ruidosa.npy"), np.load(d / "train_limpia.npy"))
    xv = torch.from_numpy(np.load(d / "val_ruidosa.npy"))
    yv = torch.from_numpy(np.load(d / "val_limpia.npy"))
    return tr, xv, yv


def crear_loader(ds, batch, seed):
    """DataLoader con workers persistentes: el arranque de los workers no entra en ninguna ventana medida (A4)."""
    sampler = LotesAleatorios(len(ds), batch, seed)
    loader = DataLoader(ds, sampler=sampler, batch_size=None, num_workers=NUM_WORKERS,
                        pin_memory=PIN_MEMORY and torch.cuda.is_available(),
                        persistent_workers=True, prefetch_factor=PREFETCH_FACTOR)
    return loader, sampler


# =============================================================================
# Pérdidas
# =============================================================================
def perdida_atencion(mapas_s, mapas_t):
    """AKD: suma sobre los niveles (4 encoders + bottleneck) de la distancia L2 al cuadrado entre los mapas de
    atención normalizados de student y teacher, promediada sobre el lote. Los mapas tienen la misma longitud en los
    dos modelos (misma profundidad), aunque el ancho sea distinto."""
    total = 0.0
    for fs, ft in zip(mapas_s, mapas_t):
        a_s, a_t = modelos.mapa_atencion(fs), modelos.mapa_atencion(ft)
        total = total + ((a_s - a_t) ** 2).sum(dim=1).mean()
    return total


def perdida_atencion_cache(mapas_s, mapas_t_norm):
    """Igual que perdida_atencion, pero los mapas del teacher ya vienen normalizados (precalculados)."""
    total = 0.0
    for fs, a_t in zip(mapas_s, mapas_t_norm):
        total = total + ((modelos.mapa_atencion(fs) - a_t) ** 2).sum(dim=1).mean()
    return total


@torch.no_grad()
def precalcular_teacher(teacher, x, kd, dev, lote=250):
    """Salidas del teacher (kd=resp: una tupla con (N,2,L)) o mapas de atención normalizados por nivel (kd=akd: una
    tupla de 5 tensores (N,L_i)) sobre TODO el conjunto de train, en el mismo orden. Devuelve tensores en CPU."""
    teacher.eval()
    n = x.shape[0]
    salidas, niveles = [], None
    ext = modelos.ExtractorMapas(teacher) if kd == "akd" else None
    with (ext if ext is not None else contextlib.nullcontext()):
        for i in range(0, n, lote):
            xb = x[i:i + lote].to(dev)
            if ext is not None:
                ext.mapas = []
            out = teacher(xb)
            if kd == "resp":
                salidas.append(out.cpu())
            else:
                m = [modelos.mapa_atencion(f).cpu() for f in ext.mapas]
                if niveles is None:
                    niveles = [[] for _ in m]
                for lista, a in zip(niveles, m):
                    lista.append(a)
    if kd == "resp":
        return (torch.cat(salidas),)
    return tuple(torch.cat(lista) for lista in niveles)


# =============================================================================
# Entrenador
# =============================================================================
class Entrenador:
    """Modelo + optimizador + datos de UNA configuración y semilla. `epoca(e, et)` hace una época completa
    (carga, forward del teacher si hay KD, forward, backward, paso del optimizador y validación) y admite un
    cronómetro de etapas `et` (medir.Etapas) o None: el trabajo es el mismo con y sin cronómetro (D20)."""

    def __init__(self, args, dev, ds_train, xv, yv, teacher=None):
        self.args, self.dev, self.kd = args, dev, args.kd
        self.cache_teacher, self.t_precalculo_s = False, 0.0
        ds_train.extras = ()
        if teacher is not None and not args.teacher_vivo:        # D60: teacher precalculado, no se calcula en el bucle
            t0 = time.monotonic()
            ds_train.extras = precalcular_teacher(teacher, ds_train.x, args.kd, dev)
            self.t_precalculo_s = time.monotonic() - t0
            self.cache_teacher, teacher = True, None             # libera el teacher (y sus hooks) de la GPU
        torch.manual_seed(args.seed)
        self.modelo = modelos.crear_modelo(f"unet{args.ancho}").to(dev)
        self.opt = torch.optim.Adam(self.modelo.parameters(), lr=args.lr)
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, factor=0.5, patience=2, min_lr=1e-5)
        self.teacher = teacher
        self.ds = ds_train
        self.loader, self.sampler = crear_loader(ds_train, args.batch, args.seed)
        self.n_pasos = len(self.sampler)
        self.xv, self.yv = xv, yv
        self.cero = torch.zeros((), device=dev)
        self.ext_s = self.ext_t = None
        if self.kd == "akd":
            self.ext_s = modelos.ExtractorMapas(self.modelo)
            if self.teacher is not None:
                self.ext_t = modelos.ExtractorMapas(self.teacher)
        self._k_lotes = 0

    @torch.no_grad()
    def validar(self, lote=250):
        """MSE por valor real (I o Q) del modelo frente a la señal limpia en val. Es la métrica de early stopping
        para TODOS los modelos (con y sin KD), así que es comparable."""
        self.modelo.eval()
        n = self.xv.shape[0]
        tot = torch.zeros((), device=self.dev)
        for i in range(0, n, lote):
            x = self.xv[i:i + lote].to(self.dev)
            y = self.yv[i:i + lote].to(self.dev)
            tot += F.mse_loss(self.modelo(x), y, reduction="sum")
        return (tot / self.xv[:n].numel()).item()

    def _hooks(self):
        """Hooks de AKD activos solo durante el entrenamiento (no en la validación)."""
        pila = contextlib.ExitStack()
        for ext in (self.ext_s, self.ext_t):
            if ext is not None:
                pila.enter_context(ext)
        return pila

    def _paso(self, it, st):
        """UN paso de optimización con el patrón de etapas canónicas. Devuelve [loss, mse, extra] (detached, en GPU)."""
        dev, kd, a = self.dev, self.kd, self.args
        with st("carga_datos"):
            lote = next(it)
            x, y = lote[0].to(dev, non_blocking=True), lote[1].to(dev, non_blocking=True)
            ext = [t.to(dev, non_blocking=True) for t in lote[2:]]       # caché del teacher (vacío si no hay)
        t_out = None
        if self.teacher is not None:                                     # teacher en vivo
            with st("forward_teacher"):
                with torch.no_grad():
                    if self.ext_t is not None:
                        self.ext_t.mapas = []
                    t_out = self.teacher(x)
        elif ext and kd == "resp":
            t_out = ext[0]
        with st("forward"):
            if self.ext_s is not None:
                self.ext_s.mapas = []
            out = self.modelo(x)
            mse = F.mse_loss(out, y)
            if kd == "resp":
                extra = F.mse_loss(out, t_out)
                loss = (1.0 - a.alfa) * mse + a.alfa * extra
            elif kd == "akd":
                if self.ext_t is not None:
                    extra = perdida_atencion(self.ext_s.mapas, self.ext_t.mapas)
                else:
                    extra = perdida_atencion_cache(self.ext_s.mapas, ext)
                loss = mse + a.beta * extra
            else:
                extra, loss = self.cero, mse
        with st("backward"):
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
        with st("optim_step"):
            self.opt.step()
        return torch.stack([loss.detach(), mse.detach(), extra.detach()])

    def _lotes_infinitos(self):
        """Lotes de varias épocas seguidas (para las rebanadas medidas). Usa épocas de orden >= 10**6, que no se
        usan en el entrenamiento real."""
        while True:
            self._k_lotes += 1
            self.sampler.set_epoch(10 ** 6 + self._k_lotes)
            yield from iter(self.loader)

    def pasos(self, n, et=None):
        """n pasos de entrenamiento (cambia el modelo y el optimizador: úsalo sobre un Entrenador desechable).
        Hace el mismo trabajo con y sin cronómetro `et` (D20)."""
        nada = contextlib.nullcontext()
        st = (lambda nombre: et.etapa(nombre)) if et is not None else (lambda nombre: nada)
        self.modelo.train()
        acum = torch.zeros(3, device=self.dev)
        it = self._lotes_infinitos()
        with self._hooks():
            for _ in range(n):
                acum += self._paso(it, st)
        return acum

    def epoca(self, e, et=None):
        """Una época. Devuelve dict con pérdidas medias de train, MSE de val y tiempos de reloj real (s)."""
        nada = contextlib.nullcontext()
        st = (lambda n: et.etapa(n)) if et is not None else (lambda n: nada)
        self.sampler.set_epoch(e)
        it = iter(self.loader)
        self.modelo.train()
        acum = torch.zeros(3, device=self.dev)
        t0 = time.monotonic()
        with self._hooks():
            for _ in range(self.n_pasos):
                acum += self._paso(it, st)                      # sin sincronizar por paso
        med = (acum / self.n_pasos).tolist()                  # .tolist() sincroniza: fin del entrenamiento de la época
        t_train = time.monotonic() - t0
        with st("validacion"):
            mse_val = self.validar()
        t_total = time.monotonic() - t0
        return {"loss_train": med[0], "mse_train": med[1], "extra_train": med[2], "mse_val": mse_val,
                "t_train_s": t_train, "t_epoca_s": t_total, "pasos": self.n_pasos,
                "muestras": self.n_pasos * self.args.batch}


# =============================================================================
# Utilidades de E/S
# =============================================================================
def nombre_run(args):
    n = f"unet{args.ancho}_{args.kd}"
    if args.kd == "resp":
        n += f"_a{args.alfa:g}"
    elif args.kd == "akd":
        n += f"_b{args.beta:g}"
    return ("prueba_" if args.prueba else "") + f"{n}_s{args.seed}"


def guardar_atomico(obj, ruta):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(ruta.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, ruta)


CAMPOS_CURVA = ["epoca", "loss_train", "mse_train", "extra_train", "mse_val", "lr", "t_train_s", "t_epoca_s",
                "pasos", "muestras", "mejor"]


def escribir_curva(hist, ruta):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS_CURVA)
        w.writeheader()
        for h in hist:
            w.writerow({k: (f"{h[k]:.8g}" if isinstance(h[k], float) else h[k]) for k in CAMPOS_CURVA})
    os.replace(tmp, ruta)


def git_commit():
    try:
        r = subprocess.run(["git", "-C", str(DIR_BASE), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def cargar_teacher(args, dev):
    """Teacher congelado y en eval(). Con --prueba o --teacher-aleatorio y sin --teacher: aleatorio (solo estima/mide coste)."""
    t = modelos.crear_modelo(f"unet{args.ancho_teacher}").to(dev)
    if args.teacher:
        t.load_state_dict(torch.load(args.teacher, map_location=dev, weights_only=True))
    elif args.prueba or args.teacher_aleatorio:
        torch.manual_seed(999)
        t = modelos.crear_modelo(f"unet{args.ancho_teacher}").to(dev)
        print(f"AVISO: teacher ALEATORIO de ancho {args.ancho_teacher} (solo para estimar tiempo o medir coste).")
    else:
        raise SystemExit("ERROR: con --kd resp|akd hace falta --teacher <ruta .pth> (salvo con --prueba).")
    t.eval()
    for p in t.parameters():
        p.requires_grad_(False)
    return t


# =============================================================================
# Entrenamiento completo con early stopping
# =============================================================================
def entrenar(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = nombre_run(args)
    dir_mod = Path(args.dir_modelos)
    dir_res = Path(args.dir_resultados)
    ruta_best, ruta_last = dir_mod / f"{run}.pth", dir_mod / f"{run}.last.pt"
    ruta_csv, ruta_json = dir_res / f"{run}.csv", dir_res / f"{run}.json"
    guardar = not args.prueba

    print(f"[{VERSION}] run {run} · dispositivo {dev} · torch {torch.__version__} · batch {args.batch} · lr {args.lr}")
    print(f"flags: cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} cudnn.benchmark={torch.backends.cudnn.benchmark} "
          f"· loader: workers={NUM_WORKERS} pin_memory={PIN_MEMORY} persistent=True prefetch={PREFETCH_FACTOR}")
    if args.kd != "no" and args.ancho_teacher <= args.ancho:
        print("AVISO: el teacher no es mayor que el student.")

    ds, xv, yv = cargar_datos(args.dir_datos)
    teacher = cargar_teacher(args, dev) if args.kd != "no" else None
    ent = Entrenador(args, dev, ds, xv, yv, teacher)
    print(f"parámetros del modelo: {modelos.contar_parametros(ent.modelo)} · pasos por época: {ent.n_pasos} "
          f"· muestras de train: {len(ds)} · val: {xv.shape[0]}")
    if args.kd != "no":
        print("teacher: " + (f"PRECALCULADO en {ent.t_precalculo_s:.1f} s (caché en RAM)" if ent.cache_teacher
                             else "en vivo (se calcula en cada paso)"), flush=True)

    hist, mejor, mejor_ep, sin_mejora, seg_previos, e0 = [], float("inf"), 0, 0, 0.0, 1
    if args.reanudar and ruta_last.is_file():
        ck = torch.load(ruta_last, map_location=dev, weights_only=True)
        ent.modelo.load_state_dict(ck["modelo"])
        ent.opt.load_state_dict(ck["opt"])
        ent.sched.load_state_dict(ck["sched"])
        hist, mejor, mejor_ep = ck["hist"], ck["mejor"], ck["mejor_ep"]
        sin_mejora, seg_previos, e0 = ck["sin_mejora"], ck["segundos"], ck["epoca"] + 1
        print(f"REANUDADO desde la época {ck['epoca']} (mejor val {mejor:.6e} en la época {mejor_ep}).")
    elif args.reanudar:
        print("--reanudar: no hay checkpoint; se empieza desde cero.")

    emax = 1 if args.prueba else args.epocas_max
    t_ini = time.monotonic()
    parada = "epocas_max"
    if sin_mejora >= args.paciencia:                           # checkpoint ya en parada por early stopping
        e0 = emax + 1
        parada = f"early_stopping (paciencia {args.paciencia})"
    for e in range(e0, emax + 1):
        r = ent.epoca(e)
        lr = ent.opt.param_groups[0]["lr"]
        mejora = r["mse_val"] < mejor * (1.0 - MEJORA_MIN)
        if mejora:
            mejor, mejor_ep, sin_mejora = r["mse_val"], e, 0
            if guardar:
                guardar_atomico(ent.modelo.state_dict(), ruta_best)
        else:
            sin_mejora += 1
        ent.sched.step(r["mse_val"])
        hist.append(dict(epoca=e, lr=lr, mejor=int(mejora), **{k: r[k] for k in
                    ("loss_train", "mse_train", "extra_train", "mse_val", "t_train_s", "t_epoca_s", "pasos", "muestras")}))
        print(f"época {e:3d}/{emax} | loss {r['loss_train']:.4e} (mse {r['mse_train']:.4e}, extra {r['extra_train']:.4e}) "
              f"| val mse {r['mse_val']:.4e}{' *' if mejora else ''} | lr {lr:.1e} | {r['t_epoca_s']:.1f} s "
              f"(train {r['t_train_s']:.1f} s)", flush=True)
        escribir_curva(hist, ruta_csv)
        segundos = seg_previos + (time.monotonic() - t_ini)
        if guardar:                                            # se guarda al final de CADA época (reanudable)
            guardar_atomico({"modelo": ent.modelo.state_dict(), "opt": ent.opt.state_dict(),
                             "sched": ent.sched.state_dict(), "hist": hist, "mejor": mejor, "mejor_ep": mejor_ep,
                             "sin_mejora": sin_mejora, "epoca": e, "segundos": segundos}, ruta_last)
        if sin_mejora >= args.paciencia:
            parada = f"early_stopping (paciencia {args.paciencia})"
            break

    segundos = seg_previos + (time.monotonic() - t_ini)
    t_ep = [h["t_epoca_s"] for h in hist]
    resumen = {"version": VERSION, "run": run, "ancho": args.ancho, "kd": args.kd, "alfa": args.alfa,
               "beta": args.beta, "seed": args.seed, "teacher": args.teacher, "batch": args.batch, "lr": args.lr,
               "epocas_hechas": len(hist), "mejor_epoca": mejor_ep, "mejor_mse_val": mejor, "parada": parada,
               "segundos_reloj_total": round(segundos, 1), "segundos_por_epoca_media": round(sum(t_ep) / len(t_ep), 2),
               "pasos_por_epoca": ent.n_pasos, "parametros": modelos.contar_parametros(ent.modelo),
               "teacher_cache": ent.cache_teacher, "teacher_precalculo_s": round(ent.t_precalculo_s, 1),
               "torch": torch.__version__, "dispositivo": str(dev),
               "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "cudnn_benchmark": torch.backends.cudnn.benchmark,
               "num_workers": NUM_WORKERS, "pin_memory": PIN_MEMORY, "git_commit": git_commit(),
               "prueba": bool(args.prueba)}
    ruta_json.parent.mkdir(parents=True, exist_ok=True)
    ruta_json.write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n")
    print(f"RESUMEN {run}: épocas {len(hist)} · mejor val {mejor:.6e} (época {mejor_ep}) · {parada} · "
          f"{segundos:.1f} s de reloj · {resumen['segundos_por_epoca_media']:.1f} s/época")
    if args.prueba:
        h = resumen["segundos_por_epoca_media"] * EPOCAS_MAX / 3600
        print(f"ESTIMACIÓN [E] con la época de prueba (incluye arranque en frío): {EPOCAS_MAX} épocas = {h:.2f} h")
    return 0


def construir_parser():
    ap = argparse.ArgumentParser(description="EXP-P3 paso 6: entrena una UNet1D (teacher / student, con o sin KD).")
    ap.add_argument("--ancho", type=int, required=True, help="ancho base del modelo a entrenar")
    ap.add_argument("--kd", choices=KD_VALORES, default="no", help="no | resp (KD de respuesta) | akd (KD por atención)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--alfa", type=float, default=0.5, help="peso del término de teacher en KD de respuesta")
    ap.add_argument("--beta", type=float, default=1.0, help="peso del término de atención en AKD")
    ap.add_argument("--teacher", default=None, help="ruta del .pth del teacher (con --kd resp|akd)")
    ap.add_argument("--ancho-teacher", type=int, default=64)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--epocas-max", type=int, default=EPOCAS_MAX)
    ap.add_argument("--paciencia", type=int, default=PACIENCIA)
    ap.add_argument("--reanudar", action="store_true", help="continúa desde modelos/<run>.last.pt si existe")
    ap.add_argument("--prueba", action="store_true", help="1 época, sin escribir en modelos/ (estimar duración)")
    ap.add_argument("--dir-datos", default=str(DIR_BASE / "datos"))
    ap.add_argument("--dir-modelos", default=str(DIR_BASE / "modelos"))
    ap.add_argument("--dir-resultados", default=str(DIR_P3 / "resultados" / "entrenamiento"))
    ap.add_argument("--teacher-vivo", action="store_true", help="calcula el teacher en cada paso (sin caché; D60)")
    ap.add_argument("--teacher-aleatorio", action="store_true", help="teacher con pesos aleatorios (solo medir coste)")
    return ap


def main(argv=None):
    args = construir_parser().parse_args(argv)
    return entrenar(args)


if __name__ == "__main__":
    sys.exit(main())
