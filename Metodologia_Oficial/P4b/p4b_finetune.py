#!/usr/bin/env python3
# VERSION: EXP-P4b-etapaB-ft-v1
"""
EXP-P4b - Etapa B1 (D110, D111): fine-tuning del teacher podado 2:4 con máscara fija, 3 semillas.

  entrenar --seed S : parte de modelos/unet64_no_sS.pth (teacher de P3, semilla S), le aplica la máscara 2:4 por
                      magnitud (la misma función que la Etapa A) y lo reentrena con EXACTAMENTE el bucle y los
                      hiperparámetros de P3 (P3/entrenar.py: clase Entrenador sin modificar; Adam lr 1e-3, MSE, batch 64,
                      ReduceLROnPlateau, parada temprana con paciencia 5 sobre el MSE de validación, tope 40 épocas,
                      FP32). La semilla S fija el orden de los lotes, como en P3. Única diferencia con P3: los pesos
                      podados vuelven a cero después de cada paso del optimizador (máscara fija, D111).
                      Salidas: modelos/unet64_no_sS_p24.pth (mejor en val; no se versiona, D70), modelos/...last.pt
                      (--reanudar) y P4b/resultados/entrenamiento/unet64_no_sS_p24.{csv,json}.
  evaluar           : calidad en val y test (PyTorch, ajustes de P3) de las 3 semillas: denso, podado en bruto y
                      podado reajustado. P4b/resultados/P4b_calidad_ft.csv. Comprueba de nuevo el patrón 2:4 al 100 %
                      y aplica la PARADA 3 (pérdida de PSNR > 0,5 dB frente al denso).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

DIR_P4B = Path(__file__).resolve().parent
MO = DIR_P4B.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(MO / "P4"))
sys.path.insert(0, str(DIR_P4B))
import calidad  # noqa: E402  (P3, sin modificar)
import entrenar as tr  # noqa: E402  (P3, sin modificar)
import evaluar_engines as ev  # noqa: E402
import p4b_viabilidad as pv  # noqa: E402  (máscara y comprobación del patrón de la Etapa A)

VERSION = "EXP-P4b-etapaB-ft-v1"
SEMILLAS = (1, 2, 3)
DIR_ENT = DIR_P4B / "resultados" / "entrenamiento"
CSV_FT = DIR_P4B / "resultados" / "P4b_calidad_ft.csv"


def run_ft(s):
    return f"unet64_no_s{s}_p24"


def mascaras(modelo):
    return {n: pv.mascara_24(c.weight) for n, c in pv.capas_elegibles(modelo)}


def aplicar(modelo, masc):
    with torch.no_grad():
        for n, c in pv.capas_elegibles(modelo):
            c.weight.mul_(masc[n].to(c.weight.device))


def patron_ok(modelo):
    return sum(pv.grupos_malos(c.weight.detach().cpu().numpy())[0] for _, c in pv.capas_elegibles(modelo))


def cmd_entrenar(seed, reanudar):
    dev = torch.device("cuda")
    run = run_ft(seed)
    ruta_best, ruta_last = MO / "modelos" / f"{run}.pth", MO / "modelos" / f"{run}.last.pt"
    ruta_csv, ruta_json = DIR_ENT / f"{run}.csv", DIR_ENT / f"{run}.json"
    print(f"[{VERSION}] {run} | entrenar.py {tr.VERSION} | torch {torch.__version__}", flush=True)
    args = SimpleNamespace(ancho=64, kd="no", seed=seed, alfa=0.5, beta=1.0, lr=tr.LR, batch=tr.BATCH,
                           teacher_vivo=False)
    ds, xv, yv = tr.cargar_datos(MO / "datos")
    ent = tr.Entrenador(args, dev, ds, xv, yv, None)          # bucle de P3 sin modificar
    # pesos del teacher denso de esta semilla, poda 2:4 y máscara fija
    denso = MO / "modelos" / f"unet64_no_s{seed}.pth"
    ent.modelo.load_state_dict(torch.load(denso, map_location=dev, weights_only=True))
    masc = mascaras(ent.modelo)
    aplicar(ent.modelo, masc)
    paso_original = ent.opt.step

    def paso_con_mascara(*a, **k):                           # D111: la máscara se reaplica tras cada paso
        r = paso_original(*a, **k)
        aplicar(ent.modelo, masc)
        return r

    ent.opt.step = paso_con_mascara
    val0 = ent.validar()
    print(f"    podado sin reajustar: val MSE {val0:.6e} | grupos que incumplen 2:4: {patron_ok(ent.modelo)}", flush=True)

    hist, mejor, mejor_ep, sin_mejora, seg_previos, e0 = [], float("inf"), 0, 0, 0.0, 1
    if reanudar and ruta_last.is_file():
        ck = torch.load(ruta_last, map_location=dev, weights_only=True)
        ent.modelo.load_state_dict(ck["modelo"])
        ent.opt.load_state_dict(ck["opt"])
        ent.sched.load_state_dict(ck["sched"])
        hist, mejor, mejor_ep = ck["hist"], ck["mejor"], ck["mejor_ep"]
        sin_mejora, seg_previos, e0 = ck["sin_mejora"], ck["segundos"], ck["epoca"] + 1
        print(f"    REANUDADO desde la época {ck['epoca']} (mejor val {mejor:.6e}, época {mejor_ep})", flush=True)
    t_ini = time.monotonic()
    parada = "epocas_max"
    if sin_mejora >= tr.PACIENCIA:
        e0, parada = tr.EPOCAS_MAX + 1, f"early_stopping (paciencia {tr.PACIENCIA})"
    for e in range(e0, tr.EPOCAS_MAX + 1):                      # misma lógica de parada que entrenar.entrenar()
        r = ent.epoca(e)
        lr = ent.opt.param_groups[0]["lr"]
        mejora = r["mse_val"] < mejor * (1.0 - tr.MEJORA_MIN)
        if mejora:
            mejor, mejor_ep, sin_mejora = r["mse_val"], e, 0
            tr.guardar_atomico(ent.modelo.state_dict(), ruta_best)
        else:
            sin_mejora += 1
        ent.sched.step(r["mse_val"])
        hist.append(dict(epoca=e, lr=lr, mejor=int(mejora), **{k: r[k] for k in
                    ("loss_train", "mse_train", "extra_train", "mse_val", "t_train_s", "t_epoca_s", "pasos", "muestras")}))
        print(f"época {e:3d}/{tr.EPOCAS_MAX} | mse train {r['mse_train']:.4e} | val mse {r['mse_val']:.4e}"
              f"{' *' if mejora else ''} | lr {lr:.1e} | {r['t_epoca_s']:.1f} s | 2:4 mal {patron_ok(ent.modelo)}",
              flush=True)
        tr.escribir_curva(hist, ruta_csv)
        segundos = seg_previos + (time.monotonic() - t_ini)
        tr.guardar_atomico({"modelo": ent.modelo.state_dict(), "opt": ent.opt.state_dict(),
                            "sched": ent.sched.state_dict(), "hist": hist, "mejor": mejor, "mejor_ep": mejor_ep,
                            "sin_mejora": sin_mejora, "epoca": e, "segundos": segundos}, ruta_last)
        if sin_mejora >= tr.PACIENCIA:
            parada = f"early_stopping (paciencia {tr.PACIENCIA})"
            break
    segundos = seg_previos + (time.monotonic() - t_ini)
    t_ep = [h["t_epoca_s"] for h in hist]
    resumen = {"version": VERSION, "version_entrenar": tr.VERSION, "run": run, "denso": denso.name, "seed": seed,
               "lr": tr.LR, "batch": tr.BATCH, "paciencia": tr.PACIENCIA, "epocas_max": tr.EPOCAS_MAX,
               "val_mse_podado_sin_reajustar": val0, "epocas_hechas": len(hist), "mejor_epoca": mejor_ep,
               "mejor_mse_val": mejor, "parada": parada, "segundos_reloj_total": round(segundos, 1),
               "segundos_por_epoca_media": round(sum(t_ep) / len(t_ep), 2) if t_ep else None,
               "mascara": "2:4 por magnitud en las Conv1d con canales de entrada múltiplos de 4 (18 capas), fija",
               "torch": torch.__version__, "git_commit": tr.git_commit()}
    DIR_ENT.mkdir(parents=True, exist_ok=True)
    ruta_json.write_text(json.dumps(resumen, indent=2, ensure_ascii=True) + "\n")
    print(f"RESUMEN {run}: épocas {len(hist)} | mejor val {mejor:.6e} (época {mejor_ep}) | {parada} | "
          f"{segundos / 3600:.2f} h", flush=True)
    return 0


def cargar_pth(ruta):
    m = pv.modelos.crear_modelo("unet64")
    m.load_state_dict(torch.load(ruta, map_location="cpu", weights_only=True))
    return m.eval()


def cmd_evaluar():
    print(f"[{VERSION}] evaluar | semillas {SEMILLAS}")
    part = {p: ev.cargar_particion(p) for p in ("val", "test")}
    filas, para3 = [], []
    for s in SEMILLAS:
        dens = cargar_pth(MO / "modelos" / f"unet64_no_s{s}.pth")
        bruto = cargar_pth(MO / "modelos" / f"unet64_no_s{s}.pth")
        aplicar(bruto, mascaras(bruto))
        ft = cargar_pth(MO / "modelos" / f"{run_ft(s)}.pth")
        malos = patron_ok(ft)
        print(f"\n=== semilla {s} | patrón 2:4 del reajustado: {malos} grupos incumplen")
        if malos:
            print("PARA: el modelo reajustado no cumple el patrón 2:4.")
            return 3
        for p, (x, y, _, grupos) in part.items():
            mets = {nom: calidad.metricas_por_ejemplo(pv.salida_gpu(m, x), y, x)
                    for nom, m in (("denso", dens), ("bruto", bruto), ("ft", ft))}
            for g, masc in grupos:
                ref_m = float(np.mean(mets["denso"]["mejora_snr_db"][masc]))
                ref_p = float(np.mean(mets["denso"]["psnr_db"][masc]))
                for nom in ("bruto", "ft"):
                    mj = float(np.mean(mets[nom]["mejora_snr_db"][masc]))
                    ps = float(np.mean(mets[nom]["psnr_db"][masc]))
                    filas.append({"fecha": pv.ahora(), "run": run_ft(s), "seed": s, "variante": nom, "particion": p,
                                  "snr_grupo": g, "n": int(masc.sum()), "mejora_denso_db": f"{ref_m:.4f}",
                                  "mejora_db": f"{mj:.4f}", "perdida_db": f"{ref_m - mj:+.4f}",
                                  "psnr_denso_db": f"{ref_p:.4f}", "psnr_db": f"{ps:.4f}",
                                  "perdida_psnr_db": f"{ref_p - ps:+.4f}",
                                  "mse_media": f"{float(np.mean(mets[nom]['mse'][masc])):.6e}",
                                  "std_mejora_db": f"{float(np.std(mets[nom]['mejora_snr_db'][masc])):.4f}",
                                  "version": VERSION})
                    if g == "todos":
                        print(f"    {p:4s} {nom:5s}: L {ref_m - mj:+.4f} dB | PSNR {ref_p - ps:+.4f} dB")
                        if nom == "ft" and p == "test" and ref_p - ps > 0.5:
                            para3.append(f"semilla {s}: {ref_p - ps:+.3f} dB")
    pv.reemplazar(CSV_FT, filas, ("run", "variante", "particion", "snr_grupo"))
    ft_test = [float(f["perdida_db"]) for f in filas
               if f["variante"] == "ft" and f["particion"] == "test" and f["snr_grupo"] == "todos"]
    print(f"\n  L test tras el fine-tuning (3 semillas): media {np.mean(ft_test):+.4f} dB, "
          f"desviación {np.std(ft_test, ddof=1):.4f} dB")
    if para3:
        print("  PARADA 3: pérdida de PSNR > 0,5 dB frente al denso en " + "; ".join(para3))
    print(f"[{VERSION}] OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P4b etapa B1: fine-tuning con máscara 2:4 fija.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("entrenar")
    e.add_argument("--seed", type=int, required=True, choices=SEMILLAS)
    e.add_argument("--reanudar", action="store_true")
    sub.add_parser("evaluar")
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        print("PARA: CUDA no disponible")
        return 2
    return cmd_entrenar(a.seed, a.reanudar) if a.cmd == "entrenar" else cmd_evaluar()


if __name__ == "__main__":
    sys.exit(main())
