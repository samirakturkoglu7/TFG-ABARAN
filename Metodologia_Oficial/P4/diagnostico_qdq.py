#!/usr/bin/env python3
# VERSION: EXP-P4-diag-v1
"""
EXP-P4 - Paso 4b (diagnóstico, D95): ¿de dónde sale la pérdida de la cuantización explícita?

Todo en CPU con ONNX Runtime SIN optimizaciones de grafo (ORT_DISABLE_ALL): cuantización simulada "ideal"
(Q y DQ en coma flotante, convoluciones en FP32). No usa TensorRT ni la GPU; no mide tiempo; no usa test.
Referencia: el MISMO ONNX original en ONNX Runtime FP32 (≈ PyTorch FP32, Paso 3: dif. ≤ 5e-4).
Umbrales: los ya calculados en el Paso 4b (engines/calib/<run>_qdq_umbrales.json); no se recalcula nada.

(A) Modelo completo con Q/DQ, 3 calibradores, VALIDACIÓN completa (5000):
    L_ort = mejora SNR(ORT FP32) - mejora SNR(ORT Q/DQ). Se compara con la L de TensorRT del mismo ONNX Q/DQ
    (P4_calidad_variantes.csv). Si L_ort ≈ L_trt, la pérdida es del esquema de cuantización; si L_ort << L_trt,
    la pérdida extra la introduce la traducción a TensorRT.
(B) Sensibilidad, calibrador entropía, 1000 ejemplos de VALIDACIÓN (200 por tramo de SNR):
    todas | solo_pesos (23 pesos, activaciones en float) | solo_activaciones | solo_<nodo> (una convolución, sus
    activaciones y pesos) para las 23 convoluciones.
Salidas: P4/resultados/P4_diag_completo.csv, P4/resultados/P4_diag_sensibilidad.csv (reanudable: salta filas hechas).
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

DIR_P4 = Path(__file__).resolve().parent
MO = DIR_P4.parent
sys.path.insert(0, str(MO / "P3"))
sys.path.insert(0, str(DIR_P4))
import calidad  # noqa: E402
import construir_engines as ce  # noqa: E402

VERSION = "EXP-P4-diag-v1"
MODELOS = ("unet16_resp_a0.3_s1", "unet4_no_s3", "unet64_no_s2")
CALIBRADORES = ("minmax", "percentil", "entropia")
TRAMOS = ((0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0))
LOTE = 25
CSV_A = ce.RES / "P4_diag_completo.csv"
CSV_B = ce.RES / "P4_diag_sensibilidad.csv"


def tramos(s):
    return [(f"{lo:g}-{hi:g}", (s >= lo) & ((s <= hi) if k == 4 else (s < hi))) for k, (lo, hi) in enumerate(TRAMOS)]


def datos_val(n_por_tramo=None):
    x = np.load(MO / "datos" / "val_ruidosa.npy").astype(np.float32)
    y = np.load(MO / "datos" / "val_limpia.npy").astype(np.float32)
    s = np.load(MO / "datos" / "val_snr_db.npy").astype(np.float64)
    if n_por_tramo:
        idx = np.sort(np.concatenate([np.where(m)[0][:n_por_tramo] for _, m in tramos(s)]))
        x, y, s = x[idx], y[idx], s[idx]
    return x, y, s


def sesion(modelo_bytes):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(modelo_bytes, so, providers=["CPUExecutionProvider"])


def inferir(ses, x):
    return np.concatenate([ses.run(["salida"], {"entrada": x[i:i + LOTE]})[0] for i in range(0, len(x), LOTE)])


def qdq_parcial(modelo_onnx, umbrales, cal, act, pesos):
    """ONNX con Q/DQ solo en las convoluciones de índice en `act` (activación) y `pesos` (pesos). Mismo esquema que
    cuantizar_explicito.py (D94): activación por tensor T/127, pesos por canal max|w|/127."""
    import onnx_graphsurgeon as gs
    g = gs.import_onnx(modelo_onnx)
    convs = [n for n in g.nodes if n.op in ("Conv", "ConvTranspose")]
    for k, nodo in enumerate(convs):
        if k in act:
            x = nodo.inputs[0]
            s = max(umbrales[x.name][cal], 1e-12) / 127.0
            sc = gs.Constant(f"d_a{k}_s", np.array(s, np.float32))
            zp = gs.Constant(f"d_a{k}_z", np.array(0, np.int8))
            q = gs.Variable(f"d_a{k}_q", dtype=np.int8)
            dq = gs.Variable(f"d_a{k}_dq", dtype=np.float32)
            g.nodes += [gs.Node("QuantizeLinear", inputs=[x, sc, zp], outputs=[q]),
                        gs.Node("DequantizeLinear", inputs=[q, sc, zp], outputs=[dq])]
            nodo.inputs[0] = dq
        if k in pesos:
            w = nodo.inputs[1]
            eje = 0 if nodo.op == "Conv" else 1
            wv = np.asarray(w.values, np.float32)
            amax = np.abs(np.moveaxis(wv, eje, 0).reshape(wv.shape[eje], -1)).max(axis=1)
            ws = gs.Constant(f"d_w{k}_s", (np.maximum(amax, 1e-12) / 127.0).astype(np.float32))
            wz = gs.Constant(f"d_w{k}_z", np.zeros(wv.shape[eje], np.int8))
            q = gs.Variable(f"d_w{k}_q", dtype=np.int8)
            dq = gs.Variable(f"d_w{k}_dq", dtype=np.float32)
            g.nodes += [gs.Node("QuantizeLinear", attrs={"axis": eje}, inputs=[w, ws, wz], outputs=[q]),
                        gs.Node("DequantizeLinear", attrs={"axis": eje}, inputs=[q, ws, wz], outputs=[dq])]
            nodo.inputs[1] = dq
    g.cleanup().toposort()
    return gs.export_onnx(g).SerializeToString(), [n.name for n in convs]


def perdidas(y_ref, y_q, y, x, s):
    mr = calidad.metricas_por_ejemplo(y_ref, y, x)["mejora_snr_db"]
    mq = calidad.metricas_por_ejemplo(y_q, y, x)["mejora_snr_db"]
    out = {"todos": float(mr.mean() - mq.mean())}
    for g, m in tramos(s):
        out[g] = float(mr[m].mean() - mq[m].mean())
    return out


def ya_hechas(ruta, claves):
    if not ruta.is_file():
        return set()
    with open(ruta, newline="") as f:
        return {tuple(r[c] for c in claves) for r in csv.DictReader(f)}


def anadir(ruta, fila):
    nuevo = not ruta.is_file()
    with open(ruta, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fila.keys()))
        if nuevo:
            w.writeheader()
        w.writerow(fila)


def l_trt(run, cal):
    ruta = ce.RES / "P4_calidad_variantes.csv"
    if not ruta.is_file():
        return ""
    with open(ruta, newline="") as f:
        for r in csv.DictReader(f):
            if r["particion"] == "val" and r["engine"] == f"{run}_qdq-{cal}" and r["snr_grupo"] == "todos":
                return r["perdida_db"]
    return ""


def main():
    import onnx
    print(f"[{VERSION}] ONNX Runtime CPU, ORT_DISABLE_ALL (cuantización simulada ideal); validación")
    hechas_a = ya_hechas(CSV_A, ("run", "calibrador"))
    hechas_b = ya_hechas(CSV_B, ("run", "config"))
    xa, ya, sa = datos_val()
    xb, yb, sb = datos_val(200)
    print(f"    (A) {len(xa)} ejemplos | (B) {len(xb)} ejemplos (200 por tramo)")
    for run in MODELOS:
        ruta_onnx = MO / "modelos" / f"{run}.onnx"
        m = onnx.load(str(ruta_onnx))
        umb = json.loads((ce.ENGINES / "calib" / f"{run}_qdq_umbrales.json").read_text())["umbrales"]
        ses_ref = sesion(m.SerializeToString())
        t0 = time.monotonic()
        ref_a = inferir(ses_ref, xa)
        ref_b = inferir(ses_ref, xb)
        print(f"\n=== {run}: referencia ORT FP32 calculada ({time.monotonic() - t0:.0f} s)", flush=True)
        todas = set(range(23))
        # (A) modelo completo
        for cal in CALIBRADORES:
            if (run, cal) in hechas_a:
                print(f"  (A) {cal}: ya hecho")
                continue
            t0 = time.monotonic()
            mb, _ = qdq_parcial(m, umb, cal, todas, todas)
            L = perdidas(ref_a, inferir(sesion(mb), xa), ya, xa, sa)
            fila = {"run": run, "calibrador": cal, "L_ort_val_db": f"{L['todos']:+.4f}",
                    "L_trt_val_db": l_trt(run, cal), **{f"L_ort_{g}": f"{v:+.4f}" for g, v in L.items() if g != "todos"},
                    "n": len(xa), "version": VERSION}
            anadir(CSV_A, fila)
            print(f"  (A) {cal:10s} L_ORT {L['todos']:+.4f} dB | L_TensorRT {fila['L_trt_val_db']} dB "
                  f"| 16-20: {L['16-20']:+.4f} ({time.monotonic() - t0:.0f} s)", flush=True)
        # (B) sensibilidad con entropía
        _, nombres = qdq_parcial(m, umb, "entropia", set(), set())
        configs = [("todas", todas, todas), ("solo_pesos", set(), todas), ("solo_activaciones", todas, set())]
        configs += [(f"solo_{nombres[k]}", {k}, {k}) for k in range(len(nombres))]
        for nombre, act, pes in configs:
            if (run, nombre) in hechas_b:
                continue
            mb, _ = qdq_parcial(m, umb, "entropia", act, pes)
            L = perdidas(ref_b, inferir(sesion(mb), xb), yb, xb, sb)
            anadir(CSV_B, {"run": run, "config": nombre, "L_db": f"{L['todos']:+.4f}",
                           **{f"L_{g}": f"{v:+.4f}" for g, v in L.items() if g != "todos"},
                           "n": len(xb), "version": VERSION})
            print(f"  (B) {nombre:40s} L {L['todos']:+.4f} dB | 16-20 {L['16-20']:+.4f}", flush=True)
    print(f"\nescrito {CSV_A}\nescrito {CSV_B}\n[{VERSION}] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
