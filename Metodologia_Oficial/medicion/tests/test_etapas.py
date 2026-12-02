#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/tests/test_etapas.py   (VERSION_TEST = "P2-3d-v1")

  - TestLogicaSinGPU: torch falso que CUENTA las llamadas a synchronize(). Comprueba cuándo se
    sincroniza, qué se cronometra, la extrapolación de total_s y el esquema de etapas.csv.
  - TestGPU: con la GPU real, una etapa con trabajo asíncrono debe medir el tiempo real de la GPU.

    cd Metodologia_Oficial/medicion && python3 tests/test_etapas.py -v
"""
import sys
import time
import types
import unittest
from pathlib import Path

VERSION_TEST = "P2-3d-v1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import medir  # noqa: E402


def _torch_falso():
    cuenta = {"sync": 0}

    def sincronizar():
        cuenta["sync"] += 1

    cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=sincronizar)
    return types.SimpleNamespace(cuda=cuda), cuenta


class TestLogicaSinGPU(unittest.TestCase):
    def setUp(self):
        medir._TORCH, self.cuenta = _torch_falso()

    def tearDown(self):
        medir._TORCH = None

    def test_cuando_se_sincroniza(self):
        # N = 3 y 10 llamadas: se cronometran las llamadas 0, 3, 6 y 9 (cuatro).
        # sync = 1 (entrar) + 2 x 4 (entrar y salir de cada etapa medida) + 1 (salir) = 10
        with medir.Etapas("train", sync_cada=3) as et:
            for _ in range(10):
                with et.etapa("forward"):
                    pass
        self.assertEqual(self.cuenta["sync"], 10)
        self.assertEqual(et.llamadas(), {"forward": 10})
        f = [x for x in et.resumen() if x["etapa"] == "forward"][0]
        self.assertEqual(f["n"], 4)

    def test_n_igual_1_mide_todo(self):
        with medir.Etapas("train", sync_cada=1) as et:
            for _ in range(7):
                with et.etapa("backward"):
                    pass
        f = [x for x in et.resumen() if x["etapa"] == "backward"][0]
        self.assertEqual(f["n"], 7)
        self.assertEqual(self.cuenta["sync"], 1 + 14 + 1)

    def test_total_exacto_con_n_1(self):
        with medir.Etapas("train", sync_cada=1) as et:
            for _ in range(20):
                with et.etapa("forward"):
                    time.sleep(0.003)
                with et.etapa("backward"):
                    time.sleep(0.006)
        c = et.cuadre()
        self.assertLess(abs(c["desviacion_pct"]), 5.0, c)
        fw = [x for x in et.resumen() if x["etapa"] == "forward"][0]
        self.assertTrue(3.0 <= fw["media_ms"] < 6.0, fw["media_ms"])
        self.assertAlmostEqual(fw["total_s"], 20 * fw["media_ms"] / 1000.0, places=9)

    def test_extrapolacion_con_n_mayor_que_1(self):
        with medir.Etapas("train", sync_cada=5) as et:
            for _ in range(50):
                with et.etapa("forward"):
                    time.sleep(0.004)
                with et.etapa("optim_step"):
                    time.sleep(0.002)
        fw = [x for x in et.resumen() if x["etapa"] == "forward"][0]
        self.assertEqual(fw["n"], 10)                                  # 50 llamadas / 5
        self.assertAlmostEqual(fw["total_s"], fw["media_ms"] * 50 / 1000.0, places=9)
        self.assertLess(abs(et.cuadre()["desviacion_pct"]), 5.0, et.cuadre())

    def test_cuadre_solo_es_comparable_con_n_1(self):
        """D20: con N > 1 el cuadre existe pero se marca como no comparable (sesgo medido en 3c: +37 %)."""
        for n, esperado in ((1, True), (2, False), (10, False)):
            with medir.Etapas("train", sync_cada=n) as et:
                with et.etapa("forward"):
                    pass
            self.assertEqual(et.cuadre()["comparable"], esperado, n)

    def test_esquema_exacto_y_fila_total(self):
        with medir.Etapas("infer", sync_cada=1) as et:
            with et.etapa("preproceso"):
                time.sleep(0.002)
            with et.etapa("inferencia"):
                time.sleep(0.004)
            with et.etapa("postproceso"):
                time.sleep(0.001)
        filas = et.filas_etapas("run_demo")
        self.assertEqual(len(filas), 4)
        for f in filas:
            self.assertEqual(list(f.keys()), medir.COLUMNAS_ETAPAS)
            self.assertEqual(f["run_id"], "run_demo")
            self.assertEqual(f["fase"], "infer")
        total = filas[-1]
        self.assertEqual(total["etapa"], medir.ETAPA_TOTAL)
        self.assertEqual(total["porcentaje_total"], 100.0)
        self.assertAlmostEqual(total["total_s"], et.total_s)
        self.assertAlmostEqual(sum(f["porcentaje_total"] for f in filas[:-1]), 100.0, delta=8.0)
        self.assertEqual(et.avisos, [])

    def test_percentiles_ordenados(self):
        with medir.Etapas("train", sync_cada=1) as et:
            for i in range(40):
                with et.etapa("forward"):
                    time.sleep(0.001 + 0.0002 * (i % 7))
        f = [x for x in et.resumen() if x["etapa"] == "forward"][0]
        self.assertLessEqual(f["p50_ms"], f["p95_ms"])

    def test_no_se_pueden_anidar(self):
        with medir.Etapas("train", sync_cada=1) as et:
            with et.etapa("forward"):
                with self.assertRaises(RuntimeError):
                    with et.etapa("backward"):
                        pass
            with et.etapa("backward"):      # el estado quedó limpio
                pass

    def test_excepcion_no_corrompe(self):
        with medir.Etapas("train", sync_cada=1) as et:
            with self.assertRaises(ZeroDivisionError):
                with et.etapa("forward"):
                    1 / 0
            with et.etapa("forward"):
                pass
        f = [x for x in et.resumen() if x["etapa"] == "forward"][0]
        self.assertEqual(f["n"], 1)         # la llamada fallida no cuenta como medida

    def test_etapa_no_canonica_avisa(self):
        with medir.Etapas("train", sync_cada=1) as et:
            with et.etapa("mi_etapa"):
                pass
        self.assertEqual(et.avisos, ["etapa_no_canonica:mi_etapa"])

    def test_argumentos_invalidos(self):
        with self.assertRaises(ValueError):
            medir.Etapas("otra")
        with self.assertRaises(ValueError):
            medir.Etapas("train", sync_cada=0)

    def test_resumen_exige_context_manager(self):
        et = medir.Etapas("train")
        with self.assertRaises(RuntimeError):
            et.resumen()

    def test_medir_etapas_atajo(self):
        with medir.medir_etapas("infer", 2) as et:
            with et.etapa("inferencia"):
                pass
        self.assertEqual(et.sync_cada, 2)


def _hay_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@unittest.skipUnless(_hay_gpu(), "necesita torch con CUDA (Jetson)")
class TestGPU(unittest.TestCase):
    def setUp(self):
        medir._TORCH = None

    def test_la_etapa_mide_el_tiempo_real_de_la_gpu(self):
        import torch
        a = torch.randn(2048, 2048, device="cuda")
        b = torch.randn(2048, 2048, device="cuda")
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(5):
            a @ b
        e1.record()
        torch.cuda.synchronize()
        gpu_ms = e0.elapsed_time(e1)

        with medir.Etapas("infer", sync_cada=1) as et:
            for _ in range(5):
                with et.etapa("inferencia"):
                    for _ in range(5):
                        a @ b
        f = [x for x in et.resumen() if x["etapa"] == "inferencia"][0]
        print(f"\n   5 matmul 2048: eventos {gpu_ms:.2f} ms | etapa (sync_cada=1) {f['media_ms']:.2f} ms")
        self.assertGreater(f["media_ms"], 0.8 * gpu_ms)        # no mide solo el tiempo de encolar
        self.assertLess(f["media_ms"], 1.3 * gpu_ms)


if __name__ == "__main__":
    print(f"test_etapas.py {VERSION_TEST} · medir.py {medir.VERSION}")
    unittest.main()
