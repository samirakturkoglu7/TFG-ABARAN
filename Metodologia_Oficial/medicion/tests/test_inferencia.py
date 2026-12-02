#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/tests/test_inferencia.py   (VERSION_TEST = "P2-3d-v1")

Dos grupos de pruebas de medir_inferencia:
  - TestLogicaSinGPU: usa un "torch" falso (eventos con perf_counter). Comprueba la LÓGICA de los
    bucles (iteraciones mínimas, duración mínima, tope de tiempo, modos). Corre en cualquier PC.
  - TestGPU: usa torch y la GPU reales. Solo corre en la Jetson (se salta si no hay CUDA).

    cd Metodologia_Oficial/medicion && python3 tests/test_inferencia.py -v
"""
import math
import sys
import time
import types
import unittest
from pathlib import Path

VERSION_TEST = "P2-3d-v1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import medir  # noqa: E402
from _falsos import SamplerFalso  # noqa: E402


def medir_sin_perfil(*a, **k):
    """medir_inferencia sin comprobar el perfil ni esperar al enfriamiento, con un sampler falso."""
    k.setdefault("verificar_perfil", False)
    k.setdefault("enfriar", False)
    k.setdefault("colchon_s", 0.05)
    k.setdefault("min_calent_s", 0.0)
    k.setdefault("sampler", SamplerFalso())
    return medir.medir_inferencia(*a, **k)


# ----------------------------------------------------------------------------
# torch falso: lo mínimo que usa medir_inferencia
# ----------------------------------------------------------------------------
class _EventoFalso:
    def __init__(self, enable_timing=False):
        self.t = None

    def record(self):
        self.t = time.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, otro):
        return (otro.t - self.t) * 1000.0


from _falsos import torch_falso as _torch_falso  # noqa: E402


def _ctx(batch=1):
    return medir.ContextoMedida(fase="infer", modelo="falso", tamano_bc=None, kd=None, runtime="pytorch",
                                precision="fp32", batch=batch, repeticion=1, seed=1)


def _dormir(seg):
    return lambda: time.sleep(seg)


class TestEstadisticas(unittest.TestCase):
    def test_valores_conocidos(self):
        e = medir._estadisticas([float(i) for i in range(1, 101)])
        self.assertAlmostEqual(e["media"], 50.5)
        self.assertAlmostEqual(e["p50"], 50.5)
        self.assertAlmostEqual(e["p95"], 95.05)
        self.assertAlmostEqual(e["p99"], 99.01)
        self.assertAlmostEqual(e["std"], 29.011491975882016, places=9)   # ddof = 1
        self.assertEqual((e["min"], e["max"]), (1.0, 100.0))

    def test_un_solo_dato(self):
        e = medir._estadisticas([3.0])
        self.assertEqual((e["media"], e["std"], e["p99"]), (3.0, 0.0, 3.0))


class TestLogicaSinGPU(unittest.TestCase):
    def setUp(self):
        medir._TORCH = _torch_falso()

    def tearDown(self):
        medir._TORCH = None

    def test_ambos_cumple_iteraciones_y_duracion(self):
        r = medir_sin_perfil(_dormir(0.002), _ctx(), modo="ambos", calentamiento=5,
                                   min_iter=30, min_seg=0.4)
        self.assertGreaterEqual(r.n_iter, 30)
        self.assertGreaterEqual(r.dur_lat_s, 0.4)
        self.assertGreaterEqual(r.n_iter_thr, 30)
        self.assertGreaterEqual(r.dur_thr_s, 0.4)
        self.assertEqual(r.avisos, [])
        self.assertTrue(1.9 < r.lat_media_ms < 8.0, r.lat_media_ms)
        self.assertLessEqual(r.lat_p50_ms, r.lat_p95_ms)
        self.assertLessEqual(r.lat_p95_ms, r.lat_p99_ms)
        self.assertLessEqual(r.lat_p99_ms, r.lat_max_ms)
        self.assertLessEqual(r.lat_min_ms, r.lat_p50_ms)
        self.assertTrue(80 < r.throughput_mps < 520, r.throughput_mps)
        t0, t1 = r.t_lat
        self.assertAlmostEqual(t1 - t0, r.dur_lat_s, places=6)
        self.assertLess(r.t_lat[1], r.t_thr[0] + 1e-6)              # primero la pasada de latencia

    def test_manda_el_minimo_de_iteraciones(self):
        r = medir_sin_perfil(_dormir(0.02), _ctx(), modo="latencia", calentamiento=0,
                                   min_iter=30, min_seg=0.1)
        self.assertGreaterEqual(r.n_iter, 30)
        self.assertGreater(r.dur_lat_s, 0.5)                        # 30 x 20 ms

    def test_manda_la_duracion_minima(self):
        r = medir_sin_perfil(_dormir(0.001), _ctx(), modo="latencia", calentamiento=0,
                                   min_iter=10, min_seg=0.5)
        self.assertGreaterEqual(r.dur_lat_s, 0.5)
        self.assertGreater(r.n_iter, 100)

    def test_throughput_amplia_bloques_hasta_cumplir(self):
        r = medir_sin_perfil(_dormir(0.001), _ctx(batch=4), modo="throughput", calentamiento=0,
                                   min_iter=5, min_seg=0.5)
        self.assertGreaterEqual(r.dur_thr_s, 0.5)
        self.assertGreaterEqual(r.n_iter_thr, 5)
        self.assertTrue(500 < r.throughput_mps < 4100, r.throughput_mps)   # 4 muestras cada >= 1 ms
        self.assertIsNone(r.lat_media_ms)                                   # modo solo throughput

    def test_solo_latencia_no_rellena_throughput(self):
        r = medir_sin_perfil(_dormir(0.001), _ctx(), modo="latencia", calentamiento=0,
                                   min_iter=10, min_seg=0.1)
        self.assertIsNone(r.throughput_mps)
        self.assertIsNone(r.n_iter_thr)
        self.assertIsNotNone(r.lat_p99_ms)

    def test_tope_de_tiempo_avisa(self):
        t0 = time.monotonic()
        r = medir_sin_perfil(_dormir(0.05), _ctx(), modo="latencia", calentamiento=0,
                                   min_iter=500, min_seg=1.0, max_seg=0.6)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertLess(r.n_iter, 500)
        self.assertIn("iter_insuficientes_lat", r.avisos)

    def test_tope_de_tiempo_throughput(self):
        r = medir_sin_perfil(_dormir(0.05), _ctx(), modo="throughput", calentamiento=0,
                                   min_iter=500, min_seg=1.0, max_seg=0.6)
        self.assertIn("iter_insuficientes_thr", r.avisos)

    def test_guardar_latencias_crudas(self):
        r = medir_sin_perfil(_dormir(0.001), _ctx(), modo="latencia", calentamiento=0,
                                   min_iter=20, min_seg=0.1, guardar_lat=True)
        self.assertEqual(len(r.lat_ms), r.n_iter)

    def test_calentamiento_se_ejecuta_y_no_se_mide(self):
        llamadas = []
        r = medir_sin_perfil(lambda: llamadas.append(1), _ctx(), modo="latencia", calentamiento=50,
                                   min_iter=20, min_seg=0.0)
        self.assertEqual(len(llamadas), 50 + r.n_iter)

    def test_calentamiento_por_tiempo(self):
        # D30: la carga lleva encendida al menos min_calent_s antes de empezar a medir
        marcas = []
        r = medir_sin_perfil(lambda: (marcas.append(time.monotonic()), time.sleep(0.005)), _ctx(), modo="latencia",
                             calentamiento=0, min_calent_s=0.4, min_iter=20, min_seg=0.0)
        n_cal = len(marcas) - r.n_iter
        self.assertGreaterEqual(marcas[n_cal - 1] - marcas[0], 0.35)

    def test_modo_invalido(self):
        with self.assertRaises(ValueError):
            medir_sin_perfil(_dormir(0.001), _ctx(), modo="otro")

    def test_sin_cuda(self):
        t = _torch_falso()
        t.cuda.is_available = lambda: False
        medir._TORCH = t
        with self.assertRaises(RuntimeError):
            medir_sin_perfil(_dormir(0.001), _ctx())


def _hay_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@unittest.skipUnless(_hay_gpu(), "necesita torch con CUDA (Jetson)")
class TestGPU(unittest.TestCase):
    def setUp(self):
        medir._TORCH = None            # torch real
        import torch
        self.torch = torch
        torch.manual_seed(1)

    def _mlp(self, batch, d=1024, capas=4):
        torch = self.torch
        x = torch.randn(batch, d, device="cuda")
        ws = [torch.randn(d, d, device="cuda") / math.sqrt(d) for _ in range(capas)]

        def infer():
            with torch.no_grad():
                y = x
                for w in ws:
                    y = y @ w
        return infer

    def test_asincronia_sin_sync_es_mucho_menor(self):
        torch = self.torch
        a = torch.randn(2048, 2048, device="cuda")
        b = torch.randn(2048, 2048, device="cuda")
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            a @ b
        t_sin = time.perf_counter() - t0
        torch.cuda.synchronize()
        t_con = time.perf_counter() - t0
        print(f"\n   20 matmul 2048: sin sync {t_sin * 1000:.2f} ms | con sync {t_con * 1000:.2f} ms")
        self.assertLess(t_sin, 0.25 * t_con)

    def test_ambos_con_la_especificacion_completa(self):
        infer = self._mlp(batch=8)
        ctx = _ctx(batch=8)
        r = medir_sin_perfil(infer, ctx, modo="ambos")     # 50 calentamiento, >= 500 iter y >= 10 s
        print(f"\n   lat: {r.n_iter} it en {r.dur_lat_s:.1f} s, media {r.lat_media_ms:.3f} ms, "
              f"p50 {r.lat_p50_ms:.3f}, p99 {r.lat_p99_ms:.3f} | thr: {r.n_iter_thr} it en "
              f"{r.dur_thr_s:.1f} s -> {r.throughput_mps:.0f} muestras/s | sobrecoste wall {r.sobrecoste_wall_ms:+.3f} ms")
        self.assertGreaterEqual(r.n_iter, 500)
        self.assertGreaterEqual(r.dur_lat_s, 10.0)
        self.assertGreaterEqual(r.n_iter_thr, 500)
        self.assertGreaterEqual(r.dur_thr_s, 10.0)
        self.assertEqual(r.avisos, [])
        self.assertLessEqual(r.lat_p50_ms, r.lat_p95_ms)
        self.assertLessEqual(r.lat_p95_ms, r.lat_p99_ms)
        self.assertLessEqual(r.lat_p99_ms, r.lat_max_ms)
        self.assertGreater(r.lat_media_ms, 0)
        # throughput coherente con la latencia (sin sync por iteración no puede ser mucho peor ni 2x mejor)
        esperado = 1000.0 * ctx.batch / r.lat_media_ms
        self.assertTrue(0.8 * esperado <= r.throughput_mps <= 2.0 * esperado, (r.throughput_mps, esperado))

    def test_eventos_y_perf_counter_coinciden(self):
        infer = self._mlp(batch=32)
        r = medir_sin_perfil(infer, _ctx(batch=32), modo="latencia", calentamiento=50,
                                   min_iter=200, min_seg=2.0)
        rel = abs(r.sobrecoste_wall_ms) / r.lat_p50_ms
        print(f"\n   p50 eventos {r.lat_p50_ms:.3f} ms | p50 perf_counter {r.lat_wall_p50_ms:.3f} ms | "
              f"diferencia {r.sobrecoste_wall_ms:+.3f} ms ({rel * 100:.1f} %)")
        self.assertLess(rel, 0.25)


if __name__ == "__main__":
    print(f"test_inferencia.py {VERSION_TEST} · medir.py {medir.VERSION}")
    unittest.main()
