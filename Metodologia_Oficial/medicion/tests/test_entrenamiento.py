#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EXP-P2 · tests/test_entrenamiento.py (P2-4c-v1): medir_entrenamiento y reposo propio, con torch y sampler falsos.
    cd Metodologia_Oficial/medicion && python3 tests/test_entrenamiento.py -v"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import medir  # noqa: E402
from _falsos import SamplerFalso, torch_falso  # noqa: E402


def ctx():
    return medir.ContextoMedida(fase="train", modelo="falso", tamano_bc=None, kd=None, runtime="pytorch",
                                precision="fp32", batch=4, repeticion=1, seed=1)


def bucle_falso(pasos=40, dt=0.01):
    def b(et):
        for _ in range(pasos):
            if et is not None:
                with et.etapa("forward"):
                    time.sleep(dt / 2)
                with et.etapa("backward"):
                    time.sleep(dt / 2)
            else:
                time.sleep(dt)
    return b


class TestEntrenamiento(unittest.TestCase):
    def setUp(self):
        medir._TORCH = torch_falso()
        self.ant = medir.MIN_VENTANA_ENERGIA_S
        medir.MIN_VENTANA_ENERGIA_S = 0.2

    def tearDown(self):
        medir._TORCH = None
        medir.MIN_VENTANA_ENERGIA_S = self.ant

    def _medir(self, **kw):
        kw.setdefault("verificar_perfil", False)
        kw.setdefault("enfriar", False)
        kw.setdefault("colchon_s", 0.05)
        kw.setdefault("sampler", SamplerFalso(p_mw=6000.0))
        return medir.medir_entrenamiento(bucle_falso(), ctx(), n_muestras=160, n_pasos=40, **kw)

    def test_protocolo_dos_pasadas(self):
        r, et = self._medir(calentar_fn=lambda: time.sleep(0.01), min_calent_s=0.1)
        self.assertIsNotNone(et)
        self.assertEqual(et.sync_cada, 1)
        self.assertAlmostEqual(r.throughput_mps, 160 / r.dur_thr_s, places=6)
        self.assertAlmostEqual(r.lat_media_ms, r.dur_thr_s * 1000 / 40, places=6)
        self.assertEqual(r.n_iter_thr, 40)
        self.assertNotIn("sin_precalentamiento", r.avisos)
        self.assertAlmostEqual(r.p_media_w, 6.0, places=2)
        self.assertEqual(r.modo, "entrenamiento")

    def test_sin_calentar_avisa(self):
        r, _ = self._medir()
        self.assertIn("sin_precalentamiento", r.avisos)
        self.assertTrue(r.estado.startswith("AVISO") or r.estado.startswith("INVALIDA"))

    def test_calentamiento_dura_lo_pedido(self):
        marcas = []
        self._medir(calentar_fn=lambda: (marcas.append(time.monotonic()), time.sleep(0.01)), min_calent_s=0.3)
        self.assertGreaterEqual(marcas[-1] - marcas[0], 0.28)

    def test_sin_desglose(self):
        r, et = self._medir(desglose=False, calentar_fn=lambda: None, min_calent_s=0.0)
        self.assertIsNone(et)

    def test_error_en_el_bucle_es_abortada(self):
        def malo(et):
            raise ValueError("boom")
        r, _ = medir.medir_entrenamiento(malo, ctx(), 160, verificar_perfil=False, enfriar=False, colchon_s=0.05,
                                         sampler=SamplerFalso(), calentar_fn=lambda: None, min_calent_s=0.0)
        self.assertTrue(r.estado.startswith("ABORTADA:ValueError"), r.estado)

    def test_ventana_corta_es_invalida(self):
        medir.MIN_VENTANA_ENERGIA_S = 10.0
        r, _ = self._medir(calentar_fn=lambda: None, min_calent_s=0.0)
        self.assertIn("ventana_corta", r.estado)


class TestReposoPropio(unittest.TestCase):
    def test_registrar_y_leer(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "reposo_medir.csv"
            self.assertIsNone(medir._p_reposo_propio("7W", ruta))
            medir.registrar_reposo_propio("7W", 5.568, 1140, ruta)
            medir.registrar_reposo_propio("MAXN", 7.4, 1140, ruta)
            medir.registrar_reposo_propio("7W", 5.57, 1140, ruta)           # actualiza, no duplica
            self.assertAlmostEqual(medir._p_reposo_propio("7W", ruta), 5.57)
            self.assertAlmostEqual(medir._p_reposo_propio("MAXN", ruta), 7.4)
            self.assertEqual(len(ruta.read_text().strip().splitlines()), 3)

    def test_resolver_prefiere_el_propio(self):
        d1 = medir.RAIZ / "P1" / "perfiles"
        if not (d1 / "estado_7W.json").is_file():
            self.skipTest("faltan ficheros de P1")
        import json
        e = json.loads((d1 / "estado_7W.json").read_text())["efectivo"]
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "r.csv"
            p = medir.resolver_perfil(estricto=False, leer_estado_fn=lambda: e, env={}, ruta_reposo_propio=ruta)
            self.assertEqual(p.reposo_fuente, "P1")
            self.assertAlmostEqual(p.p_reposo_w, 5.6499, places=3)
            medir.registrar_reposo_propio("7W", 5.568, 10, ruta)
            p = medir.resolver_perfil(estricto=False, leer_estado_fn=lambda: e, env={}, ruta_reposo_propio=ruta)
            self.assertEqual(p.reposo_fuente, "propio")
            self.assertAlmostEqual(p.p_reposo_w, 5.568, places=3)


if __name__ == "__main__":
    unittest.main()
