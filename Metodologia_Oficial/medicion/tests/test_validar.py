"""Tests de las partes puras de validar_p2.py (sin GPU): análisis de escalones, estadística e informe."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validar_p2 as v  # noqa: E402


def escalon_sintetico(retardo=0.3, tau_filtro=0.0, dt=0.1, t_on=10.0, t_off=20.0, fin=30.0, bajo=5000.0, alto=8000.0):
    """Señal con un retardo puro `retardo` y filtro de primer orden `tau_filtro`."""
    t, p, y = [], [], bajo
    k = 0
    while k * dt <= fin:
        x = k * dt
        objetivo = alto if t_on + retardo <= x < t_off + retardo else bajo
        y = objetivo if tau_filtro == 0 else y + (objetivo - y) * dt / tau_filtro
        t.append(x)
        p.append(y)
        k += 1
    return t, p


class TestEscalon(unittest.TestCase):
    def test_retardo_puro(self):
        t, p = escalon_sintetico(retardo=0.3)
        r = v.analizar_escalon(t, p, 10.0, (7.0, 9.8), (17.0, 19.8), True)
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["tau50_s"], 0.3, delta=0.06)
        self.assertAlmostEqual(r["salto_mw"], 3000.0, delta=1)

    def test_bajada(self):
        t, p = escalon_sintetico(retardo=0.3)
        r = v.analizar_escalon(t, p, 20.0, (17.0, 19.8), (27.0, 29.8), False)
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["tau50_s"], 0.3, delta=0.06)

    def test_filtro_primer_orden(self):
        t = [i * 0.1 for i in range(301)]
        p = [5000.0 if x < 10.0 else 5000.0 + 3000.0 * (1 - math.exp(-(x - 10.0) / 0.5)) for x in t]
        r = v.analizar_escalon(t, p, 10.0, (7.0, 9.8), (17.0, 19.8), True)
        self.assertAlmostEqual(r["tau50_s"], 0.5 * math.log(2), delta=0.06)

    def test_escalon_pequeno_no_vale(self):
        t, p = escalon_sintetico(alto=5300.0)
        r = v.analizar_escalon(t, p, 10.0, (7.0, 9.8), (17.0, 19.8), True)
        self.assertFalse(r["ok"])

    def test_ruido_no_cruza_falsamente(self):
        t = [i * 0.1 for i in range(300)]
        p = [5000.0 + (200.0 if i % 2 else -200.0) for i in range(300)]
        r = v.analizar_escalon(t, p, 10.0, (7.0, 9.8), (17.0, 19.8), True)
        self.assertFalse(r["ok"])


class TestEnergiaPulso(unittest.TestCase):
    def test_desfase_corrige_el_retardo(self):
        t, p = escalon_sintetico(retardo=0.3, dt=0.05)
        e_sin, e_ref = v.energia_neta_pulso(t, p, 10.0, 20.0, 5000.0, 0.0, margen_pre=1.0, margen_post=3.0)
        e_con, _ = v.energia_neta_pulso(t, p, 10.0, 20.0, 5000.0, 0.3, margen_pre=1.0, margen_post=3.0)
        self.assertAlmostEqual(e_ref, 3000.0 * 10.0, delta=3000 * 0.1)
        self.assertLess(abs(e_con / e_ref - 1), 0.01)
        self.assertGreater(abs(e_sin / e_ref - 1), 0.0)   # sin desfase hay error (~retardo/duración = 3 %... con signo)


class TestPrecalentamiento(unittest.TestCase):
    def test_error_baja_con_el_precalentamiento(self):
        # pulso de 6 s suavizado con una media móvil de 0,6 s: ventana que empieza con la carga recién encendida pierde energía
        dt, w = 0.02, 0.6
        n = int(30 / dt)
        crudo = [8000.0 if 10.0 <= i * dt < 16.0 else 5000.0 for i in range(n)]
        k = int(w / dt)
        p = [sum(crudo[max(0, i - k + 1):i + 1]) / len(crudo[max(0, i - k + 1):i + 1]) for i in range(n)]
        t = [i * dt for i in range(n)]
        e0 = v.error_precalentamiento(t, p, 10.0, 16.0, 5000.0, 0.0)
        e2 = v.error_precalentamiento(t, p, 10.0, 16.0, 5000.0, 2.0)
        self.assertLess(e0, -3.0)
        self.assertLess(abs(e2), 1.0)


class TestEstadistica(unittest.TestCase):
    def test_cv(self):
        self.assertAlmostEqual(v.cv_pct([10, 10, 10]), 0.0)
        self.assertAlmostEqual(v.cv_pct([9, 10, 11]), 10.0)

    def test_formato(self):
        self.assertEqual(v.f(None), "-")
        self.assertEqual(v.f(1.23456), "1.235")
        self.assertEqual(v.f(float("nan")), "nan")


class TestInforme(unittest.TestCase):
    def test_informe_solo_desde_json(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            res = v.nueva("a", "MAXN", "Repetibilidad", "CV < 5 %")
            v.tabla(res, "T", ["x", "y"], [[1, 2.5]])
            res["veredicto"] = "PASA"
            (d / "a_MAXN.json").write_text(json.dumps(res))
            for per, lat, p in (("7W", 10.0, 5.0), ("MAXN", 2.0, 9.0)):
                b = v.nueva("b", per, "Sensibilidad", "c")
                b["datos"] = {"lat_p50_ms": lat, "p_media_w": p, "energia_muestra_mj": lat * p}
                (d / f"b_{per}.json").write_text(json.dumps(b))
            (d / "b_comparacion.json").write_text(json.dumps(
                {"lat_7w": 10.0, "lat_maxn": 2.0, "razon_lat": 5.0, "p_7w": 5.0, "p_maxn": 9.0, "razon_p": 5 / 9,
                 "e_7w": 50.0, "e_maxn": 18.0, "veredicto": "PASA"}))
            ruta = v.generar_informe(d)
            txt = ruta.read_text()
            self.assertIn("Repetibilidad", txt)
            self.assertIn("2.500", txt)
            self.assertIn("| 7W y MAXN | **PASA** |", txt)
            self.assertEqual(txt.count("· Sensibilidad |"), 1)

    def test_comparar_b_detecta_fallo(self):
        with tempfile.TemporaryDirectory() as d:
            ant = v.DIR_SAL
            v.DIR_SAL = Path(d)
            try:
                for per, lat, p in (("7W", 1.0, 9.0), ("MAXN", 2.0, 5.0)):
                    b = v.nueva("b", per, "S", "c")
                    b["datos"] = {"lat_p50_ms": lat, "p_media_w": p, "energia_muestra_mj": 1.0}
                    v.guardar(b)
                cb = v.comparar_b()
                self.assertEqual(cb["veredicto"], "FALLA")
            finally:
                v.DIR_SAL = ant


class TestCarga(unittest.TestCase):
    def test_bloques_definidos(self):
        for b, ids in v.BLOQUES.items():
            for i in ids:
                self.assertIn(i, v.PRUEBAS)


if __name__ == "__main__":
    unittest.main()
