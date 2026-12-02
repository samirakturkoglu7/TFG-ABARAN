#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/tests/test_parser.py   (VERSION_TEST = "P2-3a-v1")

Pruebas del parser de tegrastats, de la integral trapezoidal y del TegrastatsSampler.
No necesitan GPU: se pueden ejecutar en el PC y en la Jetson.

    cd Metodologia_Oficial/medicion && python3 tests/test_parser.py -v

Las pruebas con logs reales buscan los de P1 (P1/resultados/tegrastats/) y los del paso 1
(P2/resultados/entorno/). Si no están, esa prueba se SALTA (no falla).
Prueba con el tegrastats real de la Jetson (solo si se activa):  TFG_TEST_REAL=1 python3 tests/test_parser.py -v
"""
import glob
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

VERSION_TEST = "P2-3a-v1"
MEDICION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MEDICION))
import medir  # noqa: E402

RAIZ = MEDICION.parent

# Líneas REALES copiadas de los logs de P1 (con sudo) y del paso 1 (sin sudo)
L_P1_7W = ("12-01-2026 15:51:04 RAM 478/7620MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB) "
           "CPU [0%@960,0%@960,0%@960,0%@960,off,off] EMC_FREQ 0%@2133 GR3D_FREQ 0%@[407] "
           "NVDEC off NVJPG off NVJPG1 off VIC off OFA off APE 200 cpu@37.031C soc2@37.218C "
           "soc0@37.312C gpu@39.031C tj@39.031C soc1@36.75C VDD_IN 5689mW/5709mW "
           "VDD_CPU_GPU_CV 520mW/520mW VDD_SOC 3040mW/3040mW")
L_P1_MAXN = ("12-01-2026 16:01:37 RAM 475/7620MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB) "
             "CPU [8%@1728,0%@1728,0%@1728,0%@1728,0%@1728,0%@1728] EMC_FREQ 0%@3199 "
             "GR3D_FREQ 0%@[1019] NVDEC off NVJPG off NVJPG1 off VIC off OFA off APE 200 "
             "cpu@38.375C soc2@38.625C soc0@38.406C gpu@40.562C tj@40.562C soc1@37.75C "
             "VDD_IN 7463mW/7467mW VDD_CPU_GPU_CV 1642mW/1644mW VDD_SOC 3605mW/3606mW")
L_NOSUDO = ("12-02-2026 10:58:05 RAM 1566/7620MB (lfb 5x4MB) SWAP 0/3810MB (cached 0MB) "
            "CPU [11%@729,0%@729,30%@729,18%@960,off,off] GR3D_FREQ 32% cpu@42.375C "
            "soc2@43.093C soc0@42.468C gpu@44.625C tj@44.625C soc1@42.093C "
            "VDD_IN 3489mW/3503mW VDD_CPU_GPU_CV 445mW/459mW VDD_SOC 1095mW/1108mW")
L_ENTERA = ("12-01-2026 10:00:00 RAM 500/7620MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB) "
            "CPU [0%@960,off] GR3D_FREQ 0% cpu@37C gpu@39C tj@39C "
            "VDD_IN 5000mW/5000mW VDD_CPU_GPU_CV 500mW/500mW VDD_SOC 1000mW/1000mW")


class TestParserLinea(unittest.TestCase):
    def test_p1_con_sudo_7w(self):
        m = medir.parsear_linea(L_P1_7W)
        self.assertEqual((m.ram_usada_mb, m.ram_total_mb, m.swap_usada_mb), (478, 7620, 0))
        self.assertEqual(len(m.cpu), 6)
        self.assertEqual(m.cpu[0], (0.0, 960))
        self.assertIsNone(m.cpu[4])
        self.assertIsNone(m.cpu[5])
        self.assertEqual((m.emc_pct, m.emc_mhz), (0.0, 2133))
        self.assertEqual((m.gr3d_pct, m.gr3d_mhz), (0.0, 407))
        self.assertAlmostEqual(m.temp_c["soc1"], 36.75)
        self.assertAlmostEqual(m.temp_c["tj"], 39.031)
        self.assertEqual(m.temp_max_c(), 39.031)
        self.assertEqual(m.fecha_txt, "12-01-2026 15:51:04")

    def test_valor_instantaneo_frente_a_media(self):
        m = medir.parsear_linea(L_P1_7W)
        self.assertEqual(m.p_mw["VDD_IN"], 5689)              # instantáneo (el que se usa)
        self.assertEqual(m.p_media_acum_mw["VDD_IN"], 5709)   # media acumulada (NO se usa)
        self.assertEqual(m.p_mw["VDD_CPU_GPU_CV"], 520)
        self.assertEqual(m.p_mw["VDD_SOC"], 3040)

    def test_maxn_seis_nucleos(self):
        m = medir.parsear_linea(L_P1_MAXN)
        self.assertEqual(sum(1 for c in m.cpu if c), 6)
        self.assertEqual(m.cpu[0], (8.0, 1728))
        self.assertEqual(m.gr3d_mhz, 1019)
        self.assertEqual(m.emc_mhz, 3199)

    def test_sin_sudo_campos_ausentes(self):
        m = medir.parsear_linea(L_NOSUDO)
        self.assertIsNone(m.emc_pct)
        self.assertIsNone(m.emc_mhz)
        self.assertEqual(m.gr3d_pct, 32.0)
        self.assertIsNone(m.gr3d_mhz)
        self.assertEqual(m.p_mw["VDD_IN"], 3489)
        self.assertEqual(m.cpu[3], (18.0, 960))

    def test_temperaturas_sin_decimales(self):
        m = medir.parsear_linea(L_ENTERA)
        self.assertEqual(m.temp_c, {"cpu": 37.0, "gpu": 39.0, "tj": 39.0})
        self.assertEqual(m.cpu, [(0.0, 960), None])

    def test_lineas_que_no_son_datos(self):
        for basura in ["", "   ", "# EXP-P1 reposo perfil=7W", "#     PID COMMAND         %CPU",
                       "sudo: a password is required", "Usage: tegrastats [-option]",
                       "12-01-2026 15:51:04 RAM 478/7620MB sin raíles"]:
            self.assertIsNone(medir.parsear_linea(basura), basura)


def _logs(patron):
    return sorted(glob.glob(str(RAIZ / patron)))


class TestLogsReales(unittest.TestCase):
    def _comprobar(self, patron, nucleos_activos=None, con_emc=None):
        rutas = _logs(patron)
        if not rutas:
            self.skipTest(f"no hay logs para {patron}")
        ruta = rutas[0]
        with open(ruta, encoding="utf-8", errors="replace") as fh:
            datos = [l for l in fh if l.strip() and not l.startswith("#")]
        ms = medir.leer_log(ruta)
        self.assertEqual(len(ms), len(datos), "alguna línea real no se ha interpretado")
        self.assertTrue(all("VDD_IN" in m.p_mw and m.p_mw["VDD_IN"] > 0 for m in ms))
        if nucleos_activos is not None:
            self.assertTrue(all(sum(1 for c in m.cpu if c) == nucleos_activos for m in ms))
        if con_emc is not None:
            self.assertEqual(all(m.emc_mhz is not None for m in ms), con_emc)
        return ms

    def test_p1_7w(self):
        ms = self._comprobar("P1/resultados/tegrastats/reposo_7W_r1_*.log", nucleos_activos=4, con_emc=True)
        self.assertEqual({m.emc_mhz for m in ms}, {2133})

    def test_p1_maxn(self):
        ms = self._comprobar("P1/resultados/tegrastats/reposo_MAXN_r1_*.log", nucleos_activos=6, con_emc=True)
        self.assertEqual({m.emc_mhz for m in ms}, {3199})

    def test_paso1_con_sudo(self):
        self._comprobar("P2/resultados/entorno/tegrastats_sudo_*.log", nucleos_activos=4, con_emc=True)

    def test_paso1_sin_sudo(self):
        ms = self._comprobar("P2/resultados/entorno/tegrastats_nosudo_*.log", nucleos_activos=4, con_emc=False)
        # la media acumulada debe diferir del instantáneo en alguna línea (si no, serían lo mismo)
        self.assertTrue(any(m.p_mw["VDD_IN"] != m.p_media_acum_mw["VDD_IN"] for m in ms))

    def test_escalon_de_40mw_en_reposo_p1(self):
        rutas = _logs("P1/resultados/tegrastats/reposo_7W_r1_*.log")
        if not rutas:
            self.skipTest("sin log de P1")
        v = sorted({m.p_mw["VDD_IN"] for m in medir.leer_log(rutas[0])})
        saltos = {b - a for a, b in zip(v, v[1:])}
        self.assertTrue(saltos <= {40, 41, 80, 81}, f"saltos inesperados: {saltos}")


class TestLeerLogPropio(unittest.TestCase):
    def test_prefijo_y_sin_prefijo(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "x.log"
            ruta.write_text("# cabecera\n"
                            f"100.000000\t{L_P1_7W}\n"
                            f"100.110000\t{L_P1_MAXN}\n"
                            f"{L_NOSUDO}\n", encoding="utf-8")
            ms = medir.leer_log(ruta)
            self.assertEqual(len(ms), 3)
            self.assertEqual((ms[0].t, ms[1].t), (100.0, 100.11))
            self.assertIsNone(ms[2].t)


class TestTrapecio(unittest.TestCase):
    def test_potencia_constante_es_P_por_T(self):
        t = [0.0, 0.11, 0.25, 0.30, 0.52, 1.0, 3.0, 7.7, 10.0, 10.5]
        p = [5000.0] * len(t)
        e, cob = medir.integrar_trapecio(t, p, 0.0, 10.0)
        self.assertAlmostEqual(e, 50000.0, places=6)           # 5000 mW x 10 s = 50000 mJ
        e2, _ = medir.integrar_trapecio(t, p, 1.234, 9.876)     # ventana con bordes interpolados
        self.assertAlmostEqual(e2, 5000.0 * (9.876 - 1.234), places=6)

    def test_rampa_lineal_exacta(self):
        t = [0.0, 0.4, 1.0, 2.5, 6.0, 9.0, 10.0, 11.0]          # muestreo irregular
        p = [1000.0 * x for x in t]                              # P(t) = 1000 t mW
        e, _ = medir.integrar_trapecio(t, p, 2.0, 8.0)
        self.assertAlmostEqual(e, 500.0 * (8.0 ** 2 - 2.0 ** 2), places=6)   # 30000 mJ

    def test_desfase(self):
        t = [float(x) for x in range(0, 21)]
        p = [1000.0 * x for x in t]
        e0, _ = medir.integrar_trapecio(t, p, 2.0, 8.0)
        e1, _ = medir.integrar_trapecio(t, p, 2.0, 8.0, desfase_s=1.0)
        self.assertAlmostEqual(e1, 500.0 * (9.0 ** 2 - 3.0 ** 2), places=6)
        self.assertGreater(e1, e0)

    def test_ventana_fuera_de_las_muestras(self):
        t, p = [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]
        with self.assertRaises(ValueError):
            medir.integrar_trapecio(t, p, 0.5, 2.0)
        with self.assertRaises(ValueError):
            medir.integrar_trapecio(t, p, 1.0, 3.5)
        with self.assertRaises(ValueError):
            medir.integrar_trapecio(t, p, 2.0, 2.0)
        with self.assertRaises(ValueError):
            medir.integrar_trapecio([1.0], [1.0], 1.0, 1.0)

    def test_cobertura_con_hueco(self):
        t = [0.0, 0.1, 0.2, 0.3, 0.4, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0]   # hueco de 2 s
        p = [1000.0] * len(t)
        e, cob = medir.integrar_trapecio(t, p, 0.0, 3.0)
        self.assertAlmostEqual(e, 3000.0, places=6)             # el trapecio puentea el hueco
        self.assertAlmostEqual(cob, 1.0 - 2.0 / 3.0, places=6)  # pero la cobertura avisa
        _, cob_ok = medir.integrar_trapecio(t, p, 2.5, 3.0)
        self.assertAlmostEqual(cob_ok, 1.0, places=6)

    def test_marcas_decrecientes(self):
        with self.assertRaises(ValueError):
            medir.integrar_trapecio([0.0, 2.0, 1.0, 3.0], [1.0] * 4, 0.5, 2.5)


# ----------------------------------------------------------------------------
# Sampler con un "tegrastats" falso (un script de bash), para no depender de la Jetson
# ----------------------------------------------------------------------------
FALSO = r'''#!/bin/bash
# falso tegrastats: una línea cada ~0,1 s. FAKE_N líneas (por defecto, sin fin). FAKE_GAP=1: pausa de 1,2 s en la línea 10
N=${FAKE_N:-1000000}
for ((i=0;i<N;i++)); do
  echo "12-02-2026 10:00:00 RAM 500/7620MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB) CPU [0%@960,0%@960,0%@960,0%@960,off,off] GR3D_FREQ 0% cpu@40C soc2@40C soc0@40C gpu@40C tj@40C soc1@40C VDD_IN $((5000+(i%3)*40))mW/5000mW VDD_CPU_GPU_CV 500mW/500mW VDD_SOC 1000mW/1000mW"
  if [ "${FAKE_GAP:-0}" = "1" ] && [ "$i" = "10" ]; then sleep 1.2; fi
  sleep 0.1
done
'''


class TestSampler(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.exe = Path(self.d.name) / "tegrastats"     # mismo nombre: así lo ve pgrep -x
        self.exe.write_text(FALSO)
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR)
        self._env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        self.d.cleanup()

    def _sampler(self, **kw):
        return medir.TegrastatsSampler(binario=str(self.exe), **kw)

    def test_lee_marca_tiempos_y_escribe_log(self):
        import time
        log = Path(self.d.name) / "s.log"
        with self._sampler(ruta_log=log) as s:
            time.sleep(2.0)
            n = len(s.muestras)
            ts = [m.t for m in s.muestras]
            self.assertGreaterEqual(n, 14)
            self.assertLessEqual(n, 25)
            self.assertTrue(all(b >= a for a, b in zip(ts, ts[1:])), "marcas no monotónicas")
            self.assertTrue(8.0 <= s.tasa_efectiva() <= 10.5, s.tasa_efectiva())
            self.assertTrue(s.vivo())
            self.assertEqual(s.huecos(), [])
            t, p = s.serie("VDD_IN")
            e, cob = s.energia_mj(t[2], t[-3])
            self.assertAlmostEqual(cob, 1.0, places=6)
            self.assertTrue(5000 <= e / (t[-3] - t[2]) <= 5080)   # potencia media entre 5000 y 5080 mW
        self.assertFalse(s.vivo())
        releido = medir.leer_log(log)
        self.assertEqual(len(releido), len(s.muestras))
        self.assertTrue(all(m.t is not None for m in releido))
        s.stop()                                              # idempotente

    def test_detecta_huecos(self):
        import time
        os.environ["FAKE_GAP"] = "1"
        with self._sampler() as s:
            time.sleep(2.6)
            h = s.huecos()
            self.assertEqual(len(h), 1, h)
            self.assertGreater(h[0][1] - h[0][0], 1.0)
            self.assertEqual(s.resumen()["n_huecos"], 1)

    def test_detecta_que_tegrastats_muere(self):
        import time
        os.environ["FAKE_N"] = "5"
        with self._sampler() as s:
            time.sleep(1.2)
            self.assertFalse(s.vivo())
            self.assertEqual(len(s.muestras), 5)

    def test_segunda_instancia_es_error(self):
        with self._sampler():
            with self.assertRaises(medir.SamplerError):
                self._sampler().start()

    def test_binario_inexistente(self):
        with self.assertRaises(medir.SamplerError):
            medir.TegrastatsSampler(binario="/no/existe/tegrastats").start()

    def test_no_deja_procesos(self):
        with self._sampler():
            pass
        self.assertEqual(medir._pids_tegrastats(), [])


@unittest.skipUnless(os.environ.get("TFG_TEST_REAL") == "1", "solo en la Jetson: TFG_TEST_REAL=1")
class TestTegrastatsReal(unittest.TestCase):
    def test_real_sin_sudo(self):
        import time
        if medir._pids_tegrastats():
            self.skipTest("ya hay un tegrastats en marcha")
        with medir.TegrastatsSampler() as s:
            time.sleep(4.0)
            self.assertGreaterEqual(len(s.muestras), 25)
            self.assertTrue(8.0 <= s.tasa_efectiva() <= 10.5, s.tasa_efectiva())
            self.assertTrue(all(m.p_mw["VDD_IN"] > 500 for m in s.muestras))
            self.assertEqual(s.huecos(), [])


if __name__ == "__main__":
    print(f"test_parser.py {VERSION_TEST} · medir.py {medir.VERSION}")
    unittest.main()
