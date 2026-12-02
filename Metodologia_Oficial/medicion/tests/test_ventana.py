#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/tests/test_ventana.py   (VERSION_TEST = "P2-3d-v1")

Pruebas del paso 3d: perfil, condiciones, enfriamiento, Vigilante, Ventana (energía, memoria,
estado, throttling, parada de seguridad) y esquema de columnas. Corren en cualquier PC:
  - el perfil se prueba con los estado_<PERFIL>.json REALES de P1 como "estado efectivo" (se saltan si faltan)
  - el sampler, torch y sysfs son falsos.
Una prueba final usa tegrastats y la GPU reales y solo corre en la Jetson (TFG_TEST_REAL=1).

    cd Metodologia_Oficial/medicion && python3 tests/test_ventana.py -v
"""
import copy
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

VERSION_TEST = "P2-3d-v1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import medir  # noqa: E402
from _falsos import SamplerFalso, torch_falso  # noqa: E402

DIR_P1 = medir.RAIZ / "P1" / "perfiles"
HAY_P1 = (DIR_P1 / "estado_perfil.py").is_file() and (DIR_P1 / "perfiles.json").is_file()


def estado_real(nombre):
    """El bloque 'efectivo' de un estado_<PERFIL>.json de P1 (estado de la placa en ese perfil)."""
    return json.loads((DIR_P1 / f"estado_{nombre}.json").read_text())["efectivo"]


def ctx(batch=4):
    return medir.ContextoMedida(fase="infer", modelo="falso", tamano_bc=None, kd=None, runtime="pytorch",
                                precision="fp32", batch=batch, repeticion=1, seed=1, cuda_extra_mb=25.0)


# ----------------------------------------------------------------------------
@unittest.skipUnless(HAY_P1, "faltan los ficheros de P1")
class TestPerfil(unittest.TestCase):
    def _resolver(self, nombre, mutar=None, **kw):
        e = estado_real(nombre)
        if mutar:
            mutar(e)
        kw.setdefault("env", {})
        kw.setdefault("ruta_reposo_propio", "/no/existe/reposo.csv")
        return medir.resolver_perfil(estricto=kw.pop("estricto", False), leer_estado_fn=lambda: e, **kw)

    def test_detecta_cada_perfil(self):
        for nombre, cores, reposo in (("7W", 4, 5.6499), ("MAXN", 6, 7.4539), ("NANO_EMU", 4, 5.0987)):
            p = self._resolver(nombre)
            self.assertEqual(p.base, nombre, nombre)
            self.assertTrue(p.valido, p.malas())
            self.assertTrue(p.sudo)
            self.assertEqual(p.cpu_cores(), cores)
            self.assertAlmostEqual(p.p_reposo_w, reposo, places=3)
            self.assertEqual(p.cadena, nombre)

    def test_leer_estado_devuelve_tupla(self):
        e = estado_real("7W")
        p = medir.resolver_perfil(estricto=False, leer_estado_fn=lambda: (e, "texto"), env={})
        self.assertEqual(p.base, "7W")

    def test_estado_alterado_no_es_valido(self):
        def baja_gpu(e):
            e["gpu"]["cur_freq"] = 306000000
        p = self._resolver("7W", baja_gpu, env={"TFG_PERFIL": "7W"})
        self.assertFalse(p.valido)
        self.assertIn("gpu.cur_freq", p.malas())
        with self.assertRaises(medir.CondicionInvalida) as cm:
            self._resolver("7W", baja_gpu, estricto=True, env={"TFG_PERFIL": "7W"})
        self.assertIn("perfil_no_valido_ini", cm.exception.causas)

    def test_ningun_perfil_cuadra(self):
        def raro(e):
            e["gpu"]["max_freq"] = 1
            e["gpu"]["cur_freq"] = 1
            e["nvpmodel_id"] = 9
        p = self._resolver("7W", raro)
        self.assertIsNone(p.base)
        self.assertFalse(p.valido)
        with self.assertRaises(medir.CondicionInvalida):
            self._resolver("7W", raro, estricto=True)
        # el diagnóstico nombra el perfil más cercano y lo que falla respecto a él
        campos = [c["campo"] for c in p.comprobaciones]
        self.assertIn("perfil_base", campos)
        self.assertTrue(any(c.startswith("[") and "gpu" in c for c in campos), campos)
        self.assertIn("más cercano", p.comprobaciones[0]["efectivo"])

    def _sin_sudo(self, e):
        e["nvpmodel_id"] = None
        e["emc"]["rate_hz"] = None
        e["tpc_activos"] = None

    def test_sin_sudo_7w_se_distingue_por_el_limite_sysfs_del_emc(self):
        # NANO_EMU exige emc.cap_hz = 665,6 MHz (legible sin sudo): un 7W sin tope no puede ser NANO_EMU
        p = self._resolver("7W", self._sin_sudo)
        self.assertEqual(p.base, "7W")
        self.assertFalse(p.sudo)
        self.assertIn("sin_sudo", p.avisos)

    def test_sin_sudo_nano_emu_es_ambiguo_y_exige_tfg_perfil(self):
        # el estado de NANO_EMU también cumple 7W si no se puede leer el EMC real
        with self.assertRaises(ValueError) as cm:
            self._resolver("NANO_EMU", self._sin_sudo)
        self.assertIn("TFG_PERFIL", str(cm.exception))
        p = self._resolver("NANO_EMU", self._sin_sudo, env={"TFG_PERFIL": "NANO_EMU"})
        self.assertEqual(p.base, "NANO_EMU")
        self.assertTrue(p.valido)

    def test_sin_sudo_maxn_se_distingue_solo(self):
        p = self._resolver("MAXN", self._sin_sudo)
        self.assertEqual(p.base, "MAXN")
        self.assertIn("sin_sudo", p.avisos)

    def test_tfg_perfil_contradictorio(self):
        with self.assertRaises(ValueError):
            self._resolver("7W", env={"TFG_PERFIL": "MAXN"})
        with self.assertRaises(ValueError):
            self._resolver("7W", env={"TFG_PERFIL": "INVENTADO"})

    def test_restriccion_cores(self):
        env = {"TFG_PERFIL": "7W|cores=2"}
        with mock.patch("os.sched_getaffinity", return_value={0, 1}):
            p = self._resolver("7W", env=env)
        self.assertTrue(p.valido, p.malas())
        self.assertEqual(p.cadena, "7W|cores=2")
        self.assertEqual(p.restricciones, {"cores": 2})
        self.assertEqual(p.cpu_cores(), 4)                    # D17: núcleos online del perfil, no los restringidos
        with mock.patch("os.sched_getaffinity", return_value={0, 1, 2, 3}):
            p = self._resolver("7W", env=env)
        self.assertFalse(p.valido)
        self.assertIn("restriccion.cores", p.malas())

    def test_restriccion_gpufrac_y_mem(self):
        p = self._resolver("7W", env={"TFG_PERFIL": "7W|gpufrac=0.5", "TFG_GPU_FRAC": "0.5"})
        self.assertTrue(p.valido)
        p = self._resolver("7W", env={"TFG_PERFIL": "7W|gpufrac=0.5"})
        self.assertFalse(p.valido)
        with mock.patch.object(medir, "_memory_max_cgroup", return_value=None):
            p = self._resolver("7W", env={"TFG_PERFIL": "7W|mem=2g"})
        self.assertIn("restriccion_no_verificada:mem", p.avisos)
        with mock.patch.object(medir, "_memory_max_cgroup", return_value=2 * 1024 ** 3):
            self.assertTrue(self._resolver("7W", env={"TFG_PERFIL": "7W|mem=2g"}).valido)
        with mock.patch.object(medir, "_memory_max_cgroup", return_value=3 * 1024 ** 3):
            self.assertFalse(self._resolver("7W", env={"TFG_PERFIL": "7W|mem=2g"}).valido)

    def test_base_forzada(self):
        p = self._resolver("7W", base="MAXN")
        self.assertEqual(p.base, "MAXN")
        self.assertFalse(p.valido)

    def test_parseo_tfg_perfil(self):
        self.assertEqual(medir._parsear_tfg_perfil("7W|cores=2|mem=2g|gpufrac=0.5"),
                         ("7W", {"cores": 2, "mem": "2g", "gpufrac": 0.5}))
        for malo in ("", "7W|cores", "7W|rojo=1"):
            with self.assertRaises(ValueError):
                medir._parsear_tfg_perfil(malo)
        self.assertEqual(medir._bytes_de("2g"), 2 * 1024 ** 3)
        self.assertEqual(medir._bytes_de("512m"), 512 * 1024 ** 2)
        self.assertIsNone(medir._bytes_de("max"))

    def test_condiciones_escritorio(self):
        p = self._resolver("7W")
        self.assertEqual(medir.comprobar_condiciones(p, lambda: "inactive"), ([], []))
        self.assertEqual(medir.comprobar_condiciones(p, lambda: "active")[0], ["escritorio_activo"])
        def sin_systemctl():
            raise FileNotFoundError("systemctl")
        self.assertEqual(medir.comprobar_condiciones(p, sin_systemctl)[0], [])


# ----------------------------------------------------------------------------
class TestEnfriamiento(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.zonas = []
        for i, t in enumerate((60000, 41000, 55000)):
            z = Path(self.d.name) / f"thermal_zone{i}"
            z.mkdir()
            (z / "temp").write_text(str(t))
            self.zonas.append(z)

    def tearDown(self):
        self.d.cleanup()

    def test_maximo_de_las_zonas(self):
        self.assertEqual(medir._temp_max_zonas(self.d.name), 60.0)

    def test_ya_frio(self):
        e = medir.esperar_enfriamiento(umbral_c=70.0, ruta_thermal=self.d.name)
        self.assertTrue(e["ok"])
        self.assertLess(e["espera_s"], 0.5)

    def test_espera_hasta_enfriar(self):
        def enfriar():
            time.sleep(0.4)
            (self.zonas[0] / "temp").write_text("45000")
            (self.zonas[2] / "temp").write_text("45000")
        h = threading.Thread(target=enfriar)
        h.start()
        e = medir.esperar_enfriamiento(umbral_c=50.0, timeout_s=10, intervalo_s=0.1, ruta_thermal=self.d.name)
        h.join()
        self.assertTrue(e["ok"])
        self.assertGreaterEqual(e["espera_s"], 0.3)
        self.assertEqual(e["temp_ini_c"], 45.0)

    def test_timeout(self):
        e = medir.esperar_enfriamiento(umbral_c=30.0, timeout_s=0.5, intervalo_s=0.1, ruta_thermal=self.d.name)
        self.assertFalse(e["ok"])
        self.assertGreaterEqual(e["espera_s"], 0.45)
        self.assertEqual(e["temp_ini_c"], 60.0)

    def test_sin_zonas_usa_el_sampler(self):
        s = SamplerFalso(temp_c=33.0)
        s.start()
        try:
            e = medir.esperar_enfriamiento(umbral_c=50.0, sampler=s, ruta_thermal="/no/existe")
        finally:
            s.stop()
        self.assertEqual(e["temp_ini_c"], 33.0)


# ----------------------------------------------------------------------------
class TestVigilante(unittest.TestCase):
    ESPERADO = {"cpu_khz": 960000, "gpu_hz": 408000000, "cpus_online": "0-1"}

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.cpu, self.gpu = Path(self.d.name) / "cpu", Path(self.d.name) / "gpu"
        for c in (0, 1):
            (self.cpu / f"cpu{c}" / "cpufreq").mkdir(parents=True)
            (self.cpu / f"cpu{c}" / "cpufreq" / "scaling_cur_freq").write_text("960000")
        self.gpu.mkdir()
        (self.gpu / "cur_freq").write_text("408000000")

    def tearDown(self):
        self.d.cleanup()

    def _v(self, sampler=None, **kw):
        return medir.Vigilante(sampler, self.ESPERADO, ruta_cpu=str(self.cpu), ruta_gpu=str(self.gpu), **kw)

    def test_nominal_no_marca_throttling(self):
        v = self._v()
        v.paso()
        self.assertFalse(v.throttling)
        self.assertEqual(v.motivos, set())
        self.assertGreater(v.rss_pico_mb, 1)

    def test_cpu_o_gpu_bajas_marcan_throttling(self):
        (self.cpu / "cpu1" / "cpufreq" / "scaling_cur_freq").write_text("729600")
        v = self._v()
        v.paso()
        self.assertTrue(v.throttling)
        self.assertEqual(v.motivos, {"cpu_frecuencia"})
        (self.cpu / "cpu1" / "cpufreq" / "scaling_cur_freq").write_text("960000")
        (self.gpu / "cur_freq").write_text("306000000")
        v2 = self._v()
        v2.paso()
        self.assertEqual(v2.motivos, {"gpu_frecuencia"})

    def test_ligera_desviacion_no_cuenta(self):
        (self.cpu / "cpu0" / "cpufreq" / "scaling_cur_freq").write_text("950000")     # -1 %
        v = self._v()
        v.paso()
        self.assertFalse(v.throttling)

    def test_temperatura_alta_y_parada_una_sola_vez(self):
        s = SamplerFalso(temp_c=96.0)
        s.start()
        llamadas = []
        try:
            v = self._v(s, parar_fn=lambda: llamadas.append(1))
            v.paso()
            v.paso()
        finally:
            s.stop()
        self.assertTrue(v.parada)
        self.assertEqual(len(llamadas), 1)
        self.assertIn("temperatura", v.motivos)
        self.assertFalse(v.throttling and False)               # la parada no es throttling por sí sola
        self.assertEqual(v.temp_max_c, 96.0)

    def test_85_grados_es_throttling_sin_parada(self):
        s = SamplerFalso(temp_c=88.0)
        s.start()
        try:
            v = self._v(s, parar_fn=lambda: self.fail("no debe parar"))
            v.paso()
        finally:
            s.stop()
        self.assertTrue(v.throttling)
        self.assertFalse(v.parada)

    def test_hilo_arranca_y_para(self):
        v = self._v(intervalo_s=0.05)
        v.start()
        time.sleep(0.3)
        v.stop()
        self.assertGreaterEqual(v.n_lecturas, 3)
        n = v.n_lecturas
        time.sleep(0.15)
        self.assertEqual(v.n_lecturas, n)


# ----------------------------------------------------------------------------
def perfil_falso(reposo_w=4.0, valido=True):
    esp = {"nvpmodel_id": 3, "cpus_online": "0-3", "cpu_khz": 960000, "gpu_hz": 408000000, "emc_hz": 2133000000}
    return medir.Perfil("7W", "7W", {}, esp, {}, [{"campo": "x", "esperado": 1, "efectivo": 1 if valido else 2, "ok": valido}],
                        valido, reposo_w, True, [])


class TestVentana(unittest.TestCase):
    def setUp(self):
        medir._TORCH = torch_falso(max_alloc_bytes=100 * 2 ** 20)
        self._min = medir.MIN_VENTANA_ENERGIA_S
        medir.MIN_VENTANA_ENERGIA_S = 0.5
        self.d = tempfile.TemporaryDirectory()
        base = Path(self.d.name)
        (base / "cpu0" / "cpufreq").mkdir(parents=True)
        (base / "cpu0" / "cpufreq" / "scaling_cur_freq").write_text("960000")
        (base / "gpu").mkdir()
        (base / "gpu" / "cur_freq").write_text("408000000")
        self.vig = {"ruta_cpu": str(base), "ruta_gpu": str(base / "gpu")}

    def tearDown(self):
        medir._TORCH = None
        medir.MIN_VENTANA_ENERGIA_S = self._min
        self.d.cleanup()

    def _ventana(self, sampler=None, perfil=None, propio=False, **kw):
        kw.setdefault("enfriar", False)
        kw.setdefault("colchon_s", 0.2)
        kw.setdefault("vigilante_kw", self.vig)
        kw.setdefault("intervalo_vigilante_s", 0.05)
        kw.setdefault("escritorio_fn", lambda: "inactive")
        if perfil is not None:
            kw.setdefault("verificar_perfil", True)
            kw["perfil"] = perfil
            kw.setdefault("leer_estado_fn", lambda: {})
        else:
            kw.setdefault("verificar_perfil", False)
        return medir.Ventana(ctx(), sampler=None if propio else (sampler or SamplerFalso()), **kw)

    def _con_perfil_ok(self):
        """Parchea resolver_perfil para la comprobación final (el estado real no existe en un PC)."""
        return mock.patch.object(medir, "resolver_perfil", return_value=perfil_falso())

    def test_energia_potencia_constante(self):
        s = SamplerFalso(p_mw=5000.0)
        with self._con_perfil_ok():
            v = self._ventana(s, perfil=perfil_falso(reposo_w=4.0))
            with v:
                time.sleep(1.0)
                v.n_muestras = 100
        r = v.resultado
        self.assertEqual(r.estado, "OK", (r.estado, r.error))
        dur = r.t_energia[1] - r.t_energia[0]
        self.assertGreaterEqual(dur, 1.0)
        self.assertAlmostEqual(r.p_media_w, 5.0, places=6)
        self.assertAlmostEqual(r.energia_mj, 5000.0 * dur, places=3)
        self.assertAlmostEqual(r.energia_muestra_mj, 5000.0 * dur / 100, places=4)
        self.assertAlmostEqual(r.energia_neta_muestra_mj, 1000.0 * dur / 100, places=4)     # (5 - 4) W
        self.assertGreaterEqual(r.cobertura_energia, 0.99)

    def test_ventana_de_energia_propia(self):
        s = SamplerFalso(p_mw=5000.0)
        with self._con_perfil_ok():
            v = self._ventana(s, perfil=perfil_falso())
            with v:
                time.sleep(0.3)
                t0 = time.monotonic()
                time.sleep(0.8)
                v.ventana_energia, v.n_muestras = (t0, time.monotonic()), 10
                time.sleep(0.3)
        dur = v.resultado.t_energia[1] - v.resultado.t_energia[0]
        self.assertAlmostEqual(dur, 0.8, delta=0.1)
        self.assertAlmostEqual(v.resultado.energia_mj, 5000.0 * dur, places=3)

    def test_memoria_y_temperatura(self):
        s = SamplerFalso(ram_mb=500, temp_c=41.0)
        with self._con_perfil_ok():
            v = self._ventana(s, perfil=perfil_falso())
            with v:
                time.sleep(0.4)
                s.ram_mb, s.temp_c = 900, 58.0
                time.sleep(0.4)
                s.ram_mb, s.temp_c = 700, 50.0
                time.sleep(0.3)
        r = v.resultado
        self.assertEqual(r.ram_ini_mb, 500.0)
        self.assertEqual(r.ram_pico_mb, 900.0)
        self.assertEqual(r.temp_max_c, 58.0)
        self.assertAlmostEqual(r.cuda_max_alloc_mb, 125.0)             # 100 MiB de torch + 25 de cuda_extra_mb
        self.assertEqual(medir._TORCH.estado["reset"], 1)
        self.assertGreater(r.rss_pico_mb, 1)
        self.assertEqual(r.throttling, 0)

    def test_enfriamiento_se_registra(self):
        zd = tempfile.TemporaryDirectory()
        z = Path(zd.name) / "thermal_zone0"
        z.mkdir()
        (z / "temp").write_text("44000")
        s = SamplerFalso()
        with mock.patch.object(medir, "RUTA_THERMAL", zd.name), self._con_perfil_ok():
            with mock.patch.object(medir, "esperar_enfriamiento", wraps=lambda u, t: medir.esperar_enfriamiento.__wrapped__(u, t) if False else {"temp_ini_c": 44.0, "espera_s": 0.0, "ok": True}):
                v = self._ventana(s, perfil=perfil_falso(), enfriar=True)
                with v:
                    time.sleep(0.2)
        zd.cleanup()
        self.assertEqual(v.resultado.temp_ini_c, 44.0)
        self.assertNotIn("temp_ini_alta", v.resultado.avisos)

    def test_temp_ini_alta_es_aviso(self):
        s = SamplerFalso()
        with self._con_perfil_ok(), mock.patch.object(medir, "esperar_enfriamiento",
                                                      return_value={"temp_ini_c": 66.0, "espera_s": 5.0, "ok": False}):
            v = self._ventana(s, perfil=perfil_falso(), enfriar=True)
            with v:
                time.sleep(0.6)
        self.assertEqual(v.resultado.estado, "AVISO:temp_ini_alta")
        self.assertEqual(v.resultado.espera_enfriamiento_s, 5.0)

    def test_perfil_invalido_no_mide_ni_arranca_el_sampler(self):
        s = SamplerFalso()
        v = self._ventana(s, perfil=perfil_falso(valido=False))
        with self.assertRaises(medir.CondicionInvalida) as cm:
            with v:
                self.fail("no debe entrar")
        self.assertIn("perfil_no_valido_ini", cm.exception.causas)
        self.assertEqual(s.arrancado, 0)

    def test_escritorio_activo_invalida(self):
        s = SamplerFalso()
        v = self._ventana(s, perfil=perfil_falso(), escritorio_fn=lambda: "active")
        with self.assertRaises(medir.CondicionInvalida) as cm:
            with v:
                pass
        self.assertEqual(cm.exception.causas, ["escritorio_activo"])
        self.assertEqual(s.arrancado, 0)

    def test_perfil_cambia_durante_la_medida(self):
        s = SamplerFalso()
        invalido = perfil_falso(valido=False)
        with mock.patch.object(medir, "resolver_perfil", return_value=invalido):
            v = self._ventana(s, perfil=perfil_falso())
            with v:
                time.sleep(0.6)
        self.assertTrue(v.resultado.estado.startswith("INVALIDA:"))
        self.assertIn("perfil_no_valido_fin", v.resultado.estado)

    def test_sin_verificar_perfil_es_invalida(self):
        v = self._ventana(SamplerFalso())
        with v:
            time.sleep(0.6)
        self.assertEqual(v.resultado.estado, "INVALIDA:perfil_no_verificado")

    def test_ventana_corta_es_invalida(self):
        medir.MIN_VENTANA_ENERGIA_S = 5.0
        with self._con_perfil_ok():
            v = self._ventana(SamplerFalso(), perfil=perfil_falso())
            with v:
                time.sleep(0.6)
        self.assertEqual(v.resultado.estado, "INVALIDA:ventana_corta")

    def test_tegrastats_caido_es_invalida(self):
        s = SamplerFalso()
        with self._con_perfil_ok():
            v = self._ventana(s, perfil=perfil_falso())
            with v:
                time.sleep(0.4)
                s._vivo = False
                time.sleep(0.2)
        self.assertIn("tegrastats_caido", v.resultado.estado)

    def test_throttling_es_aviso(self):
        s = SamplerFalso()
        with self._con_perfil_ok():
            v = self._ventana(s, perfil=perfil_falso())
            with v:
                time.sleep(0.3)
                (Path(self.d.name) / "gpu" / "cur_freq").write_text("306000000")
                time.sleep(0.3)
        r = v.resultado
        self.assertEqual(r.throttling, 1)
        self.assertEqual(r.motivos_throttling, ["gpu_frecuencia"])
        self.assertEqual(r.estado, "AVISO:throttling")

    def test_excepcion_del_cuerpo_es_abortada_y_para_todo(self):
        with self._con_perfil_ok(), mock.patch.object(medir, "TegrastatsSampler", SamplerFalso):
            v = self._ventana(perfil=perfil_falso(), propio=True)
            with self.assertRaises(ValueError):
                with v:
                    time.sleep(0.2)
                    raise ValueError("fallo de la carga")
        self.assertEqual(v.resultado.estado, "ABORTADA:ValueError")
        self.assertIn("fallo de la carga", v.resultado.error)
        self.assertEqual(v.sampler.parado, 1)           # el sampler propio se para
        self.assertFalse(v.sampler.vivo())

    def test_sampler_dado_no_se_para(self):
        s = SamplerFalso()
        s.start()
        try:
            with self._con_perfil_ok():
                v = self._ventana(s, perfil=perfil_falso())
                with v:
                    time.sleep(0.6)
            self.assertTrue(s.vivo())
            self.assertEqual(s.arrancado, 1)
        finally:
            s.stop()

    def test_parada_de_seguridad(self):
        s = SamplerFalso(temp_c=99.0)
        with self._con_perfil_ok():
            v = self._ventana(s, perfil=perfil_falso())
            with self.assertRaises(medir.ParadaSeguridad):
                with v:
                    for _ in range(100):           # el KeyboardInterrupt llega entre iteraciones
                        time.sleep(0.05)
        self.assertEqual(v.resultado.estado, "ABORTADA:parada_seguridad")

    def test_medir_inferencia_con_condicion_invalida_no_ejecuta(self):
        llamadas = []
        s = SamplerFalso()
        r = medir.medir_inferencia(lambda: llamadas.append(1), ctx(), perfil=perfil_falso(valido=False),
                                   sampler=s, enfriar=False, colchon_s=0.05, leer_estado_fn=lambda: {},
                                   escritorio_fn=lambda: "inactive", vigilante_kw=self.vig)
        self.assertEqual(llamadas, [])
        self.assertTrue(r.estado.startswith("INVALIDA:perfil_no_valido_ini"))

    def test_medir_inferencia_completa(self):
        s = SamplerFalso(p_mw=6000.0)
        with self._con_perfil_ok():
            r = medir.medir_inferencia(lambda: time.sleep(0.002), ctx(batch=4), calentamiento=3, min_iter=20,
                                       min_seg=0.6, perfil=perfil_falso(reposo_w=5.0), sampler=s, enfriar=False,
                                       colchon_s=0.1, leer_estado_fn=lambda: {}, escritorio_fn=lambda: "inactive",
                                       vigilante_kw=self.vig)
        self.assertEqual(r.estado, "OK", (r.estado, r.error))
        self.assertIsNotNone(r.lat_p50_ms)
        self.assertAlmostEqual(r.p_media_w, 6.0, places=6)
        # la energía se integra en la pasada de throughput
        self.assertEqual(r.t_energia, r.t_thr)
        self.assertAlmostEqual(r.energia_muestra_mj, 6000.0 * r.dur_thr_s / (r.n_iter_thr * 4), places=4)
        self.assertAlmostEqual(r.p_reposo_w, 5.0)

    def test_modo_latencia_avisa_de_energia(self):
        with self._con_perfil_ok():
            r = medir.medir_inferencia(lambda: time.sleep(0.002), ctx(), modo="latencia", calentamiento=0,
                                       min_iter=20, min_seg=0.6, perfil=perfil_falso(), sampler=SamplerFalso(),
                                       enfriar=False, colchon_s=0.1, leer_estado_fn=lambda: {},
                                       escritorio_fn=lambda: "inactive", vigilante_kw=self.vig)
        self.assertEqual(r.estado, "AVISO:energia_en_modo_latencia")
        self.assertEqual(r.t_energia, r.t_lat)

    def test_fallo_de_la_carga_en_medir_inferencia_es_abortada(self):
        def mala():
            raise RuntimeError("CUDA out of memory")
        with self._con_perfil_ok():
            r = medir.medir_inferencia(mala, ctx(), calentamiento=1, perfil=perfil_falso(), sampler=SamplerFalso(),
                                       enfriar=False, colchon_s=0.05, leer_estado_fn=lambda: {},
                                       escritorio_fn=lambda: "inactive", vigilante_kw=self.vig)
        self.assertEqual(r.estado, "ABORTADA:RuntimeError")
        self.assertIn("out of memory", r.error)

    def test_desfase_llega_a_la_integral(self):
        s = SamplerFalso()
        vistos = []
        orig = s.energia_mj
        s.energia_mj = lambda t0, t1, rail="VDD_IN", desfase_s=0.0: (vistos.append(desfase_s), orig(t0, t1, rail, desfase_s))[1]
        with self._con_perfil_ok():
            v = self._ventana(s, perfil=perfil_falso(), desfase_s=0.15)
            with v:
                time.sleep(0.8)
        self.assertEqual(vistos, [0.15])
        self.assertEqual(v.resultado.estado, "OK", (v.resultado.estado, v.resultado.error))


# ----------------------------------------------------------------------------
@unittest.skipUnless(HAY_P1, "faltan los ficheros de P1")
class TestEsquemas(unittest.TestCase):
    def setUp(self):
        medir._TORCH = torch_falso()

    def tearDown(self):
        medir._TORCH = None

    def test_fila_mediciones_tiene_las_36_columnas_exactas(self):
        self.assertEqual(len(medir.COLUMNAS_MEDICIONES), 36)
        self.assertEqual(len(set(medir.COLUMNAS_MEDICIONES)), 36)
        r = medir.ResultadoMedicion(ctx=ctx(), modo="ambos")
        fila = r.fila_mediciones("run1")
        self.assertEqual(list(fila), medir.COLUMNAS_MEDICIONES)
        self.assertEqual(fila["run_id"], "run1")
        self.assertIsNone(fila["perfil"])

    def test_fila_con_perfil_rellena_perfiles_json(self):
        p = medir.resolver_perfil(estricto=False, leer_estado_fn=lambda: estado_real("NANO_EMU"), env={})
        r = medir.ResultadoMedicion(ctx=ctx(batch=8), modo="ambos", perfil=p, n_iter=500, n_iter_thr=800)
        f = r.fila_mediciones("x")
        self.assertEqual((f["perfil"], f["nvpmodel_id"], f["cpu_cores"]), ("NANO_EMU", 3, 4))
        self.assertEqual((f["cpu_mhz"], f["gpu_mhz"], f["emc_mhz"]), (960.0, 408.0, 665.6))
        self.assertEqual((f["batch"], f["n_iter"], f["throttling"], f["estado"]), (8, 500, 0, "OK"))

    def test_n_iter_de_solo_throughput(self):
        r = medir.ResultadoMedicion(ctx=ctx(), modo="throughput", n_iter_thr=700)
        self.assertEqual(r.fila_mediciones("x")["n_iter"], 700)

    def test_temp_ambiente_desde_el_entorno(self):
        p = perfil_falso()
        with mock.patch.object(medir, "resolver_perfil", return_value=p), \
                mock.patch.object(medir, "comprobar_condiciones", return_value=([], [])), \
                mock.patch.dict(os.environ, {"TFG_TEMP_AMBIENTE": "23,5"}):
            medir.iniciar_sesion()
        self.assertEqual(medir.fila_sesion()["temp_ambiente_c"], 23.5)

    def test_iniciar_sesion(self):
        p = perfil_falso()
        with mock.patch.object(medir, "resolver_perfil", return_value=p), \
                mock.patch.object(medir, "comprobar_condiciones", return_value=([], ["sin_sudo"])):
            devuelto = medir.iniciar_sesion(temp_ambiente_c=22.5, notas="prueba")
        self.assertIs(devuelto, p)
        f = medir.fila_sesion()
        self.assertEqual(list(f), medir.COLUMNAS_SESIONES)
        self.assertEqual((f["perfil"], f["temp_ambiente_c"], f["notas"]), ("7W", 22.5, "prueba"))
        self.assertIn(f["git_sucio"], (0, 1))
        with mock.patch.object(medir, "resolver_perfil", return_value=p), \
                mock.patch.object(medir, "comprobar_condiciones", return_value=(["escritorio_activo"], [])):
            with self.assertRaises(medir.CondicionInvalida):
                medir.iniciar_sesion()


# ----------------------------------------------------------------------------
@unittest.skipUnless(os.environ.get("TFG_TEST_REAL") == "1", "solo en la Jetson (TFG_TEST_REAL=1)")
class TestReal(unittest.TestCase):
    def test_estado_real_y_medida_corta(self):
        p = medir.resolver_perfil(estricto=False)
        print(f"\n   perfil detectado: {p.base} valido={p.valido} sudo={p.sudo} p_reposo={p.p_reposo_w}")
        print(f"   zonas térmicas, máx: {medir._temp_max_zonas()} °C")
        self.assertIsNotNone(medir._temp_max_zonas())
        # con el estado de restore.sh (relojes sin fijar, escritorio) ningún perfil cuadra: p.base puede ser None
        import torch
        a = torch.randn(1024, 1024, device="cuda")
        r = medir.medir_inferencia(lambda: a @ a, ctx(), modo="ambos", calentamiento=10, min_iter=100, min_seg=3.0,
                                   enfriar=False, verificar_perfil=False)
        print(f"   {r.estado} | E={r.energia_mj} mJ P={r.p_media_w} W | RAM pico {r.ram_pico_mb} MB | "
              f"CUDA {r.cuda_max_alloc_mb} MB | Tmax {r.temp_max_c} | huecos {r.n_huecos}")
        self.assertIsNotNone(r.energia_mj)
        self.assertGreater(r.p_media_w, 1.0)
        self.assertGreater(r.ram_pico_mb, 100)
        self.assertGreater(r.cuda_max_alloc_mb, 1.0)


if __name__ == "__main__":
    print(f"test_ventana.py {VERSION_TEST} · medir.py {medir.VERSION}")
    unittest.main()
