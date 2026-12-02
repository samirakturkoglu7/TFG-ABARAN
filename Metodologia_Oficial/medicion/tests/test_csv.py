#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXP-P2 · medicion/tests/test_csv.py   (VERSION_TEST = "P2-3e-v1")

Escritura de mediciones.csv, etapas.csv y sesiones.csv: esquema exacto, run_id, duplicados (D12),
cabeceras ajenas, ficheros truncados, celdas vacías y escritura CONCURRENTE de varios procesos.

    cd Metodologia_Oficial/medicion && python3 tests/test_csv.py -v
"""
import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

VERSION_TEST = "P2-3e-v1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import medir  # noqa: E402


def fila(run_id="r1", estado="OK", **kw):
    f = {c: None for c in medir.COLUMNAS_MEDICIONES}
    f.update({"run_id": run_id, "fase": "infer", "estado": estado, "modelo": "m", "batch": 1, "error": ""})
    f.update(kw)
    return f


def leer(ruta):
    with open(ruta, newline="") as fh:
        return list(csv.DictReader(fh))


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.ruta = Path(self.d.name) / "sub" / "mediciones.csv"

    def tearDown(self):
        self.d.cleanup()


class TestRunId(unittest.TestCase):
    ARGS = ("7W", "infer", "resnet18", None, None, "tensorrt", "fp16", 8, 1)

    def test_determinista_y_legible(self):
        a, b = medir.generar_run_id(*self.ARGS), medir.generar_run_id(*self.ARGS)
        self.assertEqual(a, b)
        self.assertRegex(a, r"^infer_resnet18_tensorrt_fp16_b8_r1_[0-9a-f]{8}$")

    def test_cada_campo_cambia_el_id(self):
        base = medir.generar_run_id(*self.ARGS)
        cambios = [("MAXN", 0), ("7W|cores=2", 0), ("train", 1), ("otro", 2), (4, 3), (2, 4), ("pytorch", 5),
                   ("fp32", 6), (16, 7), (2, 8)]
        for valor, i in cambios:
            a = list(self.ARGS)
            a[i] = valor
            self.assertNotEqual(medir.generar_run_id(*a), base, (i, valor))

    def test_acepta_un_perfil(self):
        p = type("P", (), {"cadena": "7W"})()
        self.assertEqual(medir.generar_run_id(p, *self.ARGS[1:]), medir.generar_run_id("7W", *self.ARGS[1:]))

    def test_modelo_con_caracteres_raros(self):
        rid = medir.generar_run_id("7W", "infer", "mi modelo/v2 (x)", None, None, "pytorch", "fp32", 1, 1)
        self.assertNotRegex(rid, r"[ /()]")


class TestMediciones(Base):
    def test_crea_cabecera_y_directorio(self):
        medir.escribir_medicion(fila(), self.ruta)
        txt = self.ruta.read_text().splitlines()
        self.assertEqual(txt[0], ",".join(medir.COLUMNAS_MEDICIONES))
        self.assertEqual(len(txt), 2)

    def test_no_repite_cabecera(self):
        medir.escribir_medicion(fila("a"), self.ruta)
        medir.escribir_medicion(fila("b"), self.ruta)
        self.assertEqual(self.ruta.read_text().count("run_id,timestamp"), 1)
        self.assertEqual([f["run_id"] for f in leer(self.ruta)], ["a", "b"])

    def test_none_y_nan_son_celdas_vacias_y_los_floats_van_y_vuelven(self):
        medir.escribir_medicion(fila(lat_media_ms=0.1 + 0.2, lat_p50_ms=float("nan"), lat_p99_ms=None,
                                     throughput_mps=float("inf"), throttling=True), self.ruta)
        f = leer(self.ruta)[0]
        self.assertEqual(float(f["lat_media_ms"]), 0.1 + 0.2)
        self.assertEqual((f["lat_p50_ms"], f["lat_p99_ms"], f["throughput_mps"]), ("", "", ""))
        self.assertEqual(f["throttling"], "1")

    def test_error_con_comas_y_saltos_de_linea(self):
        medir.escribir_medicion(fila(estado="ABORTADA:RuntimeError", error='falló, "mal"\nlínea 2'), self.ruta)
        self.assertEqual(leer(self.ruta)[0]["error"], 'falló, "mal"\nlínea 2')

    def test_clave_desconocida(self):
        with self.assertRaises(medir.CsvError):
            medir.escribir_medicion(dict(fila(), columna_inventada=1), self.ruta)
        self.assertFalse(self.ruta.exists())

    def test_cabecera_ajena_no_se_toca(self):
        self.ruta.parent.mkdir(parents=True)
        original = "a,b,c\n1,2,3\n"
        self.ruta.write_text(original)
        with self.assertRaises(medir.CsvError):
            medir.escribir_medicion(fila(), self.ruta)
        self.assertEqual(self.ruta.read_text(), original)

    def test_fichero_truncado(self):
        medir.escribir_medicion(fila("a"), self.ruta)
        with open(self.ruta, "a") as f:
            f.write("b,2026-01-01,7W")                    # una escritura anterior cortada a medias
        antes = self.ruta.read_text()
        with self.assertRaises(medir.CsvError):
            medir.escribir_medicion(fila("c"), self.ruta)
        self.assertEqual(self.ruta.read_text(), antes)

    def test_estado_y_fase_validos(self):
        for malo in ("", "BIEN", "ok", "AVISO:", "INVALIDA"):
            with self.assertRaises(medir.CsvError, msg=malo):
                medir.escribir_medicion(fila(estado=malo), self.ruta)
        with self.assertRaises(medir.CsvError):
            medir.escribir_medicion(fila(fase="test"), self.ruta)
        with self.assertRaises(medir.CsvError):
            medir.escribir_medicion(fila(run_id=""), self.ruta)

    def test_estados_validos(self):
        for i, e in enumerate(("OK", "AVISO:throttling", "AVISO:a;b", "INVALIDA:escritorio_activo", "ABORTADA:ValueError")):
            medir.escribir_medicion(fila(f"r{i}", e), self.ruta, duplicados="permitir")
        self.assertEqual(len(leer(self.ruta)), 5)

    def test_duplicado_ok_o_aviso_es_error(self):
        for estado in ("OK", "AVISO:throttling"):
            ruta = Path(self.d.name) / f"{estado[:2]}.csv"
            medir.escribir_medicion(fila("x", estado), ruta)
            with self.assertRaises(medir.CsvError) as cm:
                medir.escribir_medicion(fila("x", "OK"), ruta)
            self.assertIn("duplicado", str(cm.exception))
            self.assertEqual(len(leer(ruta)), 1)

    def test_tras_invalida_o_abortada_se_puede_repetir(self):
        medir.escribir_medicion(fila("x", "INVALIDA:perfil_no_valido_ini"), self.ruta)
        medir.escribir_medicion(fila("x", "ABORTADA:ValueError"), self.ruta)
        medir.escribir_medicion(fila("x", "OK"), self.ruta)
        self.assertEqual([f["estado"] for f in leer(self.ruta)], ["INVALIDA:perfil_no_valido_ini", "ABORTADA:ValueError", "OK"])
        with self.assertRaises(medir.CsvError):
            medir.escribir_medicion(fila("x", "INVALIDA:otra"), self.ruta)    # ya hay una OK: no se admite nada más

    def test_duplicados_permitir(self):
        medir.escribir_medicion(fila("x"), self.ruta)
        medir.escribir_medicion(fila("x"), self.ruta, duplicados="permitir")
        self.assertEqual(len(leer(self.ruta)), 2)


class TestEtapasYSesion(Base):
    def _filas(self, rid):
        return [{"run_id": rid, "fase": "train", "etapa": e, "n": 3, "media_ms": 1.0, "p50_ms": 1.0, "p95_ms": 1.2,
                 "total_s": 0.1, "porcentaje_total": 50.0} for e in ("forward", "backward")]

    def test_etapas_esquema_y_duplicados(self):
        r = Path(self.d.name) / "etapas.csv"
        medir.escribir_etapas(self._filas("a"), r)
        self.assertEqual(r.read_text().splitlines()[0], ",".join(medir.COLUMNAS_ETAPAS))
        medir.escribir_etapas(self._filas("b"), r)
        with self.assertRaises(medir.CsvError):
            medir.escribir_etapas(self._filas("a"), r)
        self.assertEqual(len(leer(r)), 4)
        with self.assertRaises(medir.CsvError):
            medir.escribir_etapas([dict(self._filas("c")[0], inventada=1)], r)

    def test_etapas_duplicadas_en_la_misma_llamada(self):
        r = Path(self.d.name) / "etapas.csv"
        with self.assertRaises(medir.CsvError):
            medir.escribir_etapas(self._filas("a") + self._filas("a"), r)
        self.assertFalse(r.exists() and r.read_text().count("\n") > 1)

    def test_sesion(self):
        r = Path(self.d.name) / "sesiones.csv"
        f = {c: None for c in medir.COLUMNAS_SESIONES}
        f.update({"sesion_id": "s1", "perfil": "7W", "temp_ambiente_c": 22.5, "git_sucio": 0})
        medir.escribir_sesion(f, r)
        self.assertEqual(r.read_text().splitlines()[0], ",".join(medir.COLUMNAS_SESIONES))
        self.assertEqual(leer(r)[0]["temp_ambiente_c"], "22.5")


class TestRegistrar(Base):
    def _resultado(self, estado):
        c = medir.ContextoMedida(fase="train", modelo="m", tamano_bc=None, kd=None, runtime="pytorch",
                                 precision="fp32", batch=4, repeticion=2, seed=1)
        r = medir.ResultadoMedicion(ctx=c, modo="ambos", n_iter=10, estado=estado)
        r.t_energia = None
        return r

    def _etapas(self):
        with medir.Etapas("train", sync_cada=1) as et:
            with et.etapa("forward"):
                pass
        return et

    def test_ok_escribe_medicion_y_etapas(self):
        re, rm = Path(self.d.name) / "e.csv", self.ruta
        rid = medir.registrar_medicion(self._resultado("OK"), self._etapas(), rm, re)
        self.assertEqual(leer(rm)[0]["run_id"], rid)
        self.assertEqual({f["run_id"] for f in leer(re)}, {rid})
        self.assertEqual({f["etapa"] for f in leer(re)}, {"forward", "total_extremo_a_extremo"})

    def test_invalida_no_escribe_etapas(self):
        re = Path(self.d.name) / "e.csv"
        medir.registrar_medicion(self._resultado("INVALIDA:escritorio_activo"), self._etapas(), self.ruta, re)
        self.assertEqual(len(leer(self.ruta)), 1)
        self.assertFalse(re.exists())

    def test_misma_medida_dos_veces_falla(self):
        medir.registrar_medicion(self._resultado("OK"), None, self.ruta)
        with self.assertRaises(medir.CsvError):
            medir.registrar_medicion(self._resultado("OK"), None, self.ruta)


class TestConcurrencia(Base):
    def test_varios_procesos_a_la_vez(self):
        ruta = Path(self.d.name) / "c.csv"
        ps = [subprocess.Popen([sys.executable, str(Path(medir.__file__)), "escritor-csv", "--ruta", str(ruta),
                                "--id", str(k), "--filas", "60"]) for k in range(6)]
        self.assertEqual([p.wait() for p in ps], [0] * 6)
        filas = leer(ruta)
        self.assertEqual(len(filas), 360)
        self.assertEqual(len({f["run_id"] for f in filas}), 360)
        self.assertEqual(ruta.read_text().count("run_id,timestamp"), 1)
        for f in filas:
            self.assertEqual(len(f), 36)
            self.assertNotIn(None, f.values())

    def test_cli_probar_csv(self):
        ruta = Path(self.d.name) / "p.csv"
        r = subprocess.run([sys.executable, str(Path(medir.__file__)), "probar-csv", "--ruta", str(ruta),
                            "--procesos", "4", "--filas", "30"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("RESULTADO: OK", r.stdout)


if __name__ == "__main__":
    print(f"test_csv.py {VERSION_TEST} · medir.py {medir.VERSION}")
    unittest.main()
