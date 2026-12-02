# -*- coding: utf-8 -*-
"""Piezas falsas compartidas por los tests de EXP-P2 (no es un test)."""
import time
import types

import medir


class SamplerFalso:
    """Imita TegrastatsSampler con una potencia constante (o una función del tiempo)."""

    def __init__(self, p_mw=5000.0, ram_mb=500, temp_c=40.0, hz=20.0, p_fn=None, **ignorados):
        self.p_mw, self.ram_mb, self.temp_c, self.hz, self.p_fn = p_mw, ram_mb, temp_c, hz, p_fn
        self.muestras = []
        self._vivo = False
        self.arrancado = 0
        self.parado = 0

    def _nueva(self):
        t = time.monotonic()
        p = self.p_fn(t) if self.p_fn else self.p_mw
        return medir.Muestra(t=t, fecha_txt="", ram_usada_mb=self.ram_mb, ram_total_mb=7620, swap_usada_mb=0,
                             temp_c={"tj": self.temp_c, "gpu": self.temp_c - 1}, p_mw={"VDD_IN": p})

    def start(self, timeout_s=5.0):
        self._vivo = True
        self.arrancado += 1
        self.muestras.append(self._nueva())
        import threading
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()

    def _bucle(self):
        while self._vivo:
            time.sleep(1.0 / self.hz)
            self.muestras.append(self._nueva())

    def stop(self):
        self._vivo = False
        self.parado += 1

    def vivo(self):
        return self._vivo

    def ultima(self):
        return self.muestras[-1] if self.muestras else None

    def huecos(self):
        return []

    def serie(self, rail="VDD_IN"):
        ms = list(self.muestras)
        return [m.t for m in ms], [m.p_mw[rail] for m in ms]

    def energia_mj(self, t0, t1, rail="VDD_IN", desfase_s=0.0):
        t, p = self.serie(rail)
        return medir.integrar_trapecio(t, p, t0, t1, desfase_s=desfase_s)


class _EventoFalso:
    def __init__(self, enable_timing=False):
        self.t = None

    def record(self):
        self.t = time.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, otro):
        return (otro.t - self.t) * 1000.0


def torch_falso(max_alloc_bytes=100 * 2 ** 20):
    estado = {"reset": 0, "sync": 0}

    def sync():
        estado["sync"] += 1

    def reset():
        estado["reset"] += 1

    cuda = types.SimpleNamespace(Event=_EventoFalso, is_available=lambda: True, synchronize=sync,
                                 reset_peak_memory_stats=reset,
                                 max_memory_allocated=lambda: max_alloc_bytes)
    t = types.SimpleNamespace(cuda=cuda, __version__="falso")
    t.estado = estado
    return t
