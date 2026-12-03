#!/usr/bin/env python3
"""
EXP-P3 · Paso 4 · Modelos de denoising para P3-P8.
Marcador de versión: EXP-P3-paso4-v1

Contenido:
  - UNet1D(ancho, profundidad, kernel): Conv1d + BatchNorm + ReLU (x2 por bloque), MaxPool1d,
    ConvTranspose1d, skip connections y salida RESIDUAL: salida = entrada - ruido estimado (D48).
  - ExtractorMapas: hooks de forward sobre los encoders y el bottleneck (para AKD), sin tocar forward().
  - mapa_atencion(): mapa de atención normalizado (Zagoruyko y Komodakis, 2017), independiente del nº de canales.
  - Identidad: devuelve una copia de la entrada (1 kernel de copia): suelo de coste fijo (D49).
  - contar_parametros(), contar_macs(): para el dimensionado del Paso 5.
  - crear_modelo(nombre): fábrica única que usarán entrenar.py y P4-P8 ("unet<ancho>" o "identidad").

Prueba (CPU o GPU):
    python3 Metodologia_Oficial/P3/modelos.py --prueba
"""
import argparse
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

VERSION = "EXP-P3-paso4-v1"

# Hiperparámetros de arquitectura fijados (D47). Solo el ancho varía entre teacher y students.
PROFUNDIDAD = 4
KERNEL = 5
LONGITUD = 1024
CANALES_ENTRADA = 2
ANCHOS_DIMENSIONADO = (4, 8, 16, 32, 64, 96)
# Valores de la columna kd de mediciones.csv y calidad.csv en TODO el TFG (A9, D50)
KD_VALORES = ("no", "resp", "akd")


class BloqueConv(nn.Module):
    """Dos capas Conv1d -> BatchNorm1d -> ReLU. 'same' padding: la longitud no cambia."""

    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.red = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.red(x)


class UNet1D(nn.Module):
    """UNet 1D. Canales por nivel: ancho·2^i (i = 0..profundidad-1); bottleneck: ancho·2^profundidad.
    Longitudes: 1024, 512, 256, 128 en los encoders y 64 en el bottleneck (profundidad 4)."""

    def __init__(self, ancho=16, profundidad=PROFUNDIDAD, kernel=KERNEL, c_in=CANALES_ENTRADA):
        super().__init__()
        self.ancho, self.profundidad, self.kernel = ancho, profundidad, kernel
        canales = [ancho * 2 ** i for i in range(profundidad)]
        self.encoders = nn.ModuleList()
        c = c_in
        for co in canales:
            self.encoders.append(BloqueConv(c, co, kernel))
            c = co
        self.pool = nn.MaxPool1d(2)
        self.bottleneck = BloqueConv(c, ancho * 2 ** profundidad, kernel)
        c = ancho * 2 ** profundidad
        self.subidas = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for co in reversed(canales):
            self.subidas.append(nn.ConvTranspose1d(c, co, kernel_size=2, stride=2))
            self.decoders.append(BloqueConv(2 * co, co, kernel))     # 2·co: concatenación con el skip
            c = co
        self.cabeza = nn.Conv1d(c, c_in, kernel_size=1)               # estima el RUIDO (2 canales)

    def forward(self, x):
        skips = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)
        h = self.bottleneck(h)
        for sub, dec, s in zip(self.subidas, self.decoders, reversed(skips)):
            h = sub(h)
            h = dec(torch.cat([h, s], dim=1))
        ruido = self.cabeza(h)
        return x - ruido                                               # salida residual (D48)

    def modulos_mapas(self):
        """Módulos cuyas salidas se usan en AKD: cada encoder y el bottleneck (profundidad + 1 mapas)."""
        return list(self.encoders) + [self.bottleneck]


class Identidad(nn.Module):
    """Devuelve una copia de la entrada. En PyTorch lanza exactamente 1 kernel de copia en GPU:
    mide el coste fijo (llamada, lanzamiento, sincronización) sin cálculo útil (D49)."""

    def forward(self, x):
        return x.clone()


class ExtractorMapas:
    """Registra hooks de forward y guarda las salidas de los módulos indicados.
    Uso:
        with ExtractorMapas(modelo) as ext:
            y = modelo(x)
            mapas = ext.mapas          # lista de tensores (B, C_i, L_i)
    Los hooks se quitan al salir del 'with'; fuera de él el modelo no cambia (exportable a ONNX)."""

    def __init__(self, modelo, modulos=None):
        self.modulos = modulos if modulos is not None else modelo.modulos_mapas()
        self.mapas = []
        self._hooks = []

    def _guardar(self, _mod, _ent, sal):
        self.mapas.append(sal)

    def __enter__(self):
        self.mapas = []
        self._hooks = [m.register_forward_hook(self._guardar) for m in self.modulos]
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        return False


def mapa_atencion(f, p=2, eps=1e-12):
    """Mapa de atención espacial: media sobre canales de |F|^p, aplanado y normalizado L2.
    f: (B, C, L) -> (B, L). No depende de C, así que teacher y students con distinto ancho
    (y la MISMA profundidad) producen mapas comparables."""
    a = f.abs().pow(p).mean(dim=1)
    return F.normalize(a, p=2, dim=1, eps=eps)     # divide por max(||a||, eps): norma exactamente 1


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


def contar_macs(modelo, longitud=LONGITUD, batch=1):
    """MACs (multiplicaciones-acumulaciones) de Conv1d y ConvTranspose1d para una pasada.
    No cuenta BN, ReLU, pool ni concatenaciones (son memoria, no aritmética densa)."""
    total = [0]

    def hook(mod, ent, sal):
        if isinstance(mod, nn.Conv1d):
            total[0] += sal.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0]
        elif isinstance(mod, nn.ConvTranspose1d):
            total[0] += ent[0].numel() * mod.out_channels * mod.kernel_size[0]

    hs = [m.register_forward_hook(hook) for m in modelo.modules()
          if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d))]
    dispositivo = next(modelo.parameters()).device if any(True for _ in modelo.parameters()) else "cpu"
    with torch.no_grad():
        modelo(torch.zeros(batch, CANALES_ENTRADA, longitud, device=dispositivo))
    for h in hs:
        h.remove()
    return total[0]


def crear_modelo(nombre):
    """Fábrica: 'identidad' o 'unet<ancho>' (p. ej. 'unet16')."""
    if nombre == "identidad":
        return Identidad()
    if nombre.startswith("unet"):
        return UNet1D(ancho=int(nombre[4:]))
    raise ValueError(f"modelo desconocido: {nombre}")


# ---------------------------------------------------------------------------
def _prueba(dispositivo):
    ok = True
    print(f"[{VERSION}] torch {torch.__version__}, dispositivo {dispositivo}")
    print(f"arquitectura: profundidad={PROFUNDIDAD}, kernel={KERNEL}, longitud={LONGITUD}")

    # 1. Formas de entrada y salida, batch 1 y 32
    for b in (1, 32):
        m = UNet1D(16).to(dispositivo).eval()
        x = torch.randn(b, 2, LONGITUD, device=dispositivo)
        with torch.no_grad():
            y = m(x)
        bien = tuple(y.shape) == (b, 2, LONGITUD)
        ok &= bien
        print(f"forma unet16 batch {b}: entrada {tuple(x.shape)} -> salida {tuple(y.shape)} {'OK' if bien else 'MAL'}")

    # 2. Salida residual: con la cabeza a cero, la salida debe ser exactamente la entrada
    m = UNet1D(8).to(dispositivo).eval()
    nn.init.zeros_(m.cabeza.weight)
    nn.init.zeros_(m.cabeza.bias)
    x = torch.randn(4, 2, LONGITUD, device=dispositivo)
    with torch.no_grad():
        dif = (m(x) - x).abs().max().item()
    ok &= dif == 0.0
    print(f"residual con cabeza a cero: max|salida - entrada| = {dif:.3e} {'OK' if dif == 0.0 else 'MAL'}")

    # 3. Hooks y mapas de atención: mismas longitudes en teacher y student de distinto ancho
    x = torch.randn(3, 2, LONGITUD, device=dispositivo)
    formas = {}
    for ancho in (8, 32):
        m = UNet1D(ancho).to(dispositivo).eval()
        with torch.no_grad(), ExtractorMapas(m) as ext:
            m(x)
        formas[ancho] = [tuple(f.shape) for f in ext.mapas]
        att = [tuple(mapa_atencion(f).shape) for f in ext.mapas]
        normas = [round(mapa_atencion(f).norm(dim=1).mean().item(), 4) for f in ext.mapas]
        print(f"unet{ancho}: mapas {formas[ancho]}")
        print(f"unet{ancho}: atención {att}, norma L2 media {normas}")
        quedan = sum(len(mod._forward_hooks) for mod in m.modules())
        ok &= quedan == 0
        print(f"unet{ancho}: hooks restantes tras el with = {quedan} {'OK' if quedan == 0 else 'MAL'}")
    iguales = [a[2] for a in formas[8]] == [a[2] for a in formas[32]]
    ok &= iguales
    print(f"longitudes de mapas iguales entre anchos: {'OK' if iguales else 'MAL'}")

    # 4. Identidad
    mi = Identidad()
    y = mi(x)
    bien = torch.equal(y, x) and y.data_ptr() != x.data_ptr()
    ok &= bien
    print(f"identidad: igual a la entrada y en memoria distinta: {'OK' if bien else 'MAL'}")

    # 5. Parámetros y MACs por ancho
    print("ancho | parametros | MB_fp32 | MACs_batch1 (M)")
    for ancho in ANCHOS_DIMENSIONADO:
        m = UNet1D(ancho).to(dispositivo).eval()
        n = contar_parametros(m)
        macs = contar_macs(m)
        print(f"{ancho:5d} | {n:10d} | {n * 4 / 1e6:7.2f} | {macs / 1e6:10.1f}")
        del m
    print(f"identidad | 0 | 0.00 | 0.0")
    print(f"[{VERSION}] {'PRUEBA OK' if ok else 'PRUEBA CON FALLOS'}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="EXP-P3: modelos de denoising (UNet1D, identidad).")
    ap.add_argument("--prueba", action="store_true", help="ejecuta las pruebas de formas, hooks y tamaños")
    ap.add_argument("--cpu", action="store_true", help="fuerza CPU aunque haya CUDA")
    args = ap.parse_args(argv)
    if not args.prueba:
        ap.print_help()
        return 0
    dispositivo = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    return _prueba(dispositivo)


if __name__ == "__main__":
    sys.exit(main())
