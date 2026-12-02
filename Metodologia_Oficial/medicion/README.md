# medicion/ · Instrumento de medida (EXP-P2)

`medir.py` mide **latencia, throughput, energía y memoria** de inferencias y entrenamientos en la Jetson Orin Nano y
escribe `resultados/mediciones.csv`, `etapas.csv` y `sesiones.csv`. Es el único módulo que P3-P8 deben usar para medir.
Validación completa: `P2/resultados/validacion_p2/validacion_p2.md`. Versión: `python3 medicion/medir.py version`.

## 1. Condiciones obligatorias (si fallan, la medida sale `INVALIDA` y no se ejecuta)
1. **Sin escritorio** (`multi-user.target`), en consola de texto, sin SSH durante la medida.
2. **Perfil aplicado y verificado**: relojes fijos (`jetson_clocks`), ventilador fijo (pwm1=255), todo lo de `P1/perfiles/perfiles.json`.
   Se aplica con `P1/perfiles/set_profile.sh` (lo hace el lanzador). Cambiar de grupo de TPC (7W/NANO_EMU <-> MAXN/25W/15W) exige reinicio.
3. **Temperatura de partida <= 50 °C**: `medir.py` espera a enfriar antes de cada medida (hasta 600 s).
4. **Ventana de energía >= 10 s** (si no, `INVALIDA:ventana_corta`) y **calentamiento previo de 3 s** con la carga puesta (`min_calent_s`).
5. Anota la **temperatura ambiente** (`export TFG_TEMP_AMBIENTE=22`; el lanzador la pide). Va a `sesiones.csv`.
Se vigila durante la medida: throttling (frecuencia < 98 % de la esperada o T > 85 °C = aviso) y parada de seguridad a T > 95 °C.

## 2. Ejemplo: inferencia
```python
import sys; sys.path.insert(0, "Metodologia_Oficial/medicion")
import medir

medir.iniciar_sesion()                       # una vez por proceso: comprueba perfil/condiciones, apunta la sesión
medir.escribir_sesion(medir.fila_sesion())

ctx = medir.ContextoMedida(fase="infer", modelo="cnn_tiny", tamano_bc=None, kd=None, runtime="pytorch",
                           precision="fp32", batch=8, repeticion=1, seed=123)
def infer():                                 # UNA inferencia completa; no sincronices dentro
    with torch.no_grad():
        modelo(x)

r = medir.medir_inferencia(infer, ctx)       # modo="ambos": latencia (eventos CUDA) + throughput + energía + memoria
print(r.estado, r.lat_p50_ms, r.throughput_mps, r.energia_muestra_mj)
medir.registrar_medicion(r)                  # fila en resultados/mediciones.csv (también si es INVALIDA/ABORTADA)
```
`r.estado`: `OK` | `AVISO:<causas>` | `INVALIDA:<causas>` (no se midió) | `ABORTADA:<error>`. Solo OK/AVISO son datos.
Un run OK/AVISO no se puede registrar dos veces: sube `repeticion`.

## 3. Ejemplo: entrenamiento (protocolo D20)
```python
def bucle(et):                               # et es un Etapas, o None en la pasada sin cronometrar
    nada = contextlib.nullcontext()
    e = (lambda n: et.etapa(n)) if et is not None else (lambda n: nada)
    for _ in range(epocas):
        for x, y in datos:
            with e("carga_datos"):  x, y = x.cuda(), y.cuda()
            with e("forward"):      perdida = crit(modelo(x), y)
            with e("backward"):     opt.zero_grad(set_to_none=True); perdida.backward()
            with e("optim_step"):   opt.step()
        with e("validacion"):       validar()

ctx = medir.ContextoMedida(fase="train", modelo="cnn_tiny", ..., batch=32, repeticion=1, seed=123)
r, et = medir.medir_entrenamiento(bucle, ctx, n_muestras=epocas * len(datos) * 32, n_pasos=epocas * len(datos),
                                  calentar_fn=lambda: unos_pasos(20))   # trabajo real de calentamiento (>= 3 s)
medir.registrar_medicion(r, etapas=et)       # mediciones.csv + etapas.csv
```
Dos pasadas: (1) `bucle(Etapas)` con sincronización en cada etapa -> desglose exacto por etapa; (2) `bucle(None)` dentro de la ventana de
energía -> tiempo, energía y memoria **sin** el coste de cronometrar. `lat_media_ms` = tiempo medio por paso (no hay p50/p95).
Etapas canónicas de `train`: `carga_datos, forward, forward_teacher, backward, optim_step, validacion`. Con `calentar_fn=None` sale
`AVISO:sin_precalentamiento` (la energía queda ~0,4 s x ΔP baja). Ejemplo ejecutable: `python3 medicion/medir.py demo-etapas --protocolo`.

## 4. Plantilla de lanzamiento sin escritorio (P3-P8)
Un bloque por grupo de TPC: primero todo lo de 7W, reinicio, luego todo lo de MAXN, y `restore.sh` al final.
```bash
cd ~/ABARAN/TFG-GIT/TFG-ABARAN/Metodologia_Oficial
export TFG_TEMP_AMBIENTE=22                  # la de la sala
# Perfil + comprobaciones + comando. Si el grupo de TPC cambia: avisa, haces `sudo nvpmodel -m <ID>` (YES), reinicias y repites el comando.
bash P2/scripts/p2_lanzar.sh 7W --siguiente "bash P2/scripts/p2_lanzar.sh MAXN -- python3 P3/scripts/mi_experimento.py" \
     -- python3 P3/scripts/mi_experimento.py 2>&1 | tee P3/resultados/consola_7W.txt
# Restricciones (cores, memoria, fracción de GPU): --restr "cores=2|mem=2g"
# Al terminar TODO: bash P1/perfiles/restore.sh && sudo systemctl set-default graphical.target && sudo reboot
```
El script del experimento hace `iniciar_sesion()` y `medir_*` como en los ejemplos. El lanzador exporta `TFG_PERFIL` y `TFG_TEMP_AMBIENTE`.
Las comprobaciones de `medir.py` NO sustituyen al lanzador: sin él el perfil no se aplica.

## 5. Valores por defecto y por qué (de la validación)
| parámetro | valor | motivo |
|---|---|---|
| `min_calent_s` | 3 s | el sensor tarda ~0,29 s (tau50): una ventana que empieza con la carga recién encendida pierde ~0,4 s x ΔP (error -6,7 % en 6 s). Tras 1,5 s el error es <0,1 % |
| `desfase_s` | 0 | desplazar la ventana no corrige el sesgo (-6,7 % -> -4,5 %); lo corrige el calentamiento |
| `Etapas(sync_cada)` | 1 | con N > 1 la suma de etapas se sesga (+37 % con N=10) y `forward` sale -10/-13 %. El coste de N=1 (+53 %) no importa: el tiempo y la energía se miden en la pasada sin cronometrar |
| reposo de la energía neta | el propio (`P2/resultados/reposo_medir.csv`) | el de P1 es ~1,5 % mayor (más actividad de CPU al medirlo); restar un reposo distinto de la instrumentación daría una neta ~3 % baja en 7W |
| muestreador | tegrastats 100 ms + vigilante 0,5 s | efecto observador en la latencia +0,005 % (7W) |

## 6. Límites conocidos (decláralos en la memoria)
- **Resolución de VDD_IN: ~40 mW** (valor instantáneo del INA3221). Con energías por muestra muy pequeñas (batch 1, modelos diminutos) la neta puede quedar dentro del ruido: compara con el reposo (`p_reposo_w`) y con `cuda`/`ram` del mismo run.
- **Un solo sensor**: tegrastats y sysfs leen el mismo INA3221: se valida la lectura, no la exactitud absoluta (no hay medidor externo).
- **La energía neta incluye la fuga térmica**: el reposo se midió a ~38-41 °C y las cargas calientan hasta ~57 °C (MAXN). En la validación la neta varió <0,4 % con Tmax 50-57 °C.
- **`ram_pico_mb` (tegrastats, ~9 Hz) incluye el contexto CUDA** (~0,7-0,8 GB) y es un mínimo del pico real; para el modelo usa `cuda_max_alloc_mb`.
- **Efecto observador medido solo en 7W** (carga de 16 ms/iteración). En MAXN no se midió.
- 7W no acota VDD_IN: la etiqueta del modo no es un tope de potencia (media 8-11 W en las cargas de prueba).
- El entrenamiento necesita una ejecución de >= 10 s; `interrupt_main` no interrumpe una llamada CUDA bloqueada (la parada de seguridad puede tardar).
- Una carga de 7W gasta MÁS energía por muestra que en MAXN en cargas limitadas por cálculo (129 frente a 73 mJ en la matmul de prueba).

## 7. Comandos y tests
```
python3 medicion/medir.py estado | enfriar | probar-sampler | demo-inferencia | demo-etapas | version
cd medicion && for t in parser inferencia etapas ventana csv entrenamiento validar; do python3 tests/test_$t.py | tail -n 3; done
python3 medicion/validar_p2.py bloque 7W|MAXN      # validación (desde p2_lanzar.sh)
python3 medicion/validar_p2.py informe             # regenera validacion_p2.md
```
